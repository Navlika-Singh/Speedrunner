"""
Tool-integrated reasoning client: wraps vLLM's OpenAI-compatible API with an
execute_python tool, using vLLM's *native* tool-calling parser (not a
hand-rolled prompt-based parser). Sources:
  - vLLM tool calling docs: https://docs.vllm.ai/en/latest/features/tool_calling/
    ("--enable-auto-tool-choice", "--tool-call-parser hermes" for Qwen models)
  - Qwen's official Function Calling guide:
    https://qwen.readthedocs.io/en/latest/framework/function_call.html
    ("For Qwen3, the chat template in tokenizer_config.json has already
    included support for the Hermes-style tool use" -- no --chat-template
    override needed, unlike Llama/Mistral)
  - vLLM reasoning + tool calling together:
    https://docs.vllm.ai/en/latest/features/reasoning_outputs/

Requires the server launched with (see models.py's "qwen3-32b-agentic" entry
+ launch_vllm.sh, which wires this up automatically):
  --enable-auto-tool-choice --tool-call-parser hermes --reasoning-parser qwen3

Deliberately NON-streaming. vLLM's hermes tool-call parser has a known rough
edge in streaming mode where structured tool_calls can arrive as unparsed
raw text instead (vllm-project/vllm#31871). Non-streaming chat completions
give the fully-parsed message.tool_calls reliably, at the cost of losing the
live token-by-token progress view the plain baseline client has. As a
fallback for the case where a tool call ever *does* leak through as raw
text instead of a structured tool_calls entry, we still run extract.py's
boxed-answer parser over the final content.
"""
import json
import re
import time
from pathlib import Path
from typing import Optional

import aiohttp
from dataclasses import dataclass

from models import ModelConfig
from sandbox import run_python

EXECUTE_PYTHON_TOOL = {
    "type": "function",
    "function": {
        "name": "execute_python",
        "description": (
            "Execute Python code in a fresh interpreter and return its stdout/stderr. "
            "Use this for any arithmetic, algebraic simplification, combinatorial "
            "enumeration, or verification you would otherwise do by hand -- it's exact, "
            "unlike mental math. math, itertools, functools, collections, fractions "
            "(Fraction) and, if available, sympy are pre-imported. Print whatever you "
            "want returned to you; there is no persistent state between calls, so "
            "include everything a given call needs."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "code": {"type": "string", "description": "Python source to execute."},
            },
            "required": ["code"],
        },
    },
}

AGENTIC_SYSTEM_PROMPT = """You are an expert competition mathematician solving AIME problems. You have access to a Python execution tool -- use it freely for arithmetic, algebra, casework enumeration, or verification, rather than risking a hand-calculation slip. Reason about *what* to compute; let the tool do the computing.

Work step by step:
1. Understand the problem and plan a solution approach.
2. Use execute_python as needed to carry out calculations or enumerate cases exactly. Prefer exact arithmetic (integers, Fractions, sympy) over floating point.
3. Verify your final answer independently before finalizing (e.g. substitute back into the original conditions, check a smaller/special case, or re-derive via a different method) -- using the tool again if useful.

AIME answers are always integers from 0 to 999 inclusive. If you get something outside that range, you've made an error -- find it before answering.

Once you are done and have no more tool calls to make, end your final message with exactly:
\\boxed{ANSWER}
where ANSWER is the integer answer, and nothing follows it."""

_TOOL_CALL_OPEN_RE = re.compile(r"<tool_call>\s*")


def _extract_balanced_json(text: str, start: int) -> Optional[str]:
    """Starting at text[start] == '{', return the substring up to its
    matching closing brace, correctly handling nested objects (a
    non-greedy regex like \\{.*?\\} breaks on nested braces -- it stops at
    the FIRST '}', which closes an inner object, not the outer one)."""
    if start >= len(text) or text[start] != "{":
        return None
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    return None  # unbalanced -- truncated mid-object


def _extract_embedded_tool_calls(text: str) -> list:
    """
    Fallback for an observed vLLM/Qwen3 gap: when the model emits a
    <tool_call>{...}</tool_call> block *before* closing </think>, the
    qwen3 reasoning parser classifies the whole output (tool-call tag
    included) as reasoning, and the hermes tool-call parser -- which only
    scans `content` -- never sees it. Structured message.tool_calls comes
    back empty even though the model clearly tried to call a tool.

    We recover it by scanning the raw text (content + reasoning) for the
    same <tool_call> tag hermes itself looks for, and synthesizing the
    same tool_calls shape vLLM would have produced natively, so the rest
    of the loop doesn't need to know the difference.
    """
    calls = []
    if not text:
        return calls
    for i, m in enumerate(_TOOL_CALL_OPEN_RE.finditer(text)):
        json_str = _extract_balanced_json(text, m.end())
        if json_str is None:
            continue
        try:
            payload = json.loads(json_str)
        except json.JSONDecodeError:
            continue
        name = payload.get("name")
        if not name:
            continue
        calls.append({
            "id": f"fallback_call_{i}",
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(payload.get("arguments", {}))},
        })
    return calls


@dataclass
class AgentResult:
    problem_idx: int
    final_text: str
    raw_text: str              # alias of final_text, for drop-in compatibility with extract.py callers
    final_reasoning: str        # reasoning_content of the last round, if any -- fallback extraction source
    transcript: list           # full message list, for logging/replay
    n_rounds: int
    n_tool_calls: int
    finish_reason: str
    completion_tokens: int     # summed across all rounds
    latency_s: float
    requested_at: float
    completed_at: float


class AgentLLMClient:
    def __init__(self, model_cfg: ModelConfig, base_url: str = "http://127.0.0.1:8000/v1",
                 max_rounds: int = 6, tool_timeout_s: float = 10.0,
                 transcript_dir: Optional[str] = "logs/agentic_transcripts"):
        self.cfg = model_cfg
        self.base_url = base_url.rstrip("/")
        self.max_rounds = max_rounds
        self.tool_timeout_s = tool_timeout_s
        self.transcript_dir = Path(transcript_dir) if transcript_dir else None
        if self.transcript_dir:
            self.transcript_dir.mkdir(parents=True, exist_ok=True)
        self._session: Optional[aiohttp.ClientSession] = None

    async def __aenter__(self):
        self._session = aiohttp.ClientSession()
        return self

    async def __aexit__(self, *exc):
        if self._session:
            await self._session.close()

    async def _call(self, messages: list) -> dict:
        body = {
            "model": self.cfg.served_name,
            "messages": messages,
            "tools": [EXECUTE_PYTHON_TOOL],
            "tool_choice": "auto",
            "max_tokens": self.cfg.default_max_tokens,
            "temperature": self.cfg.temperature,
            "top_p": self.cfg.top_p,
            "stream": False,
        }
        if self.cfg.top_k:
            body["top_k"] = self.cfg.top_k
        body.update(self.cfg.chat_extra_body)
        async with self._session.post(
            f"{self.base_url}/chat/completions", json=body,
            timeout=aiohttp.ClientTimeout(total=None, sock_connect=15),
        ) as r:
            return await r.json()

    async def solve(self, problem_idx: int, statement: str) -> AgentResult:
        messages = [
            {"role": "system", "content": self.cfg.system_prompt or AGENTIC_SYSTEM_PROMPT},
            {"role": "user", "content": statement},
        ]
        t0 = time.time()
        n_tool_calls = 0
        total_completion_tokens = 0
        finish_reason = "unknown"
        final_text = ""
        final_reasoning = ""
        round_idx = -1
        raw_rounds = []   # full, unmodified API response per round -- ground truth for debugging

        for round_idx in range(self.max_rounds):
            print(f"    ...[problem {problem_idx:>2}] round {round_idx + 1}/{self.max_rounds}: "
                  f"calling model ({time.time() - t0:.1f}s elapsed so far)")
            data = await self._call(messages)
            raw_rounds.append(data)
            if "choices" not in data:
                raise RuntimeError(f"vLLM error for problem {problem_idx}: {data}")
            choice = data["choices"][0]
            msg = choice["message"]
            finish_reason = choice.get("finish_reason", "unknown")
            usage = data.get("usage", {})
            total_completion_tokens += usage.get("completion_tokens", 0)

            # Different vLLM versions/endpoints have used different key
            # names for this (we observed "reasoning" in practice; docs
            # elsewhere show "reasoning_content") -- check both.
            reasoning_content = msg.get("reasoning_content") or msg.get("reasoning") or ""
            final_reasoning = reasoning_content or final_reasoning

            tool_calls = msg.get("tool_calls") or []
            if not tool_calls:
                # vLLM's own parser may have missed a tool call the model
                # embedded inside unclosed reasoning text (see
                # _extract_embedded_tool_calls docstring) -- recover it.
                combined = f"{reasoning_content}\n{msg.get('content') or ''}"
                fallback_calls = _extract_embedded_tool_calls(combined)
                if fallback_calls:
                    tool_calls = fallback_calls
                    print(f"    ...[problem {problem_idx:>2}] recovered {len(tool_calls)} tool call(s) "
                          f"vLLM's parser missed (embedded in reasoning before </think>)")

            assistant_msg = {"role": "assistant", "content": msg.get("content")}
            if reasoning_content:
                assistant_msg["reasoning_content"] = reasoning_content   # kept for transcript/debugging only
            if tool_calls:
                assistant_msg["tool_calls"] = tool_calls
            messages.append(assistant_msg)

            if not tool_calls:
                final_text = msg.get("content") or ""
                if not final_text:
                    print(f"    ...[problem {problem_idx:>2}] WARNING: empty content "
                          f"(finish_reason={finish_reason!r}, {len(reasoning_content)} chars in "
                          f"reasoning, {usage.get('completion_tokens', '?')} completion_tokens "
                          f"this round) -- see logs/agentic_transcripts/problem_{problem_idx:02d}_raw.json "
                          f"for the complete unmodified API response.")
                break

            print(f"    ...[problem {problem_idx:>2}] round {round_idx + 1}: "
                  f"{len(tool_calls)} tool call(s)")
            for tc in tool_calls:
                n_tool_calls += 1
                fn = tc["function"]
                try:
                    args = json.loads(fn["arguments"])
                    code = args.get("code", "")
                except (json.JSONDecodeError, KeyError, TypeError):
                    code = ""
                if code:
                    result = run_python(code, timeout_s=self.tool_timeout_s)
                else:
                    result = {"stdout": "", "stderr": "no code provided", "timed_out": False, "returncode": None}

                tool_content = json.dumps({
                    "stdout": result["stdout"],
                    "stderr": result["stderr"],
                    "timed_out": result["timed_out"],
                })
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "name": fn["name"],
                    "content": tool_content,
                })
        else:
            # Loop completed all max_rounds iterations without `break` --
            # i.e. the model never stopped calling tools on its own.
            final_text = messages[-1].get("content") or ""
            finish_reason = "max_rounds_exceeded"

        t1 = time.time()

        if self.transcript_dir:
            path = self.transcript_dir / f"problem_{problem_idx:02d}.json"
            path.write_text(json.dumps(messages, indent=2))
            raw_path = self.transcript_dir / f"problem_{problem_idx:02d}_raw.json"
            raw_path.write_text(json.dumps(raw_rounds, indent=2))

        return AgentResult(
            problem_idx=problem_idx,
            final_text=final_text,
            raw_text=final_text,
            final_reasoning=final_reasoning,
            transcript=messages,
            n_rounds=round_idx + 1,
            n_tool_calls=n_tool_calls,
            finish_reason=finish_reason,
            completion_tokens=total_completion_tokens,
            latency_s=t1 - t0,
            requested_at=t0,
            completed_at=t1,
        )