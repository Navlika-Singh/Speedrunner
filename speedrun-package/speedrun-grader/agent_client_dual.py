"""
Tool-integrated reasoning client: wraps vLLM's OpenAI-compatible API with an
execute_python tool, using vLLM's *native* tool-calling parser (not a
hand-rolled prompt-based parser).

Updated for two-lane agentic runs:
- per-call overrides for max_rounds / max_tokens / enable_thinking
- cooperative cancellation via stop_event so long solves can stop once
  the target number of correct answers has been reached
"""
import asyncio
import copy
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
            "Use this for arithmetic, algebraic simplification, combinatorial "
            "enumeration, or verification. math, itertools, functools, collections, "
            "fractions (Fraction) and, if available, sympy are pre-imported."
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

AGENTIC_SYSTEM_PROMPT = """You are an expert competition mathematician solving AIME problems. You have access to a Python execution tool -- use it freely for arithmetic, algebra, casework enumeration, or verification, rather than risking a hand-calculation slip. Reason about what to compute; let the tool do the computing.

Work step by step:
1. Understand the problem and plan a solution approach.
2. Use execute_python as needed to carry out calculations or enumerate cases exactly. Prefer exact arithmetic (integers, Fractions, sympy) over floating point.
3. Verify your final answer independently before finalizing.

AIME answers are always integers from 0 to 999 inclusive. If you get something outside that range, you've made an error.

Once you are done and have no more tool calls to make, end your final message with exactly:
\\boxed{ANSWER}
where ANSWER is the integer answer, and nothing follows it."""

_TOOL_CALL_OPEN_RE = re.compile(r"<tool_call>\s*")


def _extract_balanced_json(text: str, start: int) -> Optional[str]:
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
    return None


def _extract_embedded_tool_calls(text: str) -> list:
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
            "function": {
                "name": name,
                "arguments": json.dumps(payload.get("arguments", {})),
            },
        })
    return calls


@dataclass
class AgentResult:
    problem_idx: int
    final_text: str
    raw_text: str
    final_reasoning: str
    transcript: list
    n_rounds: int
    n_tool_calls: int
    finish_reason: str
    completion_tokens: int
    latency_s: float
    requested_at: float
    completed_at: float


class AgentLLMClient:
    def __init__(
        self,
        model_cfg: ModelConfig,
        base_url: str = "http://127.0.0.1:8000/v1",
        max_rounds: int = 6,
        tool_timeout_s: float = 10.0,
        transcript_dir: Optional[str] = "logs/agentic_transcripts",
    ):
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

    def _merged_chat_extra_body(self, enable_thinking: Optional[bool]) -> dict:
        extra = copy.deepcopy(self.cfg.chat_extra_body or {})
        if enable_thinking is None:
            return extra
        ctk = dict(extra.get("chat_template_kwargs", {}))
        ctk["enable_thinking"] = enable_thinking
        extra["chat_template_kwargs"] = ctk
        return extra

    async def _call(
        self,
        messages: list,
        *,
        max_tokens: Optional[int] = None,
        enable_thinking: Optional[bool] = None,
    ) -> dict:
        body = {
            "model": self.cfg.served_name,
            "messages": messages,
            "tools": [EXECUTE_PYTHON_TOOL],
            "tool_choice": "auto",
            "max_tokens": max_tokens if max_tokens is not None else self.cfg.default_max_tokens,
            "temperature": self.cfg.temperature,
            "top_p": self.cfg.top_p,
            "stream": False,
        }
        if self.cfg.top_k:
            body["top_k"] = self.cfg.top_k
        body.update(self._merged_chat_extra_body(enable_thinking))

        async with self._session.post(
            f"{self.base_url}/chat/completions",
            json=body,
            timeout=aiohttp.ClientTimeout(total=None, sock_connect=15),
        ) as r:
            return await r.json()

    async def solve(
        self,
        problem_idx: int,
        statement: str,
        *,
        max_rounds: Optional[int] = None,
        max_tokens: Optional[int] = None,
        enable_thinking: Optional[bool] = None,
        stop_event: Optional[asyncio.Event] = None,
    ) -> AgentResult:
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
        raw_rounds = []

        effective_max_rounds = max_rounds if max_rounds is not None else self.max_rounds

        for round_idx in range(effective_max_rounds):
            if stop_event is not None and stop_event.is_set():
                finish_reason = "cancelled_target_reached"
                break

            print(
                f"    ...[problem {problem_idx:>2}] round {round_idx + 1}/{effective_max_rounds}: "
                f"calling model ({time.time() - t0:.1f}s elapsed so far)"
            )

            data = await self._call(
                messages,
                max_tokens=max_tokens,
                enable_thinking=enable_thinking,
            )
            raw_rounds.append(data)

            if stop_event is not None and stop_event.is_set():
                finish_reason = "cancelled_target_reached"
                break

            if "choices" not in data:
                raise RuntimeError(f"vLLM error for problem {problem_idx}: {data}")

            choice = data["choices"][0]
            msg = choice["message"]
            finish_reason = choice.get("finish_reason", "unknown")
            usage = data.get("usage", {})
            total_completion_tokens += usage.get("completion_tokens", 0)

            reasoning_content = msg.get("reasoning_content") or msg.get("reasoning") or ""
            final_reasoning = reasoning_content or final_reasoning

            tool_calls = msg.get("tool_calls") or []
            if not tool_calls:
                combined = f"{reasoning_content}\n{msg.get('content') or ''}"
                fallback_calls = _extract_embedded_tool_calls(combined)
                if fallback_calls:
                    tool_calls = fallback_calls
                    print(
                        f"    ...[problem {problem_idx:>2}] recovered {len(tool_calls)} tool call(s) "
                        f"vLLM missed"
                    )

            assistant_msg = {"role": "assistant", "content": msg.get("content")}
            if reasoning_content:
                assistant_msg["reasoning_content"] = reasoning_content
            if tool_calls:
                assistant_msg["tool_calls"] = tool_calls
            messages.append(assistant_msg)

            if not tool_calls:
                final_text = msg.get("content") or ""
                break

            print(f"    ...[problem {problem_idx:>2}] round {round_idx + 1}: {len(tool_calls)} tool call(s)")
            for tc in tool_calls:
                if stop_event is not None and stop_event.is_set():
                    finish_reason = "cancelled_target_reached"
                    break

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
                    result = {
                        "stdout": "",
                        "stderr": "no code provided",
                        "timed_out": False,
                        "returncode": None,
                    }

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

            if finish_reason == "cancelled_target_reached":
                break
        else:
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
            n_rounds=max(0, round_idx + 1),
            n_tool_calls=n_tool_calls,
            finish_reason=finish_reason,
            completion_tokens=total_completion_tokens,
            latency_s=t1 - t0,
            requested_at=t0,
            completed_at=t1,
        )