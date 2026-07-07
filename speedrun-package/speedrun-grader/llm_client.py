"""
Thin async wrapper around vLLM's OpenAI-compatible /chat/completions.
Model-specific quirks (thinking-mode toggle, sampling params, stop tokens)
live entirely in ModelConfig -- this file has no per-model branches.

Uses streaming so we can print live per-problem progress -- this is
purely a diagnostic/visibility feature (to tell "genuinely long
reasoning" apart from "stuck/looping" while it's happening) and does not
change what gets generated.
"""
import json
import time
import aiohttp
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from models import ModelConfig

DEFAULT_SYSTEM_PROMPT = (
    "You are an expert competition mathematician. Solve the problem step by "
    "step. The final line of your response must be exactly:\n"
    "\\boxed{ANSWER}\n"
    "where ANSWER is a single integer (AIME answers are integers 0-999)."
)


@dataclass
class GenerationResult:
    problem_idx: int
    raw_text: str
    finish_reason: str
    prompt_tokens: int
    completion_tokens: int
    latency_s: float
    ttft_s: float          # time to first token -- isolates queue-wait from active generation
    requested_at: float
    completed_at: float


class LLMClient:
    def __init__(self, model_cfg: ModelConfig, base_url: str = "http://127.0.0.1:8000/v1",
                 progress_interval_s: float = 15.0,
                 transcript_dir: Optional[str] = "logs/completions"):
        self.cfg = model_cfg
        self.base_url = base_url.rstrip("/")
        self.progress_interval_s = progress_interval_s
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

    async def generate(self, problem_idx: int, statement: str,
                        max_tokens: Optional[int] = None,
                        temperature: Optional[float] = None) -> GenerationResult:
        # max_tokens resolution, in priority order:
        #   explicit int (including -1, meaning "uncapped" -- see below)
        #   -> self.cfg.default_max_tokens
        #   -> None (uncapped)
        # -1 is a deliberate override sentinel: since Python's `None` already
        # means "no override given, use the config default" for this param,
        # we need a *different* way to say "yes, I explicitly want NO cap
        # even though the config has one" -- passing -1 does that (used by
        # run scripts' --max-tokens -1 flag).
        if max_tokens == -1:
            resolved_max_tokens = None
        elif max_tokens is not None:
            resolved_max_tokens = max_tokens
        else:
            resolved_max_tokens = self.cfg.default_max_tokens  # may itself be None -- that's fine

        body = {
            "model": self.cfg.served_name,
            "messages": [
                {"role": "system", "content": self.cfg.system_prompt or DEFAULT_SYSTEM_PROMPT},
                {"role": "user", "content": statement},
            ],
            "temperature": self.cfg.temperature if temperature is None else temperature,
            "top_p": self.cfg.top_p,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if resolved_max_tokens is not None:
            body["max_tokens"] = resolved_max_tokens
        # else: omit entirely -- vLLM then generates up to (max_model_len -
        # prompt_tokens), i.e. "full girth" given whatever the server was
        # launched with.
        if self.cfg.top_k:
            body["top_k"] = self.cfg.top_k
        if self.cfg.stop:
            body["stop"] = self.cfg.stop
        body.update(self.cfg.chat_extra_body)

        t0 = time.time()
        text_parts = []
        reasoning_parts = []
        finish_reason = "unknown"
        usage = {}
        last_print = t0
        last_len = 0
        first_token_at = None

        async with self._session.post(
            f"{self.base_url}/chat/completions", json=body,
            timeout=aiohttp.ClientTimeout(total=None, sock_connect=15),
        ) as r:
            async for line_bytes in r.content:
                line = line_bytes.decode("utf-8", errors="ignore").strip()
                if not line or not line.startswith("data:"):
                    continue
                payload = line[len("data:"):].strip()
                if payload == "[DONE]":
                    break
                try:
                    chunk = json.loads(payload)
                except json.JSONDecodeError:
                    continue

                if chunk.get("usage"):
                    usage = chunk["usage"]

                choices = chunk.get("choices") or []
                if not choices:
                    continue
                choice = choices[0]
                delta = choice.get("delta", {})
                if delta.get("content"):
                    if first_token_at is None:
                        first_token_at = time.time()
                    text_parts.append(delta["content"])
                if delta.get("reasoning_content"):
                    if first_token_at is None:
                        first_token_at = time.time()
                    reasoning_parts.append(delta["reasoning_content"])
                if choice.get("finish_reason"):
                    finish_reason = choice["finish_reason"]

                now = time.time()
                if now - last_print >= self.progress_interval_s:
                    cur_len = sum(len(p) for p in text_parts) + sum(len(p) for p in reasoning_parts)
                    chars_per_s = (cur_len - last_len) / max(now - last_print, 1e-6)
                    ttft_note = f"ttft={first_token_at - t0:.1f}s" if first_token_at else "no tokens yet (still queued)"
                    print(f"    ...[problem {problem_idx:>2}] {now - t0:6.1f}s elapsed ({ttft_note}), "
                          f"{cur_len:>6} chars so far ({chars_per_s:5.1f} chars/s recent) -- still generating")
                    last_print = now
                    last_len = cur_len

        t1 = time.time()
        reasoning = "".join(reasoning_parts)
        content = "".join(text_parts)
        full_text = f"{reasoning}\n</think>\n{content}" if reasoning else content

        if self.transcript_dir:
            path = self.transcript_dir / f"problem_{problem_idx:02d}.txt"
            path.write_text(
                f"=== PROMPT ===\n{statement}\n\n=== FINISH_REASON: {finish_reason} ===\n"
                f"=== OUTPUT ({usage.get('completion_tokens', '?')} tokens, "
                f"{t1 - t0:.1f}s) ===\n{full_text}"
            )

        return GenerationResult(
            problem_idx=problem_idx,
            raw_text=full_text,
            finish_reason=finish_reason,
            prompt_tokens=usage.get("prompt_tokens", 0),
            completion_tokens=usage.get("completion_tokens", 0),
            latency_s=t1 - t0,
            ttft_s=(first_token_at - t0) if first_token_at else (t1 - t0),
            requested_at=t0,
            completed_at=t1,
        )