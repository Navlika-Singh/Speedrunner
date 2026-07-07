"""
Triage pass (see conversation: "intelligently allocate jobs" discussion).

Not the scored solving pass -- a cheap, short-max_tokens generation over
ALL problems first, used purely as a RUNTIME SIGNAL to decide what order
to feed problems into the real (expensive, unrestricted-token thinking
mode) generation queue. The reasoning:

  - The grader queue is not the bottleneck here (30 verifications cost at
    most 150s total); GPU generation time is (thousands of seconds).
  - We need 18-correct-in-minimum-time, not all-30-fastest, so banking
    correct answers EARLY matters more than total throughput.
  - We can't hardcode a difficulty order (against the rules, and it
    wouldn't generalize to a held-out set) -- but a short trial run IS a
    legitimate runtime signal: problems the model converges on quickly
    even under a tight budget are plausibly easier; problems that blow
    through the triage budget without reaching a boxed answer are
    plausibly harder.
  - Triage answers are NEVER submitted to the grader and never used as
    the final answer -- only their *convergence/latency/hedging* meta-
    data feeds the ordering. This keeps the real generation pass fully
    general (same system prompt, same unrestricted budget, same model)
    -- only the SEQUENCE in which problems enter that pass changes.

Triage budget default (4500 tokens): chosen from the baseline run's own
data -- the smallest completion_tokens among genuinely correct answers we
observed was ~3770, so 4500 gives a bit of headroom for an easy problem to
actually finish inside the triage budget, while still being far cheaper
than the ~8700 median and nowhere near the ~17000 tail. This is a
runtime-data-derived choice, not a hardcoded per-problem one -- it should
be re-tuned (not re-guessed) if you change models or datasets.
"""
import asyncio
import time
from dataclasses import dataclass

from llm_client import LLMClient
from extract import extract_candidate
from diagnostics import hedge_marker_count

DEFAULT_TRIAGE_MAX_TOKENS = 4500


@dataclass
class TriageResult:
    problem_idx: int
    converged: bool         # did it reach a boxed answer within the triage budget
    latency_s: float
    completion_tokens: int
    hedge_count: int
    finish_reason: str


def priority_key(t: TriageResult):
    """
    Sort key for the real generation queue: converged-and-fast first,
    converged-but-hedgy next, never-converged (plausibly hardest) last.
    Ascending sort -- smaller key = higher priority = scheduled first.
    """
    return (
        0 if t.converged else 1,   # primary: did it converge at all
        t.hedge_count,             # secondary: how much backtracking (even if converged)
        t.latency_s,               # tertiary: how long it took
    )


async def run_triage(model_cfg, problems, base_url: str = "http://127.0.0.1:8000/v1",
                      max_tokens: int = DEFAULT_TRIAGE_MAX_TOKENS,
                      max_concurrent: int = None) -> list:
    """
    Runs a short-budget generation for every problem, fully concurrently
    (short sequences need much less KV cache than the real pass, so this
    is typically far less constrained than the main run). Returns a list
    of TriageResult, one per problem, in problems' original order (NOT
    yet priority-sorted -- caller decides what to do with it, e.g. via
    priority_key above).
    """
    sem = asyncio.Semaphore(max_concurrent or len(problems))
    results: dict = {}

    async def _triage_one(llm: LLMClient, problem):
        async with sem:
            print(f"[triage {problem.idx:>2}] starting (max_tokens={max_tokens})...")
            gen = await llm.generate(problem.idx, problem.statement, max_tokens=max_tokens)
        candidate = extract_candidate(gen.raw_text)
        hedges = hedge_marker_count(gen.raw_text)
        results[problem.idx] = TriageResult(
            problem_idx=problem.idx,
            converged=candidate is not None,
            latency_s=gen.latency_s,
            completion_tokens=gen.completion_tokens,
            hedge_count=hedges,
            finish_reason=gen.finish_reason,
        )
        tag = "converged" if candidate is not None else "no answer"
        print(f"[triage {problem.idx:>2}] {tag}  latency={gen.latency_s:6.1f}s  "
              f"tok={gen.completion_tokens:>5}  hedges={hedges}")

    # Separate transcript dir from the real run's, and no need to keep
    # progress-print spam for short generations -- disable both.
    async with LLMClient(model_cfg, base_url=base_url,
                          progress_interval_s=1e9,
                          transcript_dir="logs/triage_completions") as llm:
        tasks = [asyncio.create_task(_triage_one(llm, p)) for p in problems]
        await asyncio.gather(*tasks, return_exceptions=True)

    # Return in original problem order; caller applies priority_key to sort.
    return [results[p.idx] for p in problems if p.idx in results]