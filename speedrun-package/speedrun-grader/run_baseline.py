"""
Baseline system (Basic Requirement #1): single sample per problem, submitted
to the grader in dataset order, no adaptivity, no self-consistency. This
gives:
  - single-shot accuracy of the chosen model
  - raw per-problem generation latency
  - a wall-clock number to compare every later, smarter version against

Two phases, timed separately and also reported combined, because the task's
official clock only starts at "first problem submitted":
  1. GENERATE: ask the model for all 30 problems. This can be done fully
     concurrently -- vLLM's continuous batching handles many in-flight
     requests -- so "generation time" here means wall-clock for the whole
     batch, not sum of latencies.
  2. SUBMIT: fire verify() for every problem as soon as its answer is ready
     (we don't wait for generation to finish for ALL problems before we
     start submitting -- each problem is submitted the moment its own
     generation completes). This overlaps generation and grader-queue time
     as much as the baseline (no adaptivity) allows.

Usage:
  python run_baseline.py --model qwen3-32b --data speedrun-grader/data/aime_2025.jsonl
"""
import argparse
import asyncio
import json
import time
from pathlib import Path

from models import get_model
from dataset import load_problems
from llm_client import LLMClient
from grader_client import GraderClient
from extract import extract_candidate
from diagnostics import diagnose


async def solve_one(llm: LLMClient, grader: GraderClient, problem, run_log: list,
                     t_run_start: float, gen_semaphore: asyncio.Semaphore):
    """Generate once, extract, submit once. Log every event with a
    timestamp relative to run start so we can reconstruct the marginal
    curve afterward.

    gen_semaphore caps how many *generations* run concurrently (this is
    the knob for the sequential-vs-parallel experiment) -- it does NOT
    limit grader submissions, which remain fire-and-forget regardless,
    since verification is cheap (5s) and already overlaps with other
    problems' generations independent of this setting.
    """
    print(f"[problem {problem.idx:>2}] queued (waiting for a generation slot)...")
    async with gen_semaphore:
        print(f"[problem {problem.idx:>2}] starting generation...")
        gen = await llm.generate(problem.idx, problem.statement)
    candidate = extract_candidate(gen.raw_text)
    rep_diag = diagnose(gen.raw_text)

    event = {
        "problem_idx": problem.idx,
        "gen_latency_s": gen.latency_s,
        "ttft_s": gen.ttft_s,
        "gen_completed_at_rel": gen.completed_at - t_run_start,
        "completion_tokens": gen.completion_tokens,
        "finish_reason": gen.finish_reason,
        "extracted_candidate": candidate,
        "repetition_diagnosis": rep_diag,
    }

    tok_per_s = gen.completion_tokens / gen.latency_s if gen.latency_s > 0 else 0.0

    if candidate is None:
        event["submitted"] = False
        event["verdict"] = None
        run_log.append(event)
        print(f"[problem {problem.idx:>2}] NO EXTRACTION  "
              f"gen={gen.latency_s:6.1f}s  tok={gen.completion_tokens:>6} ({tok_per_s:4.1f} tok/s)  "
              f"finish_reason={gen.finish_reason}  {rep_diag}  "
              f"-> see logs/completions/problem_{problem.idx:02d}.txt")
        return

    result = await grader.verify(problem.idx, candidate)
    event.update({
        "submitted": True,
        "candidate": candidate,
        "verdict": result.verdict,
        "submit_seq": result.seq,
        "verified_at_rel": result.answered_at - t_run_start,
        "queue_wait_s": result.queue_wait_s,
    })
    run_log.append(event)
    tag = "CORRECT" if result.verdict else "wrong  "
    print(f"[problem {problem.idx:>2}] {tag}  candidate={candidate!r:<8} "
          f"gen={gen.latency_s:6.1f}s  tok={gen.completion_tokens:>6} ({tok_per_s:4.1f} tok/s)  "
          f"finish_reason={gen.finish_reason}  {rep_diag}  "
          f"verified_at={event['verified_at_rel']:6.1f}s (queue_wait={result.queue_wait_s:.1f}s)")


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3-32b")
    ap.add_argument("--data", default="../speedrun-grader/data/aime_2025.jsonl")
    ap.add_argument("--llm-base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--grader-base-url", default="http://127.0.0.1:8077")
    ap.add_argument("--out", default="results/baseline_run.jsonl")
    ap.add_argument("--limit", type=int, default=None, help="only solve first N problems (debug)")
    ap.add_argument("--max-concurrent-gens", type=int, default=None,
                     help="cap how many generations run at once (client-side, on top of "
                          "whatever vLLM itself admits). Use 1 to test fully-sequential "
                          "generation; omit for unbounded (let every problem's generate() "
                          "fire immediately and let vLLM's own scheduler decide admission).")
    args = ap.parse_args()

    model_cfg = get_model(args.model)
    problems = load_problems(args.data)
    if args.limit:
        problems = problems[: args.limit]

    print(f"Model: {model_cfg.key} ({model_cfg.hf_repo})")
    print(f"Problems: {len(problems)}")

    run_log = []
    async with LLMClient(model_cfg, base_url=args.llm_base_url) as llm, \
               GraderClient(base_url=args.grader_base_url, agent_id=f"baseline-{model_cfg.key}") as grader:

        health = await grader.health()
        print(f"Grader health: {health}")

        sem_size = args.max_concurrent_gens or len(problems)
        gen_semaphore = asyncio.Semaphore(sem_size)
        print(f"Generation concurrency cap: {sem_size}"
              f"{' (unbounded / vLLM decides admission)' if not args.max_concurrent_gens else ''}")

        t_run_start = time.time()
        # Fire every problem concurrently. vLLM continuous-batches the
        # generations; each problem submits to the grader independently
        # the instant its own generation finishes, so slow problems don't
        # block fast ones from banking a correct answer early.
        #
        # return_exceptions=True is deliberate: without it, one unhandled
        # exception in any single task cancels every other in-flight task
        # (asyncio.gather's default fail-fast behavior), which would mean
        # one bad problem silently kills the whole run.
        tasks = [
            asyncio.create_task(solve_one(llm, grader, p, run_log, t_run_start, gen_semaphore))
            for p in problems
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        for p, r in zip(problems, results):
            if isinstance(r, Exception):
                print(f"[problem {p.idx:>2}] TASK FAILED: {type(r).__name__}: {r}")
                run_log.append({
                    "problem_idx": p.idx, "submitted": False, "verdict": None,
                    "error": f"{type(r).__name__}: {r}",
                })
        t_run_end = time.time()

    # ---- Summarize (shared with run_scheduled.py / run_agentic.py via reporting.py) ----
    from reporting import summarize_and_save
    summarize_and_save(run_log, t_run_start, t_run_end, len(problems), args.out, model_cfg.key)


if __name__ == "__main__":
    asyncio.run(main())