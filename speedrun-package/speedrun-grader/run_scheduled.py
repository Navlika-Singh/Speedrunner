"""
Triage-scheduled run: same solving logic as run_baseline.py (imports its
solve_one directly -- no duplicated/drifted copy), but problems are fed
into the real generation queue in an order determined by a cheap triage
pass (triage.py) instead of dataset order.

Why reordering task *creation* order works as a scheduling lever: the
concurrency cap is an asyncio.Semaphore, and asyncio's Semaphore serves
waiters FIFO. So whichever task calls sem.acquire() first (i.e. whichever
task we create first) gets the next free generation slot first. Creating
tasks in triage-priority order, not dataset order, is enough to make
"more promising" problems jump the queue when slots free up -- no change
to solve_one or the semaphore mechanism itself is needed.

Usage:
  python run_scheduled.py --model qwen3-32b --data ../speedrun-grader/data/aime_2025.jsonl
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
from run_baseline import solve_one          # reuse, don't duplicate
from reporting import summarize_and_save
from triage import run_triage, priority_key, DEFAULT_TRIAGE_MAX_TOKENS


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3-32b")
    ap.add_argument("--data", default="../speedrun-grader/data/aime_2025.jsonl")
    ap.add_argument("--llm-base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--grader-base-url", default="http://127.0.0.1:8077")
    ap.add_argument("--out", default="results/scheduled_run.jsonl")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max-concurrent-gens", type=int, default=None,
                     help="concurrency cap for the REAL generation pass")
    ap.add_argument("--triage-max-concurrent", type=int, default=None,
                     help="concurrency cap for the triage pass (short sequences need far "
                          "less KV cache, so this can usually be left unbounded / None)")
    ap.add_argument("--triage-max-tokens", type=int, default=DEFAULT_TRIAGE_MAX_TOKENS)
    ap.add_argument("--skip-triage", action="store_true",
                     help="debug: run in plain dataset order, skipping the triage pass entirely "
                          "(equivalent to run_baseline.py, but through this script's plumbing)")
    args = ap.parse_args()

    model_cfg = get_model(args.model)
    problems = load_problems(args.data)
    if args.limit:
        problems = problems[: args.limit]

    print(f"Model: {model_cfg.key} ({model_cfg.hf_repo})")
    print(f"Problems: {len(problems)}")

    # ---- Triage pass (excluded from the scored clock -- see note below) ----
    ordered_problems = problems
    triage_results = []
    if not args.skip_triage:
        print(f"\n--- TRIAGE PASS (max_tokens={args.triage_max_tokens}, not scored, not submitted) ---")
        t_triage_start = time.time()
        triage_results = await run_triage(
            model_cfg, problems, base_url=args.llm_base_url,
            max_tokens=args.triage_max_tokens, max_concurrent=args.triage_max_concurrent,
        )
        t_triage_end = time.time()
        print(f"--- Triage pass done in {t_triage_end - t_triage_start:.1f}s ---\n")

        by_idx = {t.problem_idx: t for t in triage_results}
        ordered_problems = sorted(
            problems,
            key=lambda p: priority_key(by_idx[p.idx]) if p.idx in by_idx else (2, 0, 1e18),
        )
        print("Scheduling order (problem_idx: converged, hedges, latency_s):")
        for p in ordered_problems:
            t = by_idx.get(p.idx)
            if t:
                print(f"  {p.idx:>2}: converged={t.converged}  hedges={t.hedge_count}  "
                      f"latency={t.latency_s:.1f}s")

        Path("results").mkdir(parents=True, exist_ok=True)
        with open("results/triage_run.jsonl", "w") as f:
            for t in triage_results:
                f.write(json.dumps(vars(t)) + "\n")

    # ---- Real, scored generation pass, in triage-priority order ----
    run_log = []
    async with LLMClient(model_cfg, base_url=args.llm_base_url) as llm, \
               GraderClient(base_url=args.grader_base_url, agent_id=f"scheduled-{model_cfg.key}") as grader:

        health = await grader.health()
        print(f"Grader health: {health}")

        sem_size = args.max_concurrent_gens or len(ordered_problems)
        gen_semaphore = asyncio.Semaphore(sem_size)
        print(f"Generation concurrency cap: {sem_size}")

        t_run_start = time.time()
        # Task creation order == priority order (see module docstring for why
        # this is sufficient to control semaphore admission order).
        tasks = [
            asyncio.create_task(solve_one(llm, grader, p, run_log, t_run_start, gen_semaphore))
            for p in ordered_problems
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        for p, r in zip(ordered_problems, results):
            if isinstance(r, Exception):
                print(f"[problem {p.idx:>2}] TASK FAILED: {type(r).__name__}: {r}")
                run_log.append({"problem_idx": p.idx, "submitted": False, "verdict": None,
                                 "error": f"{type(r).__name__}: {r}"})
        t_run_end = time.time()

    summarize_and_save(
        run_log, t_run_start, t_run_end, len(problems), args.out, model_cfg.key,
        extra_summary_fields={"triage_max_tokens": args.triage_max_tokens if not args.skip_triage else None,
                                "triage_skipped": args.skip_triage},
    )


if __name__ == "__main__":
    asyncio.run(main())