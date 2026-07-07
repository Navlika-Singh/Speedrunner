"""
Tool-integrated reasoning run: same submit-in-order, single-attempt-per-
problem structure as run_baseline.py, but each "attempt" is a multi-round
agent loop (AgentLLMClient) with a Python execution tool instead of a
single generate() call. See agent_client.py for the loop itself and why
it's non-streaming.

Requires vLLM launched with the agentic-enabled model config, e.g.:
  ./launch_vllm.sh qwen3-32b-agentic

Usage:
  python run_agentic.py --model qwen3-32b-agentic --data ../speedrun-grader/data/aime_2025.jsonl
"""
import argparse
import asyncio
import json
import time
from pathlib import Path

from models import get_model
from dataset import load_problems
from agent_client import AgentLLMClient
from grader_client import GraderClient
from extract import extract_candidate
from diagnostics import diagnose


async def solve_one(agent: AgentLLMClient, grader: GraderClient, problem, run_log: list,
                     t_run_start: float, gen_semaphore: asyncio.Semaphore):
    print(f"[problem {problem.idx:>2}] queued (waiting for a generation slot)...")
    async with gen_semaphore:
        print(f"[problem {problem.idx:>2}] starting agent loop...")
        result = await agent.solve(problem.idx, problem.statement)

    candidate = extract_candidate(result.final_text)
    used_reasoning_fallback = False
    if candidate is None and result.final_reasoning:
        candidate = extract_candidate(result.final_reasoning)
        used_reasoning_fallback = candidate is not None

    rep_diag = diagnose(result.final_text or result.final_reasoning)

    event = {
        "problem_idx": problem.idx,
        "gen_latency_s": result.latency_s,
        "gen_completed_at_rel": result.completed_at - t_run_start,
        "completion_tokens": result.completion_tokens,
        "finish_reason": result.finish_reason,
        "n_rounds": result.n_rounds,
        "n_tool_calls": result.n_tool_calls,
        "extracted_candidate": candidate,
        "used_reasoning_fallback": used_reasoning_fallback,
        "repetition_diagnosis": rep_diag,
    }

    if candidate is None:
        event["submitted"] = False
        event["verdict"] = None
        run_log.append(event)
        print(f"[problem {problem.idx:>2}] NO EXTRACTION  gen={result.latency_s:6.1f}s  "
              f"rounds={result.n_rounds}  tool_calls={result.n_tool_calls}  "
              f"finish_reason={result.finish_reason}  {rep_diag}  "
              f"-> see logs/agentic_transcripts/problem_{problem.idx:02d}.json")
        return

    verify_result = await grader.verify(problem.idx, candidate)
    event.update({
        "submitted": True,
        "candidate": candidate,
        "verdict": verify_result.verdict,
        "submit_seq": verify_result.seq,
        "verified_at_rel": verify_result.answered_at - t_run_start,
        "queue_wait_s": verify_result.queue_wait_s,
    })
    run_log.append(event)
    tag = "CORRECT" if verify_result.verdict else "wrong  "
    fallback_note = " [via reasoning fallback]" if used_reasoning_fallback else ""
    print(f"[problem {problem.idx:>2}] {tag}  candidate={candidate!r:<8}{fallback_note} "
          f"gen={result.latency_s:6.1f}s  rounds={result.n_rounds}  tool_calls={result.n_tool_calls}  "
          f"finish_reason={result.finish_reason}  {rep_diag}  "
          f"verified_at={event['verified_at_rel']:6.1f}s (queue_wait={verify_result.queue_wait_s:.1f}s)")


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3-32b-agentic")
    ap.add_argument("--data", default="../speedrun-grader/data/aime_2025.jsonl")
    ap.add_argument("--llm-base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--grader-base-url", default="http://127.0.0.1:8077")
    ap.add_argument("--out", default="results/agentic_run.jsonl")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max-concurrent-gens", type=int, default=None)
    ap.add_argument("--max-rounds", type=int, default=6, help="max tool-call rounds per problem")
    ap.add_argument("--tool-timeout-s", type=float, default=10.0)
    args = ap.parse_args()

    model_cfg = get_model(args.model)
    if not model_cfg.tool_call_parser:
        print(f"WARNING: model config '{args.model}' has no tool_call_parser set. "
              f"Make sure vLLM was launched with --enable-auto-tool-choice --tool-call-parser "
              f"<parser> or tool calls will never be parsed.")

    problems = load_problems(args.data)
    if args.limit:
        problems = problems[: args.limit]

    print(f"Model: {model_cfg.key} ({model_cfg.hf_repo})  tool_call_parser={model_cfg.tool_call_parser}")
    print(f"Problems: {len(problems)}")

    run_log = []
    async with AgentLLMClient(model_cfg, base_url=args.llm_base_url,
                               max_rounds=args.max_rounds, tool_timeout_s=args.tool_timeout_s) as agent, \
               GraderClient(base_url=args.grader_base_url, agent_id=f"agentic-{model_cfg.key}") as grader:

        health = await grader.health()
        print(f"Grader health: {health}")

        sem_size = args.max_concurrent_gens or len(problems)
        gen_semaphore = asyncio.Semaphore(sem_size)
        print(f"Generation concurrency cap: {sem_size}")

        t_run_start = time.time()
        tasks = [
            asyncio.create_task(solve_one(agent, grader, p, run_log, t_run_start, gen_semaphore))
            for p in problems
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        for p, r in zip(problems, results):
            if isinstance(r, Exception):
                print(f"[problem {p.idx:>2}] TASK FAILED: {type(r).__name__}: {r}")
                run_log.append({"problem_idx": p.idx, "submitted": False, "verdict": None,
                                 "error": f"{type(r).__name__}: {r}"})
        t_run_end = time.time()

    n_correct = sum(1 for e in run_log if e.get("verdict") is True)
    n_submitted = sum(1 for e in run_log if e.get("submitted"))
    n_no_extraction = sum(1 for e in run_log if not e.get("submitted"))
    total_wall = t_run_end - t_run_start
    total_tool_calls = sum(e.get("n_tool_calls", 0) for e in run_log)

    print("\n" + "=" * 60)
    print(f"TOTAL WALL CLOCK: {total_wall:.1f}s")
    print(f"Correct: {n_correct}/{len(problems)}   Submitted: {n_submitted}   "
          f"No-extraction: {n_no_extraction}   Total tool calls: {total_tool_calls}")

    correct_times = sorted(e["verified_at_rel"] for e in run_log if e.get("verdict") is True)
    curve = {n: t for n, t in enumerate(correct_times, start=1)}
    print("Marginal curve (N correct -> time_s):")
    milestones = sorted(set([10, 14, 16, 18, 20, 22, 24, len(correct_times)]))
    for n in milestones:
        if 0 < n <= len(correct_times):
            print(f"  {n:>2} correct at {curve[n]:7.1f}s")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        for e in run_log:
            f.write(json.dumps(e) + "\n")

    summary_path = str(Path(args.out).with_suffix(".summary.json"))
    with open(summary_path, "w") as f:
        json.dump({
            "model": model_cfg.key, "n_problems": len(problems), "n_correct": n_correct,
            "n_submitted": n_submitted, "n_no_extraction": n_no_extraction,
            "total_tool_calls": total_tool_calls, "total_wall_s": total_wall,
            "marginal_curve": curve,
        }, f, indent=2)

    print(f"\nWrote per-problem log -> {args.out}")
    print(f"Wrote summary          -> {summary_path}")


if __name__ == "__main__":
    asyncio.run(main())