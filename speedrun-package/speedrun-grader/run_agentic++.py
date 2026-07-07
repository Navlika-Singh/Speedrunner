import argparse
import asyncio
import json
import time
from pathlib import Path

from models import get_model
from dataset import load_problems
from agent_client_dual import AgentLLMClient
from grader_client import GraderClient
from extract import extract_candidate
from diagnostics import diagnose


def build_no_submission_event(problem, result, candidate, used_reasoning_fallback, rep_diag, lane: str):
    return {
        "problem_idx": problem.idx,
        "lane": lane,
        "gen_latency_s": result.latency_s,
        "gen_completed_at_rel": None,  # filled by caller if desired
        "completion_tokens": result.completion_tokens,
        "finish_reason": result.finish_reason,
        "n_rounds": result.n_rounds,
        "n_tool_calls": result.n_tool_calls,
        "extracted_candidate": candidate,
        "used_reasoning_fallback": used_reasoning_fallback,
        "repetition_diagnosis": rep_diag,
        "submitted": False,
        "verdict": None,
    }


async def run_one_attempt(agent: AgentLLMClient, grader: GraderClient, problem, lane: str,
                          t_run_start: float, gen_semaphore: asyncio.Semaphore):
    print(f"[problem {problem.idx:>2}] queued for {lane} lane...")
    async with gen_semaphore:
        print(f"[problem {problem.idx:>2}] starting {lane} lane...")
        result = await agent.solve(problem.idx, problem.statement)

    candidate = extract_candidate(result.final_text)
    used_reasoning_fallback = False
    if candidate is None and result.final_reasoning:
        candidate = extract_candidate(result.final_reasoning)
        used_reasoning_fallback = candidate is not None

    rep_diag = diagnose(result.final_text or result.final_reasoning)

    base_event = {
        "problem_idx": problem.idx,
        "lane": lane,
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
        event = dict(base_event)
        event["submitted"] = False
        event["verdict"] = None
        print(f"[problem {problem.idx:>2}] {lane.upper()} NO EXTRACTION  "
              f"gen={result.latency_s:6.1f}s  rounds={result.n_rounds}  "
              f"tool_calls={result.n_tool_calls}  finish_reason={result.finish_reason}  {rep_diag}")
        return event

    verify_result = await grader.verify(problem.idx, candidate)
    event = dict(base_event)
    event.update({
        "submitted": True,
        "candidate": candidate,
        "verdict": verify_result.verdict,
        "submit_seq": verify_result.seq,
        "verified_at_rel": verify_result.answered_at - t_run_start,
        "queue_wait_s": verify_result.queue_wait_s,
    })

    tag = "CORRECT" if verify_result.verdict else "wrong  "
    fallback_note = " [via reasoning fallback]" if used_reasoning_fallback else ""
    print(f"[problem {problem.idx:>2}] {lane.upper()} {tag}  candidate={candidate!r:<8}{fallback_note} "
          f"gen={result.latency_s:6.1f}s  rounds={result.n_rounds}  tool_calls={result.n_tool_calls}  "
          f"finish_reason={result.finish_reason}  {rep_diag}  "
          f"verified_at={event['verified_at_rel']:6.1f}s (queue_wait={verify_result.queue_wait_s:.1f}s)")
    return event


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3-32b-agentic")
    ap.add_argument("--data", default="../speedrun-grader/data/aime_2025.jsonl")
    ap.add_argument("--llm-base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--grader-base-url", default="http://127.0.0.1:8077")
    ap.add_argument("--out", default="results/agentic_run.jsonl")
    ap.add_argument("--limit", type=int, default=None)

    # shared concurrency
    ap.add_argument("--max-concurrent-gens", type=int, default=None)

    # normal lane
    ap.add_argument("--max-rounds", type=int, default=6, help="max tool-call rounds per NORMAL-lane problem")
    ap.add_argument("--tool-timeout-s", type=float, default=10.0)

    # fast lane controls
    ap.add_argument("--fast-max-rounds", type=int, default=1,
                    help="max tool-call rounds in the FAST lane")
    ap.add_argument("--fast-max-tokens", type=int, default=8192,
                    help="per-request max_tokens override for FAST lane")
    ap.add_argument("--fast-thinking-mode", choices=["inherit", "off", "reduced"], default="off",
                    help="thinking mode override for FAST lane")
    ap.add_argument("--skip-fast-lane", action="store_true",
                    help="disable fast lane and run everything directly in normal lane")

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

    async with (
        AgentLLMClient(
            model_cfg,
            base_url=args.llm_base_url,
            max_rounds=args.fast_max_rounds,
            tool_timeout_s=args.tool_timeout_s,
            transcript_dir="logs/agentic_transcripts/fast",
            max_tokens_override=args.fast_max_tokens,
            thinking_mode=args.fast_thinking_mode,
        ) as fast_agent,
        AgentLLMClient(
            model_cfg,
            base_url=args.llm_base_url,
            max_rounds=args.max_rounds,
            tool_timeout_s=args.tool_timeout_s,
            transcript_dir="logs/agentic_transcripts/normal",
            max_tokens_override=None,
            thinking_mode="inherit",
        ) as normal_agent,
        GraderClient(base_url=args.grader_base_url, agent_id=f"agentic-{model_cfg.key}") as grader
    ):
        health = await grader.health()
        print(f"Grader health: {health}")

        sem_size = args.max_concurrent_gens or len(problems)
        gen_semaphore = asyncio.Semaphore(sem_size)
        print(f"Generation concurrency cap: {sem_size}")

        t_run_start = time.time()

        # ------------------------------------------------------------
        # Stage A: FAST LANE over all problems
        # ------------------------------------------------------------
        normal_queue = []

        if args.skip_fast_lane:
            print("Skipping fast lane; sending all problems to normal lane.")
            normal_queue = list(problems)
        else:
            print("\n" + "=" * 60)
            print("STAGE A: FAST LANE")
            print(f"  fast_max_rounds={args.fast_max_rounds}")
            print(f"  fast_max_tokens={args.fast_max_tokens}")
            print(f"  fast_thinking_mode={args.fast_thinking_mode}")
            print("=" * 60)

            fast_tasks = [
                asyncio.create_task(
                    run_one_attempt(
                        fast_agent, grader, p, "fast", t_run_start, gen_semaphore
                    )
                )
                for p in problems
            ]
            fast_results = await asyncio.gather(*fast_tasks, return_exceptions=True)

            for p, r in zip(problems, fast_results):
                if isinstance(r, Exception):
                    print(f"[problem {p.idx:>2}] FAST TASK FAILED: {type(r).__name__}: {r}")
                    run_log.append({
                        "problem_idx": p.idx,
                        "lane": "fast",
                        "submitted": False,
                        "verdict": None,
                        "error": f"{type(r).__name__}: {r}",
                    })
                    normal_queue.append(p)
                    continue

                run_log.append(r)

                # Escalate to normal if:
                #   - no candidate extracted / nothing submitted
                #   - candidate was graded wrong
                if not r.get("submitted") or r.get("verdict") is not True:
                    normal_queue.append(p)

        # ------------------------------------------------------------
        # Stage B: NORMAL LANE only for unresolved fast-lane problems
        # ------------------------------------------------------------
        if normal_queue:
            print("\n" + "=" * 60)
            print(f"STAGE B: NORMAL LANE on {len(normal_queue)} problem(s)")
            print(f"  normal_max_rounds={args.max_rounds}")
            print("=" * 60)

            normal_tasks = [
                asyncio.create_task(
                    run_one_attempt(
                        normal_agent, grader, p, "normal", t_run_start, gen_semaphore
                    )
                )
                for p in normal_queue
            ]
            normal_results = await asyncio.gather(*normal_tasks, return_exceptions=True)

            for p, r in zip(normal_queue, normal_results):
                if isinstance(r, Exception):
                    print(f"[problem {p.idx:>2}] NORMAL TASK FAILED: {type(r).__name__}: {r}")
                    run_log.append({
                        "problem_idx": p.idx,
                        "lane": "normal",
                        "submitted": False,
                        "verdict": None,
                        "error": f"{type(r).__name__}: {r}",
                    })
                    continue
                run_log.append(r)

        t_run_end = time.time()

    # ------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------
    total_wall = t_run_end - t_run_start
    total_tool_calls = sum(e.get("n_tool_calls", 0) for e in run_log)

    # Best final verdict per problem: if any lane got it correct, count it correct.
    per_problem = {}
    for e in run_log:
        per_problem.setdefault(e["problem_idx"], []).append(e)

    final_status = {}
    for pid, events in per_problem.items():
        # priority:
        # 1) any correct
        # 2) else any submitted wrong
        # 3) else unresolved / no extraction / error
        if any(ev.get("verdict") is True for ev in events):
            final_status[pid] = True
        elif any(ev.get("submitted") for ev in events):
            final_status[pid] = False
        else:
            final_status[pid] = None

    n_correct = sum(1 for v in final_status.values() if v is True)
    n_submitted = sum(1 for v in final_status.values() if v is not None)
    n_no_extraction = sum(1 for v in final_status.values() if v is None)

    # For the marginal curve, use the FIRST correct verification time for each problem.
    first_correct_times = []
    for pid, events in per_problem.items():
        correct_events = [e for e in events if e.get("verdict") is True]
        if correct_events:
            first_correct_times.append(min(e["verified_at_rel"] for e in correct_events))
    first_correct_times.sort()
    curve = {n: t for n, t in enumerate(first_correct_times, start=1)}

    n_fast_correct = sum(1 for e in run_log if e.get("lane") == "fast" and e.get("verdict") is True)
    n_fast_wrong = sum(1 for e in run_log if e.get("lane") == "fast" and e.get("submitted") and e.get("verdict") is False)
    n_fast_noextract = sum(1 for e in run_log if e.get("lane") == "fast" and not e.get("submitted"))
    n_normal_correct = sum(1 for e in run_log if e.get("lane") == "normal" and e.get("verdict") is True)

    print("\n" + "=" * 60)
    print(f"TOTAL WALL CLOCK: {total_wall:.1f}s")
    print(f"Final correct: {n_correct}/{len(problems)}   Final submitted: {n_submitted}   "
          f"Final no-extraction: {n_no_extraction}   Total tool calls: {total_tool_calls}")
    print(f"Fast lane:   correct={n_fast_correct}  wrong={n_fast_wrong}  no-extraction={n_fast_noextract}")
    print(f"Normal lane: rescued_correct={n_normal_correct}")

    print("Marginal curve (N correct -> time_s):")
    milestones = sorted(set([10, 14, 16, 18, 20, 22, 24, len(first_correct_times)]))
    for n in milestones:
        if 0 < n <= len(first_correct_times):
            print(f"  {n:>2} correct at {curve[n]:7.1f}s")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        for e in run_log:
            f.write(json.dumps(e) + "\n")

    summary_path = str(Path(args.out).with_suffix(".summary.json"))
    with open(summary_path, "w") as f:
        json.dump({
            "model": model_cfg.key,
            "n_problems": len(problems),
            "n_correct": n_correct,
            "n_submitted": n_submitted,
            "n_no_extraction": n_no_extraction,
            "total_tool_calls": total_tool_calls,
            "total_wall_s": total_wall,
            "marginal_curve": curve,
            "fast_lane": {
                "max_rounds": args.fast_max_rounds,
                "max_tokens": args.fast_max_tokens,
                "thinking_mode": args.fast_thinking_mode,
                "n_correct": n_fast_correct,
                "n_wrong": n_fast_wrong,
                "n_noextract": n_fast_noextract,
            },
            "normal_lane": {
                "max_rounds": args.max_rounds,
                "n_correct": n_normal_correct,
            },
        }, f, indent=2)

    print(f"\nWrote per-problem log -> {args.out}")
    print(f"Wrote summary          -> {summary_path}")


if __name__ == "__main__":
    asyncio.run(main())