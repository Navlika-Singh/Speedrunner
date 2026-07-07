"""
Two-lane agentic runner for AIME speedruns.

Flow:
1) Run ALL problems through a small-budget FAST lane.
2) If fast lane extracts a candidate, submit it immediately so grader work starts ASAP.
3) If fast lane is wrong or yields no candidate, enqueue that problem for NORMAL lane retry.
4) NORMAL lane runs a larger-budget solve only on failed fast problems.
5) Optional --stop-on-target:
   - once target_correct verdicts are reached, stop launching new work
   - cooperatively cancel in-flight solves via stop_event

This is designed specifically for the metric:
    "time until N correct answers have been identified by the grader"
rather than total time to finish all 30.
"""
import argparse
import asyncio
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from models import get_model
from dataset import load_problems
from agent_client_dual import AgentLLMClient
from grader_client import GraderClient
from extract import extract_candidate
from diagnostics import diagnose


def _parse_optional_bool(value: Optional[str]) -> Optional[bool]:
    if value is None:
        return None
    v = value.strip().lower()
    if v in {"true", "1", "yes", "y", "on"}:
        return True
    if v in {"false", "0", "no", "n", "off"}:
        return False
    if v in {"none", "null", "inherit"}:
        return None
    raise argparse.ArgumentTypeError(f"Invalid boolean value: {value}")


@dataclass
class ProblemState:
    idx: int
    statement: str
    fast_attempted: bool = False
    fast_candidate: Optional[str] = None
    fast_verdict: Optional[bool] = None
    normal_attempted: bool = False
    normal_candidate: Optional[str] = None
    normal_verdict: Optional[bool] = None
    done: bool = False


@dataclass
class RunState:
    target_correct: int
    stop_on_target: bool
    correct_count: int = 0
    stop_event: asyncio.Event = field(default_factory=asyncio.Event)
    first_target_verified_at_rel: Optional[float] = None

    def maybe_mark_correct(self, verified_at_rel: float) -> bool:
        self.correct_count += 1
        if (
            self.correct_count >= self.target_correct
            and self.first_target_verified_at_rel is None
        ):
            self.first_target_verified_at_rel = verified_at_rel
            if self.stop_on_target:
                self.stop_event.set()
            return True
        return False


def _build_generation_event(
    lane: str,
    problem_idx: int,
    result,
    candidate,
    used_reasoning_fallback: bool,
    t_run_start: float,
):
    rep_diag = diagnose(result.final_text or result.final_reasoning)
    return {
        "problem_idx": problem_idx,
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


async def _solve_and_extract(
    agent: AgentLLMClient,
    pstate: ProblemState,
    *,
    lane: str,
    max_rounds: int,
    max_tokens: Optional[int],
    enable_thinking: Optional[bool],
    stop_event: asyncio.Event,
):
    result = await agent.solve(
        pstate.idx,
        pstate.statement,
        max_rounds=max_rounds,
        max_tokens=max_tokens,
        enable_thinking=enable_thinking,
        stop_event=stop_event,
    )

    candidate = extract_candidate(result.final_text)
    used_reasoning_fallback = False
    if candidate is None and result.final_reasoning:
        candidate = extract_candidate(result.final_reasoning)
        used_reasoning_fallback = candidate is not None

    return result, candidate, used_reasoning_fallback


async def run_fast_lane_problem(
    pstate: ProblemState,
    *,
    agent: AgentLLMClient,
    grader: GraderClient,
    run_log: list,
    t_run_start: float,
    run_state: RunState,
    fast_sem: asyncio.Semaphore,
    normal_queue: asyncio.Queue,
    fast_max_rounds: int,
    fast_max_tokens: Optional[int],
    fast_enable_thinking: Optional[bool],
):
    if run_state.stop_event.is_set():
        return

    print(f"[problem {pstate.idx:>2}] FAST queued")
    async with fast_sem:
        if run_state.stop_event.is_set():
            return

        print(f"[problem {pstate.idx:>2}] FAST starting...")
        pstate.fast_attempted = True

        result, candidate, used_reasoning_fallback = await _solve_and_extract(
            agent,
            pstate,
            lane="fast",
            max_rounds=fast_max_rounds,
            max_tokens=fast_max_tokens,
            enable_thinking=fast_enable_thinking,
            stop_event=run_state.stop_event,
        )

    event = _build_generation_event(
        "fast", pstate.idx, result, candidate, used_reasoning_fallback, t_run_start
    )

    # Cancelled because target already reached.
    if result.finish_reason == "cancelled_target_reached":
        event["submitted"] = False
        event["verdict"] = None
        event["cancelled"] = True
        run_log.append(event)
        print(f"[problem {pstate.idx:>2}] FAST cancelled after target reached")
        return

    pstate.fast_candidate = candidate

    if candidate is None:
        event["submitted"] = False
        event["verdict"] = None
        run_log.append(event)
        print(
            f"[problem {pstate.idx:>2}] FAST no extraction  "
            f"gen={result.latency_s:6.1f}s rounds={result.n_rounds} "
            f"tool_calls={result.n_tool_calls} finish_reason={result.finish_reason}"
        )
        if not run_state.stop_event.is_set():
            await normal_queue.put(pstate)
        return

    verify_result = await grader.verify(pstate.idx, candidate)
    event.update({
        "submitted": True,
        "candidate": candidate,
        "verdict": verify_result.verdict,
        "submit_seq": verify_result.seq,
        "verified_at_rel": verify_result.answered_at - t_run_start,
        "queue_wait_s": verify_result.queue_wait_s,
        "grader_latency_s": verify_result.latency_s,
        "grader_toll_s": verify_result.toll_s,
    })
    run_log.append(event)

    pstate.fast_verdict = verify_result.verdict
    if verify_result.verdict:
        pstate.done = True
        hit = run_state.maybe_mark_correct(event["verified_at_rel"])
        print(
            f"[problem {pstate.idx:>2}] FAST CORRECT candidate={candidate!r:<8} "
            f"gen={result.latency_s:6.1f}s verified_at={event['verified_at_rel']:6.1f}s"
        )
        if hit:
            print(
                f"\n*** TARGET REACHED: {run_state.correct_count} correct at "
                f"{run_state.first_target_verified_at_rel:.1f}s ***\n"
            )
    else:
        print(
            f"[problem {pstate.idx:>2}] FAST wrong candidate={candidate!r:<8} "
            f"gen={result.latency_s:6.1f}s verified_at={event['verified_at_rel']:6.1f}s"
        )
        if not run_state.stop_event.is_set():
            await normal_queue.put(pstate)


async def normal_worker(
    worker_id: int,
    *,
    agent: AgentLLMClient,
    grader: GraderClient,
    run_log: list,
    t_run_start: float,
    run_state: RunState,
    normal_queue: asyncio.Queue,
    normal_max_rounds: int,
    normal_max_tokens: Optional[int],
    normal_enable_thinking: Optional[bool],
):
    while True:
        if run_state.stop_event.is_set() and normal_queue.empty():
            return

        try:
            pstate = await asyncio.wait_for(normal_queue.get(), timeout=0.5)
        except asyncio.TimeoutError:
            if run_state.stop_event.is_set():
                return
            continue

        try:
            if pstate.done or pstate.normal_attempted:
                continue
            if run_state.stop_event.is_set():
                continue

            pstate.normal_attempted = True
            print(f"[problem {pstate.idx:>2}] NORMAL starting (worker {worker_id})...")

            result, candidate, used_reasoning_fallback = await _solve_and_extract(
                agent,
                pstate,
                lane="normal",
                max_rounds=normal_max_rounds,
                max_tokens=normal_max_tokens,
                enable_thinking=normal_enable_thinking,
                stop_event=run_state.stop_event,
            )

            event = _build_generation_event(
                "normal", pstate.idx, result, candidate, used_reasoning_fallback, t_run_start
            )

            if result.finish_reason == "cancelled_target_reached":
                event["submitted"] = False
                event["verdict"] = None
                event["cancelled"] = True
                run_log.append(event)
                print(f"[problem {pstate.idx:>2}] NORMAL cancelled after target reached")
                continue

            pstate.normal_candidate = candidate

            if candidate is None:
                event["submitted"] = False
                event["verdict"] = None
                run_log.append(event)
                print(
                    f"[problem {pstate.idx:>2}] NORMAL no extraction  "
                    f"gen={result.latency_s:6.1f}s rounds={result.n_rounds} "
                    f"tool_calls={result.n_tool_calls} finish_reason={result.finish_reason}"
                )
                continue

            verify_result = await grader.verify(pstate.idx, candidate)
            event.update({
                "submitted": True,
                "candidate": candidate,
                "verdict": verify_result.verdict,
                "submit_seq": verify_result.seq,
                "verified_at_rel": verify_result.answered_at - t_run_start,
                "queue_wait_s": verify_result.queue_wait_s,
                "grader_latency_s": verify_result.latency_s,
                "grader_toll_s": verify_result.toll_s,
            })
            run_log.append(event)

            pstate.normal_verdict = verify_result.verdict
            if verify_result.verdict:
                pstate.done = True
                hit = run_state.maybe_mark_correct(event["verified_at_rel"])
                print(
                    f"[problem {pstate.idx:>2}] NORMAL CORRECT candidate={candidate!r:<8} "
                    f"gen={result.latency_s:6.1f}s verified_at={event['verified_at_rel']:6.1f}s"
                )
                if hit:
                    print(
                        f"\n*** TARGET REACHED: {run_state.correct_count} correct at "
                        f"{run_state.first_target_verified_at_rel:.1f}s ***\n"
                    )
            else:
                print(
                    f"[problem {pstate.idx:>2}] NORMAL wrong candidate={candidate!r:<8} "
                    f"gen={result.latency_s:6.1f}s verified_at={event['verified_at_rel']:6.1f}s"
                )
        finally:
            normal_queue.task_done()


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3.5-4b-agentic")
    ap.add_argument("--data", default="../speedrun-grader/data/aime_2025.jsonl")
    ap.add_argument("--llm-base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--grader-base-url", default="http://127.0.0.1:8077")
    ap.add_argument("--out", default="results/agentic_run.jsonl")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--tool-timeout-s", type=float, default=10.0)

    # Fast lane
    ap.add_argument("--fast-max-concurrent", type=int, default=30)
    ap.add_argument("--fast-max-rounds", type=int, default=1)
    ap.add_argument("--fast-max-tokens", type=int, default=40000)
    ap.add_argument(
        "--fast-enable-thinking",
        type=_parse_optional_bool,
        default=False,
        help="true/false/none; none means inherit model default",
    )

    # Normal lane
    ap.add_argument("--normal-max-concurrent", type=int, default=30)
    ap.add_argument("--normal-max-rounds", type=int, default=6)
    ap.add_argument("--normal-max-tokens", type=int, default=65500)
    ap.add_argument(
        "--normal-enable-thinking",
        type=_parse_optional_bool,
        default=True,
        help="true/false/none; none means inherit model default",
    )

    # Metric / stopping behavior
    ap.add_argument("--target-correct", type=int, default=18)
    ap.add_argument(
        "--stop-on-target",
        action="store_true",
        help="If set, stop launching / continue solving once target-correct is reached.",
    )

    args = ap.parse_args()

    model_cfg = get_model(args.model)
    if not model_cfg.tool_call_parser:
        print(
            f"WARNING: model config '{args.model}' has no tool_call_parser set. "
            f"Make sure vLLM was launched with --enable-auto-tool-choice --tool-call-parser <parser>."
        )

    problems = load_problems(args.data)
    if args.limit:
        problems = problems[: args.limit]

    print(f"Model: {model_cfg.key} ({model_cfg.hf_repo})  tool_call_parser={model_cfg.tool_call_parser}")
    print(f"Problems: {len(problems)}")
    print(
        f"FAST lane:   concurrency={args.fast_max_concurrent} rounds={args.fast_max_rounds} "
        f"max_tokens={args.fast_max_tokens} thinking={args.fast_enable_thinking}"
    )
    print(
        f"NORMAL lane: concurrency={args.normal_max_concurrent} rounds={args.normal_max_rounds} "
        f"max_tokens={args.normal_max_tokens} thinking={args.normal_enable_thinking}"
    )
    print(
        f"Target correct: {args.target_correct}   stop_on_target={args.stop_on_target}"
    )

    pstates = [ProblemState(idx=p.idx, statement=p.statement) for p in problems]
    run_log = []
    run_state = RunState(
        target_correct=args.target_correct,
        stop_on_target=args.stop_on_target,
    )

    async with AgentLLMClient(
        model_cfg,
        base_url=args.llm_base_url,
        max_rounds=args.normal_max_rounds,
        tool_timeout_s=args.tool_timeout_s,
    ) as agent, GraderClient(
        base_url=args.grader_base_url,
        agent_id=f"agentic-{model_cfg.key}"
    ) as grader:

        health = await grader.health()
        print(f"Grader health: {health}")

        fast_sem = asyncio.Semaphore(args.fast_max_concurrent)
        normal_queue: asyncio.Queue = asyncio.Queue()

        t_run_start = time.time()

        # Start normal workers immediately so they can begin as soon as fast failures appear.
        normal_workers = [
            asyncio.create_task(
                normal_worker(
                    i,
                    agent=agent,
                    grader=grader,
                    run_log=run_log,
                    t_run_start=t_run_start,
                    run_state=run_state,
                    normal_queue=normal_queue,
                    normal_max_rounds=args.normal_max_rounds,
                    normal_max_tokens=args.normal_max_tokens,
                    normal_enable_thinking=args.normal_enable_thinking,
                )
            )
            for i in range(args.normal_max_concurrent)
        ]

        fast_tasks = [
            asyncio.create_task(
                run_fast_lane_problem(
                    pstate,
                    agent=agent,
                    grader=grader,
                    run_log=run_log,
                    t_run_start=t_run_start,
                    run_state=run_state,
                    fast_sem=fast_sem,
                    normal_queue=normal_queue,
                    fast_max_rounds=args.fast_max_rounds,
                    fast_max_tokens=args.fast_max_tokens,
                    fast_enable_thinking=args.fast_enable_thinking,
                )
            )
            for pstate in pstates
        ]

        fast_results = await asyncio.gather(*fast_tasks, return_exceptions=True)
        for pstate, r in zip(pstates, fast_results):
            if isinstance(r, Exception):
                print(f"[problem {pstate.idx:>2}] FAST TASK FAILED: {type(r).__name__}: {r}")
                run_log.append({
                    "problem_idx": pstate.idx,
                    "lane": "fast",
                    "submitted": False,
                    "verdict": None,
                    "error": f"{type(r).__name__}: {r}",
                })

        # Wait for all queued normal-lane retries to finish, unless stop-on-target is set
        # and workers have already cooperatively exited.
        await normal_queue.join()

        # Ensure workers exit.
        run_state.stop_event.set()
        await asyncio.gather(*normal_workers, return_exceptions=True)

        t_run_end = time.time()

    # ----- Summary -----
    total_wall = t_run_end - t_run_start
    n_correct = sum(1 for e in run_log if e.get("verdict") is True)
    n_submitted = sum(1 for e in run_log if e.get("submitted"))
    n_no_extraction = sum(1 for e in run_log if e.get("submitted") is False and e.get("candidate") is None)
    total_tool_calls = sum(e.get("n_tool_calls", 0) for e in run_log)

    correct_times = sorted(e["verified_at_rel"] for e in run_log if e.get("verdict") is True)
    marginal_curve = {n: t for n, t in enumerate(correct_times, start=1)}

    target_k = args.target_correct
    topk_time = marginal_curve.get(target_k)

    print("\n" + "=" * 60)
    print(f"TOTAL WALL CLOCK: {total_wall:.1f}s")
    print(
        f"Correct: {n_correct}/{len(problems)}   Submitted: {n_submitted}   "
        f"No-extraction: {n_no_extraction}   Total tool calls: {total_tool_calls}"
    )
    print("Marginal curve (N correct -> time_s):")
    milestones = sorted(set([10, 14, 16, 18, 20, 22, 24, len(correct_times)]))
    for n in milestones:
        if 0 < n <= len(correct_times):
            print(f"  {n:>2} correct at {marginal_curve[n]:7.1f}s")

    if topk_time is not None:
        print(f"\nTIME TO {target_k} CORRECT: {topk_time:.1f}s")
    else:
        print(f"\nTIME TO {target_k} CORRECT: not reached")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        for e in run_log:
            f.write(json.dumps(e) + "\n")

    summary = {
        "model": model_cfg.key,
        "n_problems": len(problems),
        "n_correct": n_correct,
        "n_submitted": n_submitted,
        "n_no_extraction": n_no_extraction,
        "total_tool_calls": total_tool_calls,
        "total_wall_s": total_wall,
        "target_correct": target_k,
        "target_reached": topk_time is not None,
        "time_to_target_s": topk_time,
        "first_target_verified_at_rel": run_state.first_target_verified_at_rel,
        "stop_on_target": args.stop_on_target,
        "marginal_curve": marginal_curve,
        "fast_config": {
            "max_concurrent": args.fast_max_concurrent,
            "max_rounds": args.fast_max_rounds,
            "max_tokens": args.fast_max_tokens,
            "enable_thinking": args.fast_enable_thinking,
        },
        "normal_config": {
            "max_concurrent": args.normal_max_concurrent,
            "max_rounds": args.normal_max_rounds,
            "max_tokens": args.normal_max_tokens,
            "enable_thinking": args.normal_enable_thinking,
        },
    }

    summary_path = str(Path(args.out).with_suffix(".summary.json"))
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nWrote per-problem log -> {args.out}")
    print(f"Wrote summary          -> {summary_path}")


if __name__ == "__main__":
    asyncio.run(main())