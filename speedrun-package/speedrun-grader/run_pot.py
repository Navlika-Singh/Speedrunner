"""
Single-shot program-of-thought run: ONE generate() call per problem (no
multi-round tool-calling, no hermes/reasoning-parser dependency at all --
sidesteps that whole bug class by construction). The model reasons about
setup/cases in prose, then writes exactly one python block as its final
step; we execute it locally once and take its "ANSWER: <int>" print line.

Why this instead of the agentic tool-calling path: that path only
triggered actual tool calls a handful of times in practice (prompt/
stopping-behavior differences did most of the observed work, not code
execution) and adds real latency/complexity per round-trip. This forces
every problem through code for its actual arithmetic, and needs only one
LLM call, so it can't be slower than a plain single-shot baseline call
plus one cheap local subprocess execution.

Usage:
  python run_pot.py --model qwen3-4b-pot --data ../speedrun-grader/data/aime_2025.jsonl
"""
import argparse
import asyncio
import time
from pathlib import Path

from models import get_model
from dataset import load_problems
from llm_client import LLMClient
from grader_client import GraderClient
from extract import extract_candidate, extract_python_code, extract_answer_from_stdout
from diagnostics import diagnose
from reporting import summarize_and_save
from sandbox import run_python


async def solve_one(llm: LLMClient, grader: GraderClient, problem, run_log: list,
                     t_run_start: float, gen_semaphore: asyncio.Semaphore,
                     max_tokens_override: int = None):
    t_queued = time.time()
    print(f"[problem {problem.idx:>2}] queued (waiting for a generation slot)...")

    async with gen_semaphore:
        t_slot_acquired = time.time()
        gpu_queue_wait_s = t_slot_acquired - t_queued
        print(f"[problem {problem.idx:>2}] starting generation "
              f"(waited {gpu_queue_wait_s:.1f}s for a generation slot)...")
        gen = await llm.generate(problem.idx, problem.statement, max_tokens=max_tokens_override)

    code = extract_python_code(gen.raw_text)
    candidate = None
    exec_result = None
    used_code_path = False
    t_exec_start = t_exec_end = None

    if code:
        t_exec_start = time.time()
        exec_result = run_python(code, timeout_s=10.0)
        t_exec_end = time.time()
        stdout_answer = extract_answer_from_stdout(exec_result["stdout"])
        if stdout_answer is not None:
            candidate = stdout_answer
            used_code_path = True

    if candidate is None:
        # Fallback: no code block, code produced no ANSWER line, or code
        # errored -- see if the model wrote \boxed{} directly anyway
        # (some easy problems may not need code at all).
        candidate = extract_candidate(gen.raw_text)

    rep_diag = diagnose(gen.raw_text)

    # Full pipeline timeline, every timestamp relative to run start so
    # they're directly comparable/plottable against each other and across
    # problems -- this is the breakdown requested: queue wait for a GPU
    # slot, generation itself (with time-to-first-token separated out),
    # code execution, and the grader round trip.
    event = {
        "problem_idx": problem.idx,

        # --- GPU/generation-slot admission ---
        "queued_at_rel": t_queued - t_run_start,
        "gen_slot_acquired_at_rel": t_slot_acquired - t_run_start,
        "gpu_queue_wait_s": gpu_queue_wait_s,          # time waiting for a free generation slot

        # --- generation itself ---
        "gen_started_at_rel": gen.requested_at - t_run_start,
        "first_token_at_rel": gen.requested_at - t_run_start + gen.ttft_s,
        "ttft_s": gen.ttft_s,                           # time to first token, once generation started
        "gen_completed_at_rel": gen.completed_at - t_run_start,
        "gen_latency_s": gen.latency_s,                 # gen_completed - gen_started (excludes GPU queue wait)
        "completion_tokens": gen.completion_tokens,
        "finish_reason": gen.finish_reason,

        # --- code execution (local, should be near-instant) ---
        "had_code_block": code is not None,
        "used_code_path": used_code_path,
        "code_exec_started_at_rel": (t_exec_start - t_run_start) if t_exec_start else None,
        "code_exec_duration_s": (t_exec_end - t_exec_start) if t_exec_start else None,
        "exec_stderr": exec_result["stderr"] if exec_result else None,
        "exec_timed_out": exec_result["timed_out"] if exec_result else None,

        "extracted_candidate": candidate,
        "repetition_diagnosis": rep_diag,
    }

    tok_per_s = gen.completion_tokens / gen.latency_s if gen.latency_s > 0 else 0.0

    if candidate is None:
        event["submitted"] = False
        event["verdict"] = None
        run_log.append(event)
        print(f"[problem {problem.idx:>2}] NO EXTRACTION  gpu_wait={gpu_queue_wait_s:5.1f}s  "
              f"ttft={gen.ttft_s:5.1f}s  gen={gen.latency_s:6.1f}s  "
              f"tok={gen.completion_tokens:>6} ({tok_per_s:4.1f} tok/s)  "
              f"had_code={code is not None}  finish_reason={gen.finish_reason}  {rep_diag}")
        return

    t_grader_submit_sent = time.time()
    result = await grader.verify(problem.idx, candidate)
    event.update({
        "submitted": True,
        "candidate": candidate,
        "verdict": result.verdict,
        "submit_seq": result.seq,
        # When we fired the verify() call vs. the grader's own record of
        # when it received it -- these should be nearly identical; a gap
        # here would indicate client-side delay, not grader queueing.
        "grader_submit_sent_at_rel": t_grader_submit_sent - t_run_start,
        "grader_submitted_at_rel": result.submitted_at - t_run_start,
        "grader_queue_wait_s": result.queue_wait_s,   # time sitting in the grader's FIFO before being picked up
        "grader_toll_s": result.toll_s,                 # the ~5s grading cost itself, once picked up
        "verified_at_rel": result.answered_at - t_run_start,
        "queue_wait_s": result.queue_wait_s,            # kept for backward compat with earlier scripts' field name
    })
    run_log.append(event)
    tag = "CORRECT" if result.verdict else "wrong  "
    path_note = "[via code]" if used_code_path else "[via boxed, no code]"
    print(f"[problem {problem.idx:>2}] {tag}  candidate={candidate!r:<8} {path_note}  "
          f"gpu_wait={gpu_queue_wait_s:5.1f}s  ttft={gen.ttft_s:5.1f}s  gen={gen.latency_s:6.1f}s  "
          f"tok={gen.completion_tokens:>6} ({tok_per_s:4.1f} tok/s)  "
          f"grader_wait={result.queue_wait_s:4.1f}s  "
          f"verified_at={event['verified_at_rel']:6.1f}s")


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3-4b-pot")
    ap.add_argument("--data", default="../speedrun-grader/data/aime_2025.jsonl")
    ap.add_argument("--llm-base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--grader-base-url", default="http://127.0.0.1:8077")
    ap.add_argument("--out", default="results/pot_run.jsonl")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max-concurrent-gens", type=int, default=None)
    ap.add_argument("--max-tokens", type=int, default=None,
                     help="override the model config's default_max_tokens for this run. "
                          "Pass -1 for uncapped (generate up to the server's max_model_len). "
                          "Omit to use whatever models.py specifies for this model.")
    args = ap.parse_args()

    model_cfg = get_model(args.model)
    if not model_cfg.system_prompt:
        print(f"WARNING: model config '{args.model}' has no system_prompt set -- "
              f"this doesn't look like a program-of-thought variant (expected POT_SYSTEM_PROMPT).")

    problems = load_problems(args.data)
    if args.limit:
        problems = problems[: args.limit]

    print(f"Model: {model_cfg.key} ({model_cfg.hf_repo})")
    print(f"Problems: {len(problems)}")

    run_log = []
    async with LLMClient(model_cfg, base_url=args.llm_base_url) as llm, \
               GraderClient(base_url=args.grader_base_url, agent_id=f"pot-{model_cfg.key}") as grader:

        health = await grader.health()
        print(f"Grader health: {health}")

        sem_size = args.max_concurrent_gens or len(problems)
        gen_semaphore = asyncio.Semaphore(sem_size)
        print(f"Generation concurrency cap: {sem_size}")

        if args.max_tokens is None:
            print(f"max_tokens: using model config default ({model_cfg.default_max_tokens})")
        elif args.max_tokens == -1:
            print("max_tokens: UNCAPPED (generating up to the server's max_model_len)")
        else:
            print(f"max_tokens: overridden to {args.max_tokens}")

        t_run_start = time.time()
        tasks = [
            asyncio.create_task(
                solve_one(llm, grader, p, run_log, t_run_start, gen_semaphore,
                          max_tokens_override=args.max_tokens)
            )
            for p in problems
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        for p, r in zip(problems, results):
            if isinstance(r, Exception):
                print(f"[problem {p.idx:>2}] TASK FAILED: {type(r).__name__}: {r}")
                run_log.append({"problem_idx": p.idx, "submitted": False, "verdict": None,
                                 "error": f"{type(r).__name__}: {r}"})
        t_run_end = time.time()

    n_used_code = sum(1 for e in run_log if e.get("used_code_path"))
    n_had_code = sum(1 for e in run_log if e.get("had_code_block"))
    print(f"\nCode-block usage: {n_had_code}/{len(problems)} problems produced a code block, "
          f"{n_used_code}/{len(problems)} answers came from executing it.")

    summarize_and_save(
        run_log, t_run_start, t_run_end, len(problems), args.out, model_cfg.key,
        extra_summary_fields={"n_had_code_block": n_had_code, "n_used_code_path": n_used_code},
    )


if __name__ == "__main__":
    asyncio.run(main())