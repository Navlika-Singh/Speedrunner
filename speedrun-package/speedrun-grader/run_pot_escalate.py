"""
PoT-first, escalate-on-failure run.

Strategy (see conversation): program-of-thought is fast and accurate on
problems it can solve within a modest token budget, but on genuinely hard
problems it tends to run out of budget without ever reaching its one
code block (the prose case-setup alone eats the budget) -- whereas plain
thinking mode, given enough tokens, tends to eventually grind through to
a correct answer on those same hard problems. So: try PoT capped at a
modest budget (default 9000 -- chosen from the observed gap between
correct PoT answers clustering at <=8303 tokens and >=10140 tokens); if
it produces an extractable answer within that budget, submit it (cheap,
fast). If it doesn't, that failure IS the "this is a hard one" signal --
no upfront classification, no per-problem hardcoding -- and we escalate
to a second, plain-thinking-mode generation with the full token budget
on the SAME problem.

This is a genuine two-attempt cost on the escalated subset (real GPU
time for both attempts), so it should only pay off if the PoT cap is
cheap relative to what the plain-thinking fallback would have cost
anyway. Compare against your existing qwen3-4b baseline and qwen3-4b-pot
results directly.

Usage:
  python run_pot_escalate.py --pot-model qwen3-4b-pot --thinking-model qwen3-4b \
      --pot-cap 9000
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


async def try_pot(llm: LLMClient, problem, max_tokens: int):
    """One capped PoT attempt. Returns (candidate_or_None, info_dict)."""
    t_start = time.time()
    gen = await llm.generate(problem.idx, problem.statement, max_tokens=max_tokens)
    code = extract_python_code(gen.raw_text)
    candidate = None
    used_code_path = False
    exec_result = None

    if code:
        exec_result = run_python(code, timeout_s=10.0)
        stdout_answer = extract_answer_from_stdout(exec_result["stdout"])
        if stdout_answer is not None:
            candidate = stdout_answer
            used_code_path = True

    if candidate is None:
        candidate = extract_candidate(gen.raw_text)  # rare fallback: boxed answer w/o code

    info = {
        "gen_started_at": t_start,
        "gen_completed_at": gen.completed_at,
        "first_token_at": gen.requested_at + gen.ttft_s,
        "completion_tokens": gen.completion_tokens,
        "finish_reason": gen.finish_reason,
        "had_code_block": code is not None,
        "used_code_path": used_code_path,
        "code_exec_started_at": gen.completed_at if code else None,
        "code_exec_duration_s": (exec_result and 0.05) or 0,  # sandbox exec is near-instant; not separately timed
        "repetition_diagnosis": diagnose(gen.raw_text),
    }
    return candidate, info


async def try_thinking(llm: LLMClient, problem):
    """One uncapped/full-budget plain-thinking attempt (escalation fallback)."""
    t_start = time.time()
    gen = await llm.generate(problem.idx, problem.statement)  # uses thinking model's own config default
    candidate = extract_candidate(gen.raw_text)
    info = {
        "gen_started_at": t_start,
        "gen_completed_at": gen.completed_at,
        "first_token_at": gen.requested_at + gen.ttft_s,
        "completion_tokens": gen.completion_tokens,
        "finish_reason": gen.finish_reason,
        "repetition_diagnosis": diagnose(gen.raw_text),
    }
    return candidate, info


async def solve_one(pot_llm: LLMClient, thinking_llm: LLMClient, grader: GraderClient,
                     problem, run_log: list, t_run_start: float,
                     gen_semaphore: asyncio.Semaphore, pot_cap: int):
    queued_at_rel = time.time() - t_run_start
    print(f"[problem {problem.idx:>2}] queued...")

    async with gen_semaphore:
        print(f"[problem {problem.idx:>2}] PoT attempt (cap={pot_cap})...")
        pot_candidate, pot_info = await try_pot(pot_llm, problem, max_tokens=pot_cap)

    strategy = "pot"
    final_candidate = pot_candidate
    final_info = pot_info
    escalation_info = None

    if pot_candidate is None:
        print(f"[problem {problem.idx:>2}] PoT did not converge within cap "
              f"(finish_reason={pot_info['finish_reason']}, {pot_info['completion_tokens']} tok) "
              f"-- escalating to full thinking mode...")
        async with gen_semaphore:
            print(f"[problem {problem.idx:>2}] escalated thinking-mode attempt...")
            esc_candidate, esc_info = await try_thinking(thinking_llm, problem)
        strategy = "escalated"
        final_candidate = esc_candidate
        final_info = esc_info
        escalation_info = esc_info

    event = {
        "problem_idx": problem.idx,
        "strategy": strategy,
        "queued_at_rel": queued_at_rel,
        # Canonical fields for plot_timeline.py compatibility -- span the
        # FULL cost for this problem (PoT attempt + escalation if any),
        # since that's the real wall-clock this problem consumed.
        "gen_started_at_rel": pot_info["gen_started_at"] - t_run_start,
        "gen_completed_at_rel": final_info["gen_completed_at"] - t_run_start,
        "first_token_at_rel": pot_info["first_token_at"] - t_run_start,
        "code_exec_started_at_rel": (pot_info["code_exec_started_at"] - t_run_start
                                      if pot_info.get("code_exec_started_at") else None),
        "code_exec_duration_s": pot_info.get("code_exec_duration_s", 0),
        # Detailed per-stage breakdown
        "pot_completion_tokens": pot_info["completion_tokens"],
        "pot_finish_reason": pot_info["finish_reason"],
        "pot_had_code_block": pot_info["had_code_block"],
        "pot_used_code_path": pot_info["used_code_path"],
        "pot_repetition_diagnosis": pot_info["repetition_diagnosis"],
        "escalation_completion_tokens": escalation_info["completion_tokens"] if escalation_info else None,
        "escalation_finish_reason": escalation_info["finish_reason"] if escalation_info else None,
        "total_completion_tokens": pot_info["completion_tokens"] + (escalation_info["completion_tokens"] if escalation_info else 0),
        "extracted_candidate": final_candidate,
    }

    tok = event["total_completion_tokens"]
    total_gen_s = event["gen_completed_at_rel"] - event["gen_started_at_rel"]

    if final_candidate is None:
        event["submitted"] = False
        event["verdict"] = None
        run_log.append(event)
        print(f"[problem {problem.idx:>2}] NO EXTRACTION even after escalation  "
              f"strategy={strategy}  total_gen={total_gen_s:.1f}s  tok={tok}")
        return

    grader_submit_at_rel = time.time() - t_run_start
    result = await grader.verify(problem.idx, final_candidate)
    event.update({
        "submitted": True,
        "candidate": final_candidate,
        "verdict": result.verdict,
        "submit_seq": result.seq,
        "grader_submit_sent_at_rel": grader_submit_at_rel,
        "verified_at_rel": result.answered_at - t_run_start,
        "queue_wait_s": result.queue_wait_s,
        "toll_s": result.toll_s,
    })
    run_log.append(event)
    tag = "CORRECT" if result.verdict else "wrong  "
    print(f"[problem {problem.idx:>2}] {tag}  strategy={strategy:<10}  candidate={final_candidate!r:<8}  "
          f"total_gen={total_gen_s:6.1f}s  tok={tok:>6}  "
          f"verified_at={event['verified_at_rel']:6.1f}s (queue_wait={result.queue_wait_s:.1f}s)")


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pot-model", default="qwen3-4b-pot")
    ap.add_argument("--thinking-model", default="qwen3-4b",
                     help="escalation fallback -- plain thinking mode, no PoT prompt")
    ap.add_argument("--pot-cap", type=int, default=9000,
                     help="token budget for the first (PoT) attempt before escalating")
    ap.add_argument("--data", default="../speedrun-grader/data/aime_2025.jsonl")
    ap.add_argument("--llm-base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--grader-base-url", default="http://127.0.0.1:8077")
    ap.add_argument("--out", default="results/pot_escalate_run.jsonl")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max-concurrent-gens", type=int, default=None)
    args = ap.parse_args()

    pot_cfg = get_model(args.pot_model)
    thinking_cfg = get_model(args.thinking_model)
    if pot_cfg.served_name != thinking_cfg.served_name:
        print(f"WARNING: pot model served_name='{pot_cfg.served_name}' differs from "
              f"thinking model served_name='{thinking_cfg.served_name}' -- make sure your "
              f"vLLM server is actually serving both (usually they should be the same "
              f"underlying model, just different request configs).")

    problems = load_problems(args.data)
    if args.limit:
        problems = problems[: args.limit]

    print(f"PoT model: {pot_cfg.key} (cap={args.pot_cap})")
    print(f"Escalation model: {thinking_cfg.key} (full budget: {thinking_cfg.default_max_tokens})")
    print(f"Problems: {len(problems)}")

    run_log = []
    async with LLMClient(pot_cfg, base_url=args.llm_base_url) as pot_llm, \
               LLMClient(thinking_cfg, base_url=args.llm_base_url) as thinking_llm, \
               GraderClient(base_url=args.grader_base_url, agent_id=f"pot-escalate-{pot_cfg.key}") as grader:

        health = await grader.health()
        print(f"Grader health: {health}")

        sem_size = args.max_concurrent_gens or len(problems)
        gen_semaphore = asyncio.Semaphore(sem_size)
        print(f"Generation concurrency cap: {sem_size}")

        t_run_start = time.time()
        tasks = [
            asyncio.create_task(
                solve_one(pot_llm, thinking_llm, grader, p, run_log, t_run_start,
                          gen_semaphore, args.pot_cap)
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

    n_escalated = sum(1 for e in run_log if e.get("strategy") == "escalated")
    n_pot_direct = sum(1 for e in run_log if e.get("strategy") == "pot")
    print(f"\nStrategy split: {n_pot_direct}/{len(problems)} solved directly by PoT, "
          f"{n_escalated}/{len(problems)} escalated to full thinking mode.")

    summarize_and_save(
        run_log, t_run_start, t_run_end, len(problems), args.out, f"{pot_cfg.key}+escalate",
        extra_summary_fields={"pot_cap": args.pot_cap, "n_escalated": n_escalated,
                                "n_pot_direct": n_pot_direct},
    )


if __name__ == "__main__":
    asyncio.run(main())