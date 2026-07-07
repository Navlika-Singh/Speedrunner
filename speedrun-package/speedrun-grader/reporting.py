"""
Shared run-summarization logic: correct/submitted/no-extraction counts,
the marginal curve (time to Nth correct), and writing the per-problem
JSONL + summary JSON. Factored out of run_baseline.py so every runner
(baseline, scheduled, agentic) reports results the same way -- one
implementation, not three copies that can silently drift apart.
"""
import json
from pathlib import Path


def summarize_and_save(run_log: list, t_run_start: float, t_run_end: float,
                        n_problems: int, out_path: str, model_key: str,
                        extra_summary_fields: dict = None) -> dict:
    n_correct = sum(1 for e in run_log if e.get("verdict") is True)
    n_submitted = sum(1 for e in run_log if e.get("submitted"))
    n_no_extraction = sum(1 for e in run_log if not e.get("submitted"))
    total_wall = t_run_end - t_run_start

    print("\n" + "=" * 60)
    print(f"TOTAL WALL CLOCK: {total_wall:.1f}s")
    print(f"Correct: {n_correct}/{n_problems}   "
          f"Submitted: {n_submitted}   No-extraction: {n_no_extraction}")

    # Marginal curve: time (relative to run start) at which the Nth
    # distinct correct verdict arrived, in the order verdicts actually
    # came back (not submission order).
    correct_times = sorted(
        e["verified_at_rel"] for e in run_log if e.get("verdict") is True
    )
    curve = {n: t for n, t in enumerate(correct_times, start=1)}
    print("Marginal curve (N correct -> time_s):")
    milestones = sorted(set([10, 14, 16, 18, 20, 22, 24, len(correct_times)]))
    for n in milestones:
        if 0 < n <= len(correct_times):
            print(f"  {n:>2} correct at {curve[n]:7.1f}s")

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        for e in run_log:
            f.write(json.dumps(e) + "\n")

    summary = {
        "model": model_key,
        "n_problems": n_problems,
        "n_correct": n_correct,
        "n_submitted": n_submitted,
        "n_no_extraction": n_no_extraction,
        "total_wall_s": total_wall,
        "marginal_curve": curve,
    }
    if extra_summary_fields:
        summary.update(extra_summary_fields)

    summary_path = str(Path(out_path).with_suffix(".summary.json"))
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nWrote per-problem log -> {out_path}")
    print(f"Wrote summary          -> {summary_path}")
    return summary