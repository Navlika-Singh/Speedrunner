"""
Visualize a run's timing breakdown from its JSONL log (works with
run_pot.py's log format; run_baseline.py/run_scheduled.py logs will plot
with fewer segments since they don't have the code-exec/detailed-GPU-wait
fields -- missing fields are just skipped, nothing errors).

Produces two PNGs next to the input file:
  <name>_timeline.png       -- one horizontal bar per problem: GPU queue
                                wait, generation (with a tick at first-
                                token), code exec, grader queue+toll.
  <name>_marginal_curve.png -- cumulative correct count vs time, with a
                                horizontal line at 18 and a diagonal
                                "ideal" reference (5s x N, i.e. if the
                                model answered instantly and only the
                                grader's serial toll cost anything).

Usage:
  python plot_timeline.py results/pot_run.jsonl
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_log(path):
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def plot_gantt(rows, out_path, cost_c=5.0):
    # Sort by generation start (fall back to queued time, then problem_idx)
    # so the chart reads top-to-bottom in the order things actually happened.
    def sort_key(r):
        return r.get("gen_started_at_rel", r.get("queued_at_rel", r.get("problem_idx", 0)))
    rows = sorted([r for r in rows if r.get("gen_completed_at_rel") is not None], key=sort_key)

    fig, ax = plt.subplots(figsize=(13, max(4, 0.32 * len(rows))))

    for i, r in enumerate(rows):
        y = len(rows) - i
        pidx = r["problem_idx"]

        gpu_wait_start = r.get("queued_at_rel")
        gpu_wait_end = r.get("gen_slot_acquired_at_rel", r.get("gen_started_at_rel"))
        gen_start = r.get("gen_started_at_rel", gpu_wait_end)
        gen_end = r.get("gen_completed_at_rel")
        ttft = r.get("first_token_at_rel")
        exec_start = r.get("code_exec_started_at_rel")
        exec_dur = r.get("code_exec_duration_s") or 0
        grader_submit = r.get("grader_submit_sent_at_rel", gen_end)
        grader_done = r.get("verified_at_rel")

        # GPU queue wait (grey) -- waiting for a free generation slot
        if gpu_wait_start is not None and gpu_wait_end is not None and gpu_wait_end > gpu_wait_start:
            ax.barh(y, gpu_wait_end - gpu_wait_start, left=gpu_wait_start, height=0.6,
                    color="#cccccc", edgecolor="none")

        # Generation (blue), with a marker at time-to-first-token
        if gen_start is not None and gen_end is not None:
            ax.barh(y, gen_end - gen_start, left=gen_start, height=0.6,
                    color="#4c72b0", edgecolor="none")
            if ttft is not None:
                ax.plot([ttft], [y], marker="|", color="white", markersize=10, markeredgewidth=1.5)

        # Code execution (small green tick -- should be near-instant)
        if exec_start is not None and exec_dur > 0:
            ax.barh(y, max(exec_dur, 0.5), left=exec_start, height=0.6, color="#55a868")

        # Grader: queue wait + toll (orange if wrong, green outline if correct)
        if grader_done is not None:
            color = "#2ca02c" if r.get("verdict") else ("#d62728" if r.get("verdict") is False else "#999999")
            ax.barh(y, max(grader_done - grader_submit, cost_c * 0.2), left=grader_submit, height=0.6,
                    color=color, alpha=0.85, edgecolor="none")

        ax.text(-max(1, gpu_wait_start or 0) * 0.02 - 1, y, f"P{pidx}", va="center", ha="right", fontsize=7)

    legend_handles = [
        plt.Rectangle((0, 0), 1, 1, color="#cccccc", label="GPU queue wait"),
        plt.Rectangle((0, 0), 1, 1, color="#4c72b0", label="Generation (| = first token)"),
        plt.Rectangle((0, 0), 1, 1, color="#55a868", label="Code execution"),
        plt.Rectangle((0, 0), 1, 1, color="#2ca02c", label="Grader (correct)"),
        plt.Rectangle((0, 0), 1, 1, color="#d62728", label="Grader (wrong)"),
    ]
    ax.legend(handles=legend_handles, loc="upper right", fontsize=8)
    ax.set_yticks([])
    ax.set_xlabel("Time since run start (s)")
    ax.set_title("Per-problem timeline: where the time actually went")
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    print(f"Wrote {out_path}")


def plot_marginal_curve(rows, out_path, cost_c=5.0, target=18):
    correct_times = sorted(r["verified_at_rel"] for r in rows if r.get("verdict") is True)
    if not correct_times:
        print("No correct answers found -- skipping marginal curve plot.")
        return

    ns = list(range(1, len(correct_times) + 1))
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.step(correct_times, ns, where="post", color="#4c72b0", linewidth=2, label="Actual")

    # "Ideal" reference: if generation were instantaneous, the grader's own
    # serial toll (cost_c per verification) would be the only cost --
    # N-th correct at N * cost_c, i.e. 18th at 90s for cost_c=5.
    ideal_ns = list(range(1, target + 1))
    ideal_times = [n * cost_c for n in ideal_ns]
    ax.plot(ideal_times, ideal_ns, "--", color="#999999", linewidth=1.5,
            label=f"Ideal (instant model, grader-limited: {cost_c}s x N)")

    ax.axhline(target, color="#d62728", linestyle=":", linewidth=1)
    if len(correct_times) >= target:
        t18 = correct_times[target - 1]
        ax.axvline(t18, color="#d62728", linestyle=":", linewidth=1)
        ax.annotate(f"{target}-correct at {t18:.0f}s", xy=(t18, target),
                    xytext=(t18 + 5, target - 2), fontsize=9, color="#d62728")

    ax.set_xlabel("Time since run start (s)")
    ax.set_ylabel("Cumulative correct answers")
    ax.set_title("Marginal curve: actual vs. grader-only theoretical floor")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python plot_timeline.py <path/to/run.jsonl>")
        sys.exit(1)

    log_path = Path(sys.argv[1])
    rows = load_log(log_path)
    stem = log_path.with_suffix("")

    plot_gantt(rows, f"{stem}_timeline.png")
    plot_marginal_curve(rows, f"{stem}_marginal_curve.png")