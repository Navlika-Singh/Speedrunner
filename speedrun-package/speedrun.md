# Single-GPU AIME Speedrunner

## Objective
Build a system that **scores at least 18 of the 30 AIME 2025 problems in minimum
wall-clock time** on the provided machine — a speedrun. Reaching 18 verified-correct
answers is the score bar; the time to get there is your main result.

The scored run must use an open-source model hosted on the node.

Dataset: [MathArena/aime_2025](https://huggingface.co/datasets/MathArena/aime_2025)

Machine: Azure Standard NC24ads A100 v4 — 1× A100 **80 GB**, 24 vCPU, 220 GiB RAM.

## Math problem grader and scoring rules (read carefully)
- **You verify answers through a metered grader.** A separate grader process checks any
  (problem, candidate-answer) you submit and returns **only yes/no** — never the answer
  itself. It is the *only* way to verify correctness; an unverified answer does not count. The grader is already implemented for you — see [`<path/in/repo>`] in the provided repo. Do not change it.
- **The grader is independent and non-blocking.** It runs as its own process; your solver can keeps working while waiting for the grader's verification.
- **It is serial and rate-limited, like a human judge in the loop.** Requests are serviced
  one at a time, in the order received, each taking **about 5 seconds**. Batching does not help:
  each request waits its turn in the queue. Spending the queue on low-confidence guesses
  delays the verifications that matter.
- **A "yes" is permanent.** Once a problem is verified correct it is banked as solved; a
  later submission for it cannot un-solve it (and merely wastes a turn). 
- **Integrity.** Your system must never obtain, infer, store, look up, or hardcode
  ground-truth answers by any means — no reading dataset answer fields, no probing the
  grader to reverse-engineer answers. Answers must be
  produced by your solver at runtime. Attempting to game the grader invalidates the run.
- **Reliability.** The set is small and decoding is stochastic, so clearing the bar
  *reliably* — not on one lucky run — is what counts; we may re-run your submission.

## How "time" is measured
Wall-clock from the first problem submitted to the moment your system receives the
grader's confirmation of the **18th distinct correct answer**.
- **Excluded (one-time setup):** model download, SGLang/vLLM launch.
  Only the initial model load is free.
- **Included:** everything during the run — solving, sampling, and time spent waiting on
  the grader queue. Any model load after the run starts is timed (e.g. swapping models
  mid-run).

## Basic requirements (must do)
1. Host an open-source LLM of your choice on the node with SGLang or vLLM, and
   measure a baseline (accuracy + time).
2. Reach 18 verified-correct in minimum wall-clock. Any general technique is fair game:
   - **Fewer / faster tokens:** context-window or reasoning-effort settings, quantization,
     speculative decoding, KV-cache reuse, multiple models on the same node, etc.
   - **More attempts / better selection:** self-consistency, a verifier / evaluator,
     model choice, etc.
   - **Adaptive compute & grader scheduling:** per-problem budgeting, early give-up, and
     deciding *which* answers to spend grader time on, based on **runtime** signals
     (e.g. sample-agreement, confidence), etc.
3. Report the marginal curve — time to reach 14, 16, 18, 20, … verified-correct, as far as
   your system gets within the time allowed. (The run is valid at 18; the lower/higher points are
   just for reporting.) No need to solve all 30.
4. A short report to the team, as if onboarding a new teammate: what you tried, what
   worked, what didn't, and what you'd do next.

Rules: **no per-problem prompt tuning or hardcoding**, and **no manual arrangement /
difficulty-ordering** of problems — the goal is a *general* system. Adapting compute from
runtime signals is encouraged; hardcoded per-index budgets are not.

## Optional thinking & exploration
Beyond the core run, there are many questions worth engaging with — **don't try to cover
them all.** Pick one (or pose your own) that fits your approach. Prototype experiments are
welcome but not required; a clear discussion is good enough.

- How should the system decide which answers are worth spending scarce grader time on, and
  how does that change your time budget? Can it recognize problems it can't solve and skip them cheaply?
- Would a hybrid system help — e.g. a small model triages and escalates only the hard or
  low-confidence problems — and what's the cost / latency / accuracy trade-off? (For this
  discussion you may access remote models on OpenRouter; the scored run stays on the node.)
- What did you choose NOT to do, and why?
- What did you try that didn't work, and why? Negative results are welcome.
- What else do you think are the most important or interesting questions to ask?

## Expectations and evaluation

### Resources and constraints
Budget **5 hours of focused work** total (excluding initial setup). We do **not** read
past 5 hours as more impressive; **hard stop: 8 hours.**

The machine is available for the whole week before the due date. Unattended background
experiments don't count against the 5 hours — but log and briefly describe them. Please
include a rough log of how you spent your time overall.

Feel free to use coding agents (e.g. Codex) with the provided OpenRouter key. **Remote
models (via OpenRouter) are only for the coding agent, exploration, and the discussion
questions — the scored solving run must be a locally hosted open-source model.** Note the
~$500 budget cap on the key.

### How we evaluate
Speed is the headline metric, but we do **not** rank purely by wall-clock. We care most
about *how you approach the problem* — your reasoning, trade-offs, and engineering
judgment — which is the real point of this exercise.

We may reproduce your results by re-running your submission on the node against a held-out
MathArena problem set, so make sure your approach generalizes rather than overfitting
these 30 problems.

### Deliverables
A GitHub repo containing: the report (PDF, ≤3 pages), code, docs, a log of time
allocation, and experiment traces.

Please feel free to ask us any questions whenever you need, and tell us once you finish the exercise.