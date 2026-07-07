# AIME Speedrun Solver

This repository contains three solver variants for the AIME speedrun setting:

* **Baseline** — one-shot solve per problem, no tool use, no adaptivity.
* **Program-of-Thought (PoT)** — one-shot solve per problem where the model writes a Python program for the final computation, executed locally once.
* **Agentic** — multi-round tool-using solver with a Python execution tool.

The official grader/oracle is assumed to be provided separately by the reviewer. All runs follow the same **three-terminal workflow**.

---

# Setup overview

There are **two virtual environments** involved:

* **Reviewer / grader environment**: `.venv`
* **Solver / client environment**: `.venv_client`

Use them as follows:

* **Terminal 1 (grader server)** → activate **`.venv`**
* **Terminal 2 (vLLM server)** → activate **`.venv_client`**
* **Terminal 3 (baseline / PoT / agentic runner)** → activate **`.venv_client`**

---

# Running the system

## Terminal 1 — start the grader

From the `speedrun-grader/` directory provided by the reviewer:

```bash id="0pp8s1"
source .venv/bin/activate
python3 server.py
```

This starts the HTTP grader, expected by default at:

```text
http://127.0.0.1:8077
```

---

## Terminal 2 — launch vLLM

From this repository, first activate the client environment:

```bash id="8yb3uh"
source .venv_client/bin/activate
```

Then launch the model server.

## vLLM command for **baseline / PoT** (Qwen3.5-4B variants)

For **baseline** and **PoT** runs using the **Qwen3.5-4B** variants, use:

```bash id="ksq7jw"
vllm serve Qwen/Qwen3.5-4B \
  --port 8000 \
  --tensor-parallel-size 1 \
  --reasoning-parser qwen3 \
  --language-model-only \
  --gpu-memory-utilization 0.95 \
  --enable-prefix-caching \
  --host 0.0.0.0 \
  --served-model-name qwen3.5-4b
```

This is the correct serving command for:

* `qwen3.5-4b`
* `qwen3.5-4b-pot`

## vLLM command for **agentic** (Qwen3.5-4B agentic)

For the **agentic** runner, use:

```bash id="w9q7e1"
vllm serve Qwen/Qwen3.5-4B \
  --tensor-parallel-size 1 \
  --reasoning-parser qwen3 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder \
  --host 0.0.0.0 \
  --port 8000 \
  --enable-prefix-caching \
  --gpu-memory-utilization 0.95 \
  --served-model-name qwen3.5-4b-agentic
```

This is the correct serving command for:

* `qwen3.5-4b-agentic`

---

## Terminal 3 — run one of the solver variants

Activate the client environment first:

```bash id="qlf1j4"
source .venv_client/bin/activate
```

Then run one of the following.

---

# 1) Baseline

The baseline is a **single-shot, non-adaptive** solver:

* one generation per problem
* candidate extracted once
* immediately submitted to the grader
* no retries, no self-consistency, no tool use

## Run

```bash id="hvn3x6"
python3 run_baseline.py --model <model_key> --data ../speedrun-grader/data/aime_2025.jsonl
```

### Example

```bash id="0m0q6u"
python3 run_baseline.py \
  --model qwen3.5-4b \
  --data ../speedrun-grader/data/aime_2025.jsonl
```

## Common optional flags

```bash id="1l4f8m"
--limit N
--out results/baseline_run.jsonl
--max-concurrent-gens N
--llm-base-url http://127.0.0.1:8000/v1
--grader-base-url http://127.0.0.1:8077
```

Example with explicit output path and concurrency cap:

```bash id="r4b6j1"
python3 run_baseline.py \
  --model qwen3.5-4b \
  --data ../speedrun-grader/data/aime_2025.jsonl \
  --max-concurrent-gens 30 \
  --out results/baseline_qwen3.5_4b.jsonl
```

For detailed behavior and implementation notes, see:

* `run_baseline.py`
* `llm_client.py`

---

# 2) Program-of-Thought (PoT)

PoT still makes **one LLM call per problem**, but instead of asking the model to do all arithmetic in prose, it asks the model to:

1. reason about the setup in text
2. produce **exactly one Python code block**
3. print the final answer as:

```python id="x7lfdo"
print("ANSWER:", <integer_result>)
```

That Python block is then executed locally once, and the printed answer is submitted to the grader.

## Run

```bash id="s6j9h2"
python3 run_pot.py --model <pot_model_key> --data ../speedrun-grader/data/aime_2025.jsonl
```

### Example

```bash id="b0i4m8"
python3 run_pot.py \
  --model qwen3.5-4b-pot \
  --data ../speedrun-grader/data/aime_2025.jsonl
```

## Common optional flags

```bash id="swrp2g"
--limit N
--out results/pot_run.jsonl
--max-concurrent-gens N
--llm-base-url http://127.0.0.1:8000/v1
--grader-base-url http://127.0.0.1:8077
```

Example:

```bash id="w9vb0e"
python3 run_pot.py \
  --model qwen3.5-4b-pot \
  --data ../speedrun-grader/data/aime_2025.jsonl \
  --max-concurrent-gens 30 \
  --out results/pot_qwen3.5_4b.jsonl
```

For detailed behavior and implementation notes, see:

* `run_pot.py`
* `models.py` (PoT system prompts / model registry entries)

---

# 3) Agentic

The agentic solver uses a **multi-round tool-using loop** rather than a single generation call. Each problem is solved by an `AgentLLMClient` that can iteratively:

* query the model for the next step,
* parse tool calls,
* execute Python locally,
* feed tool outputs back to the model,
* continue for multiple rounds until a final answer is produced.

## Standard agentic run

```bash id="jlwm7n"
python3 run_agentic.py --model <agentic_model_key> --data ../speedrun-grader/data/aime_2025.jsonl
```

### Example

```bash id="f7thf3"
python3 run_agentic.py \
  --model qwen3.5-4b-agentic \
  --data ../speedrun-grader/data/aime_2025.jsonl
```

## Common optional flags

```bash id="w6n3ca"
--limit N
--out results/agentic_run.jsonl
--max-concurrent-gens N
--max-rounds N
--tool-timeout-s FLOAT
--llm-base-url http://127.0.0.1:8000/v1
--grader-base-url http://127.0.0.1:8077
```

Example:

```bash id="a4rc0k"
python3 run_agentic.py \
  --model qwen3.5-4b-agentic \
  --data ../speedrun-grader/data/aime_2025.jsonl \
  --max-concurrent-gens 30 \
  --max-rounds 6 \
  --tool-timeout-s 10 \
  --out results/agentic_qwen3.5_4b.jsonl
```

---

# Agentic two-lane / stop-on-target variant (Ablation)

If your current `run_agentic++.py` is the **two-lane agentic runner** (fast lane + normal lane with optional early stopping), run it the same way but with the lane-specific flags.

Example:

```bash id="t5njx2"
python3 run_agentic++.py \
  --model qwen3.5-4b-agentic \
  --data ../speedrun-grader/data/aime_2025.jsonl \
  --fast-max-concurrent 30 \
  --fast-max-rounds 1 \
  --fast-max-tokens 8192 \
  --fast-enable-thinking false \
  --normal-max-concurrent 30 \
  --normal-max-rounds 6 \
  --normal-max-tokens 65500 \
  --normal-enable-thinking true \
  --target-correct 18 \
  --stop-on-target
```

## Early stopping behavior

* If `--stop-on-target` **is set**, the run stops once `target_correct` answers have been **verified by the grader**.
* If `--stop-on-target` **is not set**, the run continues through all problems, but still records:

  * the marginal curve
  * time-to-18 (or whatever `--target-correct` is set to)

For detailed behavior and implementation notes, see:

* `run_agentic++.py`
* `agent_client_dual.py`
* `models.py`

If you also keep a separate two-lane client implementation, see that file as well.

---

# Outputs

All runners write:

* a **per-problem JSONL log** (for example `results/baseline_run.jsonl`)
* a **summary JSON** with aggregate metrics such as:

  * number correct
  * total wall clock
  * marginal curve
  * time-to-target / time-to-k-correct (when applicable)

The exact output path depends on the `--out` argument.

---

# Model keys

The model key passed to `--model` must exist in `models.py`.

Relevant examples for the Qwen3.5-4B setup described above are:

* `qwen3.5-4b`
* `qwen3.5-4b-pot`
* `qwen3.5-4b-agentic`

---

# Repository structure

Important files:

* `models.py` — model registry and system prompts
* `grader_client.py` — async client for the reviewer’s grader
* `dataset.py` — dataset loading
* `extract.py` — candidate answer extraction
* `diagnostics.py` — repetition / completion diagnostics

Runner entry points:

* `run_baseline.py`
* `run_pot.py`
* `run_agentic.py`

Client implementations:

* `llm_client.py`
* `agent_client.py`

---

# Notes

* Start the grader **before** launching any solver run.
* Start the vLLM server **before** running baseline / PoT / agentic.
* Use **`.venv`** only for the reviewer’s grader server.
* Use **`.venv_client`** for both:

  * the vLLM server
  * all solver/client-side scripts
* For the exact logic, assumptions, and rationale of each approach, refer to the docstrings and comments in the corresponding runner/client files:

  * baseline → `run_baseline.py`
  * PoT → `run_pot.py`
  * agentic → `run_agentic.py`, `agent_client.py`
