"""
Model registry. Add a new model by adding one entry here -- nothing else
in the codebase should need to change.

`served_name` must match what you pass to `--served-model-name` (or the
HF repo id if you don't override it) when launching vLLM.

`chat_extra_body` is merged into the OpenAI-compatible request body. Use
it for model-specific knobs, e.g. Qwen3's enable_thinking, or a model
that wants a fixed system prompt override.
"""
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ModelConfig:
    key: str                      # short id used on the CLI, e.g. "qwen3-32b"
    served_name: str              # name registered with the vLLM server
    hf_repo: str                  # for `vllm serve` / download
    max_model_len: Optional[int] = None     # None -> don't pass --max-model-len at launch;
                                               # vLLM uses the model's own native context length
    default_max_tokens: Optional[int] = None   # None -> no per-request cap (see llm_client.py);
                                                  # generates up to (max_model_len - prompt_tokens)
    temperature: float = 0.6
    top_p: float = 0.95
    top_k: int = 20
    stop: list = field(default_factory=list)
    chat_extra_body: dict = field(default_factory=dict)
    quantization: Optional[str] = None   # e.g. "awq", None for bf16
    tensor_parallel_size: int = 1
    system_prompt: Optional[str] = None  # None -> llm_client's DEFAULT_SYSTEM_PROMPT
    tool_call_parser: Optional[str] = None   # e.g. "hermes" -- enables --enable-auto-tool-choice
    reasoning_parser: Optional[str] = None   # e.g. "qwen3" -- needed alongside tool_call_parser
    notes: str = ""


NOTHINK_MATH_SYSTEM_PROMPT = """You are an expert competition mathematician solving problems from the AIME (American Invitational Mathematics Examination).

Work through the problem completely and explicitly before giving your final answer. Structure your response as follows:

1. **Understand**: Restate what is being asked and identify the relevant mathematical structures (algebra, combinatorics, geometry, number theory, etc.).
2. **Plan**: Identify a solution strategy. If more than one approach is plausible, briefly note why you're choosing this one.
3. **Solve**: Carry out the full solution step by step. Show every algebraic manipulation, casework branch, or geometric relationship explicitly -- do not skip steps or assert results without derivation. Track units, signs, and constraints (e.g. positivity, integrality) as you go.
4. **Verify**: Before finalizing, check your answer independently of the derivation that produced it -- e.g. substitute back into the original conditions, sanity-check against a simpler special case, re-derive via a different method, or bound the answer and confirm it's plausible. If verification fails, find the error and redo the affected steps rather than adjusting the answer to fit.
5. **Answer**: State the final result.

Notes:
- AIME answers are always integers from 0 to 999 inclusive. If your answer falls outside that range, you have made an error -- find it before answering.
- Prefer exact arithmetic (fractions, radicals) throughout; only convert to a final integer at the end.
- Be as long and thorough as the problem requires. A correct, fully-justified answer matters far more than brevity.

The final line of your response must be exactly:
\\boxed{ANSWER}
where ANSWER is the integer answer, and nothing follows it."""


POT_SYSTEM_PROMPT = """You are an expert competition mathematician solving AIME problems. Reason about the problem as usual, but for the actual computation, write ONE Python code block instead of doing arithmetic by hand -- this avoids careless calculation errors.

Work step by step:
1. Understand the problem and plan your approach.
2. Reason through the setup (what to compute, what equations/relationships/cases apply) in plain text.
3. Write exactly ONE ```python code block that carries out the full computation and prints the final result. The code's LAST print statement must be exactly:
   print("ANSWER:", <integer_result>)
   Do not print anything else after that line.

This code block is the end of your response -- do not write any text after it. It will be executed exactly once, and its printed "ANSWER:" line is taken as your final answer, so make sure the code is self-contained and actually computes the answer (not just restates it).

AIME answers are always integers from 0 to 999 inclusive."""


REGISTRY = {
    "qwen3-32b": ModelConfig(
        key="qwen3-32b",
        served_name="qwen3-32b",
        hf_repo="Qwen/Qwen3-32B",
        max_model_len=32768,
        default_max_tokens=20000,
        temperature=0.6, top_p=0.95, top_k=20,
        chat_extra_body={"chat_template_kwargs": {"enable_thinking": True}},
        quantization=None,
        notes="Default. bf16. Thinking mode on via chat_template_kwargs.",
    ),
    "qwen3.5-9b": ModelConfig(
        key="qwen3.5-9b",
        served_name="qwen3.5-9b",
        hf_repo="Qwen/Qwen3.5-9B",
        temperature=1.0, top_p=0.95, top_k=20,
        chat_extra_body={"chat_template_kwargs": {"enable_thinking": True}},
        quantization=None,
        notes="Default. bf16. Thinking mode on via chat_template_kwargs.",
    ),
    "qwen3.5-4b": ModelConfig(
        key="qwen3.5-4b",
        served_name="qwen3.5-4b",
        hf_repo="Qwen/Qwen3.5-4B",
        temperature=1.0, top_p=0.95, top_k=20,
        default_max_tokens=20000,
        chat_extra_body={"chat_template_kwargs": {"enable_thinking": True}},
        quantization=None,
        notes="Default. bf16. Thinking mode on via chat_template_kwargs.",
    ),
    "qwen3.5-4b-nothink": ModelConfig(
        key="qwen3.5-4b-nothink",
        served_name="qwen3.5-4b-nothink",
        hf_repo="Qwen/Qwen3.5-4B",
        temperature=1.0, top_p=0.95, top_k=20,
        chat_extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        quantization=None,
        notes="Default. bf16. Thinking mode on via chat_template_kwargs.",
    ),
    "qwen3-30b-a3b": ModelConfig(
        key="qwen3-30b-a3b",
        served_name="qwen3-30b-a3b",
        hf_repo="Qwen/Qwen3-30B-A3B",
        max_model_len=32768,
        default_max_tokens=20000,
        temperature=0.6, top_p=0.95, top_k=20,
        chat_extra_body={"chat_template_kwargs": {"enable_thinking": True}},
        quantization=None,
        notes="Default. bf16. Thinking mode on via chat_template_kwargs.",
    ),
    "qwen3-4b-2507": ModelConfig(
        key="qwen3-4b-2507",
        served_name="qwen3-4b-2507",
        hf_repo="Qwen/Qwen3-4B-Thinking-2507",
        temperature=0.6, top_p=0.95, top_k=20,
        chat_extra_body={"chat_template_kwargs": {"enable_thinking": True}},
        quantization=None,
        notes="Default. bf16. Thinking mode on via chat_template_kwargs.",
    ),
    "qwen3-32b-awq": ModelConfig(
        key="qwen3-32b-awq",
        served_name="qwen3-32b-awq",
        hf_repo="Qwen/Qwen3-32B-AWQ",
        max_model_len=32768,
        default_max_tokens=20000,
        temperature=0.6, top_p=0.95, top_k=20,
        chat_extra_body={"chat_template_kwargs": {"enable_thinking": True}},
        quantization="awq_marlin",   # force the fast kernel explicitly -- plain "awq" can silently
                                       # fall back to a much slower unoptimized path (measured ~7x
                                       # slower in some vLLM/GPU combos); this matches the severe
                                       # regression observed in our own run (4.7x slower than bf16).
        notes="Same model, int4. NOTE: measured 4.7x SLOWER than bf16 end-to-end with plain "
              "'awq' quantization arg -- retry with awq_marlin before trusting this config at all; "
              "if still slow, abandon AWQ for this workload (bf16 is the better choice here).",
    ),
    "qwen3-14b": ModelConfig(
        key="qwen3-14b",
        served_name="qwen3-14b",
        hf_repo="Qwen/Qwen3-14B",
        max_model_len=32768,
        default_max_tokens=20000,
        temperature=0.6, top_p=0.95, top_k=20,
        chat_extra_body={"chat_template_kwargs": {"enable_thinking": True}},
        notes="Cheaper/faster fallback -- more samples per second for self-consistency later.",
    ),
    "qwen3-8b": ModelConfig(
        key="qwen3-8b",
        served_name="qwen3-8b",
        hf_repo="Qwen/Qwen3-8B",
        max_model_len=32768,
        default_max_tokens=16000,
        temperature=0.6, top_p=0.95, top_k=20,
        chat_extra_body={"chat_template_kwargs": {"enable_thinking": True}},
        notes="Cheapest reasoning-capable option to benchmark throughput vs accuracy.",
    ),
    "r1-distill-qwen-32b": ModelConfig(
        key="r1-distill-qwen-32b",
        served_name="r1-distill-qwen-32b",
        hf_repo="deepseek-ai/DeepSeek-R1-Distill-Qwen-32B",
        max_model_len=32768,
        default_max_tokens=20000,
        temperature=0.6, top_p=0.95, top_k=None,
        chat_extra_body={},
        notes="No thinking-mode toggle needed -- always reasons. Weaker on AIME'25 than Qwen3-32B.",
    ),
    "qwen3-32b-nothink": ModelConfig(
        key="qwen3-32b-nothink",
        served_name="qwen3-32b",   # same served model as qwen3-32b -- only the request differs
        hf_repo="Qwen/Qwen3-32B",
        max_model_len=32768,
        default_max_tokens=20000,
        temperature=0.6, top_p=0.95, top_k=20,
        chat_extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        quantization=None,
        system_prompt=NOTHINK_MATH_SYSTEM_PROMPT,
        notes=("enable_thinking=False -- CoT is elicited via the system prompt into the "
               "visible content block instead of the hidden reasoning channel. Faster "
               "per-generation (usually), likely lower accuracy than thinking mode; "
               "the tailored system prompt is meant to narrow that gap, not eliminate it."),
    ),
    "qwen3-32b-agentic": ModelConfig(
        key="qwen3-32b-agentic",
        served_name="qwen3-32b",   # same served model, request-shape differs (tools + no-stream)
        hf_repo="Qwen/Qwen3-32B",
        max_model_len=32768,
        default_max_tokens=20000,
        temperature=0.6, top_p=0.95, top_k=20,
        chat_extra_body={"chat_template_kwargs": {"enable_thinking": True}},
        quantization=None,
        tool_call_parser="hermes",     # per Qwen's own vLLM Function Calling guide
        reasoning_parser="qwen3",      # dedicated Qwen3/3.5 parser; deepseek_r1 is the
                                        # documented fallback (same <think> tag format)
        notes=("Tool-integrated reasoning: model can call execute_python via vLLM's "
               "native tool calling (see agent_client.py). Needs the server launched "
               "with --enable-auto-tool-choice --tool-call-parser hermes "
               "--reasoning-parser qwen3 (launch_vllm.sh does this automatically when "
               "tool_call_parser is set)."),
    ),
    "qwen3.5-4b-agentic": ModelConfig(
        key="qwen3.5-4b-agentic",
        served_name="qwen3.5-4b-agentic",   # same served model, request-shape differs (tools + no-stream)
        hf_repo="Qwen/Qwen3.5-4B",
        temperature=0.6, top_p=0.95, top_k=20,
        chat_extra_body={"chat_template_kwargs": {"enable_thinking": True}},
        quantization=None,
        tool_call_parser="hermes",     # per Qwen's own vLLM Function Calling guide
        reasoning_parser="qwen3",      # dedicated Qwen3/3.5 parser; deepseek_r1 is the
                                        # documented fallback (same <think> tag format)
        notes=("Tool-integrated reasoning: model can call execute_python via vLLM's "
               "native tool calling (see agent_client.py). Needs the server launched "
               "with --enable-auto-tool-choice --tool-call-parser hermes "
               "--reasoning-parser qwen3 (launch_vllm.sh does this automatically when "
               "tool_call_parser is set)."),
    ),
    "qwen3-1.7b": ModelConfig(
        key="qwen3-1.7b",
        served_name="qwen3-1.7b",
        hf_repo="Qwen/Qwen3-1.7B",
        max_model_len=32768,
        default_max_tokens=20000,
        temperature=0.6, top_p=0.95, top_k=20,
        chat_extra_body={"chat_template_kwargs": {"enable_thinking": True}},
        notes="Smallest tier benchmarked -- 8/30 correct, below the 18-correct bar alone.",
    ),
    "qwen3-4b": ModelConfig(
        key="qwen3-4b",
        served_name="qwen3-4b",
        hf_repo="Qwen/Qwen3-4B",
        temperature=0.6, top_p=0.95, top_k=20,
        chat_extra_body={"chat_template_kwargs": {"enable_thinking": True}},
        notes="16-17/30 correct depending on run -- below bar alone; PoT variant is the "
              "live experiment for pushing this up without losing its speed advantage.",
    ),
    "qwen3-4b-pot": ModelConfig(
        key="qwen3-4b-pot",
        served_name="qwen3-4b",   # same served model as qwen3-4b -- request shape differs
        hf_repo="Qwen/Qwen3-4B",
        max_model_len=32768,
        default_max_tokens=20000,
        temperature=0.6, top_p=0.95, top_k=20,
        chat_extra_body={"chat_template_kwargs": {"enable_thinking": True}},
        system_prompt=POT_SYSTEM_PROMPT,
        notes=("Single-shot program-of-thought: reason in prose about setup/cases, then ONE "
               "python block does all arithmetic, executed once locally (run_pot.py). No "
               "multi-round tool-calling infra needed. Directly targets the failure mode "
               "found in 4b-agentic: long correct-but-repetitive casework (e.g. the "
               "periodic-function AIME problem) burning the whole token budget on manual "
               "arithmetic before ever reaching a final answer."),
    ),
    "qwen3-8b-pot": ModelConfig(
        key="qwen3-8b-pot",
        served_name="qwen3-8b",
        hf_repo="Qwen/Qwen3-8B",
        max_model_len=32768,
        default_max_tokens=16000,
        temperature=0.6, top_p=0.95, top_k=20,
        chat_extra_body={"chat_template_kwargs": {"enable_thinking": True}},
        system_prompt=POT_SYSTEM_PROMPT,
        notes="8B program-of-thought variant -- same rationale as qwen3-4b-pot.",
    ),
    "qwen3-32b-pot": ModelConfig(
        key="qwen3-32b-pot",
        served_name="qwen3-32b",
        hf_repo="Qwen/Qwen3-32B",
        max_model_len=32768,
        default_max_tokens=20000,
        temperature=0.6, top_p=0.95, top_k=20,
        chat_extra_body={"chat_template_kwargs": {"enable_thinking": True}},
        system_prompt=POT_SYSTEM_PROMPT,
        notes="32B program-of-thought variant -- same rationale as qwen3-4b-pot.",
    ),
    "qwen3.5-4b-pot": ModelConfig(
        key="qwen3.5-4b-pot",
        served_name="qwen3.5-4b",
        hf_repo="Qwen/Qwen3.5-4B",
        temperature=1.0, top_p=0.95, top_k=20,
        chat_extra_body={"chat_template_kwargs": {"enable_thinking": True}},
        system_prompt=POT_SYSTEM_PROMPT,
        notes="32B program-of-thought variant -- same rationale as qwen3-4b-pot.",
    ),
}


def get_model(key: str) -> ModelConfig:
    if key not in REGISTRY:
        raise KeyError(f"Unknown model '{key}'. Known: {list(REGISTRY)}")
    return REGISTRY[key]