#!/usr/bin/env bash
# Launch vLLM's OpenAI-compatible server for a model registered in models.py.
#
# Usage: ./launch_vllm.sh [model_key] [max_model_len_override]
#   model_key defaults to qwen3-32b
#   max_model_len_override (optional): overrides the config's max_model_len
#     for this launch only, without editing models.py. Pass "none" to omit
#     --max-model-len entirely (vLLM then uses the model's own native
#     context length) -- useful for a quick "full girth" experiment.
#
# Examples:
#   ./launch_vllm.sh qwen3-4b-pot            # use models.py's configured max_model_len
#   ./launch_vllm.sh qwen3-4b-pot none       # no --max-model-len flag at all
#   ./launch_vllm.sh qwen3-4b-pot 65536      # override to a specific value
#
# Model load time is excluded from the scored run per the task spec, so
# just make sure this has finished (curl /health returns 200) before you
# start timing the solver.

set -euo pipefail
MODEL_KEY="${1:-qwen3-32b}"
MAX_LEN_OVERRIDE="${2:-}"   # empty string = no override, use config's value

# Resolve config from models.py. tool_call_parser/reasoning_parser/max_model_len
# come out as the string "none" when unset (bash can't easily carry Python's None).
read -r HF_REPO SERVED_NAME QUANT MAX_LEN TOOL_PARSER REASONING_PARSER <<EOF
$(python3 -c "
from models import get_model
m = get_model('${MODEL_KEY}')
print(m.hf_repo, m.served_name, m.quantization or 'none',
      m.max_model_len if m.max_model_len is not None else 'none',
      m.tool_call_parser or 'none', m.reasoning_parser or 'none')
")
EOF

# CLI override takes precedence over the config value, if given.
if [ -n "$MAX_LEN_OVERRIDE" ]; then
  MAX_LEN="$MAX_LEN_OVERRIDE"
fi

QUANT_FLAG=""
if [ "$QUANT" != "none" ]; then
  QUANT_FLAG="--quantization ${QUANT}"
fi

TOOL_FLAGS=""
if [ "$TOOL_PARSER" != "none" ]; then
  TOOL_FLAGS="--enable-auto-tool-choice --tool-call-parser ${TOOL_PARSER}"
  # Qwen3's tokenizer_config.json already ships a Hermes-compatible tool-use
  # chat template, so no --chat-template override is needed here (unlike
  # Llama/Mistral, which do need one) -- per vLLM's tool_calling docs and
  # Qwen's own vLLM Function Calling guide.
  echo "Tool calling enabled: ${TOOL_FLAGS}"
fi

REASONING_FLAGS=""
if [ "$REASONING_PARSER" != "none" ]; then
  REASONING_FLAGS="--reasoning-parser ${REASONING_PARSER}"
  echo "Reasoning parser enabled: ${REASONING_FLAGS}"
fi

MAX_LEN_FLAG=""
if [ "$MAX_LEN" != "none" ]; then
  MAX_LEN_FLAG="--max-model-len ${MAX_LEN}"
else
  echo "No --max-model-len set -- vLLM will use ${SERVED_NAME}'s native context length."
fi

echo "Launching vLLM: repo=${HF_REPO} served_name=${SERVED_NAME} quant=${QUANT} max_len=${MAX_LEN}"

vllm serve "${HF_REPO}" \
  --served-model-name "${SERVED_NAME}" \
  --gpu-memory-utilization 0.95 \
  --enable-prefix-caching \
  ${MAX_LEN_FLAG} \
  ${QUANT_FLAG} \
  ${TOOL_FLAGS} \
  ${REASONING_FLAGS} \
  --port 8000 \
  --host 0.0.0.0