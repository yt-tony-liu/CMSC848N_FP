#!/usr/bin/env bash
# Shared settings for Zaratan jobs. Override any variable from the environment before sbatch.
set -euo pipefail

: "${MODEL:=Qwen/Qwen3-8B}"
: "${TOOL_PARSER:=hermes}"            # Qwen3: hermes; Llama-3.1: llama3_json
: "${MAX_MODEL_LEN:=32768}"
: "${TP:=1}"                          # tensor parallel size (2 for a 30B bf16 model on 40 GB GPUs)
: "${VLLM_PORT:=8000}"
: "${ARGAUTH_SCRATCH:=/scratch/zt1/project/cmsc848n/user/$USER}"  # course allocation (4 TB)
: "${VLLM_VENV:=$ARGAUTH_SCRATCH/venvs/vllm}"  # separate env: vLLM pins its own torch
: "${EXTRA_VLLM_ARGS:=}"              # e.g. --default-chat-template-kwargs '{"enable_thinking": false}'
# Assigned unconditionally: ~/.bashrc exports HF_HOME for another project and sbatch inherits it.
export HF_HOME="$ARGAUTH_SCRATCH/hf_cache"
export PATH="$ARGAUTH_SCRATCH/bin:$PATH"  # uv lives here (see README)

start_vllm() {
    # shellcheck disable=SC1091
    source "$VLLM_VENV/bin/activate"
    # shellcheck disable=SC2086
    vllm serve "$MODEL" \
        --port "$VLLM_PORT" \
        --tensor-parallel-size "$TP" \
        --max-model-len "$MAX_MODEL_LEN" \
        --enable-auto-tool-choice \
        --tool-call-parser "$TOOL_PARSER" \
        $EXTRA_VLLM_ARGS &
    VLLM_PID=$!
    deactivate
}

wait_for_vllm() {
    local url="http://localhost:${VLLM_PORT}/v1/models" deadline=$((SECONDS + ${VLLM_STARTUP_TIMEOUT:-3600}))
    until curl -sf --max-time 5 "$url" >/dev/null; do
        if ! kill -0 "$VLLM_PID" 2>/dev/null; then
            echo "vLLM exited during startup" >&2
            return 1
        fi
        if (( SECONDS > deadline )); then
            echo "vLLM not ready after ${VLLM_STARTUP_TIMEOUT:-3600}s" >&2
            return 1
        fi
        sleep 10
    done
    curl -s --max-time 5 "$url"
    echo
}
