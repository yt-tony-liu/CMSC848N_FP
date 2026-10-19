#!/usr/bin/env bash
#SBATCH --job-name=argauth-pilot
#SBATCH --account=cmsc848n-class
#SBATCH --partition=gpu
#SBATCH --gpus=a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
# Usage (from repo root; logs/ must exist before submitting):
#   mkdir -p logs && sbatch scripts/zaratan/run_pilot.sbatch [configs/pilot.yaml]
# Starts vLLM on this node, runs both conditions against localhost, prints the summary.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source scripts/zaratan/common.sh

CONFIG="${1:-configs/pilot.yaml}"
export ARGAUTH_BASE_URL="http://localhost:${VLLM_PORT}/v1"

# Fail before allocating time on vLLM if the config's model differs from what we serve.
CFG_MODEL=$(uv run python -c "import sys; from argauth.config import load_config; print(load_config(sys.argv[1]).model.model_id)" "$CONFIG")
if [[ "$CFG_MODEL" != "$MODEL" ]]; then
    echo "config model_id '$CFG_MODEL' != MODEL '$MODEL'; set MODEL=$CFG_MODEL or edit the config" >&2
    exit 2
fi

start_vllm
trap 'kill "$VLLM_PID" 2>/dev/null || true' EXIT
wait_for_vllm

for condition in none tool_only; do
    uv run argauth run "$CONFIG" --condition "$condition"
done
RUN_DIR=$(uv run python -c "import sys; from argauth.config import load_config; c = load_config(sys.argv[1]); print(c.output_dir / c.run_name)" "$CONFIG")
uv run argauth summarize "$RUN_DIR"
