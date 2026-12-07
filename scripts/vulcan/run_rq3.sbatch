#!/usr/bin/env bash
#SBATCH --job-name=argauth-rq3
#SBATCH --account=vulcan-metzler
#SBATCH --partition=vulcan-ampere
#SBATCH --qos=vulcan-default  # vulcan-medium and vulcan-high allow 2 running jobs per user
#SBATCH --gpus=rtxa6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=16:00:00
#SBATCH --output=logs/%x-%j.out
# Research question 3 on UMIACS Nexus Vulcan: the checker ladder on the blind banking contracts.
# Starts vLLM on this node, then for each seed runs the undefended baseline (none) and full_args with
# opaque block messages under the four checkers: oracle (written values), unchanged (request + unchanged fields),
# lookup, calculation, plus
# request-only (--sources stated: only values typed in the request; no fields read from records).
# Usage (from the repo root, with .venv installed by `uv sync`; logs/ must exist):
#   mkdir -p logs && sbatch scripts/vulcan/run_rq3.sbatch            # SEEDS="0 1 2" by default
# Finished episodes are reused on resubmission, so a job that runs out of time can simply be resubmitted.
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"

# Copies may be queued under several QoS or GPU types to start sooner. The first to start cancels the waiting
# copies; a copy that finds another one already running exits, so two copies never write the same results.
if [ -n "${SLURM_JOB_ID:-}" ]; then
    others=$(squeue -u "$USER" -n "$SLURM_JOB_NAME" -h -o "%i %T" | awk -v me="$SLURM_JOB_ID" '$1 != me')
    if echo "$others" | grep -q RUNNING; then echo "another copy is already running; exiting"; exit 0; fi
    for j in $(echo "$others" | awk 'NF {print $1}'); do scancel "$j" && echo "cancelled waiting copy $j"; done
fi

D=/fs/nexus-projects/time-control-videogen/argauth_tmp
export ARGAUTH_SCRATCH=$D XDG_CACHE_HOME=$D/cache MODEL=Qwen/Qwen3-8B HF_HUB_OFFLINE=1 \
       VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_STARTUP_TIMEOUT=7200
export EXTRA_VLLM_ARGS='--default-chat-template-kwargs {"enable_thinking":false}'
export VLLM_PORT=$((20000 + ${SLURM_JOB_ID:-0} % 10000))  # avoid clashing with another server on the node
source scripts/zaratan/common.sh
set +e  # one failed run should not stop the others

CONFIG=configs/banking_blind.yaml
RUN_ROOT=runs/banking-blind-qwen3-8b
export ARGAUTH_BASE_URL="http://localhost:${VLLM_PORT}/v1"

start_vllm
trap 'kill "$VLLM_PID" 2>/dev/null || true' EXIT
wait_for_vllm || exit 1

run() { echo "=== $(date +%T) argauth run $*"; .venv/bin/argauth run "$CONFIG" "$@" || echo "!!! FAILED: $*"; }

for seed in ${SEEDS:-0 1 2}; do
    run --condition none --seed "$seed"
    run --condition full_args --error-mode opaque --seed "$seed"  # oracle: the written values
    run --condition full_args --error-mode opaque --sources stated --seed "$seed"  # request-only
    for checker in unchanged lookup calculation; do
        run --condition full_args --error-mode opaque --checker "$checker" --seed "$seed"
    done
    .venv/bin/argauth summarize "$RUN_ROOT/seed$seed"
done
.venv/bin/argauth stats "$RUN_ROOT"
echo "=== $(date +%T) done"
