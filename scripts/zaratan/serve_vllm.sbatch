#!/usr/bin/env bash
#SBATCH --job-name=argauth-vllm
#SBATCH --account=cmsc848n-class
#SBATCH --partition=gpu
#SBATCH --gpus=a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
# Standalone server for interactive development. The endpoint is written to logs/vllm_endpoint.txt;
# from a login node:  export ARGAUTH_BASE_URL=$(cat logs/vllm_endpoint.txt)
# or tunnel from a laptop:  ssh -L 8000:<node>:8000 <user>@login.zaratan.umd.edu
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source scripts/zaratan/common.sh

start_vllm
trap 'kill "$VLLM_PID" 2>/dev/null || true' EXIT
wait_for_vllm
echo "http://$(hostname):${VLLM_PORT}/v1" > logs/vllm_endpoint.txt
echo "serving $MODEL at $(cat logs/vllm_endpoint.txt)"
wait "$VLLM_PID"
