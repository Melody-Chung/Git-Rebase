#!/usr/bin/env bash
# One spec run per Slurm array task (sent by: python -m sweep.spec <map> --stage ... --submit).
# Resources, job name and array range come from the sbatch command line.
set -euo pipefail
manifest=${1:?manifest}
cd "${SLURM_SUBMIT_DIR:?run through sbatch}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export RAY_USAGE_STATS_ENABLED=0 RAY_gcs_server_rpc_server_thread_num=1
export RAY_gcs_server_rpc_client_thread_num=1 RAY_num_server_call_thread=1
export PATH="$HOME/.local/bin:$PATH"   # the Claude CLI for LLM-guard runs
exec .venv/bin/python -m sweep.spec one --manifest "$manifest" --index "$SLURM_ARRAY_TASK_ID"
