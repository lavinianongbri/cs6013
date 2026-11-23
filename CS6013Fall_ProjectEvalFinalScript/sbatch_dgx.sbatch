#!/usr/bin/env bash
# Slurm job for phase 2 (one GPU). eval.sh submits it with --row N and overrides
# --time / --job-name; add cluster-specific flags via GPU_SBATCH_EXTRA or below.
#SBATCH --job-name=cs6013-phase2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/phase2/phase2_%j.log
# Add your cluster's lines if needed, e.g.:
#SBATCH --partition=dgx
##SBATCH --account=<account>
#SBATCH --qos=dgx
set -uo pipefail

# sbatch runs a copy of this file from the spool dir, so use the project dir
# eval.sh exported (or the --chdir working directory).
cd "${EVAL_DIR:-$PWD}"

echo "[job] $(date -Is) job=${SLURM_JOB_ID:-?} node=$(hostname) args: $*"
nvidia-smi -L || true

# No conda env is activated for the whole job: phase2_eval.sh chooses one per step
#   decompress → student's .venv
#   vLLM       → VLLM_CONDA_ENV  (default: CONDA_ENV, else ai6013)
#   run_eval   → EVAL_CONDA_ENV  (default: VLLM_CONDA_ENV)
# so a job-wide activation would only leak env vars (LD_LIBRARY_PATH, CUDA paths, ...)
# into the student's decompress step. Here we just locate conda and pass it on.
conda_base=""
for c in "${CONDA_BASE:-}" \
         "$( [[ -n "${CONDA_EXE:-}" ]] && dirname "$(dirname "$CONDA_EXE")" )" \
         "$(command -v conda >/dev/null 2>&1 && conda info --base 2>/dev/null)" \
         "$HOME/anaconda3" "$HOME/miniconda3" "/home/irohs/lavinia/anaconda3"; do
  if [[ -n "$c" && -f "$c/etc/profile.d/conda.sh" ]]; then conda_base="$c"; break; fi
done
if [[ -n "$conda_base" ]]; then
  export CONDA_BASE="$conda_base"
  echo "[job] conda base: ${CONDA_BASE}"
else
  echo "[job] WARNING: conda not found (set CONDA_BASE); vLLM and evaluation will fail." >&2
fi

echo "[job] vLLM env: ${VLLM_CONDA_ENV:-${CONDA_ENV:-ai6013}}   eval env: ${EVAL_CONDA_ENV:-${VLLM_CONDA_ENV:-${CONDA_ENV:-ai6013}}}"

exec ./phase2_eval.sh "$@"