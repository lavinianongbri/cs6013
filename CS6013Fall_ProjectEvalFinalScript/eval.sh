#!/usr/bin/env bash
# Run the whole evaluation for one submissions CSV.
#
#   GITHUB_USERNAME=... GITHUB_TOKEN=... ./eval.sh [weekX.csv] [results.csv] [--jobs N] [--sbatch FILE] [--interact] [--slack_log] [--batch]
#
# The week of every submission is read from its own GitHub path
# (Week01–Week08, Midsem or Final); no --week argument is needed.
#
# Default flow, for each CSV row:
#   1. phase 1 on this (login) node: fetch it and build its .venv (needs internet)
#   2. phase 2 as a Slurm job with 1 GPU for just that submission
#
#   --jobs N       keep up to N GPU jobs running at once (default 1 = wait for each job).
#                  Phase 1 of the next submission runs while earlier jobs evaluate.
#   --sbatch FILE  sbatch script for every GPU job of this run (default phase2_job.sbatch;
#                  relative paths are relative to this folder). Lets different runs use
#                  different partitions, e.g. test.csv → L40, week6.csv → DGX.
#   --batch        old flow: phase 1 for all submissions, then one GPU job for all.
#   --interact     stop at the first failure (forces --jobs 1).
#
# Slack: GPU nodes have no internet, so GPU jobs only queue their Slack messages
# in logs/slack_outbox. This script (on the login node) sends them after each GPU
# job and at the end; ./slack_flush.sh sends them by hand.
#
# Optional env:
#   GPU_SBATCH_EXTRA  extra sbatch flags for every job (these override the
#                     #SBATCH lines in the chosen file)
#   PHASE2_ROW_TIME   time limit per single-submission job (default 06:00:00)
#   PHASE2_SBATCH     default for --sbatch
#   CONDA_ENV         conda env used for vLLM + evaluation (default ai6013)
#   EVAL_MAX_JOBS     default for --jobs
#
# This script waits for its jobs, so run it inside tmux/screen or with nohup:
#   nohup bash eval.sh week6.csv --jobs 4 --sbatch sbatch_dgx.sbatch > logs/eval_week6.out 2>&1 < /dev/null &
# While it runs, its PID is in logs/eval_<csv name>.pid (e.g. logs/eval_week6.csv.pid).


set -uo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$DIR"
export EVAL_DIR="$DIR"

# Create the job-log folder long before any job starts (shared-filesystem lag).
mkdir -p "${DIR}/logs/phase2"

# ---------------------------------------------------------------------------
# Arguments
# ---------------------------------------------------------------------------
interact="${INTERACT:-0}"
batch=0
max_jobs="${EVAL_MAX_JOBS:-1}"
sbatch_file="${PHASE2_SBATCH:-phase2_job.sbatch}"
ARGS=()
POSITIONAL=()
expect=""
for arg in "$@"; do
  case "$expect" in
    week)   ARGS+=("$arg"); expect=""; continue ;;
    jobs)   max_jobs="$arg"; expect=""; continue ;;
    sbatch) sbatch_file="$arg"; expect=""; continue ;;
  esac
  case "$arg" in
    --batch) batch=1; continue ;;
    --jobs|-j) expect=jobs; continue ;;
    --jobs=*|-j=*) max_jobs="${arg#*=}"; continue ;;
    --sbatch) expect=sbatch; continue ;;
    --sbatch=*) sbatch_file="${arg#*=}"; continue ;;
    --interact|interact) interact=1 ;;
    --slack_log|slack_log|--week=*|-w=*) ;;
    --week|-w) expect=week ;;
    --row|--row=*) echo "ERROR: eval.sh chooses rows itself; use phase1_fetch.sh / phase2_eval.sh for --row." >&2; exit 2 ;;
    *) POSITIONAL+=("$arg") ;;
  esac
  ARGS+=("$arg")
done
case "$interact" in 1|true|yes) interact=1 ;; *) interact=0 ;; esac
[[ "$max_jobs" =~ ^[1-9][0-9]*$ ]] || { echo "ERROR: --jobs must be a positive number (got '${max_jobs}')." >&2; exit 2; }
CSV_IN="${POSITIONAL[0]:-weekX.csv}"

# The sbatch file for this run's GPU jobs: check it now, not at the first submission.
[[ "$sbatch_file" == /* ]] || sbatch_file="${DIR}/${sbatch_file}"
[[ -f "$sbatch_file" ]] || { echo "ERROR: sbatch file not found: ${sbatch_file}" >&2; exit 2; }

# One eval.sh per submissions CSV; different CSVs can run side by side.
lock_key="$(basename "$CSV_IN" | tr -c 'A-Za-z0-9._-' '_')"
if command -v flock >/dev/null 2>&1; then
  exec 8>"${DIR}/logs/.eval_${lock_key}.lock"
  if ! flock -n 8; then
    echo "ERROR: another eval.sh is already running on ${CSV_IN}." >&2
    echo "  See it with: ps -u \$USER -o pid,etime,args | grep 'eval\.sh' | grep -v grep" >&2
    exit 2
  fi
fi

# Record our PID (one file per CSV, like the lock) so the run can be checked
# or stopped later. Removed on exit.
PID_FILE="${DIR}/logs/eval_${lock_key}.pid"
echo $$ >"$PID_FILE"
trap 'rm -f "$PID_FILE"' EXIT

echo "[eval] GPU jobs for ${CSV_IN} will use: $(basename "$sbatch_file")"
if [[ -n "${GPU_SBATCH_EXTRA:-}" ]]; then
  echo "[eval] Note: GPU_SBATCH_EXTRA='${GPU_SBATCH_EXTRA}' overrides matching #SBATCH lines in $(basename "$sbatch_file")." >&2
fi

# ---------------------------------------------------------------------------
# Slack outbox: GPU jobs queue messages (no internet there); we send them here.
# ---------------------------------------------------------------------------
flush_slack() {
  if [[ -x "${DIR}/slack_flush.sh" ]]; then
    "${DIR}/slack_flush.sh" 8>&- || true
  fi
}

if [[ ! -x "${DIR}/slack_flush.sh" ]]; then
  echo "[eval] WARNING: ${DIR}/slack_flush.sh missing or not executable; Slack messages queued by GPU jobs will not be sent." >&2
fi
# Send anything left queued by earlier runs.
flush_slack

# ---------------------------------------------------------------------------
# Phase 2 runner: here if we have a GPU, else a Slurm job that we wait for.
# ---------------------------------------------------------------------------
have_gpu_here() {
  [[ "${PHASE2_LOCAL:-0}" == "1" ]] && return 0
  [[ -n "${SLURM_JOB_ID:-}" ]] && nvidia-smi -L >/dev/null 2>&1
}

# run_phase2_gpu JOB_NAME [extra sbatch flags...] -- PHASE2_ARGS...
run_phase2_gpu() {
  local job_name="$1"; shift
  local -a sb_flags=()
  while [[ $# -gt 0 && "$1" != "--" ]]; do sb_flags+=("$1"); shift; done
  [[ "${1:-}" == "--" ]] && shift

  if have_gpu_here; then
    echo "[eval] GPU available in this session; running phase 2 directly."
    "${DIR}/phase2_eval.sh" "$@" 8>&-
    return $?
  fi
  if ! command -v sbatch >/dev/null 2>&1; then
    echo "ERROR: no GPU in this session and sbatch not found; cannot run phase 2." >&2
    return 2
  fi

  local -a extra_opts=()
  read -r -a extra_opts <<<"${GPU_SBATCH_EXTRA:-}"
  echo "[eval] Submitting phase 2 job '${job_name}' with $(basename "$sbatch_file") ${sb_flags[*]+${sb_flags[*]}} ${extra_opts[*]+${extra_opts[*]}}"
  echo "[eval] Job output → logs/phase2/phase2_<jobid>.log"
  local rc=0
  sbatch --wait \
    --chdir="$DIR" \
    --export=ALL \
    --job-name="$job_name" \
    ${sb_flags[@]+"${sb_flags[@]}"} \
    ${extra_opts[@]+"${extra_opts[@]}"} \
    "$sbatch_file" "$@" 8>&- || rc=$?
  echo "[eval] Phase 2 job '${job_name}' finished with exit code ${rc}."
  return "$rc"
}

# ---------------------------------------------------------------------------
# --batch: phase 1 for all, then one GPU job for all
# ---------------------------------------------------------------------------
if [[ $batch -eq 1 ]]; then
  "${DIR}/phase1_fetch.sh" ${ARGS[@]+"${ARGS[@]}"} 8>&-
  rc1=$?
  if [[ $rc1 -eq 2 ]]; then
    echo "Phase 1 aborted before fetching anything; skipping phase 2." >&2
    exit 2
  fi
  if [[ $rc1 -ne 0 && $interact -eq 1 ]]; then
    echo "Phase 1 stopped on a failure (interact mode); skipping phase 2." >&2
    exit "$rc1"
  fi
  run_phase2_gpu "cs6013-phase2" -- ${ARGS[@]+"${ARGS[@]}"}
  rc2=$?
  flush_slack
  if [[ $rc2 -ne 0 ]]; then exit "$rc2"; fi
  exit "$rc1"
fi

# ---------------------------------------------------------------------------
# Default: one submission per GPU job (up to --jobs N at once)
# ---------------------------------------------------------------------------
[[ -f "$CSV_IN" ]] || { echo "ERROR: submissions CSV not found: ${CSV_IN}" >&2; exit 2; }
N_ROWS="$(python3 - "$CSV_IN" <<'PY'
import csv, sys
n = 0
with open(sys.argv[1], newline="", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        norm = {(k or "").strip(): (v or "").strip() for k, v in row.items()}
        if norm.get("GitHub URL", "") and norm.get("HuggingFace URL", ""):
            n += 1
print(n)
PY
)"
if [[ -z "$N_ROWS" || "$N_ROWS" -eq 0 ]]; then
  echo "ERROR: no submissions with both GitHub and HuggingFace URLs in ${CSV_IN}." >&2
  exit 2
fi

if (( max_jobs > 1 )) && [[ $interact -eq 1 ]]; then
  echo "[eval] --interact stops at the first failure, so it runs one job at a time (--jobs 1)."
  max_jobs=1
fi
if (( max_jobs > 1 )) && have_gpu_here; then
  echo "[eval] Already on a GPU node: running phase 2 here, one submission at a time."
  max_jobs=1
fi

ROW_STATUS_FILE="$(mktemp)"
JOB_RC_DIR="$(mktemp -d)"
export ROW_STATUS_FILE
trap 'rm -f "$ROW_STATUS_FILE" "$PID_FILE"; rm -rf "$JOB_RC_DIR"' EXIT

running_jobs() { jobs -rp | wc -l; }

wait_for_slot() {
  while (( $(running_jobs) >= max_jobs )); do
    wait -n 2>/dev/null || true
  done
}

# eval_row K: evaluate submission K on a GPU, send the Slack messages its job
# queued, and store its exit code.
eval_row() {
  local k="$1" rc=0
  run_phase2_gpu "cs6013-${lock_key%.csv}-row${k}" "--time=${PHASE2_ROW_TIME:-06:00:00}" -- \
    ${ARGS[@]+"${ARGS[@]}"} --row "$k" || rc=$?
  flush_slack
  echo "$rc" >"${JOB_RC_DIR}/row${k}"
  return "$rc"
}

echo "[eval] ${N_ROWS} submissions in ${CSV_IN}; up to ${max_jobs} GPU job(s) at a time."
overall_rc=0
n_eval=0 n_fetch_fail=0 n_skip=0 n_eval_fail=0

for ((k = 1; k <= N_ROWS; k++)); do
  # Don't fetch further ahead than there are free job slots (saves disk).
  (( max_jobs > 1 )) && wait_for_slot

  echo
  echo "################################################################"
  echo "# Submission ${k}/${N_ROWS}   $(date -Is)"
  echo "################################################################"
  : >"$ROW_STATUS_FILE"

  "${DIR}/phase1_fetch.sh" ${ARGS[@]+"${ARGS[@]}"} --row "$k" 8>&-
  rc1=$?
  if [[ $rc1 -eq 2 ]]; then
    echo "[eval] Phase 1 aborted (configuration or format-check abort); stopping." >&2
    (( max_jobs > 1 )) && { echo "[eval] Waiting for running GPU jobs first ..."; wait; }
    flush_slack
    exit 2
  fi
  status="$(head -n 1 "$ROW_STATUS_FILE" 2>/dev/null || true)"

  rc2=0
  case "$status" in
    ok)
      if (( max_jobs > 1 )); then
        eval_row "$k" &
        echo "[eval] Submission ${k} sent to Slurm in the background ($(running_jobs)/${max_jobs} jobs active)."
      else
        eval_row "$k"
        rc2=$?
      fi
      ;;
    fail)
      echo "[eval] Phase 1 failed for this submission; recording it in the results CSV (no GPU needed)."
      PHASE2_RECORD_ONLY=1 "${DIR}/phase2_eval.sh" ${ARGS[@]+"${ARGS[@]}"} --row "$k" 8>&- || true
      n_fetch_fail=$((n_fetch_fail + 1))
      rc2=1
      ;;
    evaluated)
      echo "[eval] Already evaluated (status=ok); skipping."
      n_skip=$((n_skip + 1))
      ;;
    *)
      echo "[eval] Phase 1 reported no status for this submission (exit ${rc1}); see its output above." >&2
      n_fetch_fail=$((n_fetch_fail + 1))
      rc2=1
      ;;
  esac

  if [[ $rc1 -ne 0 || $rc2 -ne 0 ]]; then
    overall_rc=1
    if [[ $interact -eq 1 ]]; then
      echo "[eval] Stopping at the first failure (interact mode)." >&2
      break
    fi
  fi
done

if (( max_jobs > 1 )); then
  echo
  echo "[eval] All submissions fetched; waiting for $(running_jobs) GPU job(s) to finish ..."
  wait
fi

for f in "$JOB_RC_DIR"/row*; do
  [[ -f "$f" ]] || continue
  if [[ "$(cat "$f")" == "0" ]]; then
    n_eval=$((n_eval + 1))
  else
    n_eval_fail=$((n_eval_fail + 1))
    overall_rc=1
  fi
done

# Final send of anything still queued (e.g. if an earlier send hit a network blip).
flush_slack

echo
echo "[eval] All done: evaluated_ok=${n_eval} eval_failed=${n_eval_fail} fetch_failed=${n_fetch_fail} already_ok=${n_skip}"
echo "[eval] Results → ${POSITIONAL[1]:-<Week|Midsem|Final|Mixed>.results.csv}"
exit "$overall_rc"