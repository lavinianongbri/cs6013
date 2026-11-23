#!/usr/bin/env bash
# Phase 2 of 2: evaluate every submission that phase 1 fetched successfully.
#
# Per submission (roll + week + compression target + SubmissionNN), using the
# clone and checkpoint phase 1 left under
# WORK_ROOT/<WeekNN|Midsem|Final>/<roll>/Compression_<t>/SubmissionNN/:
#   3. check the submission's .venv (built by phase 1 — GPU nodes have no internet),
#      including STUDENT_VENV_EXTRA_PKGS; if any are missing it is left pending
#   4. decompress with the student's decompress.py, inside the student's .venv
#   5. launch vLLM from conda env VLLM_CONDA_ENV on a free port and wait until
#      ready (or reuse a live one)
#   6. run evaluation/run_eval.py from conda env EVAL_CONDA_ENV and record
#      metrics in the results CSV (<label>.results.csv by default; label = the
#      CSV's single week, or Mixed)
#
# Parallel: one worker per GPU visible to the job (CUDA_VISIBLE_DEVICES, which
# Slurm sets from --gres=gpu:N). Each worker is pinned to its own GPU and takes
# the next unclaimed submission, so a job with 3 GPUs evaluates 3 submissions at
# a time. Worker output goes to logs/phase2/<label>_worker<i>_<jobid>.log.
# PHASE2_WORKERS=<n> uses fewer workers than GPUs.
#
# Needs a GPU, no GitHub token. Submissions phase 1 marked as failed get a
# status=fail row (with phase 1's reason) so the results CSV covers every row.
# Submissions not fetched yet are reported as pending (exit 1).
#
# Results CSV: one row per submission. Re-running replaces a submission's
# earlier fail row; status=ok submissions are skipped.
#
# After a success, vLLM is stopped and the submission's clone/checkpoints are
# deleted. After a failure (default mode), vLLM is stopped and the decompressed
# model deleted, but the clone + download are kept so a re-run retries without
# re-fetching. With --interact, stop at the first failure and keep everything
# (including the running vLLM server) for debugging.
#
# Usage:
#   ./phase2_eval.sh [weekX.csv] [results.csv] [--interact] [--slack_log] [--row N]
#
# Optional env: WORK_ROOT LIMIT MAX_CONCURRENCY CONFIG DATASET MAX_NEW_TOKENS
#               VLLM_READY_TIMEOUT_SEC VLLM_GPU_MEMORY_UTILIZATION VLLM_MAX_NUM_SEQS
#               VLLM_CONDA_ENV (default: $CONDA_ENV or ai6013)
#               EVAL_CONDA_ENV (default: $VLLM_CONDA_ENV)
#               CONDA_BASE     (conda install root, if conda is not on PATH)
#               STUDENT_VENV_EXTRA_PKGS (must match what phase 1 used)
#               INTERACT SLACK_LOG
set -euo pipefail
# shellcheck source=eval_common.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/eval_common.sh"
cd "$SCRIPT_DIR"

parse_args "$@"
init_config
echo "[phase 2] CSV=${CSV_IN}  WORK_ROOT=${WORK_ROOT}  interact=${INTERACT}"
echo "[config] DATASET=${DATASET}  LIMIT=${LIMIT}  MAX_CONCURRENCY=${MAX_CONCURRENCY}  MAX_NEW_TOKENS=${MAX_NEW_TOKENS}  MAX_MODEL_LEN=${MAX_MODEL_LEN}  VLLM_GPU_MEMORY_UTILIZATION=${VLLM_GPU_MEMORY_UTILIZATION}  VLLM_MAX_NUM_SEQS=${VLLM_MAX_NUM_SEQS}"
echo "[config] VLLM_CONDA_ENV=${VLLM_CONDA_ENV}  EVAL_CONDA_ENV=${EVAL_CONDA_ENV}"
# No internet on the GPU nodes: the course .venv (built by phase 1) runs the
# small helper scripts here; never download.
activate_course_venv
export UV_OFFLINE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

# ---------------------------------------------------------------------------
# Conda environments (vLLM server, evaluation client)
# ---------------------------------------------------------------------------

# Conda base install (for etc/profile.d/conda.sh). Override with CONDA_BASE=/path/to/miniconda3.
find_conda_base() {
  local base="${CONDA_BASE:-}"
  if [[ -z "$base" && -n "${CONDA_EXE:-}" ]]; then
    base="$(dirname "$(dirname "$CONDA_EXE")")"
  fi
  if [[ -z "$base" ]] && command -v conda >/dev/null 2>&1; then
    base="$(conda info --base 2>/dev/null || true)"
  fi
  [[ -n "$base" && -f "${base}/etc/profile.d/conda.sh" ]] || return 1
  printf '%s\n' "$base"
}

# conda_activate_cmd ENV   Prints shell code that activates ENV (exits 97 if activation fails).
conda_activate_cmd() {
  local env_name="$1" base
  base="$(find_conda_base)" || return 1
  printf 'source %q || exit 97; conda activate %q || exit 97; unset VIRTUAL_ENV PYTHONHOME; ' \
    "${base}/etc/profile.d/conda.sh" "$env_name"
}

# run_in_conda ENV CMD ARGS...   Run a command inside conda env ENV.
run_in_conda() {
  local env_name="$1" activate
  shift
  if ! activate="$(conda_activate_cmd "$env_name")"; then
    echo "ERROR: conda not found (set CONDA_BASE=/path/to/conda) — cannot activate '${env_name}'." >&2
    return 1
  fi
  env -u VIRTUAL_ENV bash -c "${activate}exec \"\$@\"" conda-run "$@"
}

# ---------------------------------------------------------------------------
# vLLM server management
# ---------------------------------------------------------------------------

# Each worker searches its own 100-port range (PORT_BASE, set per worker), so
# two workers can never be handed the same port while vLLM is still loading.
find_free_port() {
  "$PYTHON" - "${PORT_BASE:-0}" <<'PY'
import socket
import sys

base = int(sys.argv[1])
if base > 0:
    for port in range(base, base + 100):
        s = socket.socket()
        try:
            s.bind(("", port))
        except OSError:
            continue
        finally:
            s.close()
        print(port)
        raise SystemExit(0)
s = socket.socket()
s.bind(("", 0))
print(s.getsockname()[1])
s.close()
PY
}

wait_for_vllm() {
  local port="$1"
  local pid="${2:-}"
  local elapsed=0

  echo "[vllm] Waiting for server on port ${port} ..." >&2
  until curl -sf "http://127.0.0.1:${port}/v1/models" >/dev/null; do
    if [[ -n "$pid" ]] && ! kill -0 "$pid" 2>/dev/null; then
      echo "[vllm] Process ${pid} exited before becoming ready." >&2
      return 1
    fi
    if (( elapsed >= VLLM_READY_TIMEOUT_SEC )); then
      echo "[vllm] Timed out after ${VLLM_READY_TIMEOUT_SEC}s." >&2
      return 1
    fi
    sleep 10
    elapsed=$((elapsed + 10))
  done
  echo "[vllm] Server is ready." >&2
}

stop_vllm() {
  local pid="${1:-}"
  if [[ -z "$pid" ]] || ! kill -0 "$pid" 2>/dev/null; then
    return 0
  fi

  echo "[vllm] Stopping PID ${pid} ..."

  # Prefer process-group kill only when this PID is the group leader (e.g. started
  # via setsid). Otherwise only signal the PID so we don't kill the eval shell.
  local pgid child i
  pgid="$(ps -o pgid= -p "$pid" 2>/dev/null | tr -d ' ' || true)"
  if [[ -n "$pgid" && "$pgid" == "$pid" ]]; then
    echo "[vllm] PID ${pid} is process-group leader; signaling group."
    kill -TERM -- "-${pid}" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
  else
    # Recursively terminate children (EngineCore, etc.), then the parent.
    for child in $(pgrep -P "$pid" 2>/dev/null || true); do
      stop_vllm "$child"
    done
    kill -TERM "$pid" 2>/dev/null || true
  fi

  for i in 1 2 3 4 5 6 7 8 9 10; do
    if ! kill -0 "$pid" 2>/dev/null; then
      wait "$pid" 2>/dev/null || true
      echo "[vllm] PID ${pid} exited."
      return 0
    fi
    sleep 1
  done

  echo "[vllm] PID ${pid} still alive; sending SIGKILL ..."
  if [[ -n "$pgid" && "$pgid" == "$pid" ]]; then
    kill -KILL -- "-${pid}" 2>/dev/null || kill -KILL "$pid" 2>/dev/null || true
  else
    for child in $(pgrep -P "$pid" 2>/dev/null || true); do
      kill -KILL "$child" 2>/dev/null || true
    done
    kill -KILL "$pid" 2>/dev/null || true
  fi
  wait "$pid" 2>/dev/null || true
}

write_vllm_state() {
  local state_file="$1"
  local pid="$2"
  local port="$3"
  local model="$4"
  local max_model_len="${5:-$MAX_MODEL_LEN}"
  cat >"$state_file" <<EOF
pid=${pid}
port=${port}
model=${model}
max_model_len=${max_model_len}
EOF
}

read_vllm_state_field() {
  local state_file="$1"
  local key="$2"
  [[ -f "$state_file" ]] || return 1
  sed -n "s/^${key}=//p" "$state_file" | head -n 1
}

# True if PID is alive and its cmdline references model_path (absolute).
pid_serves_model() {
  local pid="$1"
  local model_path="$2"
  local cmdline

  kill -0 "$pid" 2>/dev/null || return 1
  [[ -r "/proc/${pid}/cmdline" ]] || return 1
  cmdline="$(tr '\0' ' ' <"/proc/${pid}/cmdline")"
  # Must look like a vLLM API server and reference this checkpoint path.
  [[ "$cmdline" == *vllm* ]] || [[ "$cmdline" == *api_server* ]] || return 1
  [[ "$cmdline" == *"${model_path}"* ]] || return 1
  return 0
}

# Scan for an existing vLLM process whose --model matches model_path.
# Prints: pid port   (port may be empty if not parseable)
find_vllm_process_for_model() {
  local model_path="$1"
  "$PYTHON" - "$model_path" <<'PY'
import re, sys
from pathlib import Path

model = str(Path(sys.argv[1]).resolve())
for entry in Path("/proc").iterdir():
    if not entry.name.isdigit():
        continue
    try:
        raw = (entry / "cmdline").read_bytes()
    except OSError:
        continue
    if not raw:
        continue
    parts = [p.decode("utf-8", "replace") for p in raw.split(b"\0") if p]
    text = " ".join(parts)
    if "vllm" not in text and "api_server" not in text:
        continue
    if model not in text:
        continue
    port = ""
    for i, p in enumerate(parts):
        if p in ("--port", "-p") and i + 1 < len(parts):
            port = parts[i + 1]
            break
        m = re.match(r"--port=(.+)", p)
        if m:
            port = m.group(1)
            break
    print(f"{entry.name} {port}".rstrip())
    break
PY
}

vllm_health_ok() {
  local port="$1"
  curl -sf "http://127.0.0.1:${port}/v1/models" >/dev/null
}

# Stop any vLLM process serving this submission's model (state file + /proc scan).
wind_down_vllm_for_work() {
  local work="$1"
  local model_path="${work}/decompressed_model"
  local state_file="${work}/vllm.state"
  local pid="" port="" stated_model=""

  if [[ -f "$state_file" ]]; then
    pid="$(read_vllm_state_field "$state_file" pid || true)"
    port="$(read_vllm_state_field "$state_file" port || true)"
    stated_model="$(read_vllm_state_field "$state_file" model || true)"
  fi

  if [[ -n "${VLLM_PID:-}" ]]; then
    stop_vllm "$VLLM_PID"
    VLLM_PID=""
  fi

  if [[ -n "$pid" ]]; then
    stop_vllm "$pid"
  fi

  # Catch orphans / reused servers whose PID wasn't tracked.
  if [[ -d "$model_path" ]] || [[ -n "$stated_model" ]]; then
    local target found orphan_pid
    target="$(readlink -f "${stated_model:-$model_path}" 2>/dev/null || echo "${stated_model:-$model_path}")"
    found="$(find_vllm_process_for_model "$target" || true)"
    if [[ -n "$found" ]]; then
      orphan_pid="${found%% *}"
      echo "[vllm] Found leftover server PID=${orphan_pid} for ${target}; stopping."
      stop_vllm "$orphan_pid"
    fi
  fi

  if [[ -n "$port" ]] && curl -sf "http://127.0.0.1:${port}/v1/models" >/dev/null 2>&1; then
    echo "[vllm] WARNING: port ${port} still responds after wind-down." >&2
    return 1
  fi

  rm -f "$state_file"
  echo "[vllm] Wind-down complete for ${work}."
}

# Log helper: write to run_log + stderr so stdout can carry the port only.
_vllm_log() {
  local run_log="$1"
  shift
  echo "$@" | tee -a "$run_log" >&2
}

# Reuse a live server for model_path if possible; else start one from VLLM_CONDA_ENV.
# Sets VLLM_PID, REUSED_VLLM (0/1). Prints only the port on stdout.
ensure_vllm_server() {
  local model_path="$1"
  local state_file="$2"
  local vllm_log="$3"
  local run_log="$4"
  local max_model_len="${MAX_MODEL_LEN}"

  model_path="$(readlink -f "$model_path")"
  local pid="" port="" stated_len="" stated_model=""

  # 1) Prefer saved state from a previous run (same model + same max_model_len).
  if [[ -f "$state_file" ]]; then
    pid="$(read_vllm_state_field "$state_file" pid || true)"
    port="$(read_vllm_state_field "$state_file" port || true)"
    stated_len="$(read_vllm_state_field "$state_file" max_model_len || true)"
    stated_model="$(read_vllm_state_field "$state_file" model || true)"
    if [[ -n "$pid" && -n "$port" && -n "$stated_model" ]] \
      && [[ "$(readlink -f "$stated_model" 2>/dev/null || echo "$stated_model")" == "$model_path" ]] \
      && [[ "$stated_len" == "$max_model_len" ]] \
      && pid_serves_model "$pid" "$model_path" \
      && vllm_health_ok "$port"; then
      _vllm_log "$run_log" "[vllm] Reusing existing server PID=${pid} port=${port} max_model_len=${max_model_len} (state file)."
      VLLM_PID="$pid"
      REUSED_VLLM=1
      printf '%s\n' "$port"
      return 0
    fi
  fi

  # 2) Scan /proc for a matching vLLM process with the same --max-model-len.
  local found cmdline
  found="$(find_vllm_process_for_model "$model_path" || true)"
  if [[ -n "$found" ]]; then
    pid="${found%% *}"
    port="${found#* }"
    if [[ "$port" == "$pid" ]]; then
      port=""
    fi
    if [[ -n "$pid" ]] && pid_serves_model "$pid" "$model_path"; then
      cmdline="$(tr '\0' ' ' <"/proc/${pid}/cmdline" 2>/dev/null || true)"
      if [[ "$cmdline" == *"--max-model-len ${max_model_len}"* || "$cmdline" == *"--max-model-len=${max_model_len}"* ]] \
        && [[ -n "$port" ]] && vllm_health_ok "$port"; then
        _vllm_log "$run_log" "[vllm] Reusing existing server PID=${pid} port=${port} max_model_len=${max_model_len} (process scan)."
        write_vllm_state "$state_file" "$pid" "$port" "$model_path" "$max_model_len"
        VLLM_PID="$pid"
        REUSED_VLLM=1
        printf '%s\n' "$port"
        return 0
      fi
    fi
  fi

  # 3) Launch a new server from the vLLM conda env.
  local activate vllm_ver
  if ! activate="$(conda_activate_cmd "$VLLM_CONDA_ENV")"; then
    _vllm_log "$run_log" "[vllm] ERROR: conda not found (set CONDA_BASE=/path/to/conda) — cannot activate '${VLLM_CONDA_ENV}'."
    return 1
  fi
  # Check once per worker that the env activates and imports vLLM.
  if [[ -z "${VLLM_ENV_CHECKED:-}" ]]; then
    if ! vllm_ver="$(env -u VIRTUAL_ENV bash -c "${activate}python -c 'import vllm; print(vllm.__version__)'" 2>>"$run_log")"; then
      _vllm_log "$run_log" "[vllm] ERROR: conda env '${VLLM_CONDA_ENV}' failed to activate or import vllm (see ${run_log})."
      return 1
    fi
    _vllm_log "$run_log" "[vllm] Using conda env '${VLLM_CONDA_ENV}' (vLLM ${vllm_ver})."
    VLLM_ENV_CHECKED=1
  fi

  _vllm_log "$run_log" "[vllm] Starting new server (max_model_len=${max_model_len} = 1000+${MAX_NEW_TOKENS}) ..."
  export VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"

  port="$(find_free_port)"
  # setsid → own process group so cleanup can signal the whole tree safely.
  # env and bash both exec onward, so $! is the vLLM python process itself.
  setsid env -u VIRTUAL_ENV bash -c \
    "${activate}$(cxx_env_prefix)exec python -m vllm.entrypoints.openai.api_server \"\$@\"" vllm \
    --model "$model_path" \
    --served-model-name "$SERVED_MODEL_NAME" \
    --tensor-parallel-size 1 \
    --dtype bfloat16 \
    --max-model-len "$max_model_len" \
    --language-model-only \
    --port "$port" \
    --gpu-memory-utilization "$VLLM_GPU_MEMORY_UTILIZATION" \
    --max-num-seqs "$VLLM_MAX_NUM_SEQS" \
    >"$vllm_log" 2>&1 &
  VLLM_PID=$!
  REUSED_VLLM=0
  write_vllm_state "$state_file" "$VLLM_PID" "$port" "$model_path" "$max_model_len"
  _vllm_log "$run_log" "  vLLM PID=${VLLM_PID} port=${port} env=${VLLM_CONDA_ENV} (log: ${vllm_log})"

  if ! wait_for_vllm "$port" "$VLLM_PID"; then
    echo "----- vLLM log (tail) -----" | tee -a "$run_log" >&2
    tail -n 100 "$vllm_log" | tee -a "$run_log" >&2 || true
    return 1
  fi
  printf '%s\n' "$port"
}

# ---------------------------------------------------------------------------
# Slack
# ---------------------------------------------------------------------------

# Grep Err/err lines from eval (stdout) + vLLM logs for Slack.
collect_error_snippets() {
  local run_log="$1"
  local vllm_log="$2"
  local snippet="" f

  for f in "$run_log" "$vllm_log"; do
    if [[ -f "$f" ]]; then
      snippet+="--- $(basename "$f") ---"$'\n'
      snippet+="$(grep -e Err -e err -e Error -e ERROR -e Traceback -e Exception "$f" 2>/dev/null | tail -n 100 || true)"$'\n'
    fi
  done
  printf '%s' "$snippet"
}

collect_vllm_err_snippets() {
  local vllm_log="$1"
  if [[ ! -f "$vllm_log" ]]; then
    printf '%s' "(no vLLM log at ${vllm_log})"
    return 0
  fi
  local snippet
  snippet="$(grep -e Err -e err -e Error -e ERROR -e Traceback -e Exception "$vllm_log" 2>/dev/null | tail -n 80 || true)"
  if [[ -z "$snippet" ]]; then
    # Fall back to last lines so Slack still has signal when grep misses.
    snippet="$(tail -n 40 "$vllm_log" 2>/dev/null || true)"
  fi
  printf '%s' "$snippet"
}

# notify_slack_eval STATUS NAME LABEL REASON RUN_LOG VLLM_LOG ACCURACY FAILED_STEP SIZE_FRAC
notify_slack_eval() {
  local status="$1"
  local name="$2"
  local label="$3"
  local reason="$4"
  local run_log="$5"
  local vllm_log="$6"
  local accuracy="${7:-}"
  local failed_step="${8:-}"
  local size_frac="${9:-}"
  local ds_label line1 line2 message
  ds_label="$(basename "$DATASET")"

  if [[ "$status" == "ok" ]]; then
    line1="✅ ${name} (${label}) | ${ds_label} | accuracy=${accuracy:-n/a} | size_frac=${size_frac:-n/a}"
    line2="status=ok"
  else
    line1="❌ ${name} (${label}) | ${ds_label} | step=${failed_step:-unknown} | size_frac=${size_frac:-n/a}"
    line2="${reason:-failed}"
  fi
  message="${line1}"$'\n'"${line2}"

  # Only attach grepped Err lines from the vLLM log on vLLM failures.
  if [[ "$status" != "ok" && "$failed_step" == "5_vllm" ]]; then
    local vllm_errs
    vllm_errs="$(collect_vllm_err_snippets "$vllm_log")"
    message+=$'\n'"\`\`\`"$'\n'"${vllm_errs:-"(no Err matches in vLLM log)"}"$'\n'"\`\`\`"
  elif [[ "${SLACK_LOG}" -eq 1 ]]; then
    local err_dump
    err_dump="$(collect_error_snippets "$run_log" "$vllm_log")"
    message+=$'\n'"\`\`\`"$'\n'"${err_dump:-"(no Err/err matches)"}"$'\n'"\`\`\`"
  fi

  slack_send "$message"
}

# ---------------------------------------------------------------------------
# Results CSV (one row per submission)
# ---------------------------------------------------------------------------

# append_result key=value ...
# Holds an exclusive lock on <results>.lock, since parallel workers/jobs share the file.
# Adds a row for one submission, first dropping that submission's earlier
# non-ok rows (so re-runs don't pile up duplicate failures). A submission is
# roll + week + target + SubmissionNN; older rows without a week column match on
# roll + both URLs. Older CSVs are upgraded in place (new columns left empty).
append_result() {
  "$PYTHON" - "$RESULTS_CSV" "$@" <<'PY'
import csv
import fcntl
import re
import sys
from pathlib import Path

FIELDS = [
    "roll", "name", "email", "week", "compression_target", "submission",
    "github_url", "huggingface_url",
    "accuracy", "parse_rate", "num_correct", "num_examples", "size_frac",
    "status", "error", "output_json",
]

path = Path(sys.argv[1])
row = {k: "" for k in FIELDS}
for kv in sys.argv[2:]:
    key, _, value = kv.partition("=")
    row[key] = value

def t(s):
    m = re.search(r"(\d+)", s or "")
    return m.group(1) if m else ""

def u(s):
    return (s or "").strip().rstrip("/")

def same_submission(r):
    if (r.get("roll") or "").strip() != row["roll"]:
        return False
    rweek = (r.get("week") or "").strip()
    if rweek:
        return (rweek == row["week"]
                and (r.get("submission") or "").strip() == row["submission"]
                and t(r.get("compression_target")) == t(row["compression_target"]))
    return u(r.get("github_url")) == u(row["github_url"]) and u(r.get("huggingface_url")) == u(row["huggingface_url"])

lock = open(f"{path}.lock", "w")
fcntl.flock(lock, fcntl.LOCK_EX)  # released when the process exits

rows, fields = [], list(FIELDS)
if path.exists() and path.stat().st_size > 0:
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fields += [c for c in (reader.fieldnames or []) if c and c not in fields]
        rows = list(reader)

rows = [r for r in rows if not (same_submission(r) and (r.get("status") or "").strip() != "ok")]
rows.append(row)

tmp = path.with_name(path.name + ".tmp")
with tmp.open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore", restval="", lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
tmp.replace(path)
PY
}

# record_result STATUS ERROR SIZE_FRAC   (uses the current submission context)
record_result() {
  append_result \
    roll="$roll" name="$name" email="$email" week="$WEEK_LABEL" \
    compression_target="$compression_target" submission="$submission" \
    github_url="$github_url" huggingface_url="$huggingface_url" \
    accuracy="$LAST_ACCURACY" parse_rate="$LAST_PARSE_RATE" \
    num_correct="$LAST_NUM_CORRECT" num_examples="$LAST_NUM_EXAMPLES" \
    size_frac="$3" status="$1" error="$2" output_json="$out_json"
}

# ---------------------------------------------------------------------------
# Per-submission evaluation (steps 3–6)
# ---------------------------------------------------------------------------

# evaluate_one SUBMISSION_DIR
# Uses the globals from set_student_context. On success sets LAST_ACCURACY,
# LAST_PARSE_RATE, LAST_NUM_CORRECT, LAST_NUM_EXAMPLES. On failure sets
# LAST_FAILED_STEP / LAST_FAILURE_REASON.
evaluate_one() {
  local submission_dir="$1"
  local port="" tmp_cfg="" decompress_py="" step_err="" vllm_hint="" model_path=""

  LAST_ACCURACY=""
  LAST_PARSE_RATE=""
  LAST_NUM_CORRECT=""
  LAST_NUM_EXAMPLES=""
  LAST_FAILED_STEP=""
  LAST_FAILURE_REASON=""
  VLLM_PID=""
  REUSED_VLLM=0

  # ---------- 3) venv (built by phase 1; no internet here) ----------
  decompress_py="${submission_dir}/.venv/bin/python"
  if ! student_venv_ok "$submission_dir"; then
    fail_at "3_venv" "submission .venv missing at ${submission_dir}/.venv — re-run phase1_fetch.sh (it builds venvs)"
    return 1
  fi
  log "[3/6] Using submission .venv: ${submission_dir}/.venv"

  # ---------- 4) Decompress in the student's .venv (reuse only a run that finished) ----------
  if [[ -f "${decompressed_dir}/.decompress_complete" ]] && has_model_checkpoint "$decompressed_dir"; then
    log "[4/6] Reusing existing decompressed model at: ${decompressed_dir}"
  else
    log "[4/6] Decompressing model with the student's .venv ..."
    log "  C++ compiler for torch.compile: ${CXX:-system g++}"
    rm -rf "$decompressed_dir"
    mkdir -p "$decompressed_dir"
    # Student venv's bin first on PATH (after the login profile has run), so any
    # `python`, `ninja`, etc. that decompress.py spawns also come from its venv.
    local student_env
    student_env="$(printf 'export VIRTUAL_ENV=%q PATH=%q:"$PATH"; ' \
      "${submission_dir}/.venv" "${submission_dir}/.venv/bin")"
    if ! run_logged env -u PYTHONHOME bash -lc "$(cxx_env_prefix)${student_env}cd \"${submission_dir}\" && \"${decompress_py}\" decompress.py --model_name \"${MODEL_NAME_DECOMPRESS}\" --checkpoint_path \"${compressed_dir}\" --output_path \"${decompressed_dir}\""; then
      fail_at "4_decompress" "decompress.py failed (see ${run_log})"
      return 1
    fi
    if ! has_model_checkpoint "$decompressed_dir"; then
      fail_at "4_decompress" "decompress.py exited 0 but no checkpoint found under ${decompressed_dir}"
      return 1
    fi
    touch "${decompressed_dir}/.decompress_complete"
  fi
  model_path="$(readlink -f "$decompressed_dir")"

  # ---------- 5) vLLM from VLLM_CONDA_ENV (reuse if the correct model is already served) ----------
  log "[5/6] Ensuring vLLM server for ${model_path} (conda env ${VLLM_CONDA_ENV}; may take up to ${VLLM_READY_TIMEOUT_SEC}s; progress in ${vllm_log}) ..."
  if ! capture_cmd port step_err ensure_vllm_server "$model_path" "$state_file" "$vllm_log" "$run_log"; then
    [[ -n "$step_err" ]] && printf '%s\n' "$step_err" >&2
    if [[ -f "$vllm_log" ]]; then
      vllm_hint="$(grep -E 'Error|Exception|Traceback|failed' "$vllm_log" 2>/dev/null | tail -n 3 | tr '\n' ' ' || true)"
    fi
    if [[ -n "$vllm_hint" ]]; then
      fail_at "5_vllm" "${vllm_hint} (see ${vllm_log})"
    elif [[ -n "$step_err" ]]; then
      fail_at "5_vllm" "$(printf '%s' "$step_err" | tail -n 1) (see ${vllm_log})"
    else
      fail_at "5_vllm" "vLLM failed to start or become ready (see ${vllm_log})"
    fi
    return 1
  fi
  [[ -n "$step_err" ]] && printf '%s\n' "$step_err" >&2
  if [[ -z "$port" ]]; then
    fail_at "5_vllm" "vLLM returned empty port"
    return 1
  fi

  # ---------- 6) Eval from EVAL_CONDA_ENV ----------
  log "[6/6] Running evaluation (conda env ${EVAL_CONDA_ENV}) ..."
  tmp_cfg="$(mktemp "${work}/eval_config.XXXXXX.yaml")"
  if ! "$PYTHON" - "$CONFIG" "$tmp_cfg" "$out_json" "$port" <<'PY'
import sys
from pathlib import Path
import yaml

src, dst, out_json, port = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
cfg = yaml.safe_load(Path(src).read_text(encoding="utf-8"))
cfg["output"] = out_json
cfg["vllm_base_url"] = f"http://localhost:{port}/v1"
Path(dst).write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
PY
  then
    fail_at "6_eval" "failed to write temporary eval config"
    return 1
  fi

  # Check once per worker that the eval env activates (logs which python it uses).
  if [[ -z "${EVAL_ENV_CHECKED:-}" ]]; then
    local eval_py
    if ! eval_py="$(run_in_conda "$EVAL_CONDA_ENV" python -c 'import sys; print(sys.executable)' 2>>"$run_log")"; then
      fail_at "6_eval" "conda env '${EVAL_CONDA_ENV}' failed to activate (see ${run_log})"
      return 1
    fi
    log "  Eval env '${EVAL_CONDA_ENV}': ${eval_py}"
    EVAL_ENV_CHECKED=1
  fi

  rm -f "$out_json"
  if ! run_logged run_in_conda "$EVAL_CONDA_ENV" python evaluation/run_eval.py \
    --config "$tmp_cfg" \
    --dataset "$DATASET" \
    --port "$port" \
    --limit "$LIMIT" \
    --max-new-tokens "$MAX_NEW_TOKENS" \
    --max-concurrency "$MAX_CONCURRENCY"; then
    fail_at "6_eval" "run_eval.py failed in conda env '${EVAL_CONDA_ENV}' (see ${run_log})"
    return 1
  fi

  if [[ ! -f "$out_json" ]]; then
    fail_at "6_eval" "missing output JSON ${out_json}"
    return 1
  fi

  if ! read -r LAST_ACCURACY LAST_PARSE_RATE LAST_NUM_CORRECT LAST_NUM_EXAMPLES < <(
    "$PYTHON" - "$out_json" <<'PY'
import json
import sys
from pathlib import Path

data = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
s = data["summary"]
print(s["accuracy"], s["parse_rate"], s["num_correct"], s["num_examples"])
PY
  ); then
    fail_at "6_eval" "failed to parse summary from ${out_json}"
    return 1
  fi

  LAST_FAILED_STEP=""
  LAST_FAILURE_REASON=""
}

# After a success: stop vLLM, delete code + checkpoints (results are recorded).
free_after_success() {
  wind_down_vllm_for_work "$work" || true
  VLLM_PID=""
  rm -rf "$code_dir" "$repo_dir" "$compressed_dir" "$decompressed_dir" "$phase1_json" "${work}"/eval_config.*.yaml
}

# After a failure (default mode): stop vLLM, delete the decompressed model,
# keep code + download + phase1.json so the next run retries without re-fetching.
free_after_failure() {
  wind_down_vllm_for_work "$work" || true
  VLLM_PID=""
  rm -rf "$decompressed_dir" "${work}"/eval_config.*.yaml
}

# ---------------------------------------------------------------------------
# Worker: evaluates submissions one at a time on its own GPU
# ---------------------------------------------------------------------------

# Atomically claim the current submission (mkdir succeeds for exactly one worker).
claim_submission() {
  mkdir "${CLAIM_DIR}/${sub_key}" 2>/dev/null
}

write_worker_summary() {
  {
    echo "counts ${OK_COUNT} ${FAILED_COUNT} ${FETCH_FAILED_COUNT} ${PENDING_COUNT} ${SKIPPED_COUNT}"
    local line
    for line in ${FAILED_LINES[@]+"${FAILED_LINES[@]}"} ${PENDING_LINES[@]+"${PENDING_LINES[@]}"}; do
      printf 'line %s\n' "$line"
    done
  } >"$SUMMARY_FILE"
}

# run_worker WORKER_ID SUMMARY_FILE   (run in a subshell; CUDA_VISIBLE_DEVICES set by caller)
run_worker() {
  WORKER_ID="$1"
  SUMMARY_FILE="$2"
  PORT_BASE=$(( 20000 + (${SLURM_JOB_ID:-$$} % 100) * 400 + WORKER_ID * 100 ))
  VLLM_PID=""
  REUSED_VLLM=0
  VLLM_ENV_CHECKED=""
  EVAL_ENV_CHECKED=""

  OK_COUNT=0
  FAILED_COUNT=0
  FETCH_FAILED_COUNT=0
  PENDING_COUNT=0
  SKIPPED_COUNT=0
  FAILED_LINES=()
  PENDING_LINES=()

  echo "[worker ${WORKER_ID}] $(date -Is) starting on GPU ${CUDA_VISIBLE_DEVICES:-<all>}  ports ${PORT_BASE}-$((PORT_BASE + 99))"

  local entry rc err p1_status p1_size_frac p1_err submission_dir missing_pkgs row_idx=-1
  for entry in "${SUBMISSIONS[@]}"; do
    row_idx=$((row_idx + 1))
    row_selected "$row_idx" || continue   # --row: only that submission
    set_student_context "$entry"
    # Exactly one worker handles each submission (including skips and fetch failures).
    claim_submission || continue

    STEP_LOG="$run_log"
    LAST_ACCURACY=""
    LAST_PARSE_RATE=""
    LAST_NUM_CORRECT=""
    LAST_NUM_EXAMPLES=""
    LAST_FAILED_STEP=""
    LAST_FAILURE_REASON=""

    if already_succeeded; then
      echo "Skipping ${sub_label} (${name}) — already status=ok in ${RESULTS_CSV}"
      SKIPPED_COUNT=$((SKIPPED_COUNT + 1))
      continue
    fi

    # ----- What did phase 1 say about this submission? -----
    if ! phase1_urls_match "$phase1_json" "$github_url" "$huggingface_url"; then
      echo "Pending ${sub_label} (${name}) — not fetched yet (run phase1_fetch.sh)"
      PENDING_COUNT=$((PENDING_COUNT + 1))
      PENDING_LINES+=("• ${name} (${sub_label}): not fetched yet")
      continue
    fi

    p1_status="$(read_phase1_field "$phase1_json" status || true)"
    p1_size_frac="$(read_phase1_field "$phase1_json" size_frac || true)"

    if [[ "$p1_status" != "ok" ]]; then
      p1_err="$(read_phase1_field "$phase1_json" error || true)"
      p1_err="${p1_err:-phase 1 fetch failed (see ${fetch_log})}"
      record_result fail "$p1_err" "$p1_size_frac"
      FETCH_FAILED_COUNT=$((FETCH_FAILED_COUNT + 1))
      FAILED_LINES+=("• ${name} (${sub_label}): ${p1_err}")
      echo "Recorded ${sub_label} → status=fail (phase 1: ${p1_err})"
      continue
    fi

    submission_dir="$(read_phase1_field "$phase1_json" submission_dir || true)"
    if [[ -z "$submission_dir" || ! -d "$submission_dir" ]] \
      || [[ ! -f "${compressed_dir}/.download_complete" ]] \
      || [[ ! -f "${compressed_dir}/.visual_zero_complete" ]] \
      || ! student_venv_ok "$submission_dir"; then
      echo "Pending ${sub_label} (${name}) — fetched files or .venv missing under ${work};" \
        "cleared phase1.json so phase 1 prepares it again"
      rm -f "$phase1_json"
      PENDING_COUNT=$((PENDING_COUNT + 1))
      PENDING_LINES+=("• ${name} (${sub_label}): fetched files or .venv missing; re-run phase 1")
      continue
    fi

    # Packages phase 1 adds to student venvs (STUDENT_VENV_EXTRA_PKGS). They
    # can't be installed here (no internet), so send the submission back to
    # phase 1 instead of letting decompress.py crash on the import. phase1.json
    # is kept: phase 1's "already fetched" check patches the venv quickly.
    missing_pkgs="$(student_venv_missing_pkgs "${submission_dir}/.venv" | tr '\n' ' ' || true)"
    missing_pkgs="${missing_pkgs% }"
    if [[ -n "$missing_pkgs" ]]; then
      echo "Pending ${sub_label} (${name}) — student .venv is missing: ${missing_pkgs};" \
        "re-run phase1_fetch.sh on the login node to install"
      PENDING_COUNT=$((PENDING_COUNT + 1))
      PENDING_LINES+=("• ${name} (${sub_label}): .venv missing ${missing_pkgs}; re-run phase 1")
      continue
    fi

    # ----- Evaluate -----
    mkdir -p "$work"
    # Fresh logs each attempt so Slack/grep never mixes in previous errors.
    : >"$run_log"
    : >"$vllm_log"
    {
      echo "======== $(date -Is) phase 2 start (worker ${WORKER_ID}, GPU ${CUDA_VISIBLE_DEVICES:-<all>}) ========"
      echo "roll=${roll} name=${name} week=${WEEK_LABEL} target=${compression_target} submission=${submission}"
      echo "dataset=${DATASET}"
      echo "vllm_conda_env=${VLLM_CONDA_ENV} eval_conda_env=${EVAL_CONDA_ENV}"
      echo "interact=${INTERACT}"
    } >>"$run_log"

    echo "============================================================"
    echo "[worker ${WORKER_ID}] Evaluating: ${name} (${sub_label})"
    echo "  GitHub : ${github_url}"
    echo "  HF     : ${huggingface_url}"
    echo "  Workdir: ${work}"
    echo "============================================================"

    set +e
    evaluate_one "$submission_dir"
    rc=$?
    set -e

    if [[ $rc -ne 0 ]]; then
      err="step=${LAST_FAILED_STEP:-unknown}: ${LAST_FAILURE_REASON:-see ${run_log} and ${vllm_log}}"
      record_result fail "$err" "$p1_size_frac"
      notify_slack_eval fail "$name" "$sub_label" "$err" "$run_log" "$vllm_log" \
        "$LAST_ACCURACY" "${LAST_FAILED_STEP:-unknown}" "$p1_size_frac"
      FAILED_COUNT=$((FAILED_COUNT + 1))
      FAILED_LINES+=("• ${name} (${sub_label}): ${err}")
      echo "Recorded ${sub_label} → status=fail step=${LAST_FAILED_STEP:-unknown} size_frac=${p1_size_frac}"

      if [[ "$INTERACT" -eq 1 ]]; then
        echo "[interact] Worker ${WORKER_ID} stopping at first failure."
        echo "Artifacts kept under ${work} (vLLM left running if up)."
        write_worker_summary
        exit 1
      fi

      echo "[batch] Freeing GPU and decompressed model under ${work} (code + download kept for retry)"
      free_after_failure
      echo
      continue
    fi

    record_result ok "" "$p1_size_frac"
    notify_slack_eval ok "$name" "$sub_label" "evaluation completed successfully" \
      "$run_log" "$vllm_log" "$LAST_ACCURACY" "" "$p1_size_frac"
    OK_COUNT=$((OK_COUNT + 1))
    free_after_success
    echo "Recorded ${sub_label} → status=ok accuracy=${LAST_ACCURACY} size_frac=${p1_size_frac}"
    echo
  done

  echo "[worker ${WORKER_ID}] $(date -Is) done: ok=${OK_COUNT} fail=${FAILED_COUNT} fetch_fail=${FETCH_FAILED_COUNT} pending=${PENDING_COUNT} already_ok=${SKIPPED_COUNT}"
  write_worker_summary
}

# ---------------------------------------------------------------------------
# Main: one worker per GPU
# ---------------------------------------------------------------------------

# Do not kill vLLM on EXIT — in --interact mode it is left running for debugging
# (and so a restart can reuse it).
cleanup() { :; }
trap cleanup EXIT

load_submissions
echo "Results (${RUN_LABEL}) → ${RESULTS_CSV}"

# GPUs this job may use: Slurm's CUDA_VISIBLE_DEVICES, else whatever nvidia-smi lists.
GPU_LIST=()
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  IFS=',' read -r -a GPU_LIST <<<"$CUDA_VISIBLE_DEVICES"
elif command -v nvidia-smi >/dev/null 2>&1; then
  n_gpu="$(nvidia-smi -L 2>/dev/null | grep -c '^GPU' || true)"
  for ((g = 0; g < ${n_gpu:-0}; g++)); do GPU_LIST+=("$g"); done
fi
if [[ ${#GPU_LIST[@]} -eq 0 ]]; then
  # PHASE2_RECORD_ONLY=1: eval.sh runs phase 2 on the login node just to record
  # a phase 1 failure in the results CSV — no GPU is needed for that.
  if [[ "${PHASE2_RECORD_ONLY:-0}" != "1" ]]; then
    echo "WARNING: no GPU detected; running a single worker (vLLM will likely fail)." >&2
  fi
  GPU_LIST=("")
fi

NUM_WORKERS=${#GPU_LIST[@]}
if [[ -n "${PHASE2_WORKERS:-}" ]] && (( PHASE2_WORKERS >= 1 && PHASE2_WORKERS < NUM_WORKERS )); then
  NUM_WORKERS="$PHASE2_WORKERS"
fi
if (( NUM_WORKERS > ${#SUBMISSIONS[@]} )); then
  NUM_WORKERS=${#SUBMISSIONS[@]}
fi
if [[ -n "${ONLY_ROW:-}" ]]; then
  NUM_WORKERS=1
fi

# One phase 2 run per CSV — or per CSV row with --row, so eval.sh --jobs N can
# run several single-submission jobs side by side. Claims are scoped the same way.
csv_key="$(basename "$CSV_IN" | tr -c 'A-Za-z0-9._-' '_')"
run_scope="${csv_key}${ONLY_ROW:+_row${ONLY_ROW}}"
PHASE2_STATE_DIR="${WORK_ROOT}/.phase2"
mkdir -p "$PHASE2_STATE_DIR"
if command -v flock >/dev/null 2>&1; then
  exec 9>"${PHASE2_STATE_DIR}/${run_scope}.lock"
  flock -n 9 || die "another phase 2 run for ${CSV_IN}${ONLY_ROW:+ row ${ONLY_ROW}} is still active (lock: ${PHASE2_STATE_DIR}/${run_scope}.lock)"
fi
CLAIM_DIR="${PHASE2_STATE_DIR}/claims_${run_scope}"
rm -rf "$CLAIM_DIR"
mkdir -p "$CLAIM_DIR" logs/phase2
SUMMARY_DIR="$(mktemp -d)"

echo "[phase 2] ${NUM_WORKERS} worker(s) on GPU(s): ${GPU_LIST[*]:0:$NUM_WORKERS}"
echo

WORKER_PIDS=()
if (( NUM_WORKERS == 1 )); then
  rc=0
  (
    [[ -n "${GPU_LIST[0]}" ]] && export CUDA_VISIBLE_DEVICES="${GPU_LIST[0]}"
    run_worker 0 "${SUMMARY_DIR}/0"
  ) || rc=$?
  WORKER_RCS=("$rc")
else
  for ((w = 0; w < NUM_WORKERS; w++)); do
    wlog="logs/phase2/${RUN_LABEL}_worker${w}_${SLURM_JOB_ID:-local}.log"
    (
      export CUDA_VISIBLE_DEVICES="${GPU_LIST[$w]}"
      run_worker "$w" "${SUMMARY_DIR}/${w}"
    ) >"$wlog" 2>&1 &
    WORKER_PIDS+=("$!")
    echo "[phase 2] worker ${w} → GPU ${GPU_LIST[$w]}  (log: ${wlog})"
  done
  echo "[phase 2] waiting for workers ..."
  WORKER_RCS=()
  for pid in "${WORKER_PIDS[@]}"; do
    rc=0
    wait "$pid" || rc=$?
    WORKER_RCS+=("$rc")
  done
fi

# ----- Combine worker summaries -----
T_OK=0 T_FAIL=0 T_FETCH_FAIL=0 T_PENDING=0 T_SKIPPED=0
ALL_LINES=()
for ((w = 0; w < NUM_WORKERS; w++)); do
  f="${SUMMARY_DIR}/${w}"
  if [[ ! -f "$f" ]]; then
    echo "WARNING: worker ${w} exited (code ${WORKER_RCS[$w]}) without a summary; see its log." >&2
    T_FAIL=$((T_FAIL + 1))
    ALL_LINES+=("• worker ${w} crashed (exit ${WORKER_RCS[$w]}); some submissions may be unrecorded — re-run phase 2")
    continue
  fi
  while IFS= read -r line; do
    case "$line" in
      counts\ *)
        read -r _ a b c d e <<<"$line"
        T_OK=$((T_OK + a)); T_FAIL=$((T_FAIL + b)); T_FETCH_FAIL=$((T_FETCH_FAIL + c))
        T_PENDING=$((T_PENDING + d)); T_SKIPPED=$((T_SKIPPED + e))
        ;;
      line\ *) ALL_LINES+=("${line#line }") ;;
    esac
  done <"$f"
done
rm -rf "$SUMMARY_DIR"

SUMMARY="Phase 2 (${CSV_IN}, ${RUN_LABEL}${ONLY_ROW:+, row ${ONLY_ROW}}) eval: ok=${T_OK} fail=${T_FAIL} fetch_fail=${T_FETCH_FAIL} pending=${T_PENDING} already_ok=${T_SKIPPED} (workers=${NUM_WORKERS})"
echo
echo "Done. Results written to ${RESULTS_CSV}"
echo "$SUMMARY"
SLACK_SUMMARY="🏁 ${SUMMARY}"
if [[ ${#ALL_LINES[@]} -gt 0 ]]; then
  SLACK_SUMMARY+=$'\n'"$(printf '%s\n' "${ALL_LINES[@]}")"
  printf '%s\n' "${ALL_LINES[@]}"
fi
slack_send "$SLACK_SUMMARY"

if (( T_FAIL + T_FETCH_FAIL + T_PENDING > 0 )); then
  exit 1
fi