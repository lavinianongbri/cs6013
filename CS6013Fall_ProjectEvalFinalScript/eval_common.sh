#!/usr/bin/env bash
# Shared configuration and helpers for the two-phase evaluation pipeline:
#
#   phase1_fetch.sh  validate naming, sparse-clone, download, measure size,
#                    zero visual tensors        (network; needs GitHub token; no GPU)
#   phase2_eval.sh   decompress (student venv), vLLM serve (VLLM_CONDA_ENV),
#                    evaluate (EVAL_CONDA_ENV)  (GPU; no GitHub token needed)
#
# Every CSV row is one *submission*, identified by
#   roll + week + compression target + SubmissionNN
# The week is read from each submission's own GitHub path and must be
# Week01–Week08 (two digits), Midsem/midsem (stored as "Midsem") or
# Final/final (stored as "Final"), so one CSV may mix weeks. Artifacts live under
#   WORK_ROOT/<WeekNN|Midsem|Final>/<roll>/Compression_<target>/SubmissionNN/
# and phase 1 records the outcome in phase1.json there. Phase 2 only evaluates
# submissions whose phase1.json says status=ok for the URLs currently in the CSV.
#
# Source this file; do not execute it.
#
# Exit codes for both phases:
#   0  every submission processed succeeded
#   1  at least one submission failed (phase 2: or had not been fetched yet)
#   2  configuration error or format-check abort; nothing was processed

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

die() {
  echo "ERROR: $*" >&2
  exit 2
}

# ---------------------------------------------------------------------------
# Arguments and configuration
# ---------------------------------------------------------------------------

# Sets INTERACT, SLACK_LOG, CSV_IN, RESULTS_CSV_ARG, FETCH_CSV (env override only),
# ONLY_ROW (from --row N: process only the N-th submission, 1-based; empty = all).
# RESULTS_CSV / FETCH_CSV defaults are resolved in load_submissions, once the
# weeks in the CSV are known.
parse_args() {
  INTERACT="${INTERACT:-0}"
  SLACK_LOG="${SLACK_LOG:-0}"
  ONLY_ROW=""
  local positional=() week_arg=""
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --interact|interact) INTERACT=1 ;;
      --slack_log|slack_log) SLACK_LOG=1 ;;
      --week|-w)
        if [[ $# -ge 2 ]]; then week_arg="$2"; shift; fi
        ;;
      --week=*|-w=*) week_arg="${1#*=}" ;;
      --row)
        [[ $# -ge 2 ]] || die "--row requires a number (1 = first submission)."
        ONLY_ROW="$2"
        shift
        ;;
      --row=*) ONLY_ROW="${1#*=}" ;;
      *) positional+=("$1") ;;
    esac
    shift
  done

  if [[ -n "$ONLY_ROW" && ! "$ONLY_ROW" =~ ^[1-9][0-9]*$ ]]; then
    die "--row must be a positive number (got '${ONLY_ROW}')."
  fi
  if [[ -n "$week_arg" || -n "${WEEK:-}" ]]; then
    echo "[note] --week / WEEK is ignored: each submission's week (Week01–Week08, Midsem or Final) is read from its GitHub path." >&2
  fi

  CSV_IN="${positional[0]:-weekX.csv}"
  RESULTS_CSV_ARG="${positional[1]:-}"
  RESULTS_CSV=""
  FETCH_CSV="${FETCH_CSV:-}"

  case "$INTERACT" in 1|true|yes) INTERACT=1 ;; *) INTERACT=0 ;; esac
  case "$SLACK_LOG" in 1|true|yes) SLACK_LOG=1 ;; *) SLACK_LOG=0 ;; esac
}

init_config() {
  WORK_ROOT="${WORK_ROOT:-${SCRIPT_DIR}/eval_workdir}"
  CONFIG="${CONFIG:-configs/eval_config.yaml}"
  DATASET="${DATASET:-datasets/CS6013_sample_math_format_dataset}"
  LIMIT="${LIMIT:-0}"  # 0 = no limit; else max number of eval samples to run per submission
  MAX_CONCURRENCY="${MAX_CONCURRENCY:-30}"
  MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-32000}"
  # Prompt budget (~1k) + generation budget → vLLM KV-cache / memory sizing.
  MAX_MODEL_LEN="$((1000 + MAX_NEW_TOKENS))"
  MODEL_NAME_DECOMPRESS="${MODEL_NAME_DECOMPRESS:-Qwen-3.5-4B}"
  SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-qwen-3.5-4b}"
  VLLM_READY_TIMEOUT_SEC="${VLLM_READY_TIMEOUT_SEC:-1800}"
  # Qwen3.5 GDN/Mamba: CUDA graphs need max_num_seqs <= Mamba cache blocks.
  # Low --gpu-memory-utilization shrinks those blocks; keep seqs modest.
  VLLM_GPU_MEMORY_UTILIZATION="${VLLM_GPU_MEMORY_UTILIZATION:-0.35}"
  VLLM_MAX_NUM_SEQS="${VLLM_MAX_NUM_SEQS:-128}"
  # Conda env (name or full path) whose python/vLLM serves the decompressed model (step 5).
  VLLM_CONDA_ENV="${VLLM_CONDA_ENV:-${CONDA_ENV:-ai6013}}"
  # Conda env that runs evaluation/run_eval.py (step 6). Defaults to the vLLM env.
  EVAL_CONDA_ENV="${EVAL_CONDA_ENV:-$VLLM_CONDA_ENV}"
  # Original Qwen3.5-4B text-tower size (GiB) for size_frac = compressed_text / original_text.
  ORIGINAL_TEXT_GB="${ORIGINAL_TEXT_GB:-8.0585}"

  mkdir -p "$WORK_ROOT" logs outputs
}

require_github_creds() {
  GITHUB_USERNAME="${GITHUB_USERNAME:-}"
  GITHUB_TOKEN="${GITHUB_TOKEN:-}"
  if [[ -z "$GITHUB_USERNAME" || -z "$GITHUB_TOKEN" ]]; then
    die "Set GITHUB_USERNAME and GITHUB_TOKEN in the environment (phase 1 clones private repos)."
  fi
}

# Phase 1 (login node, has internet): install/update the course .venv.
setup_course_venv() {
  echo "[setup] Syncing course .venv from pyproject.toml ..."
  (cd "$SCRIPT_DIR" && uv sync --extra cuda129)
  # GPU nodes' driver supports CUDA <= 12.9: make sure torch/vLLM are CUDA 12 builds.
  fix_cuda13_in_venv "${SCRIPT_DIR}/.venv" \
    || die "Course .venv has CUDA 13 packages that could not be replaced with CUDA 12 builds (see above)."
  activate_course_venv
}

# ---------------------------------------------------------------------------
# Packages some student venvs lack even though their dependencies import them
# at load time (e.g. gptqmodel -> utils/image.py -> requests).
# Space-separated; use pip_name:module when the two differ (e.g. PyYAML:yaml).
# ---------------------------------------------------------------------------
STUDENT_VENV_EXTRA_PKGS="${STUDENT_VENV_EXTRA_PKGS:-requests}"

# student_venv_missing_pkgs VENV_DIR  -> prints pip names that can't be imported
student_venv_missing_pkgs() {
  local py="$1/bin/python" spec pip_name mod
  [[ -x "$py" ]] || return 0
  for spec in $STUDENT_VENV_EXTRA_PKGS; do
    pip_name="${spec%%:*}"
    mod="${spec#*:}"
    "$py" -c "import ${mod}" 2>/dev/null || printf '%s\n' "$pip_name"
  done
}

# ensure_student_venv_pkgs VENV_DIR
# Installs any missing STUDENT_VENV_EXTRA_PKGS. Needs internet (phase 1 only).
# Returns 1 if the install failed.
ensure_student_venv_pkgs() {
  local venv="$1"
  local -a missing=()
  mapfile -t missing < <(student_venv_missing_pkgs "$venv")
  [[ ${#missing[@]} -eq 0 ]] && return 0

  _cuda_log "[venv] ${venv}: installing packages missing from the student's env: ${missing[*]}"
  if ! _cuda_run env -u VIRTUAL_ENV uv pip install --python "${venv}/bin/python" "${missing[@]}"; then
    _cuda_log "[venv] ERROR: could not install ${missing[*]} into ${venv}."
    return 1
  fi
}

# Phase 2 (compute node, no internet): use the .venv phase 1 built; no downloads.
activate_course_venv() {
  [[ -x "${SCRIPT_DIR}/.venv/bin/python" ]] \
    || die "Course .venv not found at ${SCRIPT_DIR}/.venv — run phase1_fetch.sh on the login node first (it builds it)."
  # shellcheck disable=SC1091
  source "${SCRIPT_DIR}/.venv/bin/activate"
  PYTHON="${SCRIPT_DIR}/.venv/bin/python"
  HF_CLI="${SCRIPT_DIR}/.venv/bin/hf"
  setup_cxx_compiler
}

# True if a submission folder has a usable .venv (built by phase 1).
student_venv_ok() {
  [[ -n "$1" && -x "$1/.venv/bin/python" ]]
}

# ---------------------------------------------------------------------------
# CUDA 12 guard: the GPU nodes' driver supports CUDA <= 12.9, but PyPI's
# default torch/vLLM wheels may be CUDA 13 builds. After a venv is built,
# swap any CUDA 13 build for the cu129 build of the same version.
# ---------------------------------------------------------------------------
CUDA12_TORCH_INDEX="${CUDA12_TORCH_INDEX:-https://download.pytorch.org/whl/cu129}"
CUDA12_VLLM_TAG="${CUDA12_VLLM_TAG:-cu129}"

_cuda_log() {
  if [[ -n "${STEP_LOG:-}" ]]; then log "$@"; else echo "$@"; fi
}

_cuda_run() {
  if [[ -n "${STEP_LOG:-}" ]]; then run_logged "$@"; else "$@"; fi
}

_venv_pkg_version() {  # _venv_pkg_version PYTHON PACKAGE
  "$1" -c "import importlib.metadata as m; print(m.version('$2'))" 2>/dev/null || true
}

_venv_torch_cuda() {  # _venv_torch_cuda PYTHON  (import works without a GPU)
  "$1" -c 'import torch; print(torch.version.cuda or "")' 2>/dev/null || true
}

_vllm_so() {  # _vllm_so VENV
  ls "$1"/lib/python3*/site-packages/vllm/_C*.so 2>/dev/null | head -n 1 || true
}

_links_cuda13() {  # _links_cuda13 FILE.so   (true if it needs libcudart.so.13)
  local out
  out="$(ldd "$1" 2>/dev/null || true)"
  [[ "$out" == *"libcudart.so.13"* ]]
}

_cuda12_vllm_wheel_url() {  # _cuda12_vllm_wheel_url VERSION
  local ver="$1" url="" plat
  local -a auth=()
  if [[ -n "${GITHUB_TOKEN:-}" ]]; then auth=(-H "Authorization: Bearer ${GITHUB_TOKEN}"); fi
  # 1) Ask the GitHub API for the release's assets.
  url="$(curl -fsSL ${auth[@]+"${auth[@]}"} \
    "https://api.github.com/repos/vllm-project/vllm/releases/tags/v${ver}" 2>/dev/null \
    | grep -o '"browser_download_url": *"[^"]*'"${CUDA12_VLLM_TAG}"'[^"]*x86_64[^"]*\.whl"' \
    | sed 's/.*"\(https[^"]*\)"/\1/' | head -n 1 || true)"
  # 2) Fallback (API rate limit, etc.): try the usual file names directly.
  if [[ -z "$url" ]]; then
    for plat in manylinux_2_28 manylinux_2_31; do
      local cand="https://github.com/vllm-project/vllm/releases/download/v${ver}/vllm-${ver}%2B${CUDA12_VLLM_TAG}-cp38-abi3-${plat}_x86_64.whl"
      if curl -fsIL -o /dev/null "$cand" 2>/dev/null; then url="$cand"; break; fi
    done
  fi
  printf '%s' "$url"
}

# fix_cuda13_in_venv VENV_DIR
# Returns 0 if the venv has no CUDA 13 torch/vLLM (repairing it if needed),
# 1 if a CUDA 13 build could not be replaced. Needs internet (phase 1 only).
fix_cuda13_in_venv() {
  local venv="$1"
  local py="${venv}/bin/python"
  local -a pkgs=() reinstall=()
  local torch_ver="" torch_cuda="" vllm_ver="" so="" url="" p v

  [[ -x "$py" ]] || return 0

  torch_ver="$(_venv_pkg_version "$py" torch)"
  if [[ -n "$torch_ver" ]]; then
    torch_cuda="$(_venv_torch_cuda "$py")"
    if [[ "$torch_cuda" == 13* ]]; then
      pkgs+=("torch==${torch_ver%%+*}")
      reinstall+=(--reinstall-package torch)
      for p in torchvision torchaudio; do
        v="$(_venv_pkg_version "$py" "$p")"
        if [[ -n "$v" ]]; then
          pkgs+=("${p}==${v%%+*}")
          reinstall+=(--reinstall-package "$p")
        fi
      done
    fi
  fi

  vllm_ver="$(_venv_pkg_version "$py" vllm)"
  if [[ -n "$vllm_ver" ]]; then
    so="$(_vllm_so "$venv")"
    if [[ -n "$so" ]] && _links_cuda13 "$so"; then
      url="$(_cuda12_vllm_wheel_url "${vllm_ver%%+*}")"
      if [[ -z "$url" ]]; then
        _cuda_log "[cuda] ERROR: vLLM ${vllm_ver} in ${venv} is a CUDA 13 build and no ${CUDA12_VLLM_TAG} wheel was found for it."
        return 1
      fi
      pkgs+=("$url")
      reinstall+=(--reinstall-package vllm)
    fi
  fi

  [[ ${#pkgs[@]} -eq 0 ]] && return 0

  _cuda_log "[cuda] ${venv}: CUDA 13 builds found (GPU driver supports <= 12.9); installing: ${pkgs[*]}"
  if ! _cuda_run env -u VIRTUAL_ENV uv pip install --python "$py" \
      "${pkgs[@]}" ${reinstall[@]+"${reinstall[@]}"} \
      --extra-index-url "$CUDA12_TORCH_INDEX" \
      --index-strategy unsafe-best-match; then
    _cuda_log "[cuda] ERROR: installing CUDA 12 builds into ${venv} failed."
    return 1
  fi

  torch_cuda="$(_venv_torch_cuda "$py")"
  if [[ "$torch_cuda" == 13* ]]; then
    _cuda_log "[cuda] ERROR: torch in ${venv} is still a CUDA 13 build."
    return 1
  fi
  so="$(_vllm_so "$venv")"
  if [[ -n "$so" ]] && _links_cuda13 "$so"; then
    _cuda_log "[cuda] ERROR: vLLM in ${venv} is still a CUDA 13 build."
    return 1
  fi
  _cuda_log "[cuda] ${venv}: now using CUDA 12 builds (torch CUDA ${torch_cuda:-n/a})."
}

# ---------------------------------------------------------------------------
# C++ compiler for torch.compile in student code: the system g++ is too old
# for -std=c++20, so use the gcc12 conda env through a folder of plain-named
# links (g++, gcc, ...). Override with GCC_ENV_PREFIX / CXX_SHIM_DIR_DEFAULT.
# ---------------------------------------------------------------------------
GCC_ENV_PREFIX="${GCC_ENV_PREFIX:-/home/irohs/lavinia/anaconda3/envs/gcc12}"
CXX_SHIM_DIR_DEFAULT="${CXX_SHIM_DIR_DEFAULT:-/home/irohs/lavinia/gcc12-shim}"
CXX_SHIM_DIR="${CXX_SHIM_DIR:-}"

setup_cxx_compiler() {
  local shim="${CXX_SHIM_DIR:-$CXX_SHIM_DIR_DEFAULT}" t
  if [[ ! -x "${shim}/g++" && -x "${GCC_ENV_PREFIX}/bin/x86_64-conda-linux-gnu-g++" ]]; then
    mkdir -p "$shim"
    for t in gcc g++ c++ cpp; do
      ln -sf "${GCC_ENV_PREFIX}/bin/x86_64-conda-linux-gnu-${t}" "${shim}/${t}"
    done
  fi
  if [[ -x "${shim}/g++" ]]; then
    CXX_SHIM_DIR="$shim"
    export CXX_SHIM_DIR
    export PATH="${shim}:${PATH}"
    export CXX="${shim}/g++"
    export CC="${shim}/gcc"
    echo "[setup] C++ compiler: ${CXX} ($("$CXX" -dumpfullversion 2>/dev/null || echo unknown version))"
  else
    CXX_SHIM_DIR=""
    echo "WARNING: newer C++ compiler not found (${shim}/g++ or ${GCC_ENV_PREFIX}); torch.compile may fail with the system g++." >&2
  fi
}

# Text to put at the start of a `bash -lc "..."` command so the login shell
# (which re-reads profiles and conda init) still uses the newer compiler.
cxx_env_prefix() {
  [[ -n "${CXX_SHIM_DIR:-}" ]] || return 0
  printf 'export PATH=%q:"$PATH" CXX=%q CC=%q; ' \
    "$CXX_SHIM_DIR" "${CXX_SHIM_DIR}/g++" "${CXX_SHIM_DIR}/gcc"
}

# ---------------------------------------------------------------------------
# Submissions CSV
# ---------------------------------------------------------------------------

# Fills SUBMISSIONS with one JSON object per usable CSV row (including its
# normalised week: Week01–Week08, Midsem, or "" if unparseable), then sets
#   RUN_LABEL    the single week in the CSV, or "Mixed"
#   RESULTS_CSV  [results.csv] argument, else <RUN_LABEL>.results.csv
#   FETCH_CSV    FETCH_CSV env, else <RUN_LABEL>.fetch.csv
load_submissions() {
  [[ -f "$CSV_IN" ]] || die "Submissions CSV not found: ${CSV_IN}"
  mapfile -t SUBMISSIONS < <(
    "$PYTHON" - "$CSV_IN" <<'PY'
import csv
import json
import re
import sys

def norm_week(s):
    s = (s or "").strip()
    if re.fullmatch(r"Week0[1-8]", s):
        return s
    if s in ("Midsem", "midsem"):
        return "Midsem"
    if s in ("Final", "final"):
        return "Final"
    return ""

def week_of(gh, hf):
    gh = (gh or "").strip().rstrip("/")
    hf = (hf or "").strip().rstrip("/")
    m = re.search(r"/tree/[^/]+/[^/]+/([^/]+)/Compression_[^/]+/Submission\d{2}$", gh)
    w = norm_week(m.group(1)) if m else ""
    if not w:
        m = re.search(r"-([^-/]+)-Compression-?\d+-Submission\d{2}$", hf)
        w = norm_week(m.group(1)) if m else ""
    return w

with open(sys.argv[1], newline="", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        norm = {(k or "").strip(): (v or "").strip() for k, v in row.items()}
        payload = {
            "email": norm.get("Email Address", ""),
            "name": norm.get("Name", ""),
            "roll": norm.get("Roll no.", norm.get("Roll no", "")),
            "compression_target": norm.get("Compression Target", ""),
            "github_url": norm.get("GitHub URL", ""),
            "huggingface_url": norm.get("HuggingFace URL", ""),
        }
        if not payload["github_url"] or not payload["huggingface_url"]:
            continue
        payload["week"] = week_of(payload["github_url"], payload["huggingface_url"])
        print(json.dumps(payload, ensure_ascii=False))
PY
  )
  echo "Found ${#SUBMISSIONS[@]} submissions in ${CSV_IN}"
  if [[ ${#SUBMISSIONS[@]} -eq 0 ]]; then
    die "No submissions with both GitHub and HuggingFace URLs in ${CSV_IN}."
  fi

  local -a run_info
  mapfile -t run_info < <("$PYTHON" -c '
import json, sys
from collections import Counter
c = Counter(json.loads(a).get("week") or "UnknownWeek" for a in sys.argv[1:])
print(next(iter(c)) if len(c) == 1 else "Mixed")
print(" ".join(f"{w}={n}" for w, n in sorted(c.items())))
' "${SUBMISSIONS[@]}")
  RUN_LABEL="${run_info[0]:-Mixed}"
  local csv_stem
  csv_stem="$(basename "${CSV_IN%.*}")"
  RESULTS_CSV="${RESULTS_CSV_ARG:-${csv_stem}.results.csv}"
  FETCH_CSV="${FETCH_CSV:-${csv_stem}.fetch.csv}"
  echo "Weeks in ${CSV_IN}: ${run_info[1]:-?}"

  if [[ -n "${ONLY_ROW:-}" ]]; then
    (( ONLY_ROW <= ${#SUBMISSIONS[@]} )) \
      || die "--row ${ONLY_ROW} is out of range (${#SUBMISSIONS[@]} submissions)."
    echo "Only processing submission ${ONLY_ROW} of ${#SUBMISSIONS[@]} (--row)"
  fi
}

# row_selected IDX (0-based): true when --row is unset or points at this row.
row_selected() {
  [[ -z "${ONLY_ROW:-}" ]] || (( $1 + 1 == ONLY_ROW ))
}

# Sets the per-submission globals used by both phases from one SUBMISSIONS entry.
#
#   roll name email compression_target github_url huggingface_url   (from the CSV)
#   WEEK_LABEL   this submission's week: Week01–Week08, Midsem, or UnknownWeek
#   target_num   digits of the compression target, e.g. "40"
#   submission   SubmissionNN from the GitHub path (or the HF repo name)
#   sub_label    human-readable id, e.g. "26D0362 Week03/Compression_40/Submission02"
#   work, code_dir, repo_dir, compressed_dir, decompressed_dir, state_file, phase1_json
#   (code_dir = the student's submission folder, flattened out of the clone)
#   out_json, fetch_log, run_log, vllm_log
#
# Rows whose week/target/submission can't be parsed (they fail the format check)
# get "unknown" path segments so they still have somewhere to record status.
set_student_context() {
  local entry="$1"
  local fields
  mapfile -t fields < <("$PYTHON" -c '
import json, re, sys
row = json.loads(sys.argv[1])
for k in ("roll", "name", "email", "compression_target", "github_url", "huggingface_url"):
    print((row.get(k) or "").replace("\n", " "))
m = re.search(r"(\d+)", row.get("compression_target") or "")
print(m.group(1) if m else "")
gh = (row.get("github_url") or "").strip().rstrip("/")
hf = (row.get("huggingface_url") or "").strip().rstrip("/")
m = re.search(r"/(Submission\d{2})$", gh) or re.search(r"-(Submission\d{2})$", hf)
print(m.group(1) if m else "")
print(row.get("week") or "")
' "$entry")
  roll="${fields[0]}"
  name="${fields[1]}"
  email="${fields[2]}"
  compression_target="${fields[3]}"
  github_url="${fields[4]}"
  huggingface_url="${fields[5]}"
  target_num="${fields[6]:-}"
  submission="${fields[7]:-}"
  WEEK_LABEL="${fields[8]:-UnknownWeek}"

  safe_roll="$(printf '%s' "$roll" | tr -c 'A-Za-z0-9._-' '_')"
  [[ -n "$safe_roll" ]] || safe_roll="noroll"
  local comp_seg="Compression_${target_num:-unknown}"
  local sub_seg="${submission:-Submission_unknown}"
  sub_label="${roll:-<no roll>} ${WEEK_LABEL}/${comp_seg}/${sub_seg}"
  sub_key="${WEEK_LABEL}_${safe_roll}_${comp_seg}_${sub_seg}"

  work="${WORK_ROOT}/${WEEK_LABEL}/${safe_roll}/${comp_seg}/${sub_seg}"
  code_dir="${work}/code"
  repo_dir="${work}/repo"   # temporary sparse clone; removed once code_dir is in place
  compressed_dir="${work}/compressed_model"
  decompressed_dir="${work}/decompressed_model"
  state_file="${work}/vllm.state"
  phase1_json="${work}/phase1.json"

  out_json="outputs/${sub_key}_sample_math.json"
  fetch_log="logs/fetch_${sub_key}.log"
  run_log="logs/eval_${sub_key}.log"
  vllm_log="logs/vllm_${sub_key}.log"
}

# One line per submission: "• Name (roll) Week"
format_students_roster() {
  "$PYTHON" - "$@" <<'PY'
import json
import sys

for raw in sys.argv[1:]:
    row = json.loads(raw)
    name = (row.get("name") or "").strip() or "(no name)"
    roll = (row.get("roll") or "").strip() or "(no roll)"
    week = (row.get("week") or "").strip() or "unknown week"
    print(f"• {name} ({roll}) {week}")
PY
}

# ---------------------------------------------------------------------------
# Phase 1 → Phase 2 handoff: <work>/phase1.json
# ---------------------------------------------------------------------------

# write_phase1_state FILE key=value ...   (atomic replace)
write_phase1_state() {
  local file="$1"
  shift
  "$PYTHON" - "$file" "$@" <<'PY'
import datetime
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
data = {}
for kv in sys.argv[2:]:
    key, _, value = kv.partition("=")
    data[key] = value
data["updated_at"] = datetime.datetime.now().isoformat(timespec="seconds")
tmp = path.with_name(path.name + ".tmp")
tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
tmp.replace(path)
PY
}

read_phase1_field() {
  local file="$1"
  local key="$2"
  [[ -f "$file" ]] || return 1
  "$PYTHON" -c '
import json, sys
try:
    d = json.load(open(sys.argv[1], encoding="utf-8"))
except (OSError, ValueError):
    raise SystemExit(1)
print(d.get(sys.argv[2], ""))
' "$file" "$key"
}

# _phase1_check FILE GITHUB_URL HF_URL REQUIRE_OK(0/1)
_phase1_check() {
  [[ -f "$1" ]] || return 1
  "$PYTHON" - "$@" <<'PY'
import json
import sys

path, gh, hf, require_ok = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4] == "1"
try:
    d = json.load(open(path, encoding="utf-8"))
except (OSError, ValueError):
    raise SystemExit(1)
ok = d.get("github_url") == gh and d.get("huggingface_url") == hf
if require_ok:
    ok = ok and d.get("status") == "ok"
raise SystemExit(0 if ok else 1)
PY
}

# True iff phase 1 finished successfully for exactly these URLs.
phase1_ok_for() { _phase1_check "$1" "$2" "$3" 1; }

# True iff phase1.json was written for these URLs (any status).
phase1_urls_match() { _phase1_check "$1" "$2" "$3" 0; }

# True if the results CSV already has a status=ok row for the *current*
# submission (uses the globals from set_student_context).
# Rows with a week column match on roll + week + target + submission.
# Older rows without one match on roll + both URLs (the URLs contain the week),
# so past evaluations are not redone and weeks never get mixed up.
already_succeeded() {
  "$PYTHON" - "$RESULTS_CSV" "$roll" "$WEEK_LABEL" "$compression_target" "$submission" \
    "$github_url" "$huggingface_url" <<'PY'
import csv
import re
import sys
from pathlib import Path

path = Path(sys.argv[1])
roll, week, target, sub, gh, hf = sys.argv[2:8]

def t(s):
    m = re.search(r"(\d+)", s or "")
    return m.group(1) if m else ""

def u(s):
    return (s or "").strip().rstrip("/")

if not path.exists():
    raise SystemExit(1)
with path.open(newline="", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        if (row.get("roll") or "").strip() != roll:
            continue
        if (row.get("status") or "").strip() != "ok":
            continue
        rweek = (row.get("week") or "").strip()
        if rweek:
            if (rweek == week
                    and (row.get("submission") or "").strip() == sub
                    and t(row.get("compression_target")) == t(target)):
                raise SystemExit(0)
        elif u(row.get("github_url")) == u(gh) and u(row.get("huggingface_url")) == u(hf):
            raise SystemExit(0)
raise SystemExit(1)
PY
}

# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------

dir_nonempty() {
  [[ -d "$1" ]] && find "$1" -mindepth 1 -print -quit 2>/dev/null | grep -q .
}

# Heuristic: HF-style checkpoint present under dir.
has_model_checkpoint() {
  local d="$1"
  [[ -d "$d" ]] || return 1
  [[ -f "${d}/config.json" ]] && return 0
  [[ -f "${d}/model.safetensors.index.json" ]] && return 0
  find "$d" -maxdepth 2 \( -name '*.safetensors' -o -name '*.bin' -o -name '*.pt' \) \
    -print -quit 2>/dev/null | grep -q .
}

# Prints three lines: clone_url, branch, subdir. Subdir is required.
parse_github() {
  "$PYTHON" - "$1" <<'PY'
import re, sys
url = sys.argv[1].rstrip("/")
m = re.match(
    r"https?://github\.com/([^/]+)/([^/]+?)(?:\.git)?/tree/([^/]+)/(.+)$",
    url,
)
if not m:
    raise SystemExit(
        f"GitHub URL must include /tree/<branch>/<EnrollmentNo>/<WeekNN|Midsem|Final>/Compression_../Submission..: {url}"
    )
owner, repo, branch, subdir = m.group(1), m.group(2), m.group(3), m.group(4)
repo = repo.removesuffix(".git")
subdir = (subdir or "").strip("/")
if not subdir:
    raise SystemExit(f"GitHub URL is missing the submission folder path: {url}")
print(f"https://github.com/{owner}/{repo}.git")
print(branch)
print(subdir)
PY
}

parse_hf_repo_id() {
  "$PYTHON" - "$1" <<'PY'
import re, sys
url = sys.argv[1].rstrip("/")
m = re.match(r"https?://huggingface\.co/([^/]+)/([^/]+)", url)
if not m:
    raise SystemExit(f"Unrecognized HuggingFace URL: {url}")
print(f"{m.group(1)}/{m.group(2)}")
PY
}

# ---------------------------------------------------------------------------
# Per-submission logging. Each phase sets STEP_LOG to that submission's log.
# ---------------------------------------------------------------------------

log() {
  echo "$@" | tee -a "$STEP_LOG"
}

fail_at() {
  LAST_FAILED_STEP="$1"
  LAST_FAILURE_REASON="$2"
  echo "[FAIL] step=$1: $2" | tee -a "$STEP_LOG" >&2
  return 1
}

# Run a command, tee its output to STEP_LOG, return its real exit code.
run_logged() {
  set +o pipefail
  "$@" 2>&1 | tee -a "$STEP_LOG"
  local rc=${PIPESTATUS[0]}
  set -o pipefail
  return "$rc"
}

# capture_cmd OUT_VAR ERR_VAR cmd args...
# Runs cmd in the *current* shell (so globals it sets, e.g. VLLM_PID, survive),
# storing its stdout in OUT_VAR and its stderr in ERR_VAR. Returns cmd's exit code.
capture_cmd() {
  local __cc_out_var="$1" __cc_err_var="$2"
  shift 2
  local __cc_out_file __cc_err_file __cc_rc=0
  __cc_out_file="$(mktemp)"
  __cc_err_file="$(mktemp)"
  "$@" >"$__cc_out_file" 2>"$__cc_err_file" || __cc_rc=$?
  printf -v "$__cc_out_var" '%s' "$(cat "$__cc_out_file")"
  printf -v "$__cc_err_var" '%s' "$(cat "$__cc_err_file")"
  rm -f "$__cc_out_file" "$__cc_err_file"
  return "$__cc_rc"
}

# ---------------------------------------------------------------------------
# Slack
# ---------------------------------------------------------------------------

# Messages are written to an outbox on the shared filesystem. GPU nodes have no
# internet, so inside a Slurm job they are only queued; on the login node they
# are sent right away (together with anything queued earlier). eval.sh sends
# whatever GPU jobs queued after each job, and ./slack_flush.sh does it by hand.
SLACK_OUTBOX="${SLACK_OUTBOX:-${SCRIPT_DIR}/logs/slack_outbox}"
export SLACK_OUTBOX
if [[ -z "${SLACK_QUEUE_ONLY:-}" ]]; then
  if [[ -n "${SLURM_JOB_ID:-}" ]]; then SLACK_QUEUE_ONLY=1; else SLACK_QUEUE_ONLY=0; fi
fi

# Never fail the pipeline because of Slack.
slack_send() {
  [[ -n "${SLACK_WEBHOOK_URL:-}" ]] || return 0
  set +e
  mkdir -p "$SLACK_OUTBOX"
  local base
  base="${SLACK_OUTBOX}/$(date +%s%N)_$$_${RANDOM}"
  # Write under a temporary name, then rename, so a sender never reads half a message.
  printf '%s\n' "$1" >"${base}.tmp" && mv "${base}.tmp" "${base}.msg"
  if [[ "$SLACK_QUEUE_ONLY" != "1" ]]; then
    "${SCRIPT_DIR}/slack_flush.sh" || true
  fi
  set -e
}