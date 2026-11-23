#!/usr/bin/env bash
# Phase 1 of 2: fetch every submission listed in the submissions CSV.
#
#   0. validate GitHub path + HuggingFace naming for all rows
#      (invalid rows are recorded as status=fail, step=0_format, and skipped;
#       the run aborts only if NO row is valid, or on any format error in
#       --interact mode)
#   1. sparse-clone only the submission folder and check its layout
#   2. download the compressed checkpoint, measure size_frac, zero visual tensors
#   3. build the submission's own .venv (uv sync), swap CUDA 13 builds for
#      CUDA 12, and add STUDENT_VENV_EXTRA_PKGS the env is missing — done here,
#      not in phase 2, because the Slurm GPU nodes have no internet access
#
# The week of each submission comes from its GitHub path and must be
# Week01–Week08 (two digits) or Midsem/midsem; the HF repo name must carry the
# same week. One CSV may mix weeks.
#
# Needs network + GitHub credentials, no GPU. Each CSV row is one submission
# (roll + week + compression target + SubmissionNN), fetched into its own directory
#   WORK_ROOT/<WeekNN|Midsem>/<roll>/Compression_<target>/SubmissionNN/
# with a phase1.json (status=ok|fail) that phase2_eval.sh reads. Each run also
# writes a snapshot of every submission's fetch status to <label>.fetch.csv
# (label = the CSV's single week, or Mixed).
#
# Submissions already status=ok in the results CSV are skipped.
# Resumable: submissions whose phase1.json is ok for the same URLs are skipped
# (after making sure their .venv has STUDENT_VENV_EXTRA_PKGS).
# A failed submission keeps its partial clone/download so a re-run can resume.
# If a submission's URLs change in the CSV, its old artifacts are discarded.
#
# Usage:
#   GITHUB_USERNAME=... GITHUB_TOKEN=... ./phase1_fetch.sh [weekX.csv] [results.csv] [--interact] [--row N]
#
#   --interact  stop at the first failure (also INTERACT=1)
#
# Exit codes: 0 all ok, 1 some students failed (phase 2 still runs),
#             2 aborted before fetching anything.
#
# Required env: GITHUB_USERNAME, GITHUB_TOKEN, SLACK_WEBHOOK_URL (for slack.py)
# Optional env: WORK_ROOT FETCH_CSV ORIGINAL_TEXT_GB INTERACT STUDENT_VENV_EXTRA_PKGS
set -euo pipefail
# shellcheck source=eval_common.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/eval_common.sh"
cd "$SCRIPT_DIR"

parse_args "$@"
init_config
require_github_creds
echo "[phase 1] CSV=${CSV_IN}  WORK_ROOT=${WORK_ROOT}  interact=${INTERACT}"
setup_course_venv

# ---------------------------------------------------------------------------
# Format validation (runs once over all rows before any fetching)
# ---------------------------------------------------------------------------

# Validate GitHub path + HuggingFace repo naming against roll / week / target.
# Tree (exact names, 2-digit Week/Submission):
#   CS6013/<roll_number>/<Week01..Week08 | Midsem | midsem>/Compression_<target>/SubmissionNN/
#     compress.py, decompress.py, pyproject.toml, README.md
#     compression/, decompression/
# HF repo: <roll>-<WeekNN|Midsem|midsem>-Compression<target>-SubmissionNN (same week as GitHub)
# Prints a human-readable report to stdout.
# If FORMAT_INVALID_FILE is set, writes one line per invalid row to it:
#   <row index (0-based, same order as args)>\t<reasons joined with "; ">
# Exit: 0 all valid, 1 some invalid, 3 none valid, 2 internal error.
validate_submission_formats() {
  "$PYTHON" - "$@" <<'PY'
import json
import os
import re
import sys

WEEK_RULE = "Week01–Week08 (two digits), Midsem/midsem or Final/final"
WEEK_PH = "<WeekNN|Midsem|Final>"

# Host/scheme only; path names below are case-sensitive to match the course tree.
gh_re = re.compile(
    r"^https?://github\.com/([^/]+)/(CS6013)(?:\.git)?/tree/([^/]+)/(.+)$",
    re.IGNORECASE,
)
# CS6013/<roll_number>/<week>/Compression_<target>/SubmissionNN  (week checked separately)
path_re = re.compile(
    r"^([^/]+)/([^/]+)/(Compression_[^/]+)/(Submission\d{2})/?$"
)
hf_re = re.compile(
    r"^https?://huggingface\.co/([^/]+)/([^/]+)/?$",
    re.IGNORECASE,
)
# <roll>-<week>-Compression<target>-SubmissionNN  (optional hyphen: Compression40 or Compression-40)
hf_name_re = re.compile(
    r"^(.+)-([^-]+)-Compression-?(\d+)-(Submission\d{2})$"
)

def norm_week(s):
    s = (s or "").strip()
    if re.fullmatch(r"Week0[1-8]", s):
        return s
    if s in ("Midsem", "midsem"):
        return "Midsem"
    if s in ("Final", "final"):
        return "Final"
    return None

def norm_target(raw: str) -> str:
    # CSV "40%" / "40" → GitHub Compression_40; HF Compression40 or Compression-40.
    m = re.search(r"(\d+)", (raw or "").strip())
    return m.group(1) if m else ""

def expected_tree(roll: str, comp: str) -> str:
    r = roll or "<roll_number>"
    return (
        f"CS6013/{r}/{WEEK_PH}/{comp}/SubmissionNN/\n"
        "    compress.py\n"
        "    decompress.py\n"
        "    pyproject.toml\n"
        "    README.md\n"
        "    compression/\n"
        "    decompression/"
    )

def norm_submission(s):
    if not s:
        return None
    m = re.fullmatch(r"Submission(\d{2})", s)
    return f"Submission{m.group(1)}" if m else None

errors: list[str] = []
invalid: list[tuple[int, str]] = []
ok = 0

for idx, raw in enumerate(sys.argv[1:]):
    row = json.loads(raw)
    roll = (row.get("roll") or "").strip()
    name = (row.get("name") or "").strip() or "(no name)"
    target = norm_target(row.get("compression_target", ""))
    gh = (row.get("github_url") or "").strip().rstrip("/")
    hf = (row.get("huggingface_url") or "").strip().rstrip("/")
    label = f"{name} ({roll})"
    row_errs: list[str] = []

    if not roll:
        row_errs.append("missing Roll no.")
    if not target:
        row_errs.append(f"unparseable Compression Target {row.get('compression_target')!r}")

    expect_comp = f"Compression_{target}" if target else "Compression_<compression_target>"
    expect_hf_name = (
        f"{roll or '<roll_number>'}-{WEEK_PH}-Compression{target}-SubmissionNN"
        if target
        else f"{roll or '<roll_number>'}-{WEEK_PH}-Compression<target>-SubmissionNN"
    )
    expect_path = f"{roll or '<roll_number>'}/{WEEK_PH}/{expect_comp}/SubmissionNN"

    gm = gh_re.match(gh)
    subdir = None
    if not gm:
        row_errs.append(
            "GitHub URL must be "
            f"https://github.com/<user>/CS6013/tree/<branch>/{expect_path} "
            f"(got {gh!r})\n      expected tree:\n      {expected_tree(roll, expect_comp)}"
        )
    else:
        repo, subdir = gm.group(2), gm.group(4)
        if repo != "CS6013":
            row_errs.append(f"GitHub repo must be exactly CS6013 (got {repo!r})")

    pm = path_re.match(subdir.strip("/")) if subdir else None
    gh_sub = None
    gh_week = None
    if subdir and not pm:
        row_errs.append(
            "GitHub path must be exactly "
            f"{expect_path} "
            f"(case-sensitive; week is {WEEK_RULE}; Compression_<target>; two-digit SubmissionNN). "
            f"got {subdir!r}"
        )
    elif pm:
        gh_enroll, gh_week_raw, gh_comp, gh_sub = pm.groups()
        if roll and gh_enroll.lower() != roll.lower():
            row_errs.append(f"GitHub <roll_number> {gh_enroll!r} != CSV roll {roll!r}")
        gh_week = norm_week(gh_week_raw)
        if not gh_week:
            row_errs.append(f"GitHub week folder {gh_week_raw!r} is not {WEEK_RULE}")
        if target and gh_comp != expect_comp:
            row_errs.append(
                f"GitHub folder {gh_comp!r} != expected {expect_comp!r} "
                "(must be Compression_<compression_target>)"
            )

    hm = hf_re.match(hf)
    hf_repo = hm.group(2) if hm else None
    hf_sub = None
    hf_week = None
    if not hm:
        row_errs.append(
            "HuggingFace URL must be "
            f"https://huggingface.co/<user>/{expect_hf_name} (got {hf!r})"
        )

    hm_name = hf_name_re.fullmatch(hf_repo) if hf_repo else None
    if hf_repo and not hm_name:
        row_errs.append(
            f"HuggingFace repo name must be {expect_hf_name} "
            f"(got {hf_repo!r}; Compression40 or Compression-40 are valid, not Compression_40; "
            f"week is {WEEK_RULE}; SubmissionNN is two digits)"
        )
    elif hm_name:
        hf_enroll, hf_week_raw, hf_tgt, hf_sub = hm_name.groups()
        if roll and hf_enroll.lower() != roll.lower():
            row_errs.append(f"HF <roll_number> {hf_enroll!r} != CSV roll {roll!r}")
        hf_week = norm_week(hf_week_raw)
        if not hf_week:
            row_errs.append(f"HF week {hf_week_raw!r} is not {WEEK_RULE}")
        if target and hf_tgt != target:
            row_errs.append(f"HF Compression target {hf_tgt!r} != expected {target!r}")

    if gh_week and hf_week and gh_week != hf_week:
        row_errs.append(f"GitHub week {gh_week} != HuggingFace week {hf_week} (weeks must match)")

    gh_sub_n, hf_sub_n = norm_submission(gh_sub), norm_submission(hf_sub)
    if gh_sub_n and hf_sub_n and gh_sub_n != hf_sub_n:
        row_errs.append(
            f"GitHub {gh_sub_n} != HuggingFace {hf_sub_n} (submission numbers must match)"
        )

    if row_errs:
        errors.append(f"• {label}")
        errors.extend(f"    - {e}" for e in row_errs)
        # One-line reason for the fetch CSV / phase1.json (no tabs/newlines).
        invalid.append((idx, "; ".join(re.sub(r"\s+", " ", e).strip() for e in row_errs)))
    else:
        ok += 1

inv_path = os.environ.get("FORMAT_INVALID_FILE")
if inv_path:
    with open(inv_path, "w", encoding="utf-8") as f:
        for idx, reason in invalid:
            f.write(f"{idx}\t{reason}\n")

total = ok + len(invalid)
print(f"Format check: {ok}/{total} submissions valid")
if errors:
    print("Failures:")
    print("\n".join(errors))
    raise SystemExit(3 if ok == 0 else 1)
print(
    f"All submissions match CS6013/<roll_number>/{WEEK_PH}/Compression_<target>/SubmissionNN "
    f"and HuggingFace <roll>-{WEEK_PH}-Compression<target>-SubmissionNN "
    f"(week: {WEEK_RULE}; Compression40 or Compression-40)."
)
PY
}

# ---------------------------------------------------------------------------
# Cloning
# ---------------------------------------------------------------------------

# Inject GITHUB_USERNAME / GITHUB_TOKEN into an https://github.com/... clone URL.
authenticated_clone_url() {
  "$PYTHON" - "$1" "$GITHUB_USERNAME" "$GITHUB_TOKEN" <<'PY'
import sys
from urllib.parse import quote, urlparse

url, user, token = sys.argv[1], sys.argv[2], sys.argv[3]
parsed = urlparse(url)
if parsed.scheme not in ("http", "https"):
    raise SystemExit(f"Unsupported clone URL scheme: {url}")
netloc = f"{quote(user, safe='')}:{quote(token, safe='')}@{parsed.hostname}"
if parsed.port:
    netloc = f"{netloc}:{parsed.port}"
print(parsed._replace(netloc=netloc).geturl())
PY
}

# Sparse-clone only the submission folder into dest; print that folder's path.
# Only call when dest does not exist. On failure, removes the partial dest.
clone_submission() {
  local github_url="$1"
  local dest="$2"
  local clone_url branch subdir auth_url err_file rc
  local -a gh_parts

  if [[ -e "$dest" ]]; then
    echo "Refusing to clone over existing path: ${dest}" >&2
    return 1
  fi
  if ! mapfile -t gh_parts < <(parse_github "$github_url") || [[ ${#gh_parts[@]} -ne 3 ]]; then
    echo "Failed to parse GitHub URL: ${github_url}" >&2
    return 1
  fi
  clone_url="${gh_parts[0]}"
  branch="${gh_parts[1]}"
  subdir="${gh_parts[2]}"

  if ! auth_url="$(authenticated_clone_url "$clone_url")"; then
    echo "Failed to build authenticated clone URL" >&2
    return 1
  fi

  mkdir -p "$(dirname "$dest")"
  err_file="$(mktemp)"

  echo "Sparse-cloning ${clone_url} branch=${branch} folder=${subdir}" >&2
  # --no-checkout + cone sparse-checkout: only blobs under subdir are fetched.
  rc=0
  GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 --filter=blob:none --sparse --no-checkout \
    --branch "$branch" "$auth_url" "$dest" >"$err_file" 2>&1 || rc=$?
  if [[ $rc -ne 0 ]]; then
    echo "git clone failed (exit ${rc}) for ${clone_url} (branch=${branch}): $(tr '\n' ' ' <"$err_file" | tail -c 1500)" >&2
    rm -rf "$dest"; rm -f "$err_file"
    return 1
  fi
  git -C "$dest" sparse-checkout set --cone "$subdir" >"$err_file" 2>&1 || rc=$?
  if [[ $rc -ne 0 ]]; then
    echo "git sparse-checkout set '${subdir}' failed (exit ${rc}): $(tr '\n' ' ' <"$err_file" | tail -c 1500)" >&2
    rm -rf "$dest"; rm -f "$err_file"
    return 1
  fi
  if [[ ! -d "${dest}/${subdir}" ]]; then
    # Some git versions set patterns but still need an explicit checkout.
    git -C "$dest" checkout "$branch" >"$err_file" 2>&1 || rc=$?
    if [[ $rc -ne 0 ]]; then
      echo "git checkout after sparse-checkout failed (exit ${rc}): $(tr '\n' ' ' <"$err_file" | tail -c 1500)" >&2
      rm -rf "$dest"; rm -f "$err_file"
      return 1
    fi
  fi
  if [[ ! -d "${dest}/${subdir}" ]]; then
    echo "sparse-checkout succeeded but path missing: ${dest}/${subdir} (check GitHub URL subdir)" >&2
    rm -rf "$dest"; rm -f "$err_file"
    return 1
  fi
  # Don't leave the token in .git/config.
  git -C "$dest" remote set-url origin "$clone_url" >/dev/null 2>&1 || true
  rm -f "$err_file"
  printf '%s\n' "${dest}/${subdir}"
}

# Resolve submission dir from an existing sparse clone (URL subdir only).
resolve_existing_submission_dir() {
  local repo_dir="$1"
  local github_url="$2"
  local -a gh_parts
  [[ -d "$repo_dir" ]] || return 1
  mapfile -t gh_parts < <(parse_github "$github_url")
  [[ ${#gh_parts[@]} -eq 3 ]] || return 1
  if [[ -d "${repo_dir}/${gh_parts[2]}" ]]; then
    printf '%s\n' "${repo_dir}/${gh_parts[2]}"
    return 0
  fi
  return 1
}

# Remove everything phase 1 (and a later phase 2) produced for one submission.
discard_student_artifacts() {
  local work="$1"
  rm -rf "${work}/code" "${work}/repo" "${work}/compressed_model" "${work}/decompressed_model" "${work}/phase1.json"
}

# ---------------------------------------------------------------------------
# Per-student fetch (steps 1–3)
# ---------------------------------------------------------------------------

# Uses the globals from set_student_context. On success sets SUBMISSION_DIR,
# LAST_TEXT_GB and LAST_SIZE_FRAC. On failure sets LAST_FAILED_STEP / REASON.
fetch_one() {
  local submission_dir="" hf_id="" step_err="" measure_json req
  local -a missing_layout=()

  SUBMISSION_DIR=""
  LAST_TEXT_GB=""
  LAST_SIZE_FRAC=""
  LAST_FAILED_STEP=""
  LAST_FAILURE_REASON=""

  # ---------- 1) Clone, then flatten the submission folder into code_dir ----------
  # The sparse clone keeps the course tree (repo/<roll>/<week>/Compression_T/SubmissionNN);
  # only that last folder matters, so it is moved to <work>/code and the clone is removed.
  if [[ -d "$code_dir" ]]; then
    submission_dir="$code_dir"
    log "[1/2] Reusing existing code at: ${code_dir}"
  else
    if [[ -d "$repo_dir" ]]; then
      # Left over from an interrupted run (or the older nested layout).
      log "[1/2] Found existing clone: ${repo_dir}"
      if ! submission_dir="$(resolve_existing_submission_dir "$repo_dir" "$github_url")"; then
        log "  Existing clone is unusable; removing it and cloning again"
        rm -rf "$repo_dir"
        submission_dir=""
      fi
    fi
    if [[ -z "$submission_dir" ]]; then
      log "[1/2] Sparse-cloning submission folder ..."
      if ! capture_cmd submission_dir step_err clone_submission "$github_url" "$repo_dir"; then
        printf '%s\n' "$step_err" >>"$STEP_LOG"
        fail_at "1_clone" "$(printf '%s' "${step_err:-git clone failed for ${github_url}}" | tail -n 1)"
        return 1
      fi
      printf '%s\n' "$step_err" >>"$STEP_LOG"
      if [[ -z "$submission_dir" || ! -d "$submission_dir" ]]; then
        fail_at "1_clone" "clone reported success but submission dir missing: '${submission_dir}'"
        return 1
      fi
    fi
    if ! mv "$submission_dir" "$code_dir"; then
      fail_at "1_clone" "could not move ${submission_dir} to ${code_dir}"
      return 1
    fi
    rm -rf "$repo_dir"
    submission_dir="$code_dir"
    log "  Code path: ${code_dir}"
  fi

  # Required layout under SubmissionNN/ (course tree).
  for req in compress.py decompress.py pyproject.toml README.md \
    compression/__init__.py decompression/__init__.py; do
    [[ -f "${submission_dir}/${req}" ]] || missing_layout+=("${req}")
  done
  if [[ ${#missing_layout[@]} -gt 0 ]]; then
    # Drop the copy so a re-run fetches again (the student may fix their repo).
    rm -rf "$code_dir"
    fail_at "0_format" "submission layout incomplete; missing: ${missing_layout[*]} (checked ${github_url})"
    return 1
  fi
  log "  Submission layout OK"

  # ---------- 2) Download (skip if checkpoint already on disk) ----------
  if ! capture_cmd hf_id step_err parse_hf_repo_id "$huggingface_url"; then
    fail_at "2_download" "${step_err:-invalid HuggingFace URL: ${huggingface_url}}"
    return 1
  fi
  if [[ -f "${compressed_dir}/.download_complete" ]] && dir_nonempty "$compressed_dir"; then
    log "[2/2] Reusing existing download at: ${compressed_dir}"
  else
    # hf download resumes partial files in --local-dir, so a failed earlier
    # attempt is continued rather than restarted.
    log "[2/2] Downloading HuggingFace model ${hf_id} ..."
    mkdir -p "$compressed_dir"
    if ! run_logged "$HF_CLI" download "$hf_id" --local-dir "$compressed_dir"; then
      fail_at "2_download" "hf download failed for ${hf_id} (see ${STEP_LOG})"
      return 1
    fi
    touch "${compressed_dir}/.download_complete"
  fi

  # Measure compressed text size vs original text tower (before zeroing visual).
  log "[2/2] Measuring compressed checkpoint text size ..."
  if ! measure_json="$("$PYTHON" "${SCRIPT_DIR}/measure_checkpoint_bits.py" --json "$compressed_dir" 2>>"$STEP_LOG")"; then
    fail_at "2_measure" "measure_checkpoint_bits.py failed on ${compressed_dir} (see ${STEP_LOG})"
    return 1
  fi
  if ! LAST_TEXT_GB="$("$PYTHON" -c 'import json,sys; print(json.loads(sys.argv[1])["text_gb"])' "$measure_json" 2>>"$STEP_LOG")"; then
    fail_at "2_measure" "could not read text_gb from measure_checkpoint_bits.py output"
    return 1
  fi
  LAST_SIZE_FRAC="$("$PYTHON" -c 'import sys; print(f"{float(sys.argv[1])/float(sys.argv[2]):.6f}")' "$LAST_TEXT_GB" "$ORIGINAL_TEXT_GB")"
  log "  compressed text=${LAST_TEXT_GB} GB  original text=${ORIGINAL_TEXT_GB} GB  size_frac=${LAST_SIZE_FRAC}"

  # Zero visual weights in the downloaded checkpoint before student decompress.
  if [[ -f "${compressed_dir}/.visual_zero_complete" ]]; then
    log "[2/2] Visual tensors already zeroed"
  else
    log "[2/2] Zeroing visual tensors in-place (${compressed_dir}) ..."
    if ! run_logged "$PYTHON" "${SCRIPT_DIR}/ensure_visual_zero.py" "$compressed_dir"; then
      fail_at "2_visual_zero" "ensure_visual_zero.py failed on ${compressed_dir} (see ${STEP_LOG})"
      return 1
    fi
    touch "${compressed_dir}/.visual_zero_complete"
    # Compressed weights changed — any earlier decompressed output is stale.
    rm -rf "$decompressed_dir"
  fi

  # ---------- 3) Submission .venv (needs internet, so it is built here) ----------
  log "[venv] Building submission .venv from its pyproject.toml (uv sync) ..."
  if ! run_logged env -u VIRTUAL_ENV bash -lc "$(cxx_env_prefix)cd \"${submission_dir}\" && uv sync"; then
    fail_at "3_venv" "uv sync failed in the submission folder (see ${STEP_LOG})"
    return 1
  fi
  if ! student_venv_ok "$submission_dir"; then
    fail_at "3_venv" "uv sync finished but ${submission_dir}/.venv/bin/python is missing"
    return 1
  fi
  if ! fix_cuda13_in_venv "${submission_dir}/.venv"; then
    fail_at "3_venv" "venv has CUDA 13 torch/vLLM that could not be replaced with CUDA 12 builds (see ${STEP_LOG})"
    return 1
  fi
  # Must run after uv sync: uv sync removes packages that are not in the lockfile.
  if ! ensure_student_venv_pkgs "${submission_dir}/.venv"; then
    fail_at "3_venv" "could not install packages missing from the student's .venv: ${STUDENT_VENV_EXTRA_PKGS} (see ${STEP_LOG})"
    return 1
  fi
  log "  venv OK: ${submission_dir}/.venv"

  SUBMISSION_DIR="$submission_dir"
}

# ---------------------------------------------------------------------------
# Fetch snapshot CSV (rewritten every run, one row per student)
# ---------------------------------------------------------------------------

init_fetch_csv() {
  printf '%s\n' \
    "roll,name,email,week,compression_target,submission,github_url,huggingface_url,compressed_text_gb,size_frac,status,error,work_dir,submission_dir,compressed_dir" \
    >"$FETCH_CSV"
}

# append_fetch_row STATUS ERROR TEXT_GB SIZE_FRAC [WORK_DIR] [SUBMISSION_DIR] [COMPRESSED_DIR]
# The path columns are for humans (inspection/debugging); phase 2 reads the
# paths from each submission's phase1.json, not from this snapshot.
append_fetch_row() {
  "$PYTHON" - "$FETCH_CSV" "$roll" "$name" "$email" "$WEEK_LABEL" "$compression_target" "$submission" \
    "$github_url" "$huggingface_url" "$3" "$4" "$1" "$2" "${5:-}" "${6:-}" "${7:-}" <<'PY'
import csv
import sys

with open(sys.argv[1], "a", newline="", encoding="utf-8") as f:
    csv.writer(f, lineterminator="\n").writerow(sys.argv[2:])
PY
}

# With --row: record the status of a row this run does not process, so the
# fetch snapshot still lists every submission.
snapshot_unselected_row() {
  local st
  if already_succeeded; then
    append_fetch_row evaluated "" "" ""
  elif phase1_urls_match "$phase1_json" "$github_url" "$huggingface_url"; then
    st="$(read_phase1_field "$phase1_json" status || true)"
    append_fetch_row "${st:-unknown}" "$(read_phase1_field "$phase1_json" error || true)" \
      "$(read_phase1_field "$phase1_json" compressed_text_gb || true)" \
      "$(read_phase1_field "$phase1_json" size_frac || true)" \
      "$work" \
      "$(read_phase1_field "$phase1_json" submission_dir || true)" \
      "$(read_phase1_field "$phase1_json" compressed_dir || true)"
  else
    append_fetch_row not_fetched "" "" ""
  fi
}

# With --row and ROW_STATUS_FILE set (eval.sh does this): tell the caller how the
# selected submission ended up — ok | fail | evaluated.
note_row_status() {
  if [[ -n "${ONLY_ROW:-}" && -n "${ROW_STATUS_FILE:-}" ]]; then
    printf '%s\n' "$1" >"$ROW_STATUS_FILE"
  fi
  return 0
}

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

load_submissions
echo "[phase 1] label=${RUN_LABEL}  results=${RESULTS_CSV}  fetch snapshot=${FETCH_CSV}"
echo

echo "[0/2] Validating GitHub path + HuggingFace naming (Week01–Week08, Midsem or Final) ..."
FORMAT_INVALID_FILE="$(mktemp)"
export FORMAT_INVALID_FILE
set +e
FORMAT_REPORT="$(validate_submission_formats "${SUBMISSIONS[@]}" 2>&1)"
FORMAT_RC=$?
set -e
printf '%s\n' "$FORMAT_REPORT"
FORMAT_ROSTER="$(format_students_roster "${SUBMISSIONS[@]}")"

# Row index → one-line reason, for rows that failed the format check.
declare -A FORMAT_INVALID=()
if [[ -s "$FORMAT_INVALID_FILE" ]]; then
  while IFS=$'\t' read -r fidx freason; do
    [[ -n "$fidx" ]] && FORMAT_INVALID["$fidx"]="$freason"
  done <"$FORMAT_INVALID_FILE"
fi
rm -f "$FORMAT_INVALID_FILE"
unset FORMAT_INVALID_FILE

format_abort() {
  echo "[FAIL] step=0_format: $1 — aborting." >&2
  slack_send "🚫 Format check failed for ${CSV_IN} (${RUN_LABEL}) — aborting (nothing fetched): $1"$'\n'"Students:"$'\n'"${FORMAT_ROSTER}"$'\n'"\`\`\`"$'\n'"${FORMAT_REPORT}"$'\n'"\`\`\`"
  exit 2
}

case "$FORMAT_RC" in
  0)
    [[ -z "${ONLY_ROW:-}" || "$ONLY_ROW" == "1" ]] && slack_send "✅ Format check successful for ${CSV_IN} (${RUN_LABEL}, ${#SUBMISSIONS[@]} submissions) — starting phase 1 (fetch)."$'\n'"Students:"$'\n'"${FORMAT_ROSTER}"$'\n'"\`\`\`"$'\n'"${FORMAT_REPORT}"$'\n'"\`\`\`" || true
    ;;
  1)
    if [[ ${#FORMAT_INVALID[@]} -eq 0 ]]; then
      format_abort "checker reported failures but produced no per-row list (internal error)"
    fi
    if [[ "$INTERACT" -eq 1 ]]; then
      format_abort "naming/folder-structure check failed (interact mode)"
    fi
    FORMAT_VALID_COUNT=$(( ${#SUBMISSIONS[@]} - ${#FORMAT_INVALID[@]} ))
    echo "[WARN] step=0_format: ${#FORMAT_INVALID[@]} submission(s) failed the format check;" \
      "recording them as failed and continuing with ${FORMAT_VALID_COUNT} valid submission(s)." >&2
    [[ -z "${ONLY_ROW:-}" || "$ONLY_ROW" == "1" ]] && slack_send "⚠️ Format check for ${CSV_IN} (${RUN_LABEL}): ${#FORMAT_INVALID[@]} invalid, ${FORMAT_VALID_COUNT} valid — continuing phase 1 (fetch) with the valid ones."$'\n'"Students:"$'\n'"${FORMAT_ROSTER}"$'\n'"\`\`\`"$'\n'"${FORMAT_REPORT}"$'\n'"\`\`\`" || true
    ;;
  3)
    format_abort "no submission passed the naming/folder-structure check"
    ;;
  *)
    format_abort "format checker exited with code ${FORMAT_RC}"
    ;;
esac
echo

init_fetch_csv
OK_COUNT=0
SKIPPED_COUNT=0
EVALUATED_COUNT=0
FAILED_COUNT=0
FORMAT_FAILED_COUNT=0
FAILED_LINES=()

row_idx=-1
for entry in "${SUBMISSIONS[@]}"; do
  row_idx=$((row_idx + 1))
  set_student_context "$entry"
  STEP_LOG="$fetch_log"

  if ! row_selected "$row_idx"; then
    snapshot_unselected_row
    continue
  fi

  if already_succeeded; then
    echo "Skipping ${sub_label} (${name}) — already evaluated (status=ok in ${RESULTS_CSV})"
    append_fetch_row evaluated "" "" ""
    EVALUATED_COUNT=$((EVALUATED_COUNT + 1))
    note_row_status evaluated
    continue
  fi

  # Rows that failed the up-front format check: record as failed, don't fetch.
  if [[ -n "${FORMAT_INVALID[$row_idx]+x}" ]]; then
    err="step=0_format: ${FORMAT_INVALID[$row_idx]}"
    mkdir -p "$work"
    write_phase1_state "$phase1_json" \
      status=fail \
      roll="$roll" \
      week="$WEEK_LABEL" \
      compression_target="$compression_target" \
      submission="$submission" \
      github_url="$github_url" \
      huggingface_url="$huggingface_url" \
      failed_step="0_format" \
      error="$err" \
      size_frac=""
    append_fetch_row fail "$err" "" "" "$work"
    FAILED_COUNT=$((FAILED_COUNT + 1))
    FORMAT_FAILED_COUNT=$((FORMAT_FAILED_COUNT + 1))
    FAILED_LINES+=("• ${name} (${sub_label}): ${err}")
    echo "Skipping ${sub_label} (${name}) — failed format check; recorded as fail"
    note_row_status fail
    continue
  fi

  # Already fetched *and* its .venv is built (CUDA 12, extra packages present)
  # → nothing to do. (Submissions fetched before venvs moved to phase 1 fall
  # through: fetch_one reuses the code and download and only builds the venv.)
  if phase1_ok_for "$phase1_json" "$github_url" "$huggingface_url" \
    && student_venv_ok "$(read_phase1_field "$phase1_json" submission_dir || true)" \
    && fix_cuda13_in_venv "$(read_phase1_field "$phase1_json" submission_dir || true)/.venv" \
    && ensure_student_venv_pkgs "$(read_phase1_field "$phase1_json" submission_dir || true)/.venv"; then
    echo "Skipping ${sub_label} (${name}) — already fetched (${phase1_json})"
    append_fetch_row ok "" \
      "$(read_phase1_field "$phase1_json" compressed_text_gb || true)" \
      "$(read_phase1_field "$phase1_json" size_frac || true)" \
      "$work" \
      "$(read_phase1_field "$phase1_json" submission_dir || true)" \
      "$(read_phase1_field "$phase1_json" compressed_dir || true)"
    SKIPPED_COUNT=$((SKIPPED_COUNT + 1))
    note_row_status ok
    continue
  fi

  if [[ -f "$phase1_json" ]] && ! phase1_urls_match "$phase1_json" "$github_url" "$huggingface_url"; then
    echo "URLs for ${sub_label} changed since the last fetch; discarding old artifacts under ${work}"
    discard_student_artifacts "$work"
  fi

  mkdir -p "$work"
  : >"$fetch_log"
  {
    echo "======== $(date -Is) phase 1 start ========"
    echo "roll=${roll} name=${name} week=${WEEK_LABEL} target=${compression_target} submission=${submission}"
    echo "github=${github_url}"
    echo "huggingface=${huggingface_url}"
  } >>"$fetch_log"

  echo "============================================================"
  echo "Fetching: ${name} (${sub_label})"
  echo "  GitHub : ${github_url}"
  echo "  HF     : ${huggingface_url}"
  echo "  Workdir: ${work}"
  echo "============================================================"

  set +e
  fetch_one
  rc=$?
  set -e

  if [[ $rc -eq 0 ]]; then
    write_phase1_state "$phase1_json" \
      status=ok \
      roll="$roll" \
      week="$WEEK_LABEL" \
      compression_target="$compression_target" \
      submission="$submission" \
      github_url="$github_url" \
      huggingface_url="$huggingface_url" \
      submission_dir="$SUBMISSION_DIR" \
      compressed_dir="$compressed_dir" \
      compressed_text_gb="$LAST_TEXT_GB" \
      size_frac="$LAST_SIZE_FRAC" \
      venv_python="${SUBMISSION_DIR}/.venv/bin/python"
    append_fetch_row ok "" "$LAST_TEXT_GB" "$LAST_SIZE_FRAC" "$work" "$SUBMISSION_DIR" "$compressed_dir"
    OK_COUNT=$((OK_COUNT + 1))
    echo "Fetched ${sub_label} → size_frac=${LAST_SIZE_FRAC}"
    note_row_status ok
    echo
    continue
  fi

  err="step=${LAST_FAILED_STEP:-unknown}: ${LAST_FAILURE_REASON:-see ${fetch_log}}"
  write_phase1_state "$phase1_json" \
    status=fail \
    roll="$roll" \
    week="$WEEK_LABEL" \
    compression_target="$compression_target" \
    submission="$submission" \
    github_url="$github_url" \
    huggingface_url="$huggingface_url" \
    failed_step="${LAST_FAILED_STEP:-unknown}" \
    error="$err" \
    size_frac="$LAST_SIZE_FRAC"
  append_fetch_row fail "$err" "$LAST_TEXT_GB" "$LAST_SIZE_FRAC" "$work"
  FAILED_COUNT=$((FAILED_COUNT + 1))
  FAILED_LINES+=("• ${name} (${sub_label}): ${err}")
  slack_send "❌ ${name} (${sub_label}) | phase 1 fetch | step=${LAST_FAILED_STEP:-unknown}"$'\n'"${LAST_FAILURE_REASON:-see ${fetch_log}}"
  echo "Recorded ${sub_label} → fetch failed (${err})"
  note_row_status fail

  if [[ "$INTERACT" -eq 1 ]]; then
    echo "[interact] Stopping at first failure. Partial artifacts kept under ${work}."
    echo "Re-run: ./phase1_fetch.sh ${CSV_IN} ${RESULTS_CSV} --interact"
    exit 1
  fi
  echo
done

SUMMARY="Phase 1 (${CSV_IN}, ${RUN_LABEL}) fetch: ok=${OK_COUNT} already_fetched=${SKIPPED_COUNT} already_evaluated=${EVALUATED_COUNT} fail=${FAILED_COUNT} (format=${FORMAT_FAILED_COUNT})"
echo "$SUMMARY"
echo "Snapshot → ${FETCH_CSV}"
SLACK_SUMMARY="📦 ${SUMMARY}"
if [[ ${#FAILED_LINES[@]} -gt 0 ]]; then
  SLACK_SUMMARY+=$'\n'"$(printf '%s\n' "${FAILED_LINES[@]}")"
fi
slack_send "$SLACK_SUMMARY"

if [[ "$FAILED_COUNT" -gt 0 ]]; then
  exit 1
fi