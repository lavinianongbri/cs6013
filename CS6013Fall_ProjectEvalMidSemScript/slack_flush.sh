#!/usr/bin/env bash
# Send every queued Slack message in logs/slack_outbox, oldest first.
# Needs internet, so run it on the login node. eval.sh calls it after each GPU
# job and at the end; you can also run it by hand at any time: ./slack_flush.sh
set -uo pipefail
shopt -s nullglob

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUTBOX="${SLACK_OUTBOX:-${DIR}/logs/slack_outbox}"
PY="${DIR}/.venv/bin/python"
[[ -x "$PY" ]] || PY="python3"

[[ -d "$OUTBOX" ]] || exit 0
if [[ -z "${SLACK_WEBHOOK_URL:-}" ]]; then
  echo "[slack] SLACK_WEBHOOK_URL is not set; queued messages kept in ${OUTBOX}." >&2
  exit 0
fi

# Only one sender at a time, so no message is ever posted twice.
if command -v flock >/dev/null 2>&1; then
  exec 7>"${OUTBOX}/.flush.lock"
  flock -n 7 || exit 0
fi

sent=0
for f in "$OUTBOX"/*.msg; do
  if timeout 60 "$PY" "${DIR}/slack.py" - <"$f" >/dev/null 2>&1; then
    rm -f "$f"
    sent=$((sent + 1))
  else
    left=("$OUTBOX"/*.msg)
    echo "[slack] Sending failed; ${#left[@]} message(s) kept in ${OUTBOX} for the next try." >&2
    exit 1
  fi
done
(( sent > 0 )) && echo "[slack] Sent ${sent} queued message(s)."
exit 0