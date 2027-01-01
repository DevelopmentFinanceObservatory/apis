#!/usr/bin/env bash
# Starts a Cloud Run job execution, or waits for one by name. The newest execution may be another
# run's, since a scheduled run of the same job can start meanwhile.
#
#   cloud_run_job.sh start JOB [ARGS]  prints the execution's name. ARGS are comma-separated.
#   cloud_run_job.sh wait NAME         prints the task's exit code, 0 on success.
#
# `wait` exits 0 for any code it could read, so the caller must compare the printed code. It
# fails, printing nothing, on an empty NAME, a timeout, or a failed execution without a non-zero
# exit code, as after a cancellation. Messages go to stderr.
#
# Env: REGION and PROJECT_ID (required), WAIT_SECONDS (default 2100, which outlasts the search
# catalogue job's 1800-second task timeout) and POLL_SECONDS (default 5).

set -euo pipefail

: "${REGION:?REGION is required}"
: "${PROJECT_ID:?PROJECT_ID is required}"
WAIT_SECONDS="${WAIT_SECONDS:-2100}"
POLL_SECONDS="${POLL_SECONDS:-5}"

fail() {
  echo "::warning::$1" >&2
  exit 1
}

start() {
  local job="$1" name
  shift
  name="$(gcloud run jobs execute "$job" \
    --region="$REGION" \
    --project="$PROJECT_ID" \
    --async \
    ${1:+"--args=$1"} \
    --format='value(metadata.name)')" || name=""
  [ -n "$name" ] || fail "No execution of '$job'${1:+ with args $1} started."
  echo "$name"
}

wait_for() {
  local name="$1" deadline=$((SECONDS + WAIT_SECONDS)) status completed succeeded code
  [ -n "$name" ] || fail "There is no execution to wait for."
  while true; do
    # A failed read counts as unfinished, so the next poll reads again.
    status="$(gcloud run jobs executions describe "$name" \
      --region="$REGION" \
      --project="$PROJECT_ID" \
      --format='csv[no-heading](status.completionTime,status.succeededCount)')" || status=""
    IFS=, read -r completed succeeded <<<"$status"
    [ -z "$completed" ] || break
    [ "$SECONDS" -lt "$deadline" ] || fail "Execution $name did not finish in $WAIT_SECONDS seconds."
    sleep "$POLL_SECONDS"
  done
  if [ "$succeeded" = 1 ]; then
    echo 0
    return
  fi
  code="$(gcloud run jobs executions tasks list \
    --execution="$name" \
    --region="$REGION" \
    --project="$PROJECT_ID" \
    --format='value(status.lastAttemptResult.exitCode)')" || code=""
  [[ "$code" =~ ^[1-9][0-9]*$ ]] || fail "Execution $name failed and its task has no exit code."
  echo "$code"
}

case "${1:-} $#" in
  "start 2" | "start 3") start "${@:2}" ;;
  "wait 2") wait_for "$2" ;;
  *)
    echo "usage: cloud_run_job.sh start JOB [ARGS] | wait NAME" >&2
    exit 2
    ;;
esac
