#!/usr/bin/env bash
# Pauses every enabled Cloud Scheduler job that runs the Cloud Run job JOB,
# then waits until no execution of JOB is running. deploy.yml runs it on a
# floor rollback, after the first preflight and before the build, so no
# scheduled or hand-started maintenance task runs across the migration step or
# the second preflight, and the floor image runs no scheduled task.
#
# A schedule is JOB's when its HTTP target is JOB's `:run` URI. A schedule
# that was already paused stays paused and is not named, so deploy.yml's
# resume step, which runs when the rollback stops before traffic moves, leaves
# alone what Terraform or an operator paused. The wait ends after two
# reads POLL_SECONDS apart both find no running execution, which covers a
# trigger that fired just before its pause.
#
# Env:
#   JOB           the datasets maintenance job (vars.JOB_DATASETS_MAINTENANCE) -- required
#   REGION        Cloud Run and Cloud Scheduler region (vars.REGION) -- required
#   PROJECT_ID    GCP project id (vars.PROJECT_ID) -- required
#   WAIT_SECONDS  how long to wait for running executions (default 3600)
#   POLL_SECONDS  seconds between reads (default 30)
#
# Writes `paused=<names>` to GITHUB_OUTPUT on any exit, naming the schedules
# it paused. Exits non-zero when a read or a pause fails, or when an execution
# still runs after WAIT_SECONDS.

set -euo pipefail

: "${JOB:?JOB is required}"
: "${REGION:?REGION is required}"
: "${PROJECT_ID:?PROJECT_ID is required}"
: "${GITHUB_OUTPUT:?GITHUB_OUTPUT is required}"
wait_seconds="${WAIT_SECONDS:-3600}"
poll_seconds="${POLL_SECONDS:-30}"

paused=""
trap 'echo "paused=${paused# }" >>"$GITHUB_OUTPUT"' EXIT

schedules="$(gcloud scheduler jobs list --location="$REGION" --project="$PROJECT_ID" --format=json |
  python3 -c '
import json, sys
target = "/jobs/" + sys.argv[1] + ":run"
for job in json.load(sys.stdin):
    if job.get("state") == "ENABLED" and job.get("httpTarget", {}).get("uri", "").endswith(target):
        print(job["name"].rsplit("/", 1)[-1])
' "$JOB")"

count=0
for name in $schedules; do
  gcloud scheduler jobs pause "$name" --location="$REGION" --project="$PROJECT_ID" --quiet
  paused="$paused $name"
  count=$((count + 1))
done
echo "Paused $count enabled schedule(s) of $JOB:${paused:- none}"

running() {
  gcloud run jobs executions list --job="$JOB" --region="$REGION" --project="$PROJECT_ID" \
    --limit=100 --format=json |
    python3 -c '
import json, sys
print(" ".join(
    execution["metadata"]["name"]
    for execution in json.load(sys.stdin)
    if not execution.get("status", {}).get("completionTime")
))
'
}

deadline=$((SECONDS + wait_seconds))
idle=0
while true; do
  active="$(running)"
  if [ -z "$active" ]; then
    idle=$((idle + 1))
    if [ "$idle" -ge 2 ]; then
      echo "No execution of $JOB is running."
      exit 0
    fi
  else
    idle=0
    echo "Waiting for running executions of $JOB: $active"
  fi
  if [ "$SECONDS" -ge "$deadline" ]; then
    echo "::error::Executions of $JOB still run after ${wait_seconds}s: $active. Wait for them or cancel them, then dispatch again."
    exit 1
  fi
  sleep "$poll_seconds"
done
