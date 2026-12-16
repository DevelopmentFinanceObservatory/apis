#!/usr/bin/env bash
# Checks that each Cloud SQL instance the datasets maintenance job JOB connects
# to is RUNNABLE, and names the state of any that is not. deploy.yml runs it
# before the build on every v2 deploy and every rollback, so a stopped
# database fails the run with its state before a build or a migration job
# tries to connect.
#
# The instances are the values of DATASET_STORE_INSTANCE_CONNECTION_NAME and
# PRESENTATION_STORE_INSTANCE_CONNECTION_NAME (project:region:instance) in
# JOB's template, which `infra` sets.
#
# Env:
#   JOB         the datasets maintenance job (vars.JOB_DATASETS_MAINTENANCE) -- required
#   REGION      Cloud Run region (vars.REGION) -- required
#   PROJECT_ID  GCP project id (vars.PROJECT_ID) -- required
#
# Exits non-zero when JOB names no instance, a read fails, or an instance is
# not RUNNABLE.

set -euo pipefail

: "${JOB:?JOB is required}"
: "${REGION:?REGION is required}"
: "${PROJECT_ID:?PROJECT_ID is required}"

connections="$(gcloud run jobs describe "$JOB" --region="$REGION" --project="$PROJECT_ID" --format=json |
  python3 -c '
import json, sys
names = ("DATASET_STORE_INSTANCE_CONNECTION_NAME", "PRESENTATION_STORE_INSTANCE_CONNECTION_NAME")
found = set()
def walk(node):
    if isinstance(node, dict):
        if node.get("name") in names and node.get("value"):
            found.add(node["value"])
        for value in node.values():
            walk(value)
    elif isinstance(node, list):
        for value in node:
            walk(value)
walk(json.load(sys.stdin))
print(" ".join(sorted(found)))
')"
[ -n "$connections" ] || {
  echo "::error::$JOB sets no DATASET_STORE_INSTANCE_CONNECTION_NAME or PRESENTATION_STORE_INSTANCE_CONNECTION_NAME, so the database state cannot be checked."
  exit 1
}

checked=0
stopped=0
for connection in $connections; do
  IFS=: read -r project _ instance <<<"$connection"
  described="$(gcloud sql instances describe "$instance" --project="$project" \
    --format='value(state,settings.activationPolicy)')"
  read -r state policy <<<"$described"
  checked=$((checked + 1))
  if [ "$state" = RUNNABLE ]; then
    echo "Cloud SQL instance $instance in $project is RUNNABLE."
  else
    echo "::error::Cloud SQL instance $instance in $project is ${state:-unknown} (activation policy ${policy:-unknown}), so no migration or service can connect. Start it before deploying."
    stopped=$((stopped + 1))
  fi
done
[ "$checked" -gt 0 ] || {
  echo "::error::checked no instance."
  exit 1
}
[ "$stopped" -eq 0 ]
