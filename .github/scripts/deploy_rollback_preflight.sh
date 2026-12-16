#!/usr/bin/env bash
# Runs the floor rollback preflight (dfo_apis.stores.database.rollback_preflight)
# on the image the apis service serves, as an execution of the datasets
# migration job, which logs in as the migrator. The step points the job at
# that image first, so the checks and the floor constants are those of the
# deployed release, whichever image an earlier failed run left on the job.
# The preflight refuses unless its own FLOOR_COMMIT is FLOOR.
#
# A refusal, an unreadable store, and an image without the preflight module
# each fail with their own `::error::`, told apart by the task's exit status.
# When RESTORE_IMAGE is set, a passing preflight points the job back at it.
#
# Env:
#   SERVICE        Cloud Run service name (vars.SERVICE_APIS) -- required
#   JOB            the datasets migration job (vars.JOB_DATASETS_MIGRATE) -- required
#   REGION         Cloud Run region (vars.REGION) -- required
#   PROJECT_ID     GCP project id (vars.PROJECT_ID) -- required
#   FLOOR          the floor commit the rollback deploys -- required
#   SERVING_IMAGE  the serving image an earlier run of this script read --
#                  optional, read from the service when unset
#   RESTORE_IMAGE  the image to point the job back at after a pass -- optional
#   GITHUB_OUTPUT  the step's output file -- required
#
# Writes `serving=<image>` to GITHUB_OUTPUT.

set -euo pipefail

# The preflight's exit statuses (REFUSED_EXIT and UNCHECKED_EXIT).
REFUSED_EXIT=3
UNCHECKED_EXIT=4
MIGRATE_ARGS=-m,dfo_apis.stores.database.migrate,up

: "${SERVICE:?SERVICE is required}"
: "${JOB:?JOB is required}"
: "${REGION:?REGION is required}"
: "${PROJECT_ID:?PROJECT_ID is required}"
: "${FLOOR:?FLOOR is required}"
: "${GITHUB_OUTPUT:?GITHUB_OUTPUT is required}"

serving="${SERVING_IMAGE:-}"
if [ -z "$serving" ]; then
  serving="$("$(dirname "$0")/serving_image.sh")"
fi
echo "serving=$serving" >>"$GITHUB_OUTPUT"

point() {
  gcloud run jobs update "$JOB" \
    --image="$1" \
    --args="$MIGRATE_ARGS" \
    --region="$REGION" \
    --project="$PROJECT_ID" \
    --quiet
}

point "$serving"
if gcloud run jobs execute "$JOB" \
  --region="$REGION" \
  --project="$PROJECT_ID" \
  --wait \
  --args="-m,dfo_apis.stores.database.rollback_preflight,--floor,$FLOOR"; then
  if [ -n "${RESTORE_IMAGE:-}" ]; then
    point "$RESTORE_IMAGE"
  fi
  echo "The floor preflight on ${serving##*/} passed."
  exit 0
fi

execution="$(gcloud run jobs executions list \
  --job="$JOB" \
  --region="$REGION" \
  --project="$PROJECT_ID" \
  --limit=1 \
  --format='value(metadata.name)')" || execution=""
code=""
if [ -n "$execution" ]; then
  code="$(gcloud run jobs executions tasks list \
    --execution="$execution" \
    --region="$REGION" \
    --project="$PROJECT_ID" \
    --format='value(status.lastAttemptResult.exitCode)')" || code=""
fi
case "$code" in
  "$REFUSED_EXIT")
    echo "::error::The floor preflight refused the rollback: its datasets_rollback_refused lines in execution $execution name each state the floor cannot take back. See deploy/README.md."
    ;;
  "$UNCHECKED_EXIT")
    echo "::error::The floor preflight could not run its checks: its datasets_rollback_preflight line in execution $execution names the error."
    ;;
  *)
    echo "::error::The floor preflight did not run on the serving image ${serving##*/} (execution '${execution:-unknown}', exit status '${code:-unknown}'). An image without dfo_apis.stores.database.rollback_preflight exits 1; deploy a release that carries it before a floor rollback."
    ;;
esac
exit 1
