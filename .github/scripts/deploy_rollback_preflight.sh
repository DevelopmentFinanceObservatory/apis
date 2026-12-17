#!/usr/bin/env bash
# Runs the floor rollback preflight (dfo_apis.stores.database.rollback_preflight)
# on the image the apis service serves, as an execution of the datasets
# migration job, which logs in as the migrator. The step points the job at
# that image first, so the checks and the floor constants are those of the
# deployed release, whichever image an earlier failed run left on the job.
# The preflight refuses unless its own FLOOR_COMMIT is FLOOR.
#
# The execution starts with `--async` and is read by the name `execute`
# returns. A refusal, an unreadable store, and an image without the preflight
# module each fail with their own `::error::`, told apart by that execution's
# task exit status.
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
#   WAIT_SECONDS   how long to wait for the execution (default 1800)
#   POLL_SECONDS   seconds between reads (default 10)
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
# `--wait` exits 1 for any failure, and the newest execution may be another
# one, so the execution starts with `--async` and is read by its own name.
execution="$(gcloud run jobs execute "$JOB" \
  --region="$REGION" \
  --project="$PROJECT_ID" \
  --async \
  --args="-m,dfo_apis.stores.database.rollback_preflight,--floor,$FLOOR" \
  --format='value(metadata.name)')" || execution=""
if [ -z "$execution" ]; then
  echo "::error::The floor preflight execution of '$JOB' did not start."
  exit 1
fi
deadline=$((SECONDS + ${WAIT_SECONDS:-1800}))
until [ -n "$(gcloud run jobs executions describe "$execution" \
  --region="$REGION" \
  --project="$PROJECT_ID" \
  --format='value(status.completionTime)')" ]; do
  if [ "$SECONDS" -ge "$deadline" ]; then
    echo "::error::The floor preflight execution $execution did not finish."
    exit 1
  fi
  sleep "${POLL_SECONDS:-10}"
done
succeeded="$(gcloud run jobs executions describe "$execution" \
  --region="$REGION" \
  --project="$PROJECT_ID" \
  --format='value(status.succeededCount)')"
if [ "$succeeded" = 1 ]; then
  if [ -n "${RESTORE_IMAGE:-}" ]; then
    point "$RESTORE_IMAGE"
  fi
  echo "The floor preflight on ${serving##*/} passed (execution $execution)."
  exit 0
fi

code="$(gcloud run jobs executions tasks list \
  --execution="$execution" \
  --region="$REGION" \
  --project="$PROJECT_ID" \
  --format='value(status.lastAttemptResult.exitCode)')" || code=""
case "$code" in
  "$REFUSED_EXIT")
    echo "::error::The floor preflight refused the rollback: its datasets_rollback_refused lines in execution $execution name each state the floor cannot take back. See deploy/README.md."
    ;;
  "$UNCHECKED_EXIT")
    echo "::error::The floor preflight could not run its checks: its datasets_rollback_preflight line in execution $execution names the error."
    ;;
  1)
    echo "::error::The floor preflight did not run on the serving image ${serving##*/} (execution $execution exited 1). An image without dfo_apis.stores.database.rollback_preflight exits 1; deploy a release that carries it before a floor rollback."
    ;;
  *)
    echo "::error::The floor preflight execution $execution failed with exit status '${code:-unknown}'."
    ;;
esac
exit 1
