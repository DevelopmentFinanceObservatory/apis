#!/usr/bin/env bash
# Points each scheduled job in JOBS at the image the apis service serves. A job writes only its
# image's format root, so a job on any other image leaves what the serving image reads
# unrefreshed. This repairs a run that stopped part-way.
#
# When traffic splits across revisions with different images, no one image serves, so the script
# warns, leaves every job alone and exits 0.
#
# Env: SERVICE, JOBS (names separated by spaces), REGION and PROJECT_ID, all required.
# ARGS_DIR is optional: one file per job, named after it, with the args it had on the serving image
# (job_args.sh). A job moved back takes them too.
#
# Exits non-zero when the service or a serving revision can't be read and, after trying every job,
# when any could not be read or updated.

set -euo pipefail

: "${SERVICE:?SERVICE is required}"
: "${JOBS:?JOBS is required}"
: "${REGION:?REGION is required}"
: "${PROJECT_ID:?PROJECT_ID is required}"
read -r -a jobs <<<"$JOBS"
[ "${#jobs[@]}" -gt 0 ] || {
  echo "::error::JOBS names no job."
  exit 1
}

# serving_image.sh exits 3 when traffic splits across images.
rc=0
serving="$("$(dirname "$0")/serving_image.sh")" || rc=$?
if [ "$rc" -eq 3 ]; then
  echo "::warning::Traffic on '$SERVICE' is split across revisions running different images, so no one image serves. Leaving jobs ${jobs[*]} as they are."
  exit 0
elif [ "$rc" -ne 0 ]; then
  exit "$rc"
fi

failed=()
for job in "${jobs[@]}"; do
  if ! job_image="$(gcloud run jobs describe "$job" \
    --region="$REGION" \
    --project="$PROJECT_ID" \
    --format='value(spec.template.spec.template.spec.containers[0].image)')"; then
    echo "::error::gcloud run jobs describe failed for job '$job'."
    failed+=("$job")
    continue
  fi

  if [ "$job_image" = "$serving" ]; then
    echo "Job '$job' runs the serving image $serving."
    continue
  fi

  echo "::notice::Job '$job' runs ${job_image:-no image}, not the serving image $serving. Pointing it at the serving image."
  args=()
  if [ -n "${ARGS_DIR:-}" ] && [ -f "$ARGS_DIR/$job" ]; then
    args=(--args="$(<"$ARGS_DIR/$job")")
  fi
  if ! gcloud run jobs update "$job" \
    --image="$serving" \
    ${args[@]+"${args[@]}"} \
    --region="$REGION" \
    --project="$PROJECT_ID" \
    --quiet; then
    echo "::error::gcloud run jobs update failed for job '$job'."
    failed+=("$job")
  fi
done
echo "Checked ${#jobs[@]} scheduled jobs."
if [ "${#failed[@]}" -gt 0 ]; then
  echo "::error::Could not point ${#failed[@]} job(s) at the serving image $serving: ${failed[*]}."
  exit 1
fi
