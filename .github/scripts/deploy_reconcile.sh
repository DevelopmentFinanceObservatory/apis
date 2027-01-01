#!/usr/bin/env bash
# Points each scheduled job in JOBS at the image the apis service serves, when
# it runs another one. A job writes only its own image's format root, and the
# serving revision reads its own image's root, so a scheduled job on any other
# image leaves what the serving image reads unrefreshed. deploy.yml runs this
# right after the decide step, before anything else moves, so a deploy that
# stopped between the traffic move and a job's update, or whose update failed,
# is repaired before this run builds or stops. It runs it again, over the graph
# release and search catalogue jobs, after a failure or a cancellation before
# the traffic move, since those two jobs move to the new image before traffic
# does.
#
# The serving image comes from serving_image.sh: the image of every revision
# that `status.traffic` gives more than 0 percent. Traffic split across
# revisions running different images has no one serving image. The script then
# prints `::warning::`, leaves every job alone and exits 0: traffic moved by
# hand or a deploy mid-rollout, and the deploy moves the jobs after its own
# traffic move.
#
# Env:
#   SERVICE      Cloud Run service name (vars.SERVICE_APIS) -- required
#   JOBS         the scheduled job names, separated by spaces
#                (vars.JOB_ORIGIN_CATALOGUE, vars.JOB_GRAPH_RELEASE,
#                vars.JOB_SEARCH_CATALOGUE) -- required
#   REGION       Cloud Run region (vars.REGION) -- required
#   PROJECT_ID   GCP project id (vars.PROJECT_ID) -- required
#   ARGS_DIR     a directory with one file for each job, named after it, that
#                holds the args the job had on the serving image (job_args.sh).
#                A job moved back takes them too. Optional: a job without a
#                file keeps its args.
#
# Exits non-zero when the service or a serving revision can't be read, and,
# after trying every job, when any job could not be read or updated. Exits 0
# when traffic splits across images.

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

# Every job is tried, so one that cannot be read or updated leaves no later
# job behind; the script fails at the end naming each one that failed.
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
