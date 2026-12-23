#!/usr/bin/env bash
# Decides whether the resolved target commit needs a deploy, by asking whether
# the revision serving the apis service runs that commit's code. Runs inside a
# checkout with full history (deploy.yml's `deploy` job checks that out with
# fetch-depth: 0 before this step), after gcloud is authenticated against the
# GCP project the service lives in.
#
# A revision records its image by digest, and the build pushes an image index
# whose digest differs from the one Cloud Run records, so the serving commit is
# read from the service template, which describes the latest created revision.
# That commit is the serving one only in the state a finished deploy leaves:
# `spec.traffic` sends 100 percent to the latest revision, the latest created
# revision is ready, and no revision carries the `candidate` tag.
# Any other state is unknown (a deploy stopped part-way, a revision that never
# started, or traffic moved by hand), and the target deploys.
#
# In the known state, a target equal to the serving commit, or one whose diff
# from it touches none of the watched paths, needs no deploy, provided every
# job in JOBS runs the serving image. A deploy points the three scheduled
# jobs, and the reference gate and takedown jobs where JOBS names them, at the serving
# revision's image after traffic moves, and the update continues on error, so a run that failed or stopped there leaves the
# service released and a job behind. It points the graph release and search
# catalogue jobs at the new image before traffic moves and back at the serving
# image when it stops before the move, so a run whose runner was lost in
# between leaves them ahead. Each job's image is compared
# with the image of the revision serving (serving_image.sh), and a job on any
# other image makes the target deploy, so a rerun of the same commit reaches
# deploy.yml's reconcile step, which moves the scheduled jobs, and its step
# after traffic, which moves the reference gate and takedown jobs. A serving tag that isn't a commit this checkout knows (a
# placeholder image, or a since-deleted branch) can't be compared, so the
# target deploys.
#
# Env:
#   SERVICE      Cloud Run service name (vars.SERVICE_APIS) -- required
#   REGION       Cloud Run region (vars.REGION) -- required
#   PROJECT_ID   GCP project id (vars.PROJECT_ID) -- required
#   TARGET       the commit deploy.yml resolved as the deploy target --
#                required
#   JOBS         the job names, separated by spaces: the scheduled jobs
#                (vars.JOB_ORIGIN_CATALOGUE, vars.JOB_GRAPH_RELEASE,
#                vars.JOB_SEARCH_CATALOGUE) and, when the environment names
#                them, the reference gate job (vars.JOB_DATASETS_REFERENCE_GATE)
#                and the takedown job (vars.JOB_DATASETS_TAKEDOWN), which the
#                same step moves after traffic -- required
#   FORCE        "true" on workflow_dispatch: deploys whatever the service
#                state, since dispatch exists to force a redeploy of exactly
#                the dispatched commit. Optional, defaults to false.
#
# Writes `deploy=true` or `deploy=false` to $GITHUB_OUTPUT (or stdout, when
# $GITHUB_OUTPUT is unset, so this runs the same way under a test). Traffic
# split across revisions on different images, found when the service looks
# finished, means traffic moved by hand, and the target deploys.
#
# Exits non-zero for these causes only:
#   - `gcloud run services describe` fails, or reports no template image
#   - serving_image.sh fails to read the service or a serving revision, finds
#     no revision taking traffic, or gets JSON that does not parse
#   - `gcloud run jobs describe` fails for a job in JOBS

set -euo pipefail

: "${SERVICE:?SERVICE is required}"
: "${REGION:?REGION is required}"
: "${PROJECT_ID:?PROJECT_ID is required}"
: "${TARGET:?TARGET is required}"
: "${JOBS:?JOBS is required}"
read -r -a jobs <<<"$JOBS"
[ "${#jobs[@]}" -gt 0 ] || {
  echo "::error::JOBS names no job."
  exit 1
}
FORCE="${FORCE:-false}"

described="$(gcloud run services describe "$SERVICE" \
  --region="$REGION" \
  --project="$PROJECT_ID" \
  --format=json)" || {
  echo "::error::gcloud run services describe failed for service '$SERVICE'."
  exit 1
}

# Two fields: the template's image, and `known` or `unknown` for whether the
# service is in the state a finished deploy leaves. A missing image prints as
# `-`.
fields="$(python3 -c '
import json, sys
service = json.loads(sys.argv[1])
spec = service.get("spec") or {}
status = service.get("status") or {}
containers = ((spec.get("template") or {}).get("spec") or {}).get("containers") or [{}]
traffic = spec.get("traffic") or []
follows = any(e.get("latestRevision") and e.get("percent") == 100 for e in traffic)
tagged = any(e.get("tag") == "candidate" for e in traffic)
latest = status.get("latestCreatedRevisionName")
known = follows and not tagged and latest and latest == status.get("latestReadyRevisionName")
print(containers[0].get("image") or "-", "known" if known else "unknown")
' "$described" 2>/dev/null)" || fields=""
read -r image state <<<"${fields:-- unknown}"

if [ "$image" = - ]; then
  echo "::error::gcloud run services describe returned no image for service '$SERVICE'."
  exit 1
fi

live="${image##*:}"
if [ "$FORCE" = true ]; then
  echo "::notice::deploy forced by workflow_dispatch: deploying $TARGET."
  deploy=true
elif [ "$state" = unknown ]; then
  echo "::notice::'$SERVICE' is not in the state a finished deploy leaves (traffic following a ready latest revision, no candidate tag), so the serving commit is unknown. Deploying $TARGET."
  deploy=true
elif [ "$live" = "$TARGET" ]; then
  deploy=false
elif ! git cat-file -e "${live}^{commit}" 2>/dev/null; then
  echo "::warning::the serving image tag '$live' on '$SERVICE' is not a commit this checkout knows, so its inputs can't be compared against target $TARGET. Deploying."
  deploy=true
elif git diff --quiet "$live" "$TARGET" -- \
  src packages contract/identity-v2/definition.schema.json pyproject.toml uv.lock .python-version Dockerfile .dockerignore log-config.json scripts/warm_resolvekit_cache.py \
  .github/workflows/deploy.yml .github/workflows/deploy-dev.yml .github/workflows/deploy-prod.yml \
  .github/workflows/deploy-v2.yml; then
  deploy=false
else
  deploy=true
fi

if [ "$deploy" = false ]; then
  rc=0
  serving="$("$(dirname "$0")/serving_image.sh")" || rc=$?
  if [ "$rc" -eq 3 ]; then
    echo "::notice::traffic on '$SERVICE' is split across revisions running different images, so it was moved by hand. Deploying $TARGET."
    deploy=true
  elif [ "$rc" -ne 0 ]; then
    exit "$rc"
  fi
fi

if [ "$deploy" = false ]; then
  for job in "${jobs[@]}"; do
    job_image="$(gcloud run jobs describe "$job" \
      --region="$REGION" \
      --project="$PROJECT_ID" \
      --format='value(spec.template.spec.template.spec.containers[0].image)')" || {
      echo "::error::gcloud run jobs describe failed for job '$job'."
      exit 1
    }
    if [ "$job_image" != "$serving" ]; then
      echo "::notice::the job '$job' runs ${job_image:-no image}, not the serving image $serving, so no finished deploy has moved it. Deploying $TARGET."
      deploy=true
      break
    fi
  done
fi

echo "target=$TARGET live=$live state=$state deploy=$deploy"

if [ -n "${GITHUB_OUTPUT:-}" ]; then
  echo "deploy=$deploy" >>"$GITHUB_OUTPUT"
else
  echo "deploy=$deploy"
fi
