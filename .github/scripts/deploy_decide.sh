#!/usr/bin/env bash
# Decides whether TARGET needs a deploy, by asking whether the serving revision runs its code. It
# needs a checkout with full history.
#
# A revision records its image by a digest that differs from the pushed index's, so the serving
# commit is read from the service template. That is the serving commit only in the state a
# finished deploy leaves: all traffic on the latest revision, that revision ready, and no
# `candidate` tag. Any other state deploys, as does a serving tag this checkout does not know.
#
# In that state no deploy is needed when the diff touches none of the watched paths and every job
# in JOBS runs the serving image. A job on another image means an earlier run stopped part-way,
# and deploying reaches the steps that move it.
#
# Env:
#   SERVICE, REGION, PROJECT_ID, TARGET -- required
#   JOBS    the scheduled jobs and, when the environment names it, the reference gate job,
#           separated by spaces -- required
#   FORCE   "true" on workflow_dispatch: deploys whatever the service state
#
# Writes `deploy=true` or `deploy=false` to $GITHUB_OUTPUT, or stdout. Exits non-zero only when
# the service, a serving revision or a job cannot be read.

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

# Prints the template's image (`-` when missing), then `known` or `unknown` for whether the
# service is in the state a finished deploy leaves.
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
