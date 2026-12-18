#!/usr/bin/env bash
# Asks the newer image whether the other image can run beside both stores, with
# `verify-compatible --other-manifest FILE` from each migrate module, run as an
# execution of that store's migration job, which logs in as the migrator.
#
# MODE=forward runs it in the incoming image, CHECKER, against the manifest of
# the image the apis service serves, before either `migrate up`. MODE=rollback
# runs it in the serving image against the manifest of TARGET, the rollback
# target. The other image's manifest comes from its commit through git alone
# (migration_manifests.py), so no code of the other image runs. On a forward
# deploy that commit is the serving image's DFO_BUILD_COMMIT, read from the
# image's config in the registry.
#
# A Cloud Run execution has no stdin and no runner file, so the manifest
# travels in the execution's DFO_OTHER_MANIFEST variable, and the execution
# runs `python -m MODULE verify-compatible --other-manifest-env
# DFO_OTHER_MANIFEST`. The variable is set with gcloud's `^@^` delimiter, since
# the manifest holds commas and never an `@`.
# Each job is pointed at CHECKER first, with its `up` args, so the job and the
# image the check ran in agree. The execution starts with `--async` and is read
# by its own name.
#
# The check's exit status decides: 0 approves, 3 refuses (REFUSED_EXIT), and
# anything else, 4 (UNCHECKED_EXIT) included, means the check could not run.
# A failure prints its class, the execution's name and a `gcloud logging read`
# query an operator can paste to see the execution's JSON lines (`refused`,
# `unchecked`), which name each code; the deploy itself reads no logs. A
# manifest longer than Cloud Run's limit for one environment variable value
# (MAX_MANIFEST_BYTES) is unchecked before its execution starts. Any state it cannot check (split traffic, an unreadable service
# or image, a commit the clone lacks, a manifest that cannot be built) counts
# as unchecked. Nothing proceeds on a check that did not run.
#
# OVERRIDE is the run's typed override_compatibility input. It must be empty or
# the full commit TARGET names; any other value fails at once. Equal to TARGET,
# it turns each refusal and each unchecked store into a warning naming what it
# overrode, and the script exits 0.
#
# Env:
#   MODE              forward or rollback -- required
#   TARGET            the commit this run deploys -- required
#   CHECKER           forward: the incoming image -- required on forward
#   SERVING_IMAGE     rollback: the serving image an earlier run read --
#                     optional, read from the service when unset
#   JOB_DATASETS      the datasets migration job (vars.JOB_DATASETS_MIGRATE) -- required
#   JOB_PRESENTATION  the presentation migration job (vars.JOB_PRESENTATION_MIGRATE) -- required
#   SERVICE           Cloud Run service name (vars.SERVICE_APIS) -- required
#   REGION            Cloud Run region (vars.REGION) -- required
#   PROJECT_ID        GCP project id (vars.PROJECT_ID) -- required
#   OVERRIDE          the override_compatibility input -- optional
#   WAIT_SECONDS      how long to wait for each execution (default 1800)
#   POLL_SECONDS      seconds between reads (default 10)
#   GITHUB_OUTPUT     the step's output file -- required
#
# Writes `serving=<image>` to GITHUB_OUTPUT once the serving image is read.
# Exits 0 when both stores approve or the override covers every failure, 3
# when a store refused, 4 when no store refused and one went unchecked, and 1
# on an override that names another commit or a rollback whose target is the
# serving image's own commit.

set -euo pipefail

REFUSED_EXIT=3
UNCHECKED_EXIT=4
# Cloud Run's limit for one environment variable value, in bytes.
MAX_MANIFEST_BYTES=32768

: "${MODE:?MODE is required}"
: "${TARGET:?TARGET is required}"
: "${JOB_DATASETS:?JOB_DATASETS is required}"
: "${JOB_PRESENTATION:?JOB_PRESENTATION is required}"
: "${SERVICE:?SERVICE is required}"
: "${REGION:?REGION is required}"
: "${PROJECT_ID:?PROJECT_ID is required}"
: "${GITHUB_OUTPUT:?GITHUB_OUTPUT is required}"
OVERRIDE="${OVERRIDE:-}"
here="$(dirname "$0")"

if [ -n "$OVERRIDE" ] && [ "$OVERRIDE" != "$TARGET" ]; then
  echo "::error::override_compatibility does not name the commit this run deploys ($TARGET). Type that full commit to override the compatibility check, or leave it empty."
  exit 1
fi

refused=0
unchecked=0
failures=()
fail() {
  # $1 refused or unchecked, $2 the message.
  if [ "$1" = refused ]; then refused=$((refused + 1)); else unchecked=$((unchecked + 1)); fi
  failures+=("$2")
  echo "::error::$2"
}

finish() {
  if [ "${#failures[@]}" -eq 0 ]; then
    echo "Both stores approve: the other image can run beside them."
    exit 0
  fi
  if [ -n "$OVERRIDE" ]; then
    for failure in "${failures[@]}"; do
      echo "::warning::override_compatibility=$OVERRIDE overrode: $failure"
    done
    echo "::warning::The compatibility check was overridden for $TARGET: $refused refused and $unchecked unchecked store(s) above."
    exit 0
  fi
  echo "::error::The compatibility check stopped the run: $refused refused and $unchecked unchecked store(s). To proceed anyway, dispatch again with override_compatibility set to $TARGET (deploy/README.md)."
  if [ "$refused" -gt 0 ]; then exit "$REFUSED_EXIT"; fi
  exit "$UNCHECKED_EXIT"
}

# Sets `serving` to the image the apis service serves.
read_serving() {
  local rc=0
  serving="$("$here/serving_image.sh")" || rc=$?
  if [ "$rc" -eq 3 ]; then
    fail unchecked "Traffic on '$SERVICE' is split across images, so no one image serves."
    return 1
  elif [ "$rc" -ne 0 ]; then
    fail unchecked "Could not read the image '$SERVICE' serves."
    return 1
  fi
  echo "serving=$serving" >>"$GITHUB_OUTPUT"
}

# Prints the commit an image's config names as DFO_BUILD_COMMIT, which the
# deploy sets to the commit it built the image from, or nothing.
build_commit() {
  docker buildx imagetools inspect "$1" --format '{{json .Image}}' |
    python3 -c '
import json, sys
image = json.load(sys.stdin)
if "config" not in image:
    image = image.get("linux/amd64") or {}
for entry in (image.get("config") or {}).get("Env") or []:
    if entry.startswith("DFO_BUILD_COMMIT="):
        print(entry.split("=", 1)[1])
'
}

# The manifest comes from one commit, named here and nowhere else: the serving
# image's build commit on a forward deploy, TARGET on a rollback. A manifest
# carries no image identity, so the check approves whatever commit it is given.
case "$MODE" in
  forward)
    : "${CHECKER:?CHECKER is required on a forward deploy}"
    read_serving || finish
    other="$(build_commit "$serving")" || other=""
    if [[ ! "$other" =~ ^[0-9a-f]{40}$ ]]; then
      fail unchecked "The serving image ${serving##*/} names no build commit, so its migrations cannot be read."
      finish
    fi
    ;;
  rollback)
    serving="${SERVING_IMAGE:-}"
    if [ -z "$serving" ]; then
      read_serving || finish
    else
      echo "serving=$serving" >>"$GITHUB_OUTPUT"
    fi
    CHECKER="$serving"
    # A target equal to the serving image's commit checks that image against
    # itself, which approves anything and rolls nothing back.
    if [ "$(build_commit "$serving" || true)" = "$TARGET" ]; then
      echo "::error::The serving image ${serving##*/} was built from $TARGET, the rollback target, so there is nothing to roll back. Dispatch without rollback to redeploy it."
      exit 1
    fi
    other="$TARGET"
    ;;
  *)
    echo "::error::MODE must be forward or rollback, not '$MODE'."
    exit 1
    ;;
esac
echo "The check runs in ${CHECKER##*/} against the migrations of $other."

manifests="$(mktemp -d)"
if ! git cat-file -e "${other}^{commit}" 2>/dev/null; then
  fail unchecked "Commit $other is not in this clone, so its migrations cannot be read."
  finish
fi
if ! python3 "$here/migration_manifests.py" "$other" "$manifests"; then
  fail unchecked "Could not build the migration manifests of $other."
  finish
fi

checked=0
for store in datasets presentation; do
  checked=$((checked + 1))
  if [ "$store" = datasets ]; then
    job="$JOB_DATASETS" module=dfo_apis.stores.database.migrate
  else
    job="$JOB_PRESENTATION" module=dfo_apis.presentation.store.migrate
  fi
  if ! gcloud run jobs update "$job" \
    --image="$CHECKER" \
    --args="-m,$module,up" \
    --region="$REGION" \
    --project="$PROJECT_ID" \
    --quiet; then
    fail unchecked "Could not point '$job' at ${CHECKER##*/}."
    continue
  fi
  manifest="$(tr -d '\n' <"$manifests/$store.json")"
  if [[ "$manifest" == *@* ]]; then
    fail unchecked "The $store manifest of $other holds an '@', the delimiter of the execution's variables."
    continue
  fi
  size="$(printf '%s' "$manifest" | wc -c | tr -d ' ')"
  if [ "$size" -gt "$MAX_MANIFEST_BYTES" ]; then
    fail unchecked "The $store manifest of $other is $size bytes, over Cloud Run's $MAX_MANIFEST_BYTES-byte limit for one environment variable value, so no check ran."
    continue
  fi
  execution="$(gcloud run jobs execute "$job" \
    --region="$REGION" \
    --project="$PROJECT_ID" \
    --async \
    --update-env-vars="^@^DFO_OTHER_MANIFEST=$manifest" \
    --args="-m,$module,verify-compatible,--other-manifest-env,DFO_OTHER_MANIFEST" \
    --format='value(metadata.name)')" || execution=""
  if [ -z "$execution" ]; then
    fail unchecked "The $store compatibility check execution of '$job' did not start."
    continue
  fi
  deadline=$((SECONDS + ${WAIT_SECONDS:-1800}))
  finished=""
  until [ -n "$finished" ]; do
    finished="$(gcloud run jobs executions describe "$execution" \
      --region="$REGION" \
      --project="$PROJECT_ID" \
      --format='value(status.completionTime)')" || finished=""
    if [ -z "$finished" ]; then
      if [ "$SECONDS" -ge "$deadline" ]; then break; fi
      sleep "${POLL_SECONDS:-10}"
    fi
  done
  if [ -z "$finished" ]; then
    fail unchecked "The $store compatibility check execution $execution did not finish."
    continue
  fi
  succeeded="$(gcloud run jobs executions describe "$execution" \
    --region="$REGION" \
    --project="$PROJECT_ID" \
    --format='value(status.succeededCount)')" || succeeded=""
  if [ "$succeeded" = 1 ]; then
    echo "$store approves (execution $execution)."
    continue
  fi
  code="$(gcloud run jobs executions tasks list \
    --execution="$execution" \
    --region="$REGION" \
    --project="$PROJECT_ID" \
    --format='value(status.lastAttemptResult.exitCode)')" || code=""
  query="gcloud logging read 'labels.\"run.googleapis.com/execution_name\"=\"$execution\"' --project=$PROJECT_ID --freshness=1d --format='value(jsonPayload,textPayload)'"
  if [ "$code" = "$REFUSED_EXIT" ]; then
    fail refused "$store: refused (exit $code) in execution $execution. Its refused lines name each code: $query"
  else
    fail unchecked "$store: unchecked (exit ${code:-unknown}) in execution $execution. Its unchecked line names the error: $query"
  fi
done
[ "$checked" -eq 2 ] || {
  echo "::error::checked $checked stores, expected 2."
  exit 1
}
finish
