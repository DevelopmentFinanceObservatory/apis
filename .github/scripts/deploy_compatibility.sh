#!/usr/bin/env bash
# Asks the newer image whether the other image can run beside both stores, with
# `verify-compatible` from each migrate module, run as an execution of that
# store's migration job, which logs in as the migrator.
#
# The direction is a fact of the two commits: a TARGET that is an ancestor of
# the serving image's build commit (DFO_BUILD_COMMIT, read from the image's
# config in the registry by the first check, which the later rollback checks
# take as SERVING_COMMIT) is a rollback, and a serving commit that is an
# ancestor of TARGET is a forward deploy. MODE, the run's rollback input, must
# agree, or the script fails with exit 1 naming the direction. Diverged
# commits, or a serving image without a known build commit, are unchecked.
#
# MODE=forward runs the check in the incoming image, CHECKER, against the
# serving commit's manifest, before either `migrate up`. MODE=rollback runs it
# against TARGET's manifest in the image each store's migration job already
# has. Only a forward deploy moves those jobs, so that is the newest image that
# was deployed, whatever an earlier rollback left serving: an older image does
# not know the protections later ones added. The first rollback check fails
# unless that image was built from the serving commit or a later one. The
# manifest comes from that
# commit through git alone (migration_manifests.py), so no code of the other
# image runs. A rollback whose TARGET already serves was moved by an earlier
# run of the dispatch; the script prints a notice and exits 0 without a check.
#
# A Cloud Run execution has no stdin and no runner file, so the manifest
# travels in the execution's DFO_OTHER_MANIFEST variable, and the execution
# runs `python -m MODULE verify-compatible --other-manifest-env
# DFO_OTHER_MANIFEST --direction MODE`, so a forward deploy runs the forward
# rules and a rollback the strict ones. The variable is set with gcloud's `^@^` delimiter, since
# the manifest holds commas and never an `@`. A forward deploy points each job
# at CHECKER first, with its `up` args, and the job goes back to the image it
# ran on exit, also on a cancellation, unless the deploy proceeds. A rollback
# moves no job. The execution starts with `--async` and is read by its own name.
#
# A forward deploy is also refused when TARGET lacks a protection (a `HONOURS`
# line, migration_manifests.py) that the serving commit or the image a
# migration job has states, as a revert of that code does. The check itself
# cannot see this: it runs in the incoming image, which no longer knows the
# protection. The refusal does not read whether the store has rows that need it.
#
# The check's exit status, read from the execution's task, decides: 0
# approves, 3 refuses for reasons an operator may override (REFUSED_EXIT), 20
# to 99 refuses for a code that no override passes, and anything else, 4
# (UNCHECKED_EXIT) included, means the check could not run. Each status from 20
# on stands for one code (`NEVER_OVERRIDE` in
# src/dfo_apis/stores/database/migrate.py, `never_override_code` here). When
# several stand, the status names one and the execution's log lists them all.
# An image from before those statuses exits 3 for every refusal, so the script
# cannot tell its codes apart and the override passes them. A failure prints its class, the
# execution's name and a `gcloud logging read` query an operator can paste to
# see the execution's JSON lines, which name each code; the script reads no
# logs. A forward approval prints the same query, since its `warning` lines
# live in the execution's log alone. A manifest longer than Cloud Run's limit
# for one environment variable value (MAX_MANIFEST_BYTES) is unchecked before
# its execution starts. Any
# state it cannot check (split traffic, an unreadable service, job or image, a
# serving image that changed since the first rollback check, a commit the
# clone lacks, a manifest that cannot be built) counts as unchecked. Nothing
# proceeds on a check that did not run.
#
# OVERRIDE is the run's typed override_compatibility input. It must be empty or
# the full commit TARGET names; any other value fails at once. Equal to TARGET,
# it turns each refusal and each unchecked store into a warning naming what it
# overrode, and the script exits 0. When a store refuses for a code that no
# override passes, it changes nothing and the script exits 5. It does not
# change a direction that disagrees with MODE.
#
# Env:
#   MODE              forward or rollback -- required
#   TARGET            the commit this run deploys -- required
#   CHECKER           forward: the incoming image -- required on forward
#   SERVING_IMAGE     the serving image the first rollback check read -- the
#                     later checks only
#   SERVING_COMMIT    the serving commit the first rollback check read -- the
#                     later checks only; it replaces the registry read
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
# Writes `serving=<image>` and `serving_commit=<commit or empty>` to
# GITHUB_OUTPUT once the serving image is read, `direction=forward|rollback|unknown` once the commits are compared, and
# `outcome=rerun` for a rollback whose target already serves or
# `outcome=serving_changed` when a later check finds another image serving.
# Exits 0 when both stores approve, the override covers every failure, or a
# rollback's target already serves; 5 when a store refused for a code that no
# override passes, whatever OVERRIDE is; 3 when a store refused; 4 when no
# store refused and one went unchecked; and 1 on an override that names another
# commit, a direction that disagrees with MODE, a migration job a forward deploy
# could not read or point at CHECKER, or a job it could not return.

set -euo pipefail

REFUSED_EXIT=3
UNCHECKED_EXIT=4
NEVER_OVERRIDE_EXIT=5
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

# Prints the code a check's exit status from 20 on stands for.
never_override_code() {
  case "$1" in
    20) echo v2_jobs_present ;;
    21) echo v2_versions_present ;;
    22) echo v2_definitions_present ;;
    23) echo account_pin_principals ;;
    24) echo answer_shares_present ;;
    25) echo v2_components_present ;;
    26) echo component_writes_present ;;
    27) echo component_subjects_present ;;
    28) echo component_withdrawals_present ;;
    29) echo share_withdrawals_present ;;
    30) echo share_revocations_present ;;
    31) echo component_card_withdrawals_present ;;
    32) echo component_card_revocations_present ;;
    33) echo computed_address_withdrawals_present ;;
    34) echo computed_address_revocations_present ;;
    35) echo share_input_withdrawals_present ;;
    36) echo share_input_revocations_present ;;
    37) echo operator_withdrawals_present ;;
    38) echo precondition_rows ;;
    39) echo history_ambiguous ;;
    40) echo migration_unrecorded ;;
    41) echo migration_absent ;;
    42) echo migration_unapproved ;;
    *) echo "a code newer than this script" ;;
  esac
}

refused=0
unchecked=0
failures=()
# Each store and code that stops the run whatever the override says.
standing=()
fail() {
  # $1 refused or unchecked, $2 the message.
  if [ "$1" = refused ]; then refused=$((refused + 1)); else unchecked=$((unchecked + 1)); fi
  failures+=("$2")
  echo "::error::$2"
}

finish() {
  if [ "${#failures[@]}" -eq 0 ]; then
    echo "Both stores approve: the other image can run beside them."
    [ "$MODE" = forward ] && keep=true
    exit 0
  fi
  if [ "${#standing[@]}" -gt 0 ]; then
    for entry in "${standing[@]}"; do
      echo "::error::$entry stopped the run. No override passes it (deploy/README.md)."
    done
    exit "$NEVER_OVERRIDE_EXIT"
  fi
  if [ -n "$OVERRIDE" ]; then
    [ "$MODE" = forward ] && keep=true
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

# Sets `serving` to the image the apis service serves now.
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

ancestor() {
  git merge-base --is-ancestor "$1" "$2" 2>/dev/null
}

case "$MODE" in
  forward | rollback) ;;
  *)
    echo "::error::MODE must be forward or rollback, not '$MODE'."
    exit 1
    ;;
esac

# The serving image. Each later rollback check reads the service again and
# stops when it no longer serves the image the first check read.
read_serving || finish
if [ -n "${SERVING_IMAGE:-}" ] && [ "$serving" != "$SERVING_IMAGE" ]; then
  echo "outcome=serving_changed" >>"$GITHUB_OUTPUT"
  fail unchecked "'$SERVICE' serves ${serving##*/}, not ${SERVING_IMAGE##*/}, which the first check read."
  finish
fi
echo "serving=$serving" >>"$GITHUB_OUTPUT"
# The later rollback checks take the serving commit the first one read, so they
# make no registry read on a login that may have expired.
if [ -n "${SERVING_IMAGE:-}" ]; then
  serving_commit="${SERVING_COMMIT:-}"
elif ! serving_commit="$(build_commit "$serving")"; then
  echo "::warning::Could not read the config of ${serving##*/} from the registry; the error is above."
  serving_commit=""
fi
[[ "$serving_commit" =~ ^[0-9a-f]{40}$ ]] || serving_commit=""
echo "serving_commit=$serving_commit" >>"$GITHUB_OUTPUT"

# A rollback whose target already serves has moved traffic in an earlier run of
# this dispatch. The store already runs beside the target, so there is nothing
# to check, and the rerun carries on with the steps after the switch. A first
# run whose target equals the serving commit looks the same from the service
# and the store, and carrying on moves everything onto the image already
# serving, which is safe.
if [ "$MODE" = rollback ] && [ "$serving_commit" = "$TARGET" ]; then
  echo "outcome=rerun" >>"$GITHUB_OUTPUT"
  echo "::notice::The serving image ${serving##*/} was built from $TARGET, the rollback target, so an earlier run moved traffic. Carrying on with the steps after the switch."
  exit 0
fi

# The direction comes from the two commits, not from the rollback input: a
# target that is an ancestor of the serving commit is a rollback, and a
# serving commit that is an ancestor of the target is a forward deploy.
direction=""
if ! git cat-file -e "${TARGET}^{commit}" 2>/dev/null; then
  fail unchecked "Commit $TARGET is not in this clone, so its direction and migrations cannot be read."
  finish
elif [ -z "$serving_commit" ]; then
  fail unchecked "The serving image ${serving##*/} names no build commit, so neither its direction nor its migrations can be read."
elif ! git cat-file -e "${serving_commit}^{commit}" 2>/dev/null; then
  fail unchecked "The serving commit $serving_commit is not in this clone, so its direction and migrations cannot be read."
elif [ "$serving_commit" = "$TARGET" ] || ancestor "$serving_commit" "$TARGET"; then
  direction=forward
elif ancestor "$TARGET" "$serving_commit"; then
  direction=rollback
else
  fail unchecked "$TARGET and the serving commit $serving_commit have diverged: neither is an ancestor of the other."
fi
echo "direction=${direction:-unknown}" >>"$GITHUB_OUTPUT"
if [ -n "$direction" ] && [ "$direction" != "$MODE" ]; then
  if [ "$direction" = rollback ]; then
    echo "::error::$TARGET is an ancestor of the serving commit $serving_commit, so this run is a rollback. Dispatch it with rollback selected."
  else
    echo "::error::$TARGET is not an ancestor of the serving commit $serving_commit, so this run is a forward deploy, not a rollback. Dispatch it with rollback cleared."
  fi
  exit 1
fi
# Only the typed override carries an unknown direction on to the check.
[ -n "$direction" ] || [ -n "$OVERRIDE" ] || finish

# The manifest comes from one commit, named here and nowhere else: the serving
# commit on a forward deploy, TARGET on a rollback. A manifest carries no image
# identity, so the check approves whatever commit it is given.
if [ "$MODE" = forward ]; then
  : "${CHECKER:?CHECKER is required on a forward deploy}"
  other="$serving_commit"
  [ -n "$other" ] || finish
else
  other="$TARGET"
fi

manifests="$(mktemp -d)"
if ! git cat-file -e "${other}^{commit}" 2>/dev/null; then
  fail unchecked "Commit $other is not in this clone, so its migrations cannot be read."
  finish
fi
if ! python3 "$here/migration_manifests.py" "$other" "$manifests"; then
  fail unchecked "Could not build the migration manifests of $other."
  finish
fi

# Fails when TARGET lacks a protection commit $1 states.
keeps_protections() {
  local stated held name
  if ! stated="$(python3 "$here/migration_manifests.py" --honours "$1")" ||
    ! held="$(python3 "$here/migration_manifests.py" --honours "$TARGET")"; then
    fail unchecked "Could not read the protections $1 and $TARGET state."
    return 0
  fi
  while read -r name; do
    if [ -n "$name" ] && ! grep -qxF "$name" <<<"$held"; then
      fail refused "$TARGET does not state the protection '$name', which $1, already deployed here, states. It would serve what that protection withholds."
    fi
  done <<<"$stated"
}
if [ "$MODE" = forward ]; then keeps_protections "$serving_commit"; fi

# On a forward deploy, each migration job goes back to the image it ran before
# the check, unless the deploy proceeds, which applies the incoming image's
# migrations next. The trap also runs when the run is cancelled.
restore=()
keep=false
# shellcheck disable=SC2329 # the EXIT trap calls it
restore_jobs() {
  local entry failed=0
  [ "$keep" = true ] && return 0
  for entry in ${restore[@]+"${restore[@]}"}; do
    if gcloud run jobs update "${entry%%=*}" \
      --image="${entry#*=}" \
      --region="$REGION" \
      --project="$PROJECT_ID" \
      --quiet; then
      echo "Returned '${entry%%=*}' to ${entry#*=}."
    else
      echo "::error::Could not return '${entry%%=*}' to ${entry#*=}."
      failed=1
    fi
  done
  [ "$failed" -eq 0 ] || exit 1
}
trap restore_jobs EXIT
trap 'exit 130' INT TERM

# A forward deploy runs `up` on these jobs next, so a job the script could not
# read or point at the incoming image stops the run whatever the override says.
# A rollback counts it as unchecked.
lost() {
  if [ "$MODE" = forward ]; then
    echo "::error::$1 The override does not cover a migration job the deploy cannot move."
    exit 1
  fi
  fail unchecked "$1"
  return 1
}

checked=0
for store in datasets presentation; do
  checked=$((checked + 1))
  if [ "$store" = datasets ]; then
    job="$JOB_DATASETS" module=dfo_apis.stores.database.migrate
  else
    job="$JOB_PRESENTATION" module=dfo_apis.presentation.store.migrate
  fi
  before="$(gcloud run jobs describe "$job" \
    --region="$REGION" \
    --project="$PROJECT_ID" \
    --format='value(spec.template.spec.template.spec.containers[0].image)')" || before=""
  if [ -z "$before" ]; then
    lost "Could not read the image '$job' runs." || continue
  fi
  # The later rollback checks make no registry read (see above).
  if [ -z "${SERVING_IMAGE:-}" ]; then
    newest="$(build_commit "$before")" || newest=""
    if ! [[ "$newest" =~ ^[0-9a-f]{40}$ ]] || ! git cat-file -e "${newest}^{commit}" 2>/dev/null; then
      fail unchecked "The image ${before##*/} of '$job' names no build commit this clone holds, so the newest deployed code is unknown."
      [ "$MODE" = forward ] || continue
    elif [ "$MODE" = forward ]; then
      [ "$newest" = "$serving_commit" ] || [ "$newest" = "${compared:-}" ] || keeps_protections "$newest"
      compared="$newest"
    elif [ -n "$serving_commit" ] && ! ancestor "$serving_commit" "$newest"; then
      fail unchecked "The image of '$job' was built from $newest, which does not hold the serving commit $serving_commit, so it may not know what that image added. Point '$job' at the serving image and dispatch again."
      continue
    fi
  fi
  if [ "$MODE" = forward ]; then
    checker="$CHECKER"
    restore+=("$job=$before")
    if ! gcloud run jobs update "$job" \
      --image="$checker" \
      --args="-m,$module,up" \
      --region="$REGION" \
      --project="$PROJECT_ID" \
      --quiet; then
      lost "Could not point '$job' at ${checker##*/}."
    fi
  else
    checker="$before"
  fi
  echo "The $store check runs in ${checker##*/} against the migrations of $other."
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
    --args="-m,$module,verify-compatible,--other-manifest-env,DFO_OTHER_MANIFEST,--direction,$MODE" \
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
  query="gcloud logging read 'labels.\"run.googleapis.com/execution_name\"=\"$execution\"' --project=$PROJECT_ID --freshness=1d --format='value(jsonPayload,textPayload)'"
  if [ "$succeeded" = 1 ]; then
    if [ "$MODE" = forward ]; then
      echo "$store approves (execution $execution). A forward check prints any warning lines to its log only: $query"
    else
      echo "$store approves (execution $execution)."
    fi
    continue
  fi
  code="$(gcloud run jobs executions tasks list \
    --execution="$execution" \
    --region="$REGION" \
    --project="$PROJECT_ID" \
    --format='value(status.lastAttemptResult.exitCode)')" || code=""
  if [ "$code" = "$REFUSED_EXIT" ]; then
    fail refused "$store: refused (exit $code) in execution $execution. Its refused lines name each code: $query"
  elif [[ "$code" =~ ^[2-9][0-9]$ ]]; then
    name="$(never_override_code "$code")"
    standing+=("$store: $name")
    fail refused "$store: refused (exit $code, $name) in execution $execution. Its refused lines name each code: $query"
  else
    fail unchecked "$store: unchecked (exit ${code:-unknown}) in execution $execution. Its unchecked line names the error: $query"
  fi
done
[ "$checked" -eq 2 ] || {
  echo "::error::checked $checked stores, expected 2."
  exit 1
}
finish
