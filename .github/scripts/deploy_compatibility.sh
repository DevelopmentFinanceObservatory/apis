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
# commits, or a serving image without a known build commit, are unread.
#
# MODE=forward runs the check in the incoming image, CHECKER, against the
# serving commit's manifest, before either `migrate up`. MODE=rollback runs it
# against TARGET's manifest in the image each store's migration job already
# has. Only a forward deploy moves those jobs, so that is the newest image that
# was deployed, whatever an earlier rollback left serving: an older image does
# not know the protections later ones added. The first rollback check fails
# unless that image was built from the serving commit or a later one. The
# manifest comes from that commit through git alone (migration_manifests.py), so no code of the other
# image runs. A rollback whose TARGET already serves was moved by an earlier
# run of the dispatch; the script prints a notice and exits 0 without a check.
#
# A Cloud Run execution has no stdin and no runner file, so the manifest
# travels in the execution's DFO_OTHER_MANIFEST variable, and the execution
# runs `python -m MODULE verify-compatible --other-manifest-env
# DFO_OTHER_MANIFEST --direction MODE`, so a forward deploy runs the forward
# rules and a rollback the strict ones. The variable is set with gcloud's `^@^` delimiter, since
# the manifest holds commas and never an `@`. A forward deploy points each job
# at CHECKER first, with its `up` args, and the job goes back to the image and
# args it had on exit, also on a cancellation, unless the deploy proceeds. A rollback
# moves no job. The execution starts with `--async` and is read by its own name.
#
# A forward deploy is also refused when TARGET lacks a protection (a `HONOURS`
# line, migration_manifests.py) that the serving commit or the image a
# migration job has states, as a revert of that code does. The check itself
# cannot see this: it runs in the incoming image, which no longer knows the
# protection. The refusal does not read whether the store has rows that need
# it. An override passes the refusal only when the serving commit was read and
# lacks the protection too. A placeholder that serves over jobs whose image
# states one is a service made again over stores in use, so it is no exception.
#
# The script reads every image and commit it can, compares them, and asks every
# store it can, and only then decides. What it could not read is one more
# failure, and hides no other. A forward deploy whose serving commit is unread
# has no manifest to ask the stores with. One that drops a protection no
# override passes stops before it moves a job, since the target must change
# whatever the stores say.
#
# The check's exit status, read from the execution's task, decides. 0 approves.
# 10 to 19 refuses for a code an operator may override, and 20 to 99 for a code
# that no override passes. Each of those statuses stands for one code
# (`OVERRIDABLE` and `NEVER_OVERRIDE` in
# src/dfo_apis/stores/database/migrate.py, `code_name` here). When several
# stand, the status names one and the execution's log lists them all. 3 comes
# from an image from before those statuses, which gives it for every refusal, so
# its codes cannot be told apart. It counts as unread, as does anything else, 4
# included, which means the check could not run. The status is read once more
# when the first read gives nothing.
#
# A failure prints its class, the execution's name and a `gcloud logging read`
# query an operator can paste to see the execution's JSON lines, which name each
# code; the script reads no logs. A forward approval prints the same query,
# since its `warning` lines live in the execution's log alone. A manifest longer
# than Cloud Run's limit for one environment variable value
# (MAX_MANIFEST_BYTES) is unread before its execution starts. Any state it
# cannot check (split traffic, an unreadable service, job or image, a serving
# image that changed since the first rollback check, a commit the clone lacks, a
# manifest that cannot be built) counts as unread. Nothing proceeds on a check
# that did not run.
#
# OVERRIDE is the run's typed override_compatibility input. It must be empty,
# the full commit TARGET names, or that commit, one space and the word `unread`.
# Any other value fails at once. The commit alone passes the refusals an
# operator may override, and the first deploy over a fresh project's placeholder
# image. `slot_withdrawals_present` is one of those refusals only when TARGET
# hides withdrawn cards in shares and predates the line that says so
# (`hides_cards_unstated`). With `unread` it also passes what the check could not
# read, whatever stands there. Neither passes a code that no override passes, or
# a direction that disagrees with MODE. Each failure the override passes prints a
# warning.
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
# rollback's target already serves; 5 on a refusal that no override passes,
# whatever OVERRIDE is; 3 on any other refusal; 4 when nothing refused and
# something went unread; and 1 on an override of another form or commit, a
# direction that disagrees with MODE, a migration job a forward deploy could not
# read or point at CHECKER, or a job it could not return.

set -euo pipefail

REFUSED_EXIT=3
UNCHECKED_EXIT=4
NEVER_OVERRIDE_EXIT=5
# The check's status in an image from before each code had its own.
OLD_REFUSED_EXIT=3
# The first commit with the whole protection of shares, and the one that states
# it (`HONOURS = "withdrawn_versions_in_shares"`).
SHARES_PROTECTED=9a682acbe61d9c3dff59722e0c003dceec18db0a
SHARES_STATED=699197f2bbdab1420ca779577500ff6a8a39bc8e
MAY_STAND="A code no override passes may stand in it, and withdrawn data may be shown again."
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

accept_unread=false
case "$OVERRIDE" in
  "" | "$TARGET") ;;
  "$TARGET unread") accept_unread=true ;;
  *)
    echo "::error::override_compatibility does not name the commit this run deploys ($TARGET). Type that full commit to override the compatibility check, the commit and the word unread to pass a store it could not read too, or leave it empty (deploy/README.md)."
    exit 1
    ;;
esac

# Prints the code a check's exit status from 10 on stands for.
code_name() {
  case "$1" in
    10) echo slot_withdrawals_present ;;
    11) echo migration_digest_differs ;;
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
    43) echo dataset_blocks_present ;;
    44) echo dataset_blocks_in_api_present ;;
    45) echo api_row_withdrawals_present ;;
    46) echo withheld_contents_present ;;
    47) echo withheld_rows_present ;;
    48) echo closed_account_components_present ;;
    *) echo "a code newer than this script" ;;
  esac
}

refused=0
unread=0
checked=0
failures=()
# Each refusal that stops the run whatever the override says.
standing=()
fail() {
  # $1 refused, unread, or placeholder, which the commit alone passes; $2 the message.
  case "$1" in
    refused) refused=$((refused + 1)) ;;
    unread) unread=$((unread + 1)) ;;
  esac
  failures+=("$2")
  echo "::error::$2"
}
unread_store() {
  fail unread "$1 This store was not read. $MAY_STAND"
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
  # The run ended before the check of either store.
  if [ "$unread" -gt 0 ] && [ "$checked" -eq 0 ]; then
    echo "::error::Neither store was read. A code no override passes may stand in them, and withdrawn data may be shown again."
  fi
  if [ -n "$OVERRIDE" ] && { [ "$unread" -eq 0 ] || [ "$accept_unread" = true ]; }; then
    [ "$MODE" = forward ] && keep=true
    for failure in "${failures[@]}"; do
      echo "::warning::override_compatibility=$OVERRIDE overrode: $failure"
    done
    echo "::warning::The compatibility check was overridden for $TARGET: ${#failures[@]} failure(s) above, $unread of them unread."
    exit 0
  fi
  if [ "$unread" -gt 0 ]; then
    echo "::error::The compatibility check stopped the run: ${#failures[@]} failure(s), $unread of them unread. First run this job again with the same input, since one failed read can cause this. If it stops again, fix what could not be read. Only if that does not help, dispatch with override_compatibility set to '$TARGET unread' (deploy/README.md), which accepts that withdrawn data may be shown again."
  else
    echo "::error::The compatibility check stopped the run: ${#failures[@]} failure(s). To proceed anyway, dispatch again with override_compatibility set to $TARGET (deploy/README.md)."
  fi
  if [ "$refused" -gt 0 ]; then exit "$REFUSED_EXIT"; fi
  exit "$UNCHECKED_EXIT"
}

# Sets `serving` to the image the apis service serves now.
read_serving() {
  local rc=0
  serving="$("$here/serving_image.sh")" || rc=$?
  if [ "$rc" -eq 3 ]; then
    fail unread "Traffic on '$SERVICE' is split across images, so no one image serves."
    return 1
  elif [ "$rc" -ne 0 ]; then
    fail unread "Could not read the image '$SERVICE' serves."
    return 1
  fi
}

# Prints the commit an image's config names as DFO_BUILD_COMMIT, which the
# deploy sets to the commit it built the image from, or nothing. Fails when the
# registry does not give the config.
config_commit() {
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

# The same, with a second read when the first one fails.
build_commit() {
  config_commit "$1" && return 0
  sleep "${POLL_SECONDS:-10}"
  config_commit "$1"
}

ancestor() {
  git merge-base --is-ancestor "$1" "$2" 2>/dev/null
}

# Whether TARGET hides withdrawn cards in shares and predates the line that says
# so. A target that holds the line's commit and does not state the protection
# has reverted it.
hides_cards_unstated() {
  ancestor "$SHARES_PROTECTED" "$TARGET" && ! ancestor "$SHARES_STATED" "$TARGET"
}

case "$MODE" in
  forward | rollback) ;;
  *)
    echo "::error::MODE must be forward or rollback, not '$MODE'."
    exit 1
    ;;
esac

# Whether image $1 is the placeholder a fresh project's service starts on.
placeholder() {
  [[ "$1" =~ ^gcr\.io/cloudrun/hello([:@].*)?$ ]]
}

in_clone() {
  [[ "$1" =~ ^[0-9a-f]{40}$ ]] && git cat-file -e "${1}^{commit}" 2>/dev/null
}

# First, read every image and commit that can be read. What cannot be read is
# recorded, and the run goes on to judge the rest, so a refusal that no override
# passes is found beside it.

# The serving image. Each later rollback check reads the service again and
# stops when it no longer serves the image the first check read. Those checks
# take the serving commit the first one read, so they make no registry read on a
# login that may have expired.
serving="" serving_commit=""
if read_serving; then
  if [ -n "${SERVING_IMAGE:-}" ] && [ "$serving" != "$SERVING_IMAGE" ]; then
    echo "outcome=serving_changed" >>"$GITHUB_OUTPUT"
    fail unread "'$SERVICE' serves ${serving##*/}, not ${SERVING_IMAGE##*/}, which the first check read."
  else
    echo "serving=$serving" >>"$GITHUB_OUTPUT"
    reason="names no build commit"
    if [ -n "${SERVING_IMAGE:-}" ]; then
      serving_commit="${SERVING_COMMIT:-}"
    elif ! serving_commit="$(build_commit "$serving")"; then
      echo "::warning::Could not read the config of ${serving##*/} from the registry; the error is above."
      serving_commit=""
      reason="has a config that could not be read"
    fi
    [[ "$serving_commit" =~ ^[0-9a-f]{40}$ ]] || serving_commit=""
    echo "serving_commit=$serving_commit" >>"$GITHUB_OUTPUT"
    if [ -n "$serving_commit" ]; then
      :
    elif [ "$MODE" = forward ] && placeholder "$serving"; then
      fail placeholder "'$SERVICE' serves the placeholder image ${serving##*/}, which names no build commit, so there is no serving code to compare."
    else
      fail unread "The serving image ${serving##*/} $reason, so neither its direction nor its migrations can be read."
    fi
  fi
fi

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
if ! in_clone "$TARGET"; then
  fail unread "Commit $TARGET is not in this clone, so its direction and migrations cannot be read."
elif [ -z "$serving_commit" ]; then
  :
elif ! in_clone "$serving_commit"; then
  fail unread "The serving commit $serving_commit is not in this clone, so its direction and migrations cannot be read."
  serving_commit=""
elif [ "$serving_commit" = "$TARGET" ] || ancestor "$serving_commit" "$TARGET"; then
  direction=forward
elif ancestor "$TARGET" "$serving_commit"; then
  direction=rollback
else
  fail unread "$TARGET and the serving commit $serving_commit have diverged: neither is an ancestor of the other."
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
in_clone "$TARGET" || finish
[ "$MODE" = rollback ] || : "${CHECKER:?CHECKER is required on a forward deploy}"

# A forward deploy runs `up` on the migration jobs next, so a job the script
# could not read or point at the incoming image stops the run whatever the
# override says. A rollback counts it as unread.
lost() {
  if [ "$MODE" = forward ]; then
    echo "::error::$1 The override does not cover a migration job the deploy cannot move."
    exit 1
  fi
  unread_store "$1"
}

NOT_COMPARED="so the protections it states were not compared with those of $TARGET. This deploy may drop one, and what it withholds would be shown to everyone."

# The image each migration job runs and the commit it was built from, datasets
# first. The later rollback checks leave the commits unread (see above).
job_images=()
job_args=()
job_commits=()
for job in "$JOB_DATASETS" "$JOB_PRESENTATION"; do
  before="$(gcloud run jobs describe "$job" \
    --region="$REGION" \
    --project="$PROJECT_ID" \
    --format='value(spec.template.spec.template.spec.containers[0].image)')" || before=""
  newest="" before_args=""
  if [ -n "$before" ] && [ "$MODE" = forward ]; then
    before_args="$("$here/job_args.sh" "$job")" || before=""
  fi
  if [ -z "$before" ]; then
    lost "Could not read the image and args '$job' runs."
  elif [ -z "${SERVING_IMAGE:-}" ]; then
    newest="$(build_commit "$before")" || newest=""
    if ! in_clone "$newest"; then
      newest=""
      reason="The image ${before##*/} of '$job' names no build commit this clone holds, or could not be read,"
      if [ "$MODE" = rollback ]; then
        fail unread "$reason so its check may not know what a later image added, and withdrawn data may be shown again."
      elif ! { placeholder "$serving" && placeholder "$before"; }; then
        fail unread "$reason $NOT_COMPARED"
      fi
    elif [ "$MODE" = rollback ] && [ -n "$serving_commit" ] && ! ancestor "$serving_commit" "$newest"; then
      fail unread "The image of '$job' was built from $newest, which does not hold the serving commit $serving_commit, so its check may not know what that image added, and withdrawn data may be shown again. Point '$job' at the serving image and dispatch again."
    fi
  fi
  job_images+=("$before")
  job_args+=("$before_args")
  job_commits+=("$newest")
done

# Prints the protections commit $1 states.
protections() {
  python3 "$here/migration_manifests.py" --honours "$1"
}

# Fails when TARGET lacks a protection that a deployed image states. An override
# passes one only when the serving commit was read and lacks it too: a job's
# image alone then states it, and what it withholds is shown already.
compare_protections() {
  local held served="" served_read=false commit stated name seen=""
  if ! held="$(protections "$TARGET")"; then
    fail unread "Could not read the protections $TARGET states. This deploy may drop one, and what it withholds would be shown to everyone."
    return 0
  fi
  if [ -n "$serving_commit" ] && served="$(protections "$serving_commit")"; then
    served_read=true
  elif ! placeholder "$serving"; then
    fail unread "What '$SERVICE' serves could not be read, $NOT_COMPARED"
  fi
  for commit in "$serving_commit" "${job_commits[@]}"; do
    [ -n "$commit" ] || continue
    if ! stated="$(protections "$commit")"; then
      [ "$commit" = "$serving_commit" ] || fail unread "The commit $commit of a migration job's image could not be read, $NOT_COMPARED"
      continue
    fi
    while read -r name; do
      if [ -z "$name" ] || grep -qxF "$name" <<<"$held" || grep -qxF "$name" <<<"$seen"; then
        continue
      fi
      seen+="$name"$'\n'
      if [ "$served_read" = true ] && ! grep -qxF "$name" <<<"$served"; then
        fail refused "$TARGET does not state the protection '$name', which $commit, the commit of a migration job's image, states. The serving commit $serving_commit does not state it. Either $commit never served, or it served before a rollback. The image that serves now lacks the protection too."
        continue
      fi
      standing+=("The protection '$name', which $TARGET drops,")
      if [ "$served_read" = true ]; then
        fail refused "$TARGET does not state the protection '$name', which the serving commit $commit states. It would serve what that protection withholds. Deploy a commit that keeps it. After a rollback to a commit without the protection, only the image of the migration jobs states it, and override_compatibility then passes this refusal."
      else
        fail refused "$TARGET does not state the protection '$name', which $commit, the commit of a migration job's image, states. No serving commit was read that lacks it, so the stores may hold what it withholds. Deploy a commit that keeps it."
      fi
    done <<<"$stated"
  done
}
if [ "$MODE" = forward ]; then
  compare_protections
  if [ "${#standing[@]}" -gt 0 ]; then
    echo "The stores were not asked and no migration job was moved, since $TARGET cannot deploy whatever they hold."
    finish
  fi
fi

# The manifest comes from one commit, named here and nowhere else: the serving
# commit on a forward deploy, TARGET on a rollback. A manifest carries no image
# identity, so the check approves whatever commit it is given. A forward deploy
# with no serving commit has nothing to ask the stores.
if [ "$MODE" = forward ]; then other="$serving_commit"; else other="$TARGET"; fi
[ -n "$other" ] || finish
manifests="$(mktemp -d)"
if ! python3 "$here/migration_manifests.py" "$other" "$manifests"; then
  fail unread "Could not build the migration manifests of $other."
  finish
fi

# Then ask both stores. On a forward deploy, each migration job goes back to the image it ran before
# the check, unless the deploy proceeds, which applies the incoming image's
# migrations next. The trap also runs when the run is cancelled.
restore=()
restore_args=()
keep=false
# shellcheck disable=SC2329 # the EXIT trap calls it
restore_jobs() {
  trap '' INT TERM
  local entry i failed=0
  [ "$keep" = true ] && return 0
  for i in ${restore[@]+"${!restore[@]}"}; do
    entry="${restore[i]}"
    if gcloud run jobs update "${entry%%=*}" \
      --image="${entry#*=}" \
      --args="${restore_args[i]}" \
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

# Reads how the task of execution $1 ended: `succeeded` is 1 when it approved,
# and `code` is its exit status otherwise.
read_outcome() {
  succeeded="$(gcloud run jobs executions describe "$1" \
    --region="$REGION" \
    --project="$PROJECT_ID" \
    --format='value(status.succeededCount)')" || succeeded=""
  code=""
  [ "$succeeded" != 1 ] || return 0
  code="$(gcloud run jobs executions tasks list \
    --execution="$1" \
    --region="$REGION" \
    --project="$PROJECT_ID" \
    --format='value(status.lastAttemptResult.exitCode)')" || code=""
}

for store in datasets presentation; do
  checked=$((checked + 1))
  if [ "$store" = datasets ]; then
    job="$JOB_DATASETS" module=dfo_apis.stores.database.migrate
  else
    job="$JOB_PRESENTATION" module=dfo_apis.presentation.store.migrate
  fi
  before="${job_images[checked - 1]}"
  [ -n "$before" ] || continue
  if [ "$MODE" = forward ]; then
    checker="$CHECKER"
    restore+=("$job=$before")
    restore_args+=("${job_args[checked - 1]}")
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
    unread_store "The $store manifest of $other holds an '@', the delimiter of the execution's variables."
    continue
  fi
  size="$(printf '%s' "$manifest" | wc -c | tr -d ' ')"
  if [ "$size" -gt "$MAX_MANIFEST_BYTES" ]; then
    unread_store "The $store manifest of $other is $size bytes, over Cloud Run's $MAX_MANIFEST_BYTES-byte limit for one environment variable value, so no check ran."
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
    unread_store "The $store compatibility check execution of '$job' did not start."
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
    unread_store "The $store compatibility check execution $execution did not finish."
    continue
  fi
  read_outcome "$execution"
  if [ "$succeeded" != 1 ] && [ -z "$code" ]; then
    sleep "${POLL_SECONDS:-10}"
    read_outcome "$execution"
  fi
  query="gcloud logging read 'labels.\"run.googleapis.com/execution_name\"=\"$execution\"' --project=$PROJECT_ID --freshness=1d --format='value(jsonPayload,textPayload)'"
  if [ "$succeeded" = 1 ]; then
    if [ "$MODE" = forward ]; then
      echo "$store approves (execution $execution). A forward check prints any warning lines to its log only: $query"
    else
      echo "$store approves (execution $execution)."
    fi
    continue
  fi
  where="in execution $execution. Its refused lines name each code: $query"
  if [[ "$code" =~ ^[1-9][0-9]$ ]]; then name="$(code_name "$code")"; fi
  if [[ "$code" =~ ^[2-9][0-9]$ ]]; then
    standing+=("$store: $name")
    fail refused "$store: refused (exit $code, $name) $where"
  elif [ "$code" = 10 ] && ! hides_cards_unstated; then
    standing+=("$store: $name")
    fail refused "$store: refused (exit $code, $name), and $TARGET is no commit that hides withdrawn cards in shares and predates the line that says so, $where"
  elif [ "$code" = 10 ] || [ "$code" = 11 ]; then
    fail refused "$store: refused (exit $code, $name) $where"
  elif [ "$code" = "$OLD_REFUSED_EXIT" ]; then
    fail unread "$store: refused (exit $code) by ${checker##*/}, an image from before each code had its own exit status, so the codes could not be told apart. A code no override passes may stand among them, and withdrawn data may be shown again. Read them $where"
  else
    unread_store "$store: unchecked (exit ${code:-unknown}) in execution $execution. Its unchecked line names the error: $query"
  fi
done
[ "$checked" -eq 2 ] || {
  echo "::error::checked $checked stores, expected 2."
  exit 1
}
finish
