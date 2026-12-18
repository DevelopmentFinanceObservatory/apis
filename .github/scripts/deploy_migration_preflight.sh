#!/usr/bin/env bash
# Refuses a deploy whose migrations the serving image could not roll back across.
# `verify-rollback` on an image refuses every recorded migration that image lacks
# unless that image approves the migration at its digest. An approval must
# therefore reach the serving image one release before its migration does.
# deploy.yml runs this after the build and before either migration job moves,
# on a deploy and not on a rollback.
#
# For each store's migrate module, the incoming image prints its migration
# files and digests (`manifest`), and the serving image checks that list
# against its own files and approvals (`verify-forward`). Both run on the
# runner through `docker run`, and neither reads a database.
#
# An image built before `verify-forward` existed answers with argparse's
# "invalid choice". The script then lists that image's migration files, and
# passes when the incoming image adds none, since then nothing needs approval.
# Every other state it cannot check (traffic split across images, an image
# without the migrate module, a failed pull) refuses.
#
# Env:
#   INCOMING     the image this deploy built -- required
#   SERVICE      Cloud Run service name (vars.SERVICE_APIS) -- required
#   REGION       Cloud Run region (vars.REGION) -- required
#   PROJECT_ID   GCP project id (vars.PROJECT_ID) -- required
#   OVERRIDE     `true` turns each refusal into a warning and exits 0. The
#                deploy sets it from the skip_migration_preflight dispatch input.
#
# Exits 1 on any refusal unless OVERRIDE is true.

set -euo pipefail

: "${INCOMING:?INCOMING is required}"
: "${SERVICE:?SERVICE is required}"
: "${REGION:?REGION is required}"
: "${PROJECT_ID:?PROJECT_ID is required}"
OVERRIDE="${OVERRIDE:-false}"

MODULES=(dfo_apis.stores.database.migrate dfo_apis.presentation.store.migrate)

refusals=0
refuse() {
  if [ "$OVERRIDE" = true ]; then
    echo "::warning::Migration preflight overridden: $1"
  else
    echo "::error::$1"
  fi
  refusals=$((refusals + 1))
}

finish() {
  if [ "$refusals" -gt 0 ] && [ "$OVERRIDE" != true ]; then
    echo "::error::The migration preflight refused $refusals time(s). A rollback approval ships in an image deployed before its migration. To deploy anyway, dispatch the deploy with skip_migration_preflight."
    exit 1
  fi
  exit 0
}

rc=0
serving="$("$(dirname "$0")/serving_image.sh")" || rc=$?
if [ "$rc" -eq 3 ]; then
  refuse "Traffic on '$SERVICE' is split across images, so no one image is the rollback target."
  finish
elif [ "$rc" -ne 0 ]; then
  refuse "Could not read the image '$SERVICE' serves."
  finish
fi
echo "Serving image: $serving"
echo "Incoming image: $INCOMING"

checked=0
for module in "${MODULES[@]}"; do
  checked=$((checked + 1))
  if ! manifest="$(docker run --rm "$INCOMING" python -m "$module" manifest)"; then
    refuse "The incoming image could not list its $module migrations."
    continue
  fi

  rc=0
  out="$(printf '%s' "$manifest" | docker run --rm -i "$serving" python -m "$module" verify-forward 2>&1)" || rc=$?
  if [ "$rc" -eq 0 ]; then
    printf '%s\n' "$out"
    continue
  fi
  if [ "$rc" -ne 2 ] || ! grep -q "invalid choice" <<<"$out"; then
    printf '%s\n' "$out" >&2
    refuse "The serving image refused the incoming $module migrations."
    continue
  fi

  # The serving image predates verify-forward: compare file names only.
  if ! own="$(docker run --rm "$serving" python -c 'import importlib, json, sys; m = importlib.import_module(sys.argv[1]); print(json.dumps(sorted(p.name for p in m.MIGRATIONS_DIR.glob("*.sql"))))' "$module")"; then
    refuse "The serving image could not list its $module migrations."
    continue
  fi
  added="$(python3 -c 'import json, sys; print(" ".join(sorted(set(json.loads(sys.argv[1])["migrations"]) - set(json.loads(sys.argv[2])))))' "$manifest" "$own")"
  if [ -n "$added" ]; then
    refuse "The serving image predates verify-forward and cannot approve the incoming $module migrations: $added."
  else
    echo "The serving image predates verify-forward; the incoming image adds no $module migration."
  fi
done
[ "$checked" -eq "${#MODULES[@]}" ] || {
  echo "::error::checked $checked modules, expected ${#MODULES[@]}."
  exit 1
}
finish
