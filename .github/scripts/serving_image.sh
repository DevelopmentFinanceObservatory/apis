#!/usr/bin/env bash
# Prints the image of the revisions that take traffic, which Cloud Run records by digest
# (`<repository>/dfo-apis@sha256:<digest>`). Messages go to stderr.
#
# Exits 1 when the service or a serving revision can't be read or none takes traffic, and 3
# (SPLIT_EXIT) when the serving revisions run different images.
#
# Env: SERVICE, REGION and PROJECT_ID, all required.

set -euo pipefail

SPLIT_EXIT=3

: "${SERVICE:?SERVICE is required}"
: "${REGION:?REGION is required}"
: "${PROJECT_ID:?PROJECT_ID is required}"

described="$(gcloud run services describe "$SERVICE" \
  --region="$REGION" \
  --project="$PROJECT_ID" \
  --format=json)" || {
  echo "::error::gcloud run services describe failed for service '$SERVICE'." >&2
  exit 1
}

# One revision name per line, or `-` for a traffic entry that names none.
revisions="$(python3 -c '
import json, sys
traffic = (json.loads(sys.argv[1]).get("status") or {}).get("traffic") or []
for entry in traffic:
    if (entry.get("percent") or 0) > 0:
        print(entry.get("revisionName") or "-")
' "$described")" || {
  echo "::error::gcloud run services describe returned JSON for service '$SERVICE' that does not parse." >&2
  exit 1
}

if [ -z "$revisions" ]; then
  echo "::error::No revision of '$SERVICE' takes traffic in status.traffic." >&2
  exit 1
fi

serving=""
counted=0
while read -r revision; do
  counted=$((counted + 1))
  if [ "$revision" = - ]; then
    echo "::error::A traffic entry of '$SERVICE' above 0 percent names no revision." >&2
    exit 1
  fi
  image="$(gcloud run revisions describe "$revision" \
    --region="$REGION" \
    --project="$PROJECT_ID" \
    --format='value(spec.containers[0].image)' </dev/null)" || image=""
  if [ -z "$image" ]; then
    echo "::error::gcloud run revisions describe returned no image for revision '$revision'." >&2
    exit 1
  fi
  if [ -n "$serving" ] && [ "$image" != "$serving" ]; then
    echo "::error::Traffic on '$SERVICE' is split across revisions running different images ($serving and $image), so no one image serves." >&2
    exit "$SPLIT_EXIT"
  fi
  serving="$image"
done <<<"$revisions"

[ "$counted" -gt 0 ] || {
  echo "::error::read no serving revision of '$SERVICE'." >&2
  exit 1
}
echo "$serving"
