#!/usr/bin/env bash
# Report the breaking changes from the contract at $1 to this one, by the rules of
# .oasdiff.yaml. Exits 1 when it finds one, and any other status but 0 when it could not compare.
set -euo pipefail
base="$(realpath "$1")"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# oasdiff v1.46.0
docker run --rm --volume "$base:/base.yaml:ro" --volume "$here:/contract:ro" --workdir /contract \
  tufin/oasdiff@sha256:67581554d27e2ea46d16723da327be473d4d5480541f57dabb91fee8a7ae06cf \
  breaking /base.yaml openapi.yaml
