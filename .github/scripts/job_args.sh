#!/usr/bin/env bash
# Prints the args of the Cloud Run job named in $1 as a value for gcloud's `--args`: `^@^`, then the
# args separated by `@`, or nothing when the job has none, which resets the flag to the image's
# default. An image and the module its job runs belong together, so whatever puts an older image
# back on a job puts these back with it.
#
# Env: REGION and PROJECT_ID, both required. Exits non-zero when the job cannot be read.

set -euo pipefail

described="$(gcloud run jobs describe "$1" \
  --region="${REGION:?REGION is required}" \
  --project="${PROJECT_ID:?PROJECT_ID is required}" \
  --format=json)"
python3 -c '
import json, sys
job = json.loads(sys.argv[1])["spec"]["template"]["spec"]["template"]["spec"]
args = job["containers"][0].get("args") or []
if any("@" in arg for arg in args):
    sys.exit("An arg of the job holds an @, the delimiter.")
print("^@^" + "@".join(args) if args else "")
' "$described"
