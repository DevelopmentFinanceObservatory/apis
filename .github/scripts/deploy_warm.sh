#!/usr/bin/env bash
# Probes one apis revision at its tagged URL before traffic moves to it, so a revision that
# answers an error never serves. Cloud Run throttles the CPU of an instance with no request in
# flight, which stalls the startup builds of a revision nobody calls. A waiting request keeps the
# CPU, so a 503 the script retries means the build runs on. Each route has its own deadline.
#
# The routes depend on what the revision's image mounts, which is read from its environment by the
# rule of the checked-out source (revision_flag.py). An image with src/dfo_apis/app.py's setting
# `v2_mount_service` mounts by the DFO_V2_MOUNT_* settings, and one with only
# src/dfo_apis/readiness.py always mounts the service. An image without /v2 gets its /api routes.
#
# Only the traffic entry with PROBE_TAG on REVISION reaches the revision, so without it the script
# ends as `error`. The token's audience is the service URL, which Cloud Run requires for a tagged
# URL too. A 401 or 403 after the audience matched means Cloud Run refused the token on the tagged
# URL or the deployer lacks roles/run.invoker. Minting the token needs
# roles/iam.serviceAccountOpenIdTokenCreator on the deployer itself.
#
# The UN terms route answers 404 `origin_not_served` where the UN origin is off, and the script
# skips it.
#
# Env:
#   SERVICE, REGION, PROJECT_ID, REVISION, PROBE_TAG -- required
#   DEPLOYER                email of the deployer service account -- required
#   REQUIRE_PROBE           `true` in production and v2: `slow`, `forbidden` and `unavailable`
#                           end as `error`. By default they warn, except that `forbidden` and
#                           `unavailable` are errors when the revision mounts /v2
#   ROLLBACK                `true` for an explicit rollback: a target from before
#                           src/dfo_apis/readiness.py keeps its earlier probes even with all
#                           v2 mounts on
#   ROUTE_DEADLINE_SECONDS  per route, retries included (default 300)
#   IAM_CREDENTIALS_BASE    tests point it at a local server
#
# Writes `status=<outcome>` to $GITHUB_OUTPUT, or stdout:
#   warm         every route answered 200
#   slow         a route still answered 502, 503, 504 or 429 at its deadline
#   forbidden    the token mint or the revision answered 401 or 403
#   unavailable  the service URL, the access token or the ID token could not be had
#   error        any other answer, no answer at all, no tagged URL, or a wrong audience
#
# Exits 0 for every outcome, and deploy.yml's next step fails the job on `error`. Exits non-zero
# only on a missing required variable.

set -euo pipefail

: "${SERVICE:?SERVICE is required}"
: "${REGION:?REGION is required}"
: "${PROJECT_ID:?PROJECT_ID is required}"
: "${DEPLOYER:?DEPLOYER is required}"
: "${REVISION:?REVISION is required}"
: "${PROBE_TAG:?PROBE_TAG is required}"
route_seconds="${ROUTE_DEADLINE_SECONDS:-300}"
iam_base="${IAM_CREDENTIALS_BASE:-https://iamcredentials.googleapis.com}"
require_probe="${REQUIRE_PROBE:-false}"

un_terms=/api/graph/schema/terms/un_system
stated_scope_body='{"texts": ["total aid to Kenya in 2022"]}'

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

mount_service=""
finish() {
  local status="$1"
  # With the mount on, /v2 must answer 200 everywhere, so a probe that could
  # not read it fails in every environment.
  if [ "$mount_service" = true ] && { [ "$status" = unavailable ] || [ "$status" = forbidden ]; }; then
    echo "::error::Revision $REVISION mounts /v2, and the probe ended as $status without reading it."
    status=error
  fi
  if [ "$require_probe" = true ] && [ "$status" != warm ] && [ "$status" != error ]; then
    echo "::error::Revision $REVISION ended the probe as $status, and this environment requires every route to answer 200 before traffic moves."
    status=error
  fi
  echo "warm status=$status"
  if [ -n "${GITHUB_OUTPUT:-}" ]; then
    echo "status=$status" >>"$GITHUB_OUTPUT"
  else
    echo "status=$status"
  fi
  exit 0
}

# Waits the Retry-After seconds in the given headers file, or 5, up to the given deadline.
pause() {
  local headers="$1" until="$2" wait_seconds retry_after
  retry_after="$(tr -d '\r' <"$headers" 2>/dev/null | awk -F': *' 'tolower($1) == "retry-after" && $2 ~ /^[0-9]+$/ { print $2; exit }')"
  wait_seconds="${retry_after:-5}"
  if [ "$wait_seconds" -gt $((until - SECONDS)) ]; then
    wait_seconds=$((until - SECONDS))
  fi
  if [ "$wait_seconds" -gt 0 ]; then
    sleep "$wait_seconds"
  fi
}

# What the script cannot settle, such as a value from a secret, is an error and never off.
service_setting=DFO_V2_MOUNT_SERVICE
search_setting=DFO_V2_MOUNT_SEARCH
graph_setting=DFO_V2_MOUNT_GRAPH
if [ -f src/dfo_apis/readiness.py ] && [ -f src/dfo_apis/app.py ] \
  && ! grep -q "v2_mount_service" src/dfo_apis/app.py; then
  service_setting=""
  search_setting=DFO_DATASETS_SURFACE
  graph_setting=DFO_GRAPH_SURFACE
fi

revision_json="$(gcloud run revisions describe "$REVISION" \
  --region="$REGION" \
  --project="$PROJECT_ID" \
  --format=json 2>"$work/revision.err")" || revision_json=""

# Prints nothing when that cannot be settled, with the reason in revision.err.
setting_is_on() {
  if [ -n "$revision_json" ]; then
    python3 "$(dirname "$0")/revision_flag.py" "$1" \
      <<<"$revision_json" 2>"$work/revision.err" || true
  fi
}

mount_service=true
if [ -n "$service_setting" ]; then
  mount_service="$(setting_is_on "$service_setting")"
  if [ -z "$mount_service" ]; then
    echo "::error::Could not settle $service_setting on revision $REVISION, so the probe cannot tell whether it serves /v2: $(head -c 500 "$work/revision.err")"
    finish error
  fi
fi
serves_v1=true
if [ -f src/dfo_apis/readiness.py ] && [ ! -d src/dfo_apis/skills ]; then
  serves_v1=false
fi
if [ "$serves_v1" = false ] && [ "$mount_service" != true ]; then
  echo "::error::The image of revision $REVISION has no /api routes, and DFO_V2_MOUNT_SERVICE is off, so it serves neither API."
  finish error
fi
service_probe=/api/skills
if [ "$mount_service" = true ]; then
  service_probe=/v2
fi
echo "The v2 service is mounted: $mount_service on revision $REVISION, so the first probe reads $service_probe."
probes=("GET $service_probe")
if [ "$serves_v1" = true ]; then
  probes+=(
    "GET /api/graph/schema"
    "GET /api/graph/schema/terms/un_system"
    "POST /api/search/stated-scope"
  )
fi
if [ "$mount_service" = true ]; then
  mount_search="$(setting_is_on "$search_setting")"
  if [ -z "$mount_search" ]; then
    echo "::error::Could not settle $search_setting on revision $REVISION: $(head -c 500 "$work/revision.err")"
    finish error
  fi
  mount_graph="$(setting_is_on "$graph_setting")"
  if [ -z "$mount_graph" ]; then
    echo "::error::Could not settle $graph_setting on revision $REVISION: $(head -c 500 "$work/revision.err")"
    finish error
  fi
  if [ "$mount_search" = true ] && [ "$mount_graph" = true ]; then
    if [ "${ROLLBACK:-false}" = true ] && [ ! -f src/dfo_apis/readiness.py ]; then
      echo "Explicit rollback target predates v2 readiness; using its previous probes."
    else
      probes=("GET /v2" "GET /readyz/v2/schema" "GET /readyz/v2/un-terms" "GET /readyz/v2/stated-scope")
      require_probe=true
    fi
  fi
fi

described="$(gcloud run services describe "$SERVICE" \
  --region="$REGION" \
  --project="$PROJECT_ID" \
  --format=json 2>"$work/describe.err")" || described=""
# Two lines: the service URL, and the URL of the traffic entry carrying the tag
# on the revision. A missing one prints as an empty line.
urls="$(python3 -c '
import json, sys
try:
    status = json.loads(sys.argv[1]).get("status") or {}
except ValueError:
    status = {}
tagged = [
    e.get("url")
    for e in status.get("traffic") or []
    if e.get("tag") == sys.argv[2] and e.get("revisionName") == sys.argv[3] and e.get("url")
]
print(status.get("url") or "")
print(tagged[0] if tagged else "")
' "$described" "$PROBE_TAG" "$REVISION")"
url="$(sed -n 1p <<<"$urls")"
probe_url="$(sed -n 2p <<<"$urls")"
if [ -z "$url" ]; then
  echo "::warning::Could not read the URL of '$SERVICE', so revision $REVISION was not probed: $(head -c 500 "$work/describe.err")"
  finish unavailable
fi
if [ -z "$probe_url" ]; then
  echo "::error::No traffic entry of '$SERVICE' carries the tag '$PROBE_TAG' on revision $REVISION, so it cannot be probed, and any other URL reaches a different revision."
  finish error
fi
echo "Probing revision $REVISION at the URL of its '$PROBE_TAG' tag."


access_token="$(gcloud auth print-access-token 2>"$work/token.err")" || access_token=""
if [ -z "$access_token" ]; then
  echo "::warning::gcloud printed no access token, so revision $REVISION was not probed: $(head -c 500 "$work/token.err")"
  finish unavailable
fi

mint_attempts=0
while :; do
  mint_attempts=$((mint_attempts + 1))
  mint_status="$(curl -sS -o "$work/mint.json" -D "$work/mint.headers" -w '%{http_code}' --max-time 30 \
    -X POST "$iam_base/v1/projects/-/serviceAccounts/$DEPLOYER:generateIdToken" \
    -H "Authorization: Bearer $access_token" \
    -H "Content-Type: application/json" \
    --data "{\"audience\": \"$url\", \"includeEmail\": true}" 2>"$work/mint.err")" || mint_status="000"
  echo "generateIdToken attempt $mint_attempts answered $mint_status."
  case "$mint_status" in
    200) break ;;
    401 | 403)
      echo "::warning::generateIdToken answered $mint_status for $DEPLOYER, so revision $REVISION was not probed. The deployer needs roles/iam.serviceAccountOpenIdTokenCreator on itself (infra apis stack)."
      finish forbidden
      ;;
    000 | 429 | 5??)
      if [ "$mint_attempts" -lt 4 ]; then
        pause "$work/mint.headers" $((SECONDS + 30))
        continue
      fi
      ;;
  esac
  echo "::warning::generateIdToken answered $mint_status for $DEPLOYER after $mint_attempts attempt(s), so revision $REVISION was not probed: $(cat "$work/mint.json" "$work/mint.err" 2>/dev/null | head -c 500)"
  finish unavailable
done

# The token, then `yes` or `no` for whether its `aud` claim is the service URL.
minted="$(python3 -c '
import base64, json, sys
token = json.load(open(sys.argv[1]))["token"]
print(token)
try:
    payload = token.split(".")[1]
    claims = json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))
    print("yes" if claims.get("aud") == sys.argv[2] else "no")
except (IndexError, ValueError):
    print("no")
' "$work/mint.json" "$url")"
id_token="$(sed -n 1p <<<"$minted")"
echo "::add-mask::$id_token"
if [ "$(sed -n 2p <<<"$minted")" = yes ]; then
  echo "ID token aud claim: the service URL that describe returned."
else
  echo "::error::The ID token generateIdToken returned has an aud claim other than the service URL that describe returned, which Cloud Run requires on a tagged URL."
  finish error
fi

covered=0
outcome=warm

for probe in "${probes[@]}"; do
  method="${probe%% *}"
  path="${probe#* }"
  covered=$((covered + 1))
  curl_args=(-X "$method")
  if [ "$method" = POST ]; then
    curl_args+=(-H "Content-Type: application/json" --data "$stated_scope_body")
  fi
  end=$((SECONDS + route_seconds))
  attempts=0
  answered=false
  while :; do
    attempts=$((attempts + 1))
    remaining=$((end - SECONDS))
    if [ "$remaining" -lt 1 ]; then
      remaining=1
    fi
    max_time=$((remaining < 60 ? remaining : 60))
    status="$(curl -sS -o "$work/body" -D "$work/headers" -w '%{http_code}' \
      --max-time "$max_time" \
      "${curl_args[@]}" \
      -H "X-Serverless-Authorization: Bearer $id_token" \
      "$probe_url$path" 2>"$work/curl.err")" || status="000"
    echo "$method $path attempt $attempts answered $status."
    if [ "$status" != 000 ]; then
      answered=true
    fi

    case "$status" in
      200)
        break
        ;;
      401 | 403)
        echo "::warning::$path answered $status to a token whose aud claim is the service URL, so Cloud Run refused the token on the tagged URL, or the deployer lacks roles/run.invoker on '$SERVICE' (infra apis stack). Revision $REVISION was not probed."
        # The remaining routes would answer the same. An error an earlier route answered still
        # fails the deploy.
        if [ "$outcome" = error ]; then
          finish error
        fi
        finish forbidden
        ;;
      000 | 429 | 502 | 503 | 504)
        if [ "$SECONDS" -ge "$end" ] && [ "$answered" = false ]; then
          echo "::error::$path never answered in $attempts attempt(s) and ${route_seconds} s, so revision $REVISION hangs; probing stops here."
          finish error
        fi
        if [ "$SECONDS" -ge "$end" ] && [ "$path" = /v2 ]; then
          echo "::error::/v2 still answered $status after $attempts attempt(s) and ${route_seconds} s, and the service document must answer 200 before traffic moves."
          outcome=error
          break
        fi
        if [ "$SECONDS" -ge "$end" ]; then
          echo "::warning::$path still answered $status after $attempts attempt(s) and ${route_seconds} s; its build runs on for the next request."
          if [ "$outcome" = warm ]; then
            outcome=slow
          fi
          break
        fi
        pause "$work/headers" "$end"
        ;;
      404)
        code="$(python3 -c 'import json, sys
try:
    print(json.load(open(sys.argv[1])).get("cause", {}).get("code", ""))
except Exception:
    print("")' "$work/body")"
        if [ "$path" = "$un_terms" ] && [ "$code" = origin_not_served ]; then
          echo "$path answered 404 origin_not_served: this deployment does not serve the route, so it is skipped."
          break
        fi
        echo "::error::$path answered 404 on revision $REVISION: $(head -c 500 "$work/body")"
        outcome=error
        break
        ;;
      *)
        echo "::error::$path answered $status on revision $REVISION: $(head -c 500 "$work/body")"
        outcome=error
        break
        ;;
    esac
  done
done

if [ "$covered" -ne "${#probes[@]}" ] || [ "$covered" -eq 0 ]; then
  echo "::error::probed $covered of ${#probes[@]} routes."
  finish error
fi

finish "$outcome"
