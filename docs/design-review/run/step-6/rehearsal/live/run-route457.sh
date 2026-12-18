#!/usr/bin/env bash
set -euo pipefail
work=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
container="$(cat "$work/project")-site-db"
site_pid=''
stop_site() {
    if [[ -n "$site_pid" ]]; then
        kill "$site_pid" 2>/dev/null || true
        wait "$site_pid" 2>/dev/null || true
        site_pid=''
    fi
}
cleanup() {
    stop_site
    docker rm -f "$container" >/dev/null 2>&1 || true
}
trap cleanup EXIT
stop_site
docker run -d --rm --name "$container" -e POSTGRES_PASSWORD=postgres -p 127.0.0.1:55439:5432 postgres:18 >/dev/null
for _ in {1..30}; do
    if docker exec "$container" pg_isready -h 127.0.0.1 -U postgres >/dev/null 2>&1; then break; fi
    sleep 1
done
(cd "$work/site" && PGHOST=127.0.0.1 PGPORT=55439 node db/migrate-local.ts) 2>&1 | tee "$work/logs/route457-site-db.log"
retirement='[]'
notice='{"datasets":{"deprecated_at":"2027-01-01T00:00:00Z","sunset_at":"2027-07-01T00:00:00Z"},"share-slots":{"deprecated_at":"2027-01-01T00:00:00Z","sunset_at":"2027-07-01T00:00:00Z"}}'
auth_secret=$(openssl rand -hex 32)
caller_hmac=$(openssl rand -hex 32)
for mode in notice retirement; do
    if [[ "$mode" == retirement ]]; then
        retirement='["datasets","components","share-writes","share-slots","search","graph"]'
    fi
    (cd "$work/site" && exec env -i HOME="$HOME" PATH="$PATH" NEXT_TELEMETRY_DISABLED=1 SEARCH_API_BASE=http://127.0.0.1:58090 V2_VERSIONS_ENABLED=true V1_ROUTE_NOTICES="$notice" V1_ROUTE_RETIREMENTS="$retirement" DFO_CALLER_PRINCIPAL=local-caller-principal CALLER_HMAC_KEY="$caller_hmac" TRUSTED_PROXY_HOPS=0 RATE_LIMIT_API=100000 DATABASE_URL=postgresql://website_runtime:website_runtime_dev_password@127.0.0.1:55439/website BETTER_AUTH_URL=http://127.0.0.1:58091 BETTER_AUTH_SECRET="$auth_secret" ./node_modules/.bin/next dev -H 127.0.0.1 -p 58091) > "$work/logs/route457-site-$mode.log" 2>&1 &
    site_pid=$!
    for _ in {1..90}; do
        kill -0 "$site_pid"
        if curl -sf 'http://127.0.0.1:58091/v2/datasets/spec_7f535e528a2a527aa54b316d4eccbb6e' >/dev/null; then break; fi
        sleep 1
    done
    "$work/apis/.venv/bin/python" "$work/route457-live.py" "$mode" 2>&1 | tee "$work/logs/route457-$mode.log"
    if [[ "$mode" == retirement ]]; then bash "$work/run-site-crossing.sh"; fi
    stop_site
done
