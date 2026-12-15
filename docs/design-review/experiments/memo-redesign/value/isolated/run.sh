#!/usr/bin/env bash
# Run from the APIs candidate root. Both database and app have networking disabled.
set -euo pipefail
: "${IMAGE:?supply a local Linux amd64 engine + eval image}" "${B:?supply the absolute bank path}"
test -f "$B/manifest.json"
test -f src/dfo_apis/stores/database/migrations/1000_memo.sql
here=$(cd "$(dirname "$0")" && pwd)
out=$(mktemp -d)
echo "Results in $out"
app() {
  docker run --pull=never --rm --user 0:0 --platform linux/amd64 --network none \
    --cpuset-cpus="${CPU:-0}" --memory=4g --memory-swap=4g --tmpfs /scratch:mode=1777,size=512m \
    -v "$vol:/dbsock" -v "$PWD/src:/source:ro" -v "$B:/inputs:ro" -v "$here:/trial:ro" \
    -v "$PWD/corpus:/corpus:ro" -v "$PWD/packages:/packages:ro" \
    -e DFO_BUILD_COMMIT=unknown -e PYTHONHASHSEED=0 -e PYTHONPATH=/source:/packages/dfo-data-tools/src \
    -e RESOLVEKIT_OFFLINE=1 -e HOME=/scratch -e CLIENTS="${CLIENTS:-6}" -e ADAPTER="$adapter" "$IMAGE" "$@"
}
for adapter in ${ORDER:-thread process}; do
  [[ "$adapter" == thread || "$adapter" == process ]]
  (
    vol=$(docker volume create)
    db=
    cleanup() {
      if [[ -n "$db" ]]; then docker stop "$db" >/dev/null || echo "Check database teardown for $db" >&2; fi
      for i in {1..20}; do
        if docker volume rm "$vol" >/dev/null 2>&1; then return; fi
        sleep 1
      done
      echo "Could not remove scratch socket volume $vol" >&2
      return 1
    }
    trap cleanup EXIT
    db=$(docker run --pull=never --network none -d --rm -e POSTGRES_HOST_AUTH_METHOD=trust \
      -v "$vol:/var/run/postgresql" --tmpfs /var/lib/postgresql postgres:18 -c listen_addresses='')
    for i in {1..60}; do
      if docker exec "$db" pg_isready -U postgres >/dev/null &&
          [[ $(docker exec "$db" cat /proc/1/comm) == postgres ]]; then break; fi
      sleep 1
    done
    docker exec -i "$db" psql -U postgres -1 -v ON_ERROR_STOP=1 -c 'CREATE SCHEMA datasets' -f - \
      <src/dfo_apis/stores/database/migrations/1000_memo.sql
  app sh -ec '
    mkdir /scratch/bank
    ln -s /inputs/* /scratch/bank/
    cp -R /inputs/.resolvekit /scratch/bank/
    chmod -R u+rwX /scratch/bank/.resolvekit
    grep Cpus_allowed_list /proc/self/status
    cat /sys/fs/cgroup/memory.max
    python /trial/paired.py /scratch/bank /dbsock/.s.PGSQL.5432 /scratch/run.jsonl "$1" .05
    cat /sys/fs/cgroup/memory.peak
    cat /scratch/run.jsonl' run "${COUNT:-36}" > "$out/$adapter.out"
  if [[ "$adapter" == process ]]; then app python /trial/controls.py /dbsock/.s.PGSQL.5432; fi
  )
done
python3 "$here/report.py" "$out/thread.out" "$out/process.out"
