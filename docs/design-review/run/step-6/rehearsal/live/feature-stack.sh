#!/usr/bin/env bash
set -euo pipefail
work=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
project=$(cat "$work/project")
clean_env=(env -i HOME="$HOME" PATH="$PATH" COMPOSE_PROJECT_NAME="$project")
cd "$work/apis"
case "${1:-}" in
  up)
    "${clean_env[@]}" scripts/local-stack/stack.sh up
    "${clean_env[@]}" scripts/local-stack/stack.sh seed
    "${clean_env[@]}" scripts/local-stack/stack.sh stop-api
    ;;
  stop-api)
    "${clean_env[@]}" scripts/local-stack/stack.sh stop-api
    ;;
  down)
    "${clean_env[@]}" scripts/local-stack/stack.sh down
    exit
    ;;
  start-v2) ;;
  *) printf 'usage: %s up|start-v2|stop-api|down\n' "$0" >&2; exit 2 ;;
esac
if [[ "$1" != stop-api ]]; then
  "${clean_env[@]}" DFO_V2_MOUNT_DATASETS=1 DFO_V2_MOUNT_JOBS=1 DFO_V2_MOUNT_SERVICE=1 DFO_V2_IDENTITY=1 DFO_V2_KEEPING=1 DFO_V2_LIVE_SLOT_PASS=1 DFO_V2_DEFINITION_ROWS=1 scripts/local-stack/stack.sh start-v2
fi
