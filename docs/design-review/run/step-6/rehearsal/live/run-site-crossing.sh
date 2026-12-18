#!/usr/bin/env bash
set -euo pipefail
scratch=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
node_bin=$(command -v node)
logs="$scratch/logs/v2-crossing"
(cd "$scratch/sdk/typescript" && "$node_bin" -e "import('fzstd').then(() => console.log('fzstd available'))")
PYTHONUNBUFFERED=1 "$scratch/apis/.venv/bin/python" "$scratch/local-relay.py" > "$logs/relay.log" 2>&1 &
relay_pid=$!
trap 'kill "$relay_pid" 2>/dev/null || true' EXIT
for tries in {1..20}; do
  kill -0 "$relay_pid"
  if curl -sf 'http://127.0.0.1:58092/v2/datasets/spec_7f535e528a2a527aa54b316d4eccbb6e' >/dev/null; then break; fi
  sleep 1
done
curl -sf 'http://127.0.0.1:58092/v2/datasets/spec_7f535e528a2a527aa54b316d4eccbb6e' >/dev/null
"$scratch/sdk/python/.venv/bin/python" "$scratch/sdk/v2-site-crossing.py" write 2>&1 | tee "$logs/python-write.log"
"$node_bin" "$scratch/sdk/typescript/v2-site-crossing.ts" 2>&1 | tee "$logs/typescript-crossing.log"
"$scratch/sdk/python/.venv/bin/python" "$scratch/sdk/v2-site-crossing.py" verify 2>&1 | tee "$logs/python-read.log"
