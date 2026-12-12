#!/usr/bin/env bash
# E2: build the 13 mint-live-parity definitions under each variation, two builds per process.
# Usage: bash docs/design-review/experiments/rebuild-determinism/run_variations.sh [OUTDIR]
set -u
cd /home/user/apis
HERE=docs/design-review/experiments/rebuild-determinism
OUT=${1:-/tmp/claude-0/s/798083557427/scratchpad/rebuild-determinism/runs}
mkdir -p "$OUT"
run() {
  local name=$1; shift
  rm -f "$OUT/$name.jsonl"
  env "$@" E2_OUT="$OUT/$name.jsonl" PYTHONPATH=$HERE \
    .venv/bin/python -m pytest -q -p no:cacheprovider -p e2_plugin \
    tests/observations/test_mint_live_parity.py 2>&1 | tail -1 | sed "s/^/$name: /"
}
run base_a PYTHONHASHSEED=0
run base_b PYTHONHASHSEED=0
run seed_1 PYTHONHASHSEED=1
run seed_random PYTHONHASHSEED=random
run rows_reversed PYTHONHASHSEED=0 E2_ROW_ORDER=reverse
run facets_reversed PYTHONHASHSEED=0 E2_FACET_ORDER=reverse
run labels_edited PYTHONHASHSEED=0 E2_LABELS=edit
run release_alt PYTHONHASHSEED=0 E2_RELEASE=alt
run clock_2031 PYTHONHASHSEED=0 E2_CLOCK=2031-03-01
run window_open PYTHONHASHSEED=0 E2_WINDOW=open
run window_open_clock_2020 PYTHONHASHSEED=0 E2_WINDOW=open E2_CLOCK=2020-06-01
run window_open_clock_2031 PYTHONHASHSEED=0 E2_WINDOW=open E2_CLOCK=2031-03-01
