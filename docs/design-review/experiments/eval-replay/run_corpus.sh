#!/usr/bin/env bash
# Run the offline corpus once with the capture plugin.
# Usage: run_corpus.sh <label> <PYTHONHASHSEED> [env-file]
# Writes <scratch>/<label>.jsonl (captured events and call keys), <label>.log and <label>.time.
set -uo pipefail
label="$1"; seed="$2"; envfile="${3:-}"
repo=/home/user/apis
here="$repo/docs/design-review/experiments/eval-replay"
scratch="${SCRATCH:-/tmp/claude-0/s/798083557427/scratchpad/eval-replay}"
mkdir -p "$scratch"
rm -f "$scratch/$label.jsonl" "$scratch/$label.prompts.jsonl"
extra=()
if [[ -n "$envfile" ]]; then mapfile -t extra < "$envfile"; fi
cd "$repo"
start=$(date +%s.%N)
env "${extra[@]}" PYTHONPATH="$here" CAPTURE_OUT="$scratch/$label.jsonl" \
  CAPTURE_PROMPTS="$scratch/$label.prompts.jsonl" PYTHONHASHSEED="$seed" \
  .venv/bin/python -m pytest -p capture_plugin -p no:cacheprovider -q \
  tests/eval/test_corpus_offline.py > "$scratch/$label.log" 2>&1
rc=$?
end=$(date +%s.%N)
echo "rc=$rc wall_s=$(echo "$end - $start" | bc)" > "$scratch/$label.time"
cat "$scratch/$label.time"
