#!/usr/bin/env bash
set -eu
here=$(cd "$(dirname "$0")" && pwd)
: "${LOGS:?supply an empty log directory}"
arm() {
  export DB=$3 CPU=$4 MODE=$1 ENGINE=$4 READER=$4
  echo "$1$2 cpu=$4 db=$3 $(date -u)"
  bash "$here/run.sh" > "$LOGS/$1$2.log" 2>&1 || { tail -32 "$LOGS/$1$2.log"; return 1; }
  echo "finished $1$2 $(date -u)"
}
round() {
  arm "$2" "$1" 2 4 & a=$!
  arm "$3" "$1" 3 6 & b=$!
  arm "$4" "$1" 8 9 & c=$!
  failed=0
  for pid in "$a" "$b" "$c"; do wait "$pid" || failed=1; done
  return "$failed"
}
export ORDERED_WIDTHS=1,6
round 1 off control direct
export ORDERED_WIDTHS=6,1
round 2 direct off control
export ORDERED_WIDTHS=1,6
round 3 control direct off
