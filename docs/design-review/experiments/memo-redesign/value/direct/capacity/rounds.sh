#!/usr/bin/env bash
set -eu
here=$(cd "$(dirname "$0")" && pwd)
: "${LOGS:?supply an empty log directory}"
arm() {
  local name=$1$2
  export DB=$3 CPU=$4,$5 MODE=control ENGINE=$4 READER=$4
  case "$1" in
    one) ;;
    two) export ENGINE=$CPU READER=$CPU ;;
    split) export MODE=direct READER=$5 ;;
    *) return 1 ;;
  esac
  echo "$name engine=$ENGINE reader=$READER db=$DB $(date -u)"
  bash "$here/run.sh" > "$LOGS/$name.log" 2>&1 || { tail -18 "$LOGS/$name.log"; return 1; }
  echo "finished $name $(date -u)"
}
round() {
  arm "$2" "$1" 2 4 5 & a=$!
  arm "$3" "$1" 3 6 7 & b=$!
  arm "$4" "$1" 8 9 10 & c=$!
  failed=0
  for pid in "$a" "$b" "$c"; do wait "$pid" || failed=1; done
  return "$failed"
}
status=0
round 1 one two split || status=1
round 2 split one two || status=1
round 3 two split one || status=1
exit "$status"
