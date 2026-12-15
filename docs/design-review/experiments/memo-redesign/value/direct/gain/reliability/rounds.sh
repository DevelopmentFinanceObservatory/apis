set -eu
: "${IMAGE:?}" "${LOGS:?}" "${W:?}"
arm(){
 export CPU=$1 ENGINE=$1 READER=$1 DB=$2 MODE=control
 if [ "$3" = off ];then export MODE=off;fi
 if [ "$3" = old ];then cd "$W/oldapp";else cd "$W/proposed";fi
 bash "$W/footprint/run.sh" > "$LOGS/$3$4.log" 2>&1 || { tail -25 "$LOGS/$3$4.log";return 1; }
 echo "finished $3$4 $(date -u)"
}
round(){
 arm 4 2 "$2" "$1" & a=$!
 arm 6 3 "$3" "$1" & b=$!
 arm 9 8 "$4" "$1" & c=$!
 fail=0
 for pid in "$a" "$b" "$c"; do wait "$pid" || fail=1;done
 return "$fail"
}
export ORDERED_WIDTHS=1,6
round 1 off old new
export ORDERED_WIDTHS=6,1
round 2 new off old
export ORDERED_WIDTHS=1,6
round 3 old new off
