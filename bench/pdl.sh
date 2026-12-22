#!/bin/bash
# parallel ranged download: pdl.sh URL OUT [N]; keeps already-downloaded prefix of OUT
set -e
URL=$1; OUT=$2; N=${3:-8}
SIZE=$(curl -sIL "$URL" | grep -i '^content-length' | tail -1 | tr -dc 0-9)
HAVE=$(stat -c %s "$OUT" 2>/dev/null || echo 0)
REST=$((SIZE-HAVE)); CH=$(( (REST+N-1)/N ))
echo "size $SIZE have $HAVE chunks $N x $CH"
for i in $(seq 0 $((N-1))); do
  S=$((HAVE+i*CH)); E=$((S+CH-1)); [ $E -ge $SIZE ] && E=$((SIZE-1))
  curl -sL --retry 5 -r $S-$E -o "$OUT.part$i" "$URL" &
done
wait
for i in $(seq 0 $((N-1))); do cat "$OUT.part$i" >> "$OUT"; rm "$OUT.part$i"; done
[ $(stat -c %s "$OUT") -eq $SIZE ] && echo DONE || echo SIZE_MISMATCH
