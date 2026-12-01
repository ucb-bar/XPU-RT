#!/bin/bash
# idle_k1.sh: wait (<= 600 s) until every K1 hart is < 20 % busy over 2 s; exit 75 otherwise. Serial-use etiquette.
t0=$(date +%s)
while :; do
  a=$(grep "^cpu[0-9]" /proc/stat); sleep 2; b=$(grep "^cpu[0-9]" /proc/stat)
  m=$(paste <(echo "$a") <(echo "$b") | awk '{n=NF/2; t1=0;t2=0; for(i=2;i<=n;i++){t1+=$i; t2+=$(i+n)}; i1=$5+$6; i2=$(5+n)+$(6+n); busy=100*(1-(i2-i1)/(t2-t1)); if(busy>m)m=busy} END{printf "%d", m}')
  [ "$m" -lt 20 ] && { echo "idle maxbusy=$m"; exit 0; }
  [ $(( $(date +%s) - t0 )) -gt ${IDLE_MAX_WAIT_S:-600} ] && { echo "busy maxbusy=$m" >&2; exit 75; }
  sleep 3
done
