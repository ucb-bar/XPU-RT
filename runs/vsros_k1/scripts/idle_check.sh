#!/bin/bash
# Per-core busy % on the K1 over 2 s from /proc/stat; prints max busy core and top processes.
export PATH=/usr/local/bin:/usr/bin:/bin
timeout 30 ssh k1 'a=$(grep "^cpu[0-9]" /proc/stat); sleep 2; b=$(grep "^cpu[0-9]" /proc/stat);
paste <(echo "$a") <(echo "$b") | awk "{n=NF/2; t1=0;t2=0; for(i=2;i<=n;i++){t1+=\$i; t2+=\$(i+n)}; i1=\$5+\$6; i2=\$(5+n)+\$(6+n); busy=100*(1-(i2-i1)/(t2-t1)); printf \"%s=%.1f \", \$1, busy; if(busy>m)m=busy} END{printf \"MAXBUSY=%.1f\n\", m}";
ps -eo pid,user,pcpu,etimes,comm --sort=-pcpu | sed -n 2,5p | tr "\n" ";"; echo'
