#!/bin/bash
# A12b: A10 concurrent periodic HTP-lane profiles for L lanes (proxies on the first L cores of A10_PROXY)
A=/scratch2/dima/vsros_sweep/a9_ventuno; P=/scratch2/dima/k3_rt/venv/bin/python; export PATH=/usr/local/bin:/usr/bin:/bin
SSHO="-o BatchMode=yes -p 22624 -i $HOME/.ssh/ventuno_q"; D=/home/arduino/vq/vsros/a9
NETS=${NETS_OVR:-dronet,dronet_sb,dronet_sc,dronet_sd,dronet_se,dronet_sf,dronet_sg,yolov8_nano,yolov8_nano_sc,yolov8_nano_se,yolov8_nano_sf,fastdepth,mlp_control,mlp_control_sd,mlp_control_sf}
for L in ${LANES:-2 3 6}; do
 CH=$(( 30 / (L + 1) )); [ $CH -lt 1 ] && CH=1
 IFS=, read -ra ALL <<< "$NETS"
 for ((c0=0; c0<${#ALL[@]}; c0+=CH)); do
  SUB=$(IFS=,; echo "${ALL[*]:$c0:$CH}")
  N=L$L/${CPFX:-c}$c0; IFS=, read -ra PC <<< "$A10_PROXY"; H=(16 17 19 20 21 22 23); F=""
  for ((k=0;k<L;k++)); do F="$F${F:+,}${H[$k]}:${PC[$k]}"; done
  CP=$(echo 0 1 2 3 | tr ' ' '\n' | grep -vxF -f <(printf '%s\n' "${PC[@]:0:$L}") | paste -sd,); CE=$(echo 4 5 6 7 | tr ' ' '\n' | grep -vxF -f <(printf '%s\n' "${PC[@]:0:$L}") | paste -sd,)
  VQ_A9_CORES="B=$CP;L=$CE" $P $A/scripts/a10_prof.py tables $N $SUB $L > /dev/null
  ssh $SSHO arduino@127.0.0.1 "mkdir -p $D/a10x/prof/$N"; rsync -a -e "ssh $SSHO" $A/a10x/prof/$N/ arduino@127.0.0.1:$D/a10x/prof/$N/
  BT=$(sed "s#tables/#$D/a10x/prof/$N/tables/#g" $A/a10x/prof/$N/tables.list)
  /scratch/dima/ventuno/scripts/vq_lock.sh a9_a10L${L}_$c0 "bash $D/board/a10walk.sh $D/a10x/prof/$N models.txt $BT tr --proxy-cpu $F --qnn-poll-us 9999" > /dev/null
  rsync -a -e "ssh $SSHO" arduino@127.0.0.1:$D/a10x/prof/$N/ $A/a10x/prof/$N/; grep -E "rc=|k3mm:" /scratch/dima/ventuno/logs/a9_a10L${L}_$c0.log | head -3
  echo "L$L proxies $F cpu_p $CP cpu_e $CE $($P $A/scripts/a10_prof.py parse $N)"
 done
 $P - <<EOP
import json, glob
P = {}
for f in sorted(glob.glob("$A/a10x/prof/L$L/[cr]*/profile.json")): P.update(json.load(open(f)))
json.dump(P, open("$A/a10x/prof/L$L/profile.json", "w"), indent=1)
EOP
done
