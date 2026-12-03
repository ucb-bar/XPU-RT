#!/bin/bash
# garden: WRITE the board-in-the-loop session jobs (no submit): batch/bil_TAG.sh per (config, keep-warm, cell), as vq-integ's
# bil_all2.sh (v3 m2 / m3v3 keep-warm 0 / 30, v4 v4m3 keep-warm 30; rubble 0.5, stairs 0.3, rough 1.0) + the v4 split arms
# (v4m3s = v4m3 on the split, n512s = N512 H25 D4 on the split at 50 Hz), all on bin/$BIN. Also writes batch/bil_TAG.args (client).
W=/scratch2/dima/vq_integ2; BIN=${BIN:-xw_interp_vqa9_i5}
GP="17=0.10,18=0.27,63=1,64=40,65=0.02,66=1.0"; GW="$GP,31=-0.7,32=0.7,33=-0.3,34=2.4,35=-2.75,36=-0.95"
for CELL in rubble:0.5 stairs:0.3 rough:1.0; do
  for X in "m2 0" "m2 30" "m3v3 0" "m3v3 30" "v4m3 30" "v4m3s 30" "n512s 30"; do set -- $X; CFG=$1; KW=$2; TAG=${CFG}_kw${KW}_${CELL/:/_}
    J=$W/batch/bil_$TAG.sh; [ -e $J ] && { echo "exists: $J"; continue; }
    case $CFG in
      m2) A="--N 512 --H 25 --hn 5 --nd 2"; P=$GP; MOD=bil.models; MDL=m2@G; TB=m2;;
      m3v3) A="--N 512 --H 25 --hn 5 --nd 4 --replan 2 --latency 1"; P=$GP; MOD=bil.models; MDL=m3v3@G; TB=m3v3;;
      v4m3) A="--N 256 --H 25 --hn 5 --nd 4 --jrange wide"; P=$GW; MOD=bil_v4.models; MDL=v4m3@G; TB=v4m3;;
      v4m3s) A="--N 256 --H 25 --hn 5 --nd 4 --jrange wide"; P=$GW; MOD=bil_v4s.models; MDL=v4m3@S; TB=v4m3s;;
      n512s) A="--N 512 --H 25 --hn 5 --nd 4 --jrange wide"; P=$GW; MOD=bil_n512s.models; MDL=m3v3@S; TB=n512s;;
    esac
    { echo '#!/bin/bash'; printf 'export BIL_SOCK=%q BIL_TABLE=%q BIL_MODEL=%q BIL_MODELS=%q BIL_KW=%q BIL_P=%q BIL_TAG=%q BIL_BIN=%q\n' \
        $W/sock/$TAG.sock $TB $MDL $MOD $KW "$P" $TAG $BIN; echo "exec bash $W/scripts/bil_session.sh"; } > $J
    echo "--planner board --cells $CELL --seeds 0,1 $A" > $W/batch/bil_$TAG.args
    chmod a+r $J $W/batch/bil_$TAG.args; echo "wrote $J"
  done
done
