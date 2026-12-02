#!/bin/bash
# started by bil_session.sh's socat per client connection: the walker on the board with the served gmpc model on fds 3 / 4
# (= this ssh session's stdin / stdout); the walker's own stdout / stderr go to a log on the board.
exec $ARBITER_SSH "cd /home/arduino/dima_vq_integ && source /home/arduino/vq/env.sh >/dev/null 2>&1; export OCL_ICD_VENDORS=/etc/OpenCL/vendors/adrenocl.icd ADSP_LIBRARY_PATH=\"/home/arduino/dima_vq_integ/skel_def;\$ADSP_LIBRARY_PATH\"; mkdir -p out/bil; exec 3<&0 4>&1; trap \"\" HUP PIPE; GMPC_SERVE=$BIL_MODEL GMPC_KEEPWARM_MS=$BIL_KW GMPC_P=$BIL_P exec bin/xw_interp_vqa9_b mm --platform vq --backend neon --models tabs/bil.models --tables tabs/bil/$BIL_TABLE.table --out out/bil/$BIL_TAG --proxy-cpu 16:7,18:6 --fifo 20 --power 1 > out/bil/$BIL_TAG.log 2>&1"
