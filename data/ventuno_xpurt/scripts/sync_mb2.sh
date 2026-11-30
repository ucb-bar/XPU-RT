#!/bin/bash
# sync_mb.sh [make target]: ModelBlaster ventuno-xpurt sources -> board /home/arduino/vq/xpurt/mb2, build natively there
MB=/scratch2/dima/ventuno_xpurt/modelblaster
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20 -p 22624 -i $HOME/.ssh/ventuno_q"
$SSH arduino@127.0.0.1 "mkdir -p /home/arduino/vq/xpurt/mb2/harness_k3ir /home/arduino/vq/xpurt/mb2/runtime"
rsync -a -e "$SSH" $MB/harness_k3ir/src $MB/harness_k3ir/Makefile arduino@127.0.0.1:/home/arduino/vq/xpurt/mb2/harness_k3ir/
rsync -a -e "$SSH" $MB/runtime/*.h $MB/runtime/*.c arduino@127.0.0.1:/home/arduino/vq/xpurt/mb2/runtime/
$SSH arduino@127.0.0.1 "cd /home/arduino/vq/xpurt/mb2/harness_k3ir && make ${1:-ventuno} 2>&1 | grep -E 'error|warning: impl|Error' ; ls -la build/ | grep -E 'k3ir_vq|xk_probe'"
