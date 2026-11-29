#!/bin/bash
# sync_run.sh : board/ (models, tables) -> /home/arduino/vq/xpurt/run
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20 -p 22624 -i $HOME/.ssh/ventuno_q"
$SSH arduino@127.0.0.1 "mkdir -p /home/arduino/vq/xpurt/run"
rsync -a -e "$SSH" /scratch/dima/ventuno/xpurt/board/ arduino@127.0.0.1:/home/arduino/vq/xpurt/run/
