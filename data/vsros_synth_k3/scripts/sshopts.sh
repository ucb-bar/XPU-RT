# one multiplexed ssh connection to the K3; garden's /ecad PATH entries break execvp on the board
SSHO="-o BatchMode=yes -o ControlMaster=auto -o ControlPath=$HOME/.ssh/cm/k3synth-%r@%h -o ControlPersist=120 -o ConnectTimeout=30 -o ServerAliveInterval=15"
export PATH=/usr/local/bin:/usr/bin:/bin
