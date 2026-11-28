# one multiplexed ssh connection to the K3 (coordinator request 2026-11-27: less sshd pressure)
SSHO="-o BatchMode=yes -o ControlMaster=auto -o ControlPath=$HOME/.ssh/cm/k3mmkopt-%r@%h -o ControlPersist=120 -o ConnectTimeout=30 -o ServerAliveInterval=15"
