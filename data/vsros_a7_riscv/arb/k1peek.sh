#!/bin/bash
# A7 K1 arbiter job: print the tail of a vendor run's stdout and the node logs (diagnostics of a hung run). k1peek.sh NAME
$ARBITER_SSH "tail -30 /root/dima_vsros_a7_k1/run/$1.stdout; ls -la /root/dima_vsros_a7_k1/run/ | tail -5"
