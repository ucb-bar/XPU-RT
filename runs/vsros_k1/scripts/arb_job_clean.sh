#!/bin/bash
# ARBITER JOB (board k1): remove one cell's binaries and ROS dirs from the board.
export PATH=/usr/local/bin:/usr/bin:/bin; CELL=$1
$ARBITER_SSH "rm -f /root/dima_vsros_k1/xpurt/xpurtcp_$CELL /root/dima_vsros_k1/xpurt/xpurtcpl_$CELL; rm -rf /root/dima_vsros_k1/ros/$CELL /root/dima_vsros_k1/rost/$CELL; rm -f /root/dima_vsros_k1/run_out_*.gz"; echo CLEAN_OK $CELL
