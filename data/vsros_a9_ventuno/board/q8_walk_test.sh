#!/bin/bash
D=/home/arduino/vq/vsros/a9; T=$D/profile/periodic/b7; cd $T
grep -E "viplanner" models.txt > m_vipl.txt
WALKER=k3ir_a20 HTPDIR=htp_q8 PROXY=16:2 bash $D/board/walkq.sh $T m_vipl.txt $T/tables/prof_viplanner_H1.txt tv 2>&1 | head -5; grep -E "fail|RESULT" tv.log | head
grep -E "viplanner|da2_depth" models.txt > m_vd.txt
WALKER=k3ir_a20 HTPDIR=htp_q8 PROXY=16:2 bash $D/board/walkq.sh $T m_vd.txt $T/tables/prof_viplanner_H1.txt,$T/tables/prof_da2_depth_H1.txt tvd 2>&1 | head -3; grep -E "fail|RESULT" tvd.log | head
