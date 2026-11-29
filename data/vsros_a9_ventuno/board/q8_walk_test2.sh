#!/bin/bash
D=/home/arduino/vq/vsros/a9; T=$D/profile/periodic/b7; cd $T
grep -E "viplanner|clipseg" models.txt > m_vc.txt
WALKER=k3ir_a20 HTPDIR=htp_q8 PROXY=16:2 bash $D/board/walkq.sh $T m_vc.txt $T/tables/prof_viplanner_H1.txt,$T/tables/prof_clipseg_H1.txt tvc > /dev/null 2>&1; echo vc $(grep -E "fail|RESULT" tvc.log | cut -c1-60 | tr '\n' ' ')
grep -E "clipseg|da2_depth" models.txt > m_cd.txt
WALKER=k3ir_a20 HTPDIR=htp_q8 PROXY=16:2 bash $D/board/walkq.sh $T m_cd.txt $T/tables/prof_da2_depth_H1.txt,$T/tables/prof_clipseg_H1.txt tcd > /dev/null 2>&1; echo cd $(grep -E "fail|RESULT" tcd.log | cut -c1-60 | tr '\n' ' ')
