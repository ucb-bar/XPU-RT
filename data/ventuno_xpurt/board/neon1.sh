#!/bin/bash
# neon1.sh : NEON CPU kind in the walker: unit counts, isolated profiles (back-to-back) of loco / viplanner on B1, B2, B4, L4
cd /home/arduino/vq/xpurt/run; mkdir -p out profn
B=/home/arduino/vq/xpurt/mb2/k3ir_vqx
python3 - <<'P'
import mm_tools as mt
for node,mk,u in (('loco','loco@B',1),('viplanner','vipl@B',2)):
    ents=mt.chain_entries(node,[(0,u)],[0],root_gate=False); ents[0].preds=[(0,1)]
    mt.write_table(f'profn/u_{node}.txt',0.0,1,0,0.0,[(node,node,0.0,0.0)],1,ents)
P
$B mm --platform vq --backend neon --models models_neon.txt --tables profn/u_loco.txt --out out/nu --units 2>/dev/null | grep -E '^MMMODEL (loco|vipl)@[BL]' > out/neon_units.txt
cat out/neon_units.txt
python3 - <<'P'
import re, json, mm_tools as mt, vq_tools as vt
U={l.split()[1]: int(re.search(r'units=(\d+)',l).group(1)) for l in open('out/neon_units.txt')}
G=json.load(open('groups.json'))
for k,n in U.items(): G[k]={'groups':[[0,n]]}
json.dump(G,open('groups_neon.json','w'),indent=1)
names=vt.proftables(G,{'loco':'loco','viplanner':'vipl'},{'B':[1,2,4],'L':[4]},6,1,'profn')
open('profn/list.txt','w').write(','.join(f'profn/{n}.txt' for n in names))
P
WALKER=$B MODELS=models_neon.txt bash vqmm.sh profn $(cat profn/list.txt) --backend neon 2>&1 | sed 's#^#  #' 
