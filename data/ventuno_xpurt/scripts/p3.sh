P=/home/arduino/vq/xpurt/mb/harness_k3ir/build/xk_probe
K=/home/arduino/vq/xpurt/mb/harness_k3ir/build/k3ir_vq
M=/home/arduino/vq/models
cd /home/arduino/vq/xpurt/k3ir
echo "model loco ddpm 1 1 dlm/int8/pk dlm/win_5.bin dlm/sched_5.bin dlm/temb.bin" > models_loco.txt
for cs in "0" "0 1 2 3" "4" "4 5 6 7"; do
  n=$(echo $cs | wc -w); l=""; for c in $cs; do l="$l
l $c 1 0"; done
  printf "MMTABLE 1\nhyper_ms 0 epochs 6 warm 1 dur_s 0\nnodes 1\nnode loco loco 0 0\njobs 1 entries 1\ne 0 0 0 0 0 0 926 0 1 1 0 0 0 $n $cs 0\nlists $n$l\n" > t_loco_$n_${cs// /}.txt
  echo "== k3ir ref loco on cpus $cs"; $K mm --models models_loco.txt --tables t_loco_$n_${cs// /}.txt --out o_loco | grep -E 'RESULT|ERR|k3mm'
  python3 -c "
import csv; r=list(csv.DictReader(open('o_loco.0.csv'))); print('job_ms', [round((int(x['end_ns'])-int(x['start_ns']))/1e6,1) for x in r])"
done
echo "== aggr: clip on HTP, triad on A78 0-3"; $P aggr $M/clip/ctx/clip_fp16.bin --cpus 0-3 --n 40 --cpu 7 | grep RESULT
echo "== aggr: dlm on HTP, triad on 0-3"; $P aggr $M/dlm/ctx/dlm_fp16.bin --cpus 0-3 --n 300 --cpu 7 | grep RESULT
echo "== aggr: vipl on HTP, triad on 0-3"; $P aggr $M/vipl_mul/ctx/vipl_mul_w8a8h1.25mix.bin --cpus 0-3 --n 200 --cpu 7 | grep RESULT
echo "== aggr: da2 on HTP, triad on 0-6"; $P aggr $M/da2/ctx/da2_fp16.bin --cpus 0-6 --n 60 --cpu 7 | grep RESULT
echo "== aggr: vipl, triad on 4-6 (A55)"; $P aggr $M/vipl_mul/ctx/vipl_mul_w8a8h1.25mix.bin --cpus 4-6 --n 200 --cpu 7 | grep RESULT
echo "== aggr: vipl, triad on cpu 0"; $P aggr $M/vipl_mul/ctx/vipl_mul_w8a8h1.25mix.bin --cpus 0 --n 200 --cpu 7 | grep RESULT
