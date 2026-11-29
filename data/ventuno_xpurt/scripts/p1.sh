P=/home/arduino/vq/xpurt/mb/harness_k3ir/build/xk_probe
M=/home/arduino/vq/models
for c in xboard/ctx/dronet_int8.bin models/dlm/ctx/dlm_fp16.bin models/vipl_mul/ctx/vipl_mul_w8a8h1.25mix.bin models/da2/ctx/da2_fp16.bin models/clip/ctx/clip_fp16.bin; do
 for poll in 9999 0; do
  echo "== $c poll=$poll"; $P lat /home/arduino/vq/$c --n 100 --poll $poll --cpu 7 | grep -E 'RESULT|INFO graph'
 done
done
echo "== dlm with 100ms gaps poll=9999"; $P lat $M/dlm/ctx/dlm_fp16.bin --n 30 --gap-us 100000 --cpu 7 | grep RESULT
echo "== dlm with 18ms gaps poll=9999"; $P lat $M/dlm/ctx/dlm_fp16.bin --n 50 --gap-us 18000 --cpu 7 | grep RESULT
echo "== dlm on A78 cpu 3"; $P lat $M/dlm/ctx/dlm_fp16.bin --n 200 --cpu 3 | grep RESULT
