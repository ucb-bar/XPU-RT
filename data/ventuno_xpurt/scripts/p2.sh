P=/home/arduino/vq/xpurt/mb/harness_k3ir/build/xk_probe
M=/home/arduino/vq/models
C=$M/clip/ctx/clip_fp16.bin; D=$M/dlm/ctx/dlm_fp16.bin; V=$M/vipl_mul/ctx/vipl_mul_w8a8h1.25mix.bin
echo "== clip x dlm, default prio"; $P pair $C $D --period-ms 20 --n 150 --cpuA 6 --cpuB 7 | grep RESULT
echo "== clip(low 0) x dlm(high 200)"; $P pair $C $D --period-ms 20 --n 150 --prioA 0 --prioB 200 --cpuA 6 --cpuB 7 | grep RESULT
echo "== clip(normal 100) x dlm(normal_high 150)"; $P pair $C $D --period-ms 20 --n 150 --prioA 100 --prioB 150 --cpuA 6 --cpuB 7 | grep RESULT
echo "== clip(high 200) x dlm(low 0)"; $P pair $C $D --period-ms 20 --n 150 --prioA 0 --prioB 0 --cpuA 6 --cpuB 7 | grep RESULT
echo "== vipl(low) x dlm(high)"; $P pair $V $D --period-ms 20 --n 150 --prioA 0 --prioB 200 --cpuA 6 --cpuB 7 | grep RESULT
echo "== vipl x dlm default"; $P pair $V $D --period-ms 20 --n 150 --cpuA 6 --cpuB 7 | grep RESULT
