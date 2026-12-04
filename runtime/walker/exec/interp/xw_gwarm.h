/* xw_gwarm: the GPU side of the walker's warm primitive (vq-integ, 2026-12-02). One OpenCL context on the first GPU
 * device and a spin kernel (one work-group of 64, a dependent integer chain) calibrated at init to run about a given
 * time. The Adreno 623's kgsl driver collapses the GPU after idle_timer (80 ms); any kernel from any context wakes it,
 * so a warm kernel ahead of a job (or every < 80 ms) removes the wake-up from the job's own launch. */
#ifndef XW_GWARM_H
#define XW_GWARM_H
int xw_gwarm_init(void);                    /* 0 ok (idempotent) */
void xw_gwarm_run(double us, int blocking); /* blocking 1: clFinish; 0: enqueue + clFlush (returns at once) */
#endif
