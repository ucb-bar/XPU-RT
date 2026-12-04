/* xw_gwarm.c: GPU warm kernel for the walker's warm primitive (see xw_gwarm.h). */
#define CL_TARGET_OPENCL_VERSION 200
#include <CL/cl.h>
#include <pthread.h>
#include <stdio.h>
#include <time.h>
#include "xw_gwarm.h"

static const char *SRC =
    "__kernel void xw_spin(__global int *o, int n) {\n"
    "  int x = (int)get_global_id(0);\n"
    "  for (int i = 0; i < n; i++) x = x * 1103515245 + 12345;\n"
    "  if (x == 7) o[0] = x;\n"
    "}\n";
static cl_context ctx;
static cl_command_queue q;
static cl_kernel k;
static cl_mem buf;
static double iters_per_us = 0;
static int inited;
static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;

static double now_us(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e6 + t.tv_nsec * 1e-3; }
static void launch(int n)
{
    size_t g = 64, l = 64;
    clSetKernelArg(k, 1, sizeof(int), &n);
    clEnqueueNDRangeKernel(q, k, 1, NULL, &g, &l, 0, NULL, NULL);
}

int xw_gwarm_init(void)
{
    pthread_mutex_lock(&mu);
    if (inited) { pthread_mutex_unlock(&mu); return inited < 0; }
    cl_platform_id pf; cl_device_id dev; cl_int e;
    inited = -1;
    if (clGetPlatformIDs(1, &pf, NULL) || clGetDeviceIDs(pf, CL_DEVICE_TYPE_GPU, 1, &dev, NULL)) goto out;
    ctx = clCreateContext(NULL, 1, &dev, NULL, NULL, &e); if (e) goto out;
    q = clCreateCommandQueueWithProperties(ctx, dev, NULL, &e); if (e) goto out;
    cl_program p = clCreateProgramWithSource(ctx, 1, &SRC, NULL, &e); if (e) goto out;
    if (clBuildProgram(p, 1, &dev, "", NULL, NULL)) goto out;
    k = clCreateKernel(p, "xw_spin", &e); if (e) goto out;
    buf = clCreateBuffer(ctx, CL_MEM_READ_WRITE, 64, NULL, &e); if (e) goto out;
    clSetKernelArg(k, 0, sizeof(cl_mem), &buf);
    /* calibrate back to back (GPU awake): median-free, best of 5 at 2^16 iterations */
    launch(1 << 10); clFinish(q);
    double best = 1e30;
    for (int r = 0; r < 5; r++) {
        const double a = now_us();
        launch(1 << 16); clFinish(q);
        const double d = now_us() - a;
        if (d < best) best = d;
    }
    iters_per_us = (double)(1 << 16) / (best > 1 ? best : 1);
    printf("GWARM init iters_per_us=%.1f (2^16 iterations %.1f us)\n", iters_per_us, best);
    inited = 1;
out:
    pthread_mutex_unlock(&mu);
    if (inited < 0) fprintf(stderr, "xw_gwarm: OpenCL init failed\n");
    return inited < 0;
}

void xw_gwarm_run(double us, int blocking)
{
    if (inited <= 0 && xw_gwarm_init()) return;
    int n = (int)(us * iters_per_us);
    if (n < 1) n = 1;
    pthread_mutex_lock(&mu);
    launch(n);
    if (blocking) clFinish(q); else clFlush(q);
    pthread_mutex_unlock(&mu);
}
