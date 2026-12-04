/* xw_os_linux.c -- Linux back end of the walker OS layer: pthreads, futex, SCHED_FIFO, CLOCK_MONOTONIC.
 * The calls are the ones the legacy interpreter walker made directly (fx_wait / fx_wake / sleep_until / pthread_setschedparam). */
#define _GNU_SOURCE
#include "xw_os.h"

#include <errno.h>
#include <limits.h>
#include <pthread.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <linux/futex.h>
#include <sys/syscall.h>

typedef struct { void (*fn)(void *); void *arg; } tramp_arg;
static void *tramp(void *a_)
{
    tramp_arg a = *(tramp_arg *)a_;
    free(a_);
    a.fn(a.arg);
    return NULL;
}

int xw_os_thread_start(xw_os_thread *t, void (*fn)(void *), void *arg, size_t stack, int cpu, int slot)
{
    (void)cpu;                              /* pinned from inside the thread (xw_os_pin_self / platform place) */
    pthread_attr_t at;
    pthread_attr_init(&at);
    if (stack) pthread_attr_setstacksize(&at, stack);
    tramp_arg *a = malloc(sizeof *a);
    a->fn = fn;
    a->arg = arg;
    pthread_t th;
    const int rc = pthread_create(&th, &at, tramp, a);
    pthread_attr_destroy(&at);
    if (rc) { free(a); return rc; }
    t->h = (uintptr_t)th;
    t->slot = slot;
    return 0;
}
void xw_os_thread_join(xw_os_thread *t) { pthread_join((pthread_t)t->h, NULL); }

int xw_os_pin_self(int cpu)
{
    if (cpu < 0) return 0;
    cpu_set_t cs;
    CPU_ZERO(&cs);
    CPU_SET(cpu, &cs);
    return pthread_setaffinity_np(pthread_self(), sizeof cs, &cs);
}
int xw_os_set_rt_prio_self(int level)
{
    struct sched_param sp = {.sched_priority = level > 0 ? level : 0};
    return pthread_setschedparam(pthread_self(), level > 0 ? SCHED_FIFO : SCHED_OTHER, &sp);
}
const char *xw_os_strerror(int code) { return strerror(code); }
int xw_os_cur_cpu(void) { return sched_getcpu(); }

int64_t xw_os_now_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000000000LL + ts.tv_nsec;
}
void xw_os_sleep_until_ns(int64_t t)
{
    struct timespec ts = {.tv_sec = t / 1000000000LL, .tv_nsec = t % 1000000000LL};
    while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, NULL) == EINTR) {
    }
}
void xw_os_sleep_ns(int64_t ns)
{
    struct timespec ts = {(time_t)(ns / 1000000000LL), (long)(ns % 1000000000LL)};
    nanosleep(&ts, NULL);
}
int64_t xw_os_sleep_slack_ns(void) { return 0; }
int64_t xw_os_thread_cpu_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
    return (int64_t)ts.tv_sec * 1000000000LL + ts.tv_nsec;
}

int xw_os_wait32(_Atomic uint32_t *w, uint32_t v, int64_t timeout_ns)
{
    struct timespec ts, *tp = NULL;
    if (timeout_ns > 0) {
        ts.tv_sec = timeout_ns / 1000000000LL;
        ts.tv_nsec = timeout_ns % 1000000000LL;
        tp = &ts;
    }
    const long r = syscall(SYS_futex, w, FUTEX_WAIT_PRIVATE, v, tp, NULL, 0);
    if (r == 0) return 0;
    return errno == ETIMEDOUT ? -1 : 1;     /* EAGAIN (value changed) / EINTR: did not sleep */
}
void xw_os_wake32(_Atomic uint32_t *w) { syscall(SYS_futex, w, FUTEX_WAKE_PRIVATE, INT_MAX, NULL, NULL, 0); }

unsigned long xw_os_irq_lock(void) { return 0; }   /* user space: interrupts are the kernel's */
void xw_os_irq_unlock(unsigned long key) { (void)key; }

void *xw_os_calloc(size_t n, size_t sz)
{
    const size_t b = (n * sz + 63) & ~(size_t)63;
    void *p = aligned_alloc(64, b ? b : 64);
    if (!p) { fprintf(stderr, "xw: out of memory\n"); _exit(2); }
    memset(p, 0, b ? b : 64);
    return p;
}
void xw_os_free(void *p) { free(p); }
void xw_os_abort(int code)
{
    fflush(stdout);
    _exit(code);
}
