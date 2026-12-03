/* xw_os_zephyr.c -- Zephyr back end of the walker OS layer (developed against the ucb-bar Zephyr 4.2.99 of the
 * FireSim / Chipyard flow, zephyr-chipyard-sw/zephyr_ws/zephyr bfd185ff).
 *
 *   threads      k_thread_create(K_FOREVER) + k_thread_cpu_pin + k_thread_start (CONFIG_SCHED_CPU_MASK); static
 *                stacks, XW_OS_MAX_THREADS x CONFIG_XW_STACK_SIZE (Kconfig of the app, default 16 KiB)
 *   priority     level L > 0 -> preemptible priority max(0, CONFIG_NUM_PREEMPT_PRIORITIES - 1 - L): higher level
 *                preempts lower, as SCHED_FIFO (walker fifo, lanes fifo + boost, watchdog fifo + 10)
 *   clock        k_cycle_get_64 -> ns; sleep-until = k_sleep to the target (tick granularity: the walker's release gate
 *                sleeps to gate - max(margin, xw_os_sleep_slack_ns()) and spins the rest)
 *   wait / wake  on a 32-bit word: a parking lot of XW_LOT buckets (k_mutex + k_condvar) hashed by address; k_futex
 *                needs CONFIG_USERSPACE (kernel objects), which the FireSim builds do not enable
 *   TLS          the core uses __thread (CONFIG_THREAD_LOCAL_STORAGE=y)
 */
#include "xw_os.h"

#include <errno.h>
#include <stdio.h>
#include <string.h>
#include <zephyr/kernel.h>
#include <zephyr/init.h>
#ifdef CONFIG_UART_HTIF
#include <zephyr/drivers/htif.h>
#endif

#ifndef CONFIG_XW_STACK_SIZE
#define CONFIG_XW_STACK_SIZE 16384
#endif
#ifndef XW_OS_MAX_THREADS
#ifdef CONFIG_XW_MAX_THREADS
#define XW_OS_MAX_THREADS CONFIG_XW_MAX_THREADS     /* walker slots 0 .. N-1 (FireSim: harts 0-3, no lanes) */
#else
#define XW_OS_MAX_THREADS 40            /* XW_MAXW */
#endif
#endif
#define XW_LOT 64

K_THREAD_STACK_ARRAY_DEFINE(xw_stacks, XW_OS_MAX_THREADS, CONFIG_XW_STACK_SIZE);
static struct k_thread xw_threads[XW_OS_MAX_THREADS];

static int zprio(int level)
{
    if (level <= 0) return CONFIG_NUM_PREEMPT_PRIORITIES - 1;
    const int p = CONFIG_NUM_PREEMPT_PRIORITIES - 1 - level;
    return p < 0 ? 0 : p;
}

static void entry3(void *a, void *b, void *c)
{
    (void)c;
    ((void (*)(void *))a)(b);
}

int xw_os_thread_start(xw_os_thread *t, void (*fn)(void *), void *arg, size_t stack, int cpu, int slot)
{
    (void)stack;
    if (slot < 0 || slot >= XW_OS_MAX_THREADS) return EINVAL;
    uint32_t opt = 0;
#ifdef K_FP_REGS
    opt |= K_FP_REGS;
#endif
    k_tid_t tid = k_thread_create(&xw_threads[slot], xw_stacks[slot], K_THREAD_STACK_SIZEOF(xw_stacks[slot]), entry3,
                                  (void *)fn, arg, NULL, zprio(0), opt, K_FOREVER);
#if defined(CONFIG_SCHED_CPU_MASK) && defined(CONFIG_SMP)
    if (cpu >= 0 && cpu < CONFIG_MP_MAX_NUM_CPUS) {
        const int rc = k_thread_cpu_pin(tid, cpu);
        if (rc) return -rc;
    }
#else
    (void)cpu;
#endif
    char nm[16];
    snprintf(nm, sizeof nm, "xw%d", slot);
    k_thread_name_set(tid, nm);
    k_thread_start(tid);
    t->h = (uintptr_t)tid;
    t->slot = slot;
    return 0;
}
void xw_os_thread_join(xw_os_thread *t) { k_thread_join((k_tid_t)t->h, K_FOREVER); }
int xw_os_pin_self(int cpu)
{
    (void)cpu;                          /* pinned before start */
    return 0;
}
int xw_os_set_rt_prio_self(int level)
{
    k_thread_priority_set(k_current_get(), zprio(level));
    return 0;
}
const char *xw_os_strerror(int code)
{
    (void)code;
    return "zephyr";
}
int xw_os_cur_cpu(void)
{
#ifdef CONFIG_SMP
    unsigned int key = arch_irq_lock();
    const int id = (int)arch_curr_cpu()->id;
    arch_irq_unlock(key);
    return id;
#else
    return 0;
#endif
}

int64_t xw_os_now_ns(void) { return (int64_t)k_cyc_to_ns_floor64(k_cycle_get_64()); }
void xw_os_sleep_until_ns(int64_t t)
{
    const int64_t d = t - xw_os_now_ns();
    if (d > 0) k_sleep(K_NSEC(d));
}
void xw_os_sleep_ns(int64_t ns)
{
    if (ns <= 0) return;
    if (ns < 1000000000LL / CONFIG_SYS_CLOCK_TICKS_PER_SEC) k_busy_wait((uint32_t)((ns + 999) / 1000));
    else k_sleep(K_NSEC(ns));
}
/* a relative k_sleep rounds up to a tick and may add one more: two ticks */
int64_t xw_os_sleep_slack_ns(void) { return 2 * (1000000000LL / CONFIG_SYS_CLOCK_TICKS_PER_SEC); }
int64_t xw_os_thread_cpu_ns(void)
{
#ifdef CONFIG_SCHED_THREAD_USAGE
    k_thread_runtime_stats_t st;
    if (k_thread_runtime_stats_get(k_current_get(), &st)) return 0;
    return (int64_t)k_cyc_to_ns_floor64(st.execution_cycles);
#else
    return 0;
#endif
}

/* ---- parking lot ---------------------------------------------------------------------------------------------- */
static struct { struct k_mutex m; struct k_condvar c; } lot[XW_LOT];
static int lot_init(void)
{
    for (int i = 0; i < XW_LOT; i++) {
        k_mutex_init(&lot[i].m);
        k_condvar_init(&lot[i].c);
    }
    return 0;
}
SYS_INIT(lot_init, APPLICATION, 0);
static inline int bucket(const void *w) { return (int)(((uintptr_t)w >> 2) * 2654435761u >> 26) & (XW_LOT - 1); }

int xw_os_wait32(_Atomic uint32_t *w, uint32_t v, int64_t timeout_ns)
{
    const int b = bucket(w);
    k_mutex_lock(&lot[b].m, K_FOREVER);
    if (atomic_load_explicit(w, memory_order_seq_cst) != v) {
        k_mutex_unlock(&lot[b].m);
        return 1;
    }
    const int r = k_condvar_wait(&lot[b].c, &lot[b].m, timeout_ns > 0 ? K_NSEC(timeout_ns) : K_FOREVER);
    k_mutex_unlock(&lot[b].m);
    return r == -EAGAIN ? -1 : 0;
}
void xw_os_wake32(_Atomic uint32_t *w)
{
    const int b = bucket(w);
    k_mutex_lock(&lot[b].m, K_FOREVER);
    k_condvar_broadcast(&lot[b].c);
    k_mutex_unlock(&lot[b].m);
}

unsigned long xw_os_irq_lock(void) { return (unsigned long)arch_irq_lock(); }
void xw_os_irq_unlock(unsigned long key) { arch_irq_unlock((unsigned int)key); }

void *xw_os_calloc(size_t n, size_t sz)
{
    const size_t b = (n * sz + 63) & ~(size_t)63;
    void *p = k_aligned_alloc(64, b ? b : 64);
    if (!p) {
        printf("xw: out of memory (%zu B)\n", b);
        xw_os_abort(2);
    }
    memset(p, 0, b ? b : 64);
    return p;
}
void xw_os_free(void *p) { k_free(p); }

/* the target's exit path, weak, so a board app can supply its own. HTIF targets (FireSim, Spike): the HTIF exit
 * command with the code (0 = "*** PASSED ***"; the reboot path is an HTIF exit 0 and cannot carry a code); else halt. */
__attribute__((weak)) void xw_os_zephyr_exit(int code)
{
    printf("XW_EXIT code=%d\n", code);
#ifdef CONFIG_UART_HTIF
    fflush(stdout);
    k_mutex_lock(&htif_lock, K_FOREVER);    /* the console line before is flushed */
    while (tohost != 0) {
        if (fromhost != 0) fromhost = 0;
    }
    tohost = ((uint64_t)(unsigned)code << 1) | 1;
    for (;;) {
    }
#endif
    k_fatal_halt(code);
}
void xw_os_abort(int code)
{
    fflush(stdout);
    xw_os_zephyr_exit(code);
    for (;;) {
    }
}
