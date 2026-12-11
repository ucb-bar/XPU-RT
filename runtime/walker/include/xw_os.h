/* xw_os.h -- the OS layer of the XPU-RT canonical walker.
 *
 * Everything the walker core needs from an operating system: threads (start, join, pin, real-time priority), a
 * monotonic nanosecond clock, sleep / sleep-until, wait / wake on a 32-bit word, and a small amount of allocation and
 * process control. Atomics are C11 <stdatomic.h> (GCC provides them on every target: x86-64, riscv64 with A, aarch64),
 * so they are not wrapped. Back ends: xw_os_linux.c (pthreads, futex, SCHED_FIFO, CLOCK_MONOTONIC) and
 * xw_os_zephyr.c (k_thread, k_condvar parking lot, k_thread_cpu_pin, k_cycle_get_64).
 */
#ifndef XW_OS_H
#define XW_OS_H

#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* opaque thread handle; large enough for a pthread_t or a Zephyr k_tid_t */
typedef struct { uintptr_t h; int slot; } xw_os_thread;

/* Start fn(arg) on a new thread with `stack` bytes of stack. `cpu` >= 0 asks the back end to pin the thread to that
 * CPU before it first runs (Zephyr: k_thread_cpu_pin on the not-yet-started thread); back ends that pin from inside
 * the thread (Linux) ignore it and the walker calls xw_os_pin_self. `slot` (0 .. XW_OS_MAX_THREADS-1) selects a static
 * stack on back ends without dynamic stacks. Returns 0 on success. */
int xw_os_thread_start(xw_os_thread *t, void (*fn)(void *), void *arg, size_t stack, int cpu, int slot);
void xw_os_thread_join(xw_os_thread *t);
/* pin the calling thread to one CPU (0 = ok); a no-op returning 0 where pinning happened at thread start */
int xw_os_pin_self(int cpu);
/* real-time priority of the calling thread: level > 0 = SCHED_FIFO level (higher preempts lower), 0 = the default
 * policy. Returns 0, or an errno-style code (the walker reports it and keeps going, as the legacy interpreter walker did). */
int xw_os_set_rt_prio_self(int level);
const char *xw_os_strerror(int code);
/* CPU the calling thread runs on (for the trace), -1 if unknown */
int xw_os_cur_cpu(void);

/* monotonic clock in ns; sleep until an absolute time of that clock; relative sleep */
int64_t xw_os_now_ns(void);
void xw_os_sleep_until_ns(int64_t t);
void xw_os_sleep_ns(int64_t ns);
/* the coarsest error of xw_os_sleep_until_ns past its target (Linux hrtimers: ~0; Zephyr: one tick); the walker's
 * release gate sleeps to (gate - max(gate margin, this)) and spins the rest */
int64_t xw_os_sleep_slack_ns(void);
/* CPU time of the calling thread in ns (0 if the back end cannot measure it) */
int64_t xw_os_thread_cpu_ns(void);
static inline void xw_os_relax(void)
{
#if defined(__riscv)
    __asm__ volatile("nop");
#elif defined(__x86_64__)
    __builtin_ia32_pause();
#elif defined(__aarch64__)
    __asm__ volatile("yield");
#endif
}

/* Sleep while *w == v, at most timeout_ns (<= 0: no timeout). Returns 0 when it slept and was woken, -1 on timeout,
 * 1 when it did not sleep (*w != v on entry, or interrupted). Callers re-check their condition: wakes may be
 * spurious. */
int xw_os_wait32(_Atomic uint32_t *w, uint32_t v, int64_t timeout_ns);
/* wake every thread sleeping in xw_os_wait32 on w */
void xw_os_wake32(_Atomic uint32_t *w);

/* Mask interrupts on the calling CPU (Zephyr: arch_irq_lock; Linux and other hosted back ends: a no-op returning 0)
 * and restore them. Nests. Used by the codegen executor's IRQ guard around kernel calls (FireSim: a timer interrupt in
 * the middle of a vector kernel can return with a scalar register corrupted). */
unsigned long xw_os_irq_lock(void);
void xw_os_irq_unlock(unsigned long key);

/* zeroed, 64-byte aligned allocation that lives for the process (tables, records, teams) */
void *xw_os_calloc(size_t n, size_t sz);
void xw_os_free(void *p);
/* fatal stop (watchdog, configuration error): Linux _exit(code); Zephyr prints and halts */
void xw_os_abort(int code) __attribute__((noreturn));

#ifdef __cplusplus
}
#endif
#endif
