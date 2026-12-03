/* k3_place.h -- put the CALLING thread on one CPU, including the SpacemiT K3's A100 cluster (k3-rocky).
 *
 * Header-only port of ModelBlaster runtime/mb_placement.{h,c} (k3-bringup; see harness_xpurt/LINUX.md "SpaceMiT
 * K3"). The K3 facts it is built around:
 *   - X100 = CPUs 0-7 (VLEN 256), A100 = CPUs 8-15 (VLEN 1024). A process starts with mask 0-7.
 *   - A thread may run on an A100 CPU only after writing its own TID (gettid) + "\n" to /proc/set_ai_thread;
 *     before that sched_setaffinity({8..15}) fails with EINVAL (taskset / GOMP_CPU_AFFINITY / pthread attr affinity
 *     cannot reach the A100). Registration is one-way: the thread can never go back to 0-7.
 *   - So a thread places ITSELF, as its first action, before it builds any stack frame with RVV spill slots (they are
 *     sized by the VLEN of the core it runs on), and the process main thread stays on the X100 (never registered).
 * The AI CPUs are a compile-time property: -DK3_AI_CPU_FIRST=8 (the K3 build sets it); unset = plain pin + verify.
 * k3_place_self(cpu) returns 0 on success, else prints one line naming tid / cpu / step / errno and returns nonzero.
 * cpu < 0: nothing is done. */
#ifndef XPURT_K3_PLACE_H
#define XPURT_K3_PLACE_H
#ifndef _GNU_SOURCE
#define _GNU_SOURCE 1
#endif
#include <errno.h>
#include <fcntl.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <unistd.h>

static inline int k3_cpu_is_ai(int cpu)
{
#ifdef K3_AI_CPU_FIRST
    return cpu >= K3_AI_CPU_FIRST;
#else
    (void)cpu;
    return 0;
#endif
}

static inline int k3_place_diag(long tid, int cpu, const char *step, int err)
{
    fprintf(stderr, "k3_place: FAILED tid=%ld cpu=%d step=%s errno=%d (%s)\n", tid, cpu, step, err, strerror(err));
    return 1;
}

__attribute__((noinline)) static int k3_place_self(int cpu)
{
    if (cpu < 0) return 0;
    const long tid = (long)syscall(SYS_gettid);
    if (cpu >= CPU_SETSIZE) return k3_place_diag(tid, cpu, "cpu-range", EINVAL);
    if (k3_cpu_is_ai(cpu)) {
        const char *path = getenv("K3_AI_THREAD_PATH");
        if (!path || !*path) path = "/proc/set_ai_thread";
        char buf[32];
        const int n = snprintf(buf, sizeof buf, "%ld\n", tid);
        const int fd = open(path, O_WRONLY);
        if (fd < 0) return k3_place_diag(tid, cpu, "open-ai-thread-file", errno);
        const ssize_t w = write(fd, buf, (size_t)n);      /* one line per write */
        const int werr = errno;
        close(fd);
        if (w != n) return k3_place_diag(tid, cpu, "write-ai-thread-file", w < 0 ? werr : EIO);
    }
    cpu_set_t cs;
    CPU_ZERO(&cs);
    CPU_SET(cpu, &cs);
    if (sched_setaffinity(0, sizeof cs, &cs)) return k3_place_diag(tid, cpu, "sched_setaffinity", errno);
    if (sched_getcpu() != cpu) {
        sched_yield();
        if (sched_getcpu() != cpu) return k3_place_diag(tid, cpu, "verify", 0);
    }
    return 0;
}

/* the i-th entry of a CPU list "a,b,c" or "a-b" (or "a b c"), -1 when absent */
static inline int k3_cpu_list_at(const char *s, int i)
{
    if (!s) return -1;
    int k = 0;
    for (const char *p = s; *p; ) {
        while (*p == ' ' || *p == ',') p++;
        if (!*p) break;
        char *e;
        const long lo = strtol(p, &e, 10);
        if (e == p) return -1;
        long hi = lo;
        p = e;
        if (*p == '-') { hi = strtol(p + 1, &e, 10); p = e; }
        for (long c = lo; c <= hi; c++, k++) if (k == i) return (int)c;
    }
    return -1;
}
#endif
