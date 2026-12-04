/* FireSim / Chipyard app of the XPU-RT canonical walker (runtime/walker MIGRATION.md step 5): a Fig 5.10 FireSim
 * cell's schedule run by the canonical walker core with the codegen executor (ModelBlaster's generated per-dispatch
 * functions, Gemmini dispatches as units on their CPU hart), instead of the generated Zephyr walker.
 *
 * Run: [warm table: instance 0 of every network, untimed] -> measured one-shot table (roots gated at t0 + start) ->
 * after the drain: the trace in the generated walker's format (MODELBLASTER_XPURT_TRACE CSV, cycles = us from the
 * walker's t0; the compact form for > 5000 entries), the in-app order / gate checks, outputs + full-tensor golden check,
 * placement and late-repack checks, the HTIF exit (0 = PASSED; a failed check prints FATAL and exits 1).
 * FireSim-only behaviour carried over from the generated walker: interrupts masked around every kernel call and helper
 * slice (CONFIG_XWFS_IRQ_GUARD), nothing printed between t0 and the drain, the HTIF exit with a code, the compact trace,
 * the eager OP-V at walker start (CONFIG_RISCV_V_DECOUPLED_LAZY, as the generated walker; CONFIG_XWFS_EAGER_OPV forces it). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <zephyr/kernel.h>
#include <zephyr/sys/reboot.h>
#ifdef CONFIG_UART_HTIF
#include <zephyr/drivers/htif.h>
#endif

#include "xw.h"
#include "xw_os.h"
#include "xw_exec_codegen.h"
#include "xwfs.h"
#include "xwfs_cfg.h"

extern const xw_table_desc xwfs_main;
#if XWFS_HAVE_WARM
extern const xw_table_desc xwfs_warm;
#endif
typedef struct modelblaster_pool_state *modelblaster_pool_t;
unsigned modelblaster_pool_late_packs(void);
unsigned modelblaster_pool_helper_slices(modelblaster_pool_t pool);
void modelblaster_pool_set_run_window(int open);
unsigned xw_mbpool_forks(void);

/* ---- exit: HTIF exit with a code (FireSim / Spike: code 0 = "*** PASSED ***") ------------------------------------ */
void xw_os_zephyr_exit(int code)
{
    fflush(stdout);
    if (code == 0) sys_reboot(SYS_REBOOT_COLD);
#ifdef CONFIG_UART_HTIF
    k_mutex_lock(&htif_lock, K_FOREVER);    /* the console line before is flushed */
    while (tohost != 0) {
        if (fromhost != 0) fromhost = 0;
    }
    tohost = ((uint64_t)(unsigned)code << 1) | 1;
#endif
    k_fatal_halt((unsigned int)code);
    for (;;) {
    }
}
static void fatal_exit(void) { xw_os_abort(1); }

/* layout experiments only (the linker script puts .srodata / .sbss first in rodata / bss): move the models' weights /
 * buffers by a chosen offset */
#if CONFIG_XWFS_RODATA_PAD > 0
__attribute__((used, section(".srodata.xwfs_pad"))) const char xwfs_rodata_pad[CONFIG_XWFS_RODATA_PAD] = {1};
#endif
#if CONFIG_XWFS_BSS_PAD > 0
__attribute__((used, section(".sbss.xwfs_pad"))) char xwfs_bss_pad[CONFIG_XWFS_BSS_PAD];
#endif
#if CONFIG_XWFS_TEXT_PAD > 0
/* plain .text input sections are linked before the per-function .text.* ones, so this lands before the models' code */
#define XWFS_STR_(x) #x
#define XWFS_STR(x) XWFS_STR_(x)
__asm__(".pushsection .text\n.globl xwfs_text_pad\nxwfs_text_pad:\n.skip " XWFS_STR(CONFIG_XWFS_TEXT_PAD) "\n.popsection");
extern const char xwfs_text_pad[];
#endif

/* ---- platform: quad hetero SatGem Q31 (harts 0, 1: Rocket + Gemmini, no V; harts 2, 3: Rocket + Saturn) --------- */
static int fs_place(int hart)
{
    (void)hart;                             /* pinned at thread start (k_thread_cpu_pin) */
#if defined(CONFIG_RISCV_V_DECOUPLED_LAZY) || defined(CONFIG_XWFS_EAGER_OPV)
    /* Saturn decoupled lazy-V gap: VS is enabled only by an OP-V trap, so a first vector access that is a CSR read
     * dies; one OP-V before t0 on harts with misa.V (the generated walker's worker and pool helper start) */
    unsigned long misa;
    __asm__ volatile("csrr %0, misa" : "=r"(misa));
    if (misa & (1UL << ('V' - 'A')))
        __asm__ volatile(".option push\n.option arch, +v\nvsetivli zero, 0, e8, m1, ta, ma\n.option pop" ::: "memory");
#endif
    return 0;
}

static const xw_table *g_tab[2];
static int g_main_t;
static void on_table_done(void *ctx, int t, const xw_table *T)
{
    (void)ctx;
    g_tab[t] = T;
    if (t + 1 == g_main_t) modelblaster_pool_set_run_window(1);    /* warm table drained: the measured table is next */
    if (t == g_main_t) modelblaster_pool_set_run_window(0);
}

static int64_t *st_us, *en_us;
#if CONFIG_XWFS_WATCHDOG_MS > 0
static const xw_table *g_wd_tab;
extern volatile unsigned long fsu_diag[4][4] __attribute__((weak));   /* fs-su diagnostic marks, if linked */
static struct k_timer g_wd;
#ifdef CONFIG_XWFS_WATCHDOG_IPI_DUMP
/* fs-su C1050: at the watchdog, every other hart is sent a machine-software IPI; the (patched) Zephyr IPI handler calls
 * z_fsu_ipi_diag with the interrupted mepc / mstatus / mcause. A hart that does not answer has interrupts masked. */
#include <zephyr/kernel_structs.h>
static volatile unsigned long g_ipi_pc[4][4];   /* mepc, mstatus, mcause, count */
void z_fsu_ipi_diag(unsigned long mepc, unsigned long mstatus, unsigned long mcause)
{
    unsigned long h; __asm__ volatile("csrr %0, mhartid" : "=r"(h));
    h &= 3; g_ipi_pc[h][0] = mepc; g_ipi_pc[h][1] = mstatus; g_ipi_pc[h][2] = mcause; g_ipi_pc[h][3]++;
}
static void wd_ipi_dump(void)
{
    unsigned long me; __asm__ volatile("csrr %0, mhartid" : "=r"(me));
    for (unsigned int i = 0; i < arch_num_cpus(); i++) {
        struct k_thread *th = _kernel.cpus[i].current;
        const char *nm = th ? k_thread_name_get(th) : NULL;
        printk("XWWD cpu=%u hartid=%lu nested=%u current=%p name=%s prio=%d state=0x%x idle=%d callee_ra=0x%lx callee_sp=0x%lx\n", i,
               (unsigned long)_kernel.cpus[i].arch.hartid, (unsigned)_kernel.cpus[i].nested, (void *)th, nm ? nm : "-",
               th ? th->base.prio : 0, th ? th->base.thread_state : 0, th ? (th->base.prio == K_IDLE_PRIO) : -1,
               th ? (unsigned long)th->callee_saved.ra : 0, th ? (unsigned long)th->callee_saved.sp : 0);
    }
    unsigned long before[4];
    for (int h = 0; h < 4; h++) before[h] = g_ipi_pc[h][3];
    volatile uint32_t *msip = (volatile uint32_t *)DT_REG_ADDR(DT_NODELABEL(clint));
    for (int h = 0; h < 4; h++) if ((unsigned long)h != me) msip[h] = 1;
    unsigned long c0, c; __asm__ volatile("rdcycle %0" : "=r"(c0));
    do { __asm__ volatile("rdcycle %0" : "=r"(c)); } while (c - c0 < 20000000UL);   /* ~20 ms */
    for (int h = 0; h < 4; h++)
        printk("XWWD ipi hart=%d%s answered=%d mepc=0x%lx mstatus=0x%lx mcause=0x%lx\n", h, (unsigned long)h == me ? " (self)" : "",
               g_ipi_pc[h][3] != before[h], g_ipi_pc[h][0], g_ipi_pc[h][1], g_ipi_pc[h][2]);
}
#endif
static void wd_fire(struct k_timer *t)
{
    (void)t;
    const xw_table *T = g_wd_tab;
    printk("XWWATCHDOG fired at %d ms: t0=%lld\n", CONFIG_XWFS_WATCHDOG_MS, (long long)T->t0);
    for (int h = 0; h < XW_MAXW; h++) {
        if (!T->nlist[h] && !T->nrec[h]) continue;
        printk("XWWD slot=%d nlist=%d nrec=%d", h, T->nlist[h], T->nrec[h]);
        for (int r = T->nrec[h] - 3 < 0 ? 0 : T->nrec[h] - 3; r < T->nrec[h]; r++)
            printk(" [e=%d st=%lld en=%lld st=%d]", T->rec[h][r].entry, (long long)((T->rec[h][r].st - T->t0) / 1000),
                   (long long)((T->rec[h][r].en - T->t0) / 1000), T->rec[h][r].status);
        printk("\n");
    }
    if (fsu_diag) {
        unsigned long now; __asm__ volatile("rdcycle %0" : "=r"(now));
        for (int h = 0; h < 4; h++)
            printk("XWWD fsu hart=%d mark=%lu at_cycle=%lu (now %lu, %lu ago) marks=%lu job=%lu\n", h, fsu_diag[h][0],
                   fsu_diag[h][1], now, now - fsu_diag[h][1], fsu_diag[h][2], fsu_diag[h][3]);
    }
#ifdef CONFIG_XWFS_WATCHDOG_IPI_DUMP
    wd_ipi_dump();
#endif
    xw_os_zephyr_exit(3);
}
#endif
static int16_t *cpu_of, *status_of;

/* the generated walker's compact trace (vsros fig510 coordinator [D], > 5000 entries): per (network, instance) one
 * line, every dispatch of the aperiodic networks in the full format, per-network drift lines and the aperiodic chain */
static int is_aper(const char *n)
{
    for (int a = 0; xwfs_aper[a]; a++)
        if (!strcmp(xwfs_aper[a], n)) return 1;
    return 0;
}
#define CMP_MAXNET 16
static void print_row(int i, const xwfs_entry_meta *m, int kind)
{
    printf("%d,%s,%d,%d,%s,%s,%s,%d,%.6f,%.6f,%d,%lld,%lld,%d,%d\n", i, m->network, m->instance, m->dispatch_id, m->op,
           m->name, m->core_kind, m->hart, m->start_ms, m->dur_ms, kind, (long long)st_us[i], (long long)en_us[i],
           cpu_of[i], status_of[i]);
}
static const char TRACE_HDR[] = "entry_id,network,instance,dispatch_id,op,name,core_kind,hart,predicted_start_ms,"
                                "predicted_duration_ms,worker_kind_idx,actual_start_cycles,actual_end_cycles,cpu,status\n";
static void print_compact(const xw_platform *pf)
{
    const int N = xwfs_nent;
    static const char *cnet[CMP_MAXNET];
    static int cmaxi[CMP_MAXNET], cbase[CMP_MAXNET];
    static double dpred[CMP_MAXNET], dact[CMP_MAXNET];
    int nn = 0;
    xwfs_entry_meta m;
    for (int i = 0; i < N; i++) {
        xwfs_meta(i, &m);
        int k;
        for (k = 0; k < nn; k++)
            if (!strcmp(cnet[k], m.network)) break;
        if (k == nn && nn < CMP_MAXNET) { cnet[nn] = m.network; cmaxi[nn] = -1; nn++; }
        if (k < CMP_MAXNET && m.instance > cmaxi[k]) cmaxi[k] = m.instance;
    }
    int tot = 0;
    for (int k = 0; k < nn; k++) { cbase[k] = tot; tot += cmaxi[k] + 1; }
    int64_t *cfirst = xw_os_calloc((size_t)tot + 1, sizeof(int64_t)), *clast = xw_os_calloc((size_t)tot + 1, sizeof(int64_t));
    int *ccnt = xw_os_calloc((size_t)tot + 1, sizeof(int));
    double *cpf = xw_os_calloc((size_t)tot + 1, sizeof(double)), *cpl = xw_os_calloc((size_t)tot + 1, sizeof(double));
    double *clate = xw_os_calloc((size_t)tot + 1, sizeof(double));
    for (int j = 0; j < tot; j++) { cfirst[j] = INT64_MAX; clast[j] = 0; cpf[j] = 1e300; cpl[j] = 0; }
    double aper_pl = 0;
    int64_t aper_al = 0;
    for (int i = 0; i < N; i++) {
        xwfs_meta(i, &m);
        int k;
        for (k = 0; k < nn; k++)
            if (!strcmp(cnet[k], m.network)) break;
        if (k >= nn) continue;
        const int j = cbase[k] + m.instance;
        const double ps = m.start_ms, pe = ps + m.dur_ms;
        if (ps < cpf[j]) cpf[j] = ps;
        if (pe > cpl[j]) cpl[j] = pe;
        if (m.dispatch_id < 0 || status_of[i] != 0) continue;
        ccnt[j]++;
        if (st_us[i] < cfirst[j]) cfirst[j] = st_us[i];
        if (en_us[i] > clast[j]) clast[j] = en_us[i];
        dpred[k] += m.dur_ms;
        dact[k] += (double)(en_us[i] - st_us[i]) / 1e3;
        if (is_aper(m.network)) {
            if (pe > aper_pl) aper_pl = pe;
            if (en_us[i] > aper_al) aper_al = en_us[i];
        }
    }
    printf("=== MODELBLASTER_XPURT_TRACE_COMPACT_BEGIN ===\n");
    printf("inst,network,instance,n_dispatches,first_start_cycles,last_end_cycles,planned_first_start_ms,"
           "planned_last_end_ms\n");
    for (int k = 0; k < nn; k++)
        for (int q = 0; q <= cmaxi[k]; q++) {
            const int j = cbase[k] + q;
            if (!ccnt[j]) continue;
            printf("inst,%s,%d,%d,%lld,%lld,%.6f,%.6f\n", cnet[k], q, ccnt[j], (long long)cfirst[j], (long long)clast[j],
                   cpf[j], cpl[j]);
        }
    printf("=== MODELBLASTER_XPURT_TRACE_COMPACT_APER ===\n");
    printf("%s", TRACE_HDR);
    for (int i = 0; i < N; i++) {
        xwfs_meta(i, &m);
        if (is_aper(m.network)) print_row(i, &m, pf->kind[m.hart < 0 ? 0 : m.hart]);
    }
    for (int k = 0; k < nn; k++) {
        int n = 0;
        double mx = -1e300;
        for (int q = 0; q <= cmaxi[k]; q++) {
            const int j = cbase[k] + q;
            if (!ccnt[j]) continue;
            const double l = (double)cfirst[j] / 1e3 - cpf[j];
            clate[n++] = l;
            if (l > mx) mx = l;
        }
        for (int a = 1; a < n; a++) {
            const double v = clate[a];
            int b = a - 1;
            while (b >= 0 && clate[b] > v) { clate[b + 1] = clate[b]; b--; }
            clate[b + 1] = v;
        }
        printf("drift,%s,planned_sum_ms=%.6f,actual_sum_ms=%.6f,start_late_max_ms=%.6f,start_late_median_ms=%.6f,"
               "instances=%d\n", cnet[k], dpred[k], dact[k], n ? mx : 0.0, n ? clate[n / 2] : 0.0, n);
    }
    printf("aper_chain,planned_end_ms=%.6f,actual_end_ms=%.6f\n", aper_pl, (double)aper_al / 1e3);
    printf("=== MODELBLASTER_XPURT_TRACE_COMPACT_END ===\n");
}

int main(void)
{
    /* first line with entries=: the analysis scripts read the table size from it */
    printf("xpurt-runner: schedule=%s entries=%d kinds=2 on %s walker=canonical (XPU-RT runtime/walker, codegen "
           "executor)\n", xwfs_name, xwfs_nent, CONFIG_BOARD_TARGET);
    xwfs_init();
#if CONFIG_XWFS_RODATA_PAD > 0 || CONFIG_XWFS_BSS_PAD > 0 || CONFIG_XWFS_TEXT_PAD > 0
    printf("xw: layout experiment: text pad %d, rodata pad %d, bss pad %d bytes\n", CONFIG_XWFS_TEXT_PAD,
           CONFIG_XWFS_RODATA_PAD, CONFIG_XWFS_BSS_PAD);
#endif
#if CONFIG_XWFS_TEXT_PAD > 0
    printf("xw: text pad at %p\n", (const void *)xwfs_text_pad);
#endif
#if CONFIG_XWFS_RODATA_PAD > 0
    (void)*(volatile const char *)xwfs_rodata_pad;
#endif
#if CONFIG_XWFS_BSS_PAD > 0
    xwfs_bss_pad[0] = 1;
#endif
    xw_platform pf;
    xw_platform_flat(&pf);
    pf.name = "chipyard_quad_hetero";
    pf.kind[0] = pf.kind[1] = 0;            /* gemmini_q31 harts */
    pf.kind[2] = pf.kind[3] = 1;            /* rvv harts */
    pf.letter[0] = 'P';
    pf.letter[1] = 'E';
    pf.place = fs_place;
#ifdef CONFIG_XWFS_IRQ_GUARD
    xwfs_cg.irq_guard = 1;
#endif
    xw_exec ex;
    xw_codegen_exec(&xwfs_cg, &ex);
    xw_config cfg;
    xw_config_default(&cfg);
    cfg.tag = "xw";
    cfg.fifo = CONFIG_XWFS_FIFO;
    cfg.team_spin_only = xwfs_cg.irq_guard;
    cfg.grace_s = 100000.0;                 /* one-shot: no stop; the FireSim job timeout ends a hang */
    cfg.watch_poll_ns = 0;                  /* main blocks until the drain (the generated walker's pthread_join) */
    cfg.t0_lead_ns = 10000000;
    cfg.spin_ns = CONFIG_XWFS_SPIN_NS;
#if CONFIG_XWFS_GATE_MARGIN_NS > 0
    cfg.gate_margin_ns = CONFIG_XWFS_GATE_MARGIN_NS;
#endif
    printf("xw: irq_guard=%d team_spin_only=%d fifo=%d warm=%d compact=%d spin_ns=%lld safety_ns=%lld "
           "gate_margin_ns=%lld sleep_slack_ns=%lld\n", xwfs_cg.irq_guard, cfg.team_spin_only, cfg.fifo,
           XWFS_HAVE_WARM, xwfs_compact, (long long)cfg.spin_ns, (long long)cfg.safety_ns,
           (long long)cfg.gate_margin_ns, (long long)xw_os_sleep_slack_ns());
    xw_table *tabs[2];
    int nt = 0;
#if XWFS_HAVE_WARM
    tabs[nt++] = xw_table_bind(&xwfs_warm, &ex, &pf, &cfg);
    cfg.quiet_mask = 1;
#endif
    g_main_t = nt;
    tabs[nt++] = xw_table_bind(&xwfs_main, &ex, &pf, &cfg);
    for (int t = 0; t < nt; t++)
        if (!tabs[t]) {
            printf("FATAL: xw: table %d did not bind\n", t);
            fatal_exit();
        }
#ifdef CONFIG_XWFS_PREPARE_IRQ_GUARD
    /* opt-in (fs-su P6-fs diagnostics): the pool weight prepare runs vector code on the main thread; mask interrupts around
     * it as the IRQ guard does for every kernel call (a timer interrupt inside a vector loop can return with a scalar
     * register corrupted on Saturn) */
    const unsigned long prep_key = xw_os_irq_lock();
    const int bad = xwfs_prepare();
    xw_os_irq_unlock(prep_key);
#else
    const int bad = xwfs_prepare();
#endif
    if (bad) {
        printf("FATAL: xw: %d pool weight prepare call(s) failed\n", bad);
        fatal_exit();
    }
    if (g_main_t == 0) modelblaster_pool_set_run_window(1);
#if CONFIG_XWFS_WATCHDOG_MS > 0
    /* opt-in (fs-su C1027 diagnostics): a one-shot timer CONFIG_XWFS_WATCHDOG_MS after the run starts prints every walker
     * slot's record count and last records (entry, start, end us from t0), then exits with code 3 */
    g_wd_tab = tabs[nt - 1];
    k_timer_init(&g_wd, wd_fire, NULL);
    k_timer_start(&g_wd, K_MSEC(CONFIG_XWFS_WATCHDOG_MS), K_NO_WAIT);
#endif
    xw_hooks hk = {.table_done = on_table_done};
    const int rc = xw_run(tabs, nt, &ex, &pf, &cfg, &hk);
    if (rc) {
        printf("FATAL: xw_run returned %d\n", rc);
        fatal_exit();
    }
    /* ---- after the drain: everything below prints ------------------------------------------------------------- */
    const xw_table *T = g_tab[g_main_t];
    const xw_table_desc *D = T->d;
#if XWFS_HAVE_WARM
    {
        const xw_table *W = g_tab[0];
        int64_t a = INT64_MAX, b = 0;
        for (int h = 0; h < XW_MAXW; h++)
            for (int r = 0; r < W->nrec[h]; r++) {
                if (W->rec[h][r].st < a) a = W->rec[h][r].st;
                if (W->rec[h][r].en > b) b = W->rec[h][r].en;
            }
        printf("xpurt: warm start: one untimed frame of every network took %.3f ms (%d entries)\n",
               (double)(b - a) / 1e6, W->d->nent);
    }
#else
    printf("xpurt: cold start\n");
#endif
    for (int h = 0; h < XW_MAXH; h++)
        if (T->nlist[h] > 0)
            printf("xpurt: worker[%d] kind=%s pinned_hart=%d items=%d\n", h, xwfs_backends[pf.kind[h]], h, T->nlist[h]);
    const int N = D->nent;
    st_us = xw_os_calloc((size_t)N + 1, sizeof(int64_t));
    en_us = xw_os_calloc((size_t)N + 1, sizeof(int64_t));
    cpu_of = xw_os_calloc((size_t)N + 1, sizeof(int16_t));
    status_of = xw_os_calloc((size_t)N + 1, sizeof(int16_t));
    for (int i = 0; i < N; i++) status_of[i] = -1;          /* -1: no record */
    for (int h = 0; h < XW_MAXW; h++)
        for (int r = 0; r < T->nrec[h]; r++) {
            const xw_rec *x = &T->rec[h][r];
            st_us[x->entry] = (x->st - T->t0) / 1000;      /* k_cycle_get_64 = mtime at 1 MHz: exact us */
            en_us[x->entry] = (x->en - T->t0) / 1000;
            cpu_of[x->entry] = x->cpu;
            status_of[x->entry] = x->status;
        }
    /* checks: every entry ran once, edges, gates, placement (each kernel ran on its master hart) */
    int missing = 0, notrun = 0, order = 0, early = 0, cpu_bad = 0, first_bad = -1;
    int64_t maxlag = 0, lagsum = 0;
    int nroot = 0;
    for (int e = 0; e < N; e++) {
        if (status_of[e] < 0) { missing++; continue; }
        if (status_of[e] != 0) notrun++;
        const xw_entry_desc *x = &D->ent[e];
        for (int p = 0; p < x->npred; p++) {
            if (x->eoff[p] != 0) continue;
            const int q = x->pred[p];
            if (status_of[q] < 0 || en_us[q] > st_us[e]) order++;
        }
        if (x->root && T->H > 0) {
            const int64_t gate_us = (int64_t)(x->start_ms * 1e6) / 1000;
            const int64_t lag = st_us[e] - gate_us;
            if (st_us[e] * 1000 < (int64_t)(x->start_ms * 1e6)) early++;
            else if (lag > maxlag) maxlag = lag;
            lagsum += lag;
            nroot++;
        }
        if (cpu_of[e] != x->cpus[0]) {
            cpu_bad++;
            if (first_bad < 0) first_bad = e;
        }
    }
    printf("=== MODELBLASTER_XPURT_TRACE_BEGIN ===\n");
    if (!xwfs_compact) {
        printf("%s", TRACE_HDR);
        xwfs_entry_meta m;
        for (int i = 0; i < N; i++) {
            xwfs_meta(i, &m);
            print_row(i, &m, pf.kind[m.hart < 0 ? 0 : m.hart]);
        }
    }
    printf("=== MODELBLASTER_XPURT_TRACE_END ===\n");
    if (xwfs_compact) print_compact(&pf);
    /* first dispatch vs t0 (C821: the generated walker's warm path set t0 and then printed over HTIF, shifting every
     * dispatch by 22-25 ms; here t0 is taken after the warm drain and nothing prints before the measured drain) */
    int64_t first_us = INT64_MAX;
    double first_plan_ms = 1e300;
    for (int e = 0; e < N; e++) {
        if (status_of[e] == 0 && st_us[e] < first_us) first_us = st_us[e];
        if (D->ent[e].start_ms < first_plan_ms) first_plan_ms = D->ent[e].start_ms;
    }
    printf("XWCHECK table=%s records=%d missing=%d not_run=%d order_violations=%d early_releases=%d roots=%d "
           "gate_lag_mean_us=%.1f gate_lag_max_us=%lld cpu_mismatch=%d first_dispatch_us=%lld first_planned_us=%.0f\n",
           xwfs_name, N - missing, missing, notrun, order, early, nroot, nroot ? (double)lagsum / nroot : 0.0,
           (long long)maxlag, cpu_bad, (long long)first_us, first_plan_ms * 1e3);
    xwfs_print_outputs(st_us, en_us);
    const unsigned late = modelblaster_pool_late_packs();
    printf("modelblaster_pool[xw_mbpool_shim]: team_forks=%u helper_slices=%u\n", xw_mbpool_forks(),
           modelblaster_pool_helper_slices(NULL));
    printf("xpurt: placement check: kernels=%d cpu_mismatch=%d late_weight_repacks=%u main_prio=%d\n", N - missing,
           cpu_bad, late, k_thread_priority_get(k_current_get()));
    int fail = 0;
    if (missing || notrun || order || early) {
        printf("FATAL: xw: missing=%d not_run=%d order_violations=%d early_releases=%d\n", missing, notrun, order,
               early);
        fail = 1;
    }
    if (cpu_bad) {
        printf("FATAL: entry %d ran on cpu %d, its master hart is %d (%d mismatches)\n", first_bad, cpu_of[first_bad],
               D->ent[first_bad].cpus[0], cpu_bad);
        fail = 1;
    }
    if (late) {
        printf("FATAL: %u weight repack(s) inside the run window (model_<net>_pool_prepare missed them)\n", late);
        fail = 1;
    }
    xw_os_zephyr_exit(fail);
    return 0;
}
