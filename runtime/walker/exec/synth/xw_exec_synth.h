/* xw_exec_synth.h -- synthetic executor of the canonical walker (walker tests on any OS back end).
 * A synth model is the plan interpreter's `model NAME synth 0 0 NUNITS WORK`: each unit is 64 items, item i = WORK LCG steps seeded by
 * (unit, i), split over the entry's team with xw_team_parallel and checked after the fork (bad_items counts wrong
 * items: a lost or duplicated fork slice shows). A spin model (`model NAME spin 0 0 NUNITS US`, shedding tests) busy-waits US
 * microseconds of wall time per unit on the master instead: exact durations on a loaded host. */
#ifndef XW_EXEC_SYNTH_H
#define XW_EXEC_SYNTH_H
#include "xw.h"

#define XW_SYNTH_MAXM 16
typedef struct {
    const char *name;
    int nunits, work;
    int spin_us;                        /* > 0: a spin model (no LCG work) */
    _Atomic long bad;
    _Atomic long units_run;
} xw_synth_model;

typedef struct {
    int n;
    xw_synth_model m[XW_SYNTH_MAXM];
} xw_synth;

void xw_synth_init(xw_synth *s);
int xw_synth_add(xw_synth *s, const char *name, int nunits, int work);
int xw_synth_add_spin(xw_synth *s, const char *name, int nunits, int us);
/* the executor; ctx = s */
void xw_synth_exec(xw_synth *s, xw_exec *ex);
#endif
