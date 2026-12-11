/* xwfs.h -- interface between the FireSim / Chipyard app (main.c) and a cell's generated glue (xwfs_glue.c,
 * tools/xw_zephyr_ingest.py) */
#ifndef XWFS_H
#define XWFS_H
#include <stdint.h>
#include "xw_exec_codegen.h"

typedef struct {
    const char *network, *op, *name, *core_kind;
    int instance, dispatch_id, hart;
    double start_ms, dur_ms;
} xwfs_entry_meta;

extern xw_codegen xwfs_cg;                  /* the cell's models (codegen executor) */
extern const char *const xwfs_name;         /* schedule name */
extern const int xwfs_nent, xwfs_nwarm, xwfs_compact;
extern const char *const xwfs_aper[];       /* aperiodic networks (compact trace rows), NULL-terminated */
extern const char *const xwfs_backends[];   /* impl index -> backend name, NULL-terminated */
void xwfs_init(void);                       /* dispatch tables (+ no-op unit), states, profiles */
int xwfs_prepare(void);                     /* pool weight prepare of every composite (network, impl, width); failures */
void xwfs_meta(int entry, xwfs_entry_meta *m);
/* outputs, full-tensor golden check, per-op profile, per-instance wall cycles (from the trace, us) */
void xwfs_print_outputs(const int64_t *st_us, const int64_t *en_us);
#endif
