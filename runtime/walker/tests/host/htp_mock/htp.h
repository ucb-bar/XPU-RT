/* tests/host/htp_mock/htp.h -- host stand-in for harness_hexagon's htp.h (the v75 NPU kind), for the walker's host tests
 * (tests/host/test_vq_devices.py): the same API subset the plan-interpreter executor uses, with the plan run by the
 * interpreter's reference kernels on the calling thread. Checks the walker's NPU contract: never two ranges at once
 * (MOCKOVERLAP), counts early-wakeup calls (htp_wait_release) and prints the environment seen at load (MOCKLOAD). */
#ifndef HTP_MOCK_H
#define HTP_MOCK_H
#include <stddef.h>
#include <stdint.h>
#include "mb_interp.h"

typedef struct { int npu; const char *impl; double macs, bytes; } htp_opinfo;
typedef struct htp_graph {
    mbpi_graph g;
    htp_opinfo *oi;
    char tag[32];
    int nfallback;
} htp_graph;

int htp_init(int power_mode);
htp_graph *htp_load(const char *plan, const char *wb, const char *cb, const char *tag);
void htp_prepare(htp_graph *G);
void htp_set_input(htp_graph *G, int i, const void *src);
void htp_get_output(htp_graph *G, int i, void *dst);
void htp_enqueue_ops(htp_graph *G, int i0, int i1);
void htp_finish(void);
void htp_wait_release(double t_ms);
size_t htp_tbytes(htp_graph *G, int tid);
double htp_now_ms(void);
extern uint64_t htp_dsp_ticks;
#endif
