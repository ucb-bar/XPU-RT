/* GateNet output decode (gates/det/post.py decode): sigmoid corner heatmaps, 3x3 peak NMS + sub-cell centroid, PAF
 * line-integral edge scoring, greedy grouping. Input: the network output (12, 64, 80) float, channel-major. */
#ifndef DECODE_H
#define DECODE_H
#include "mathx.h"
#define DEC_H 64
#define DEC_W 80
#define DEC_NC 4
#define DEC_MAXPK 20
#define DEC_MAXG 32
typedef struct { int mask; real u[4], v[4], s[4]; real score; } dec_gate_t;   /* corners in full-frame 320x240 px */
int gate_decode(const float *out, real thr, real paf_thr, dec_gate_t *gates);  /* returns the number of gates */
#endif
