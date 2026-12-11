/* gen_check.c: the generated straight-line blocks (gmpc_gen.h) run on the host as the GPU kernel runs them (4 lanes,
 * exchange through an array), against the array model (gmpc_model.h), fp32. Prints the max state difference per tick.
 * Build: gcc -O1 -DREAL=float -Isrc -Ibuild tools/gen/gen_check.c -o build/gen_check -lm (needs -DPRMV_<i>=P[<i>]) */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "gmpc_model.h"
#include "gmpc_gen.h"

#define NSUBC 2
static float P[GP_NP];
int main(void)
{
    int n = 61;
    float *maps = calloc(n * n * 8, 4);
    srand(3);
    for (int i = 0; i < n * n; i++) maps[8 * i] = 0.03f * (rand() % 1000) / 1000.0f;
    for (int iy = 0; iy < n; iy++) for (int ix = 0; ix < n; ix++) {      /* slopes, filled, cost: any values */
        int x0 = ix ? ix - 1 : 0, x1 = ix < n - 1 ? ix + 1 : n - 1, y0 = iy ? iy - 1 : 0, y1 = iy < n - 1 ? iy + 1 : n - 1;
        float *o = maps + 8 * (iy * n + ix);
        o[1] = (maps[8 * (iy * n + x1)] - maps[8 * (iy * n + x0)]) / ((x1 - x0) * 0.04f);
        o[2] = (maps[8 * (y1 * n + ix)] - maps[8 * (y0 * n + ix)]) / ((y1 - y0) * 0.04f);
        o[3] = (ix + iy) % 7 == 0; o[4] = o[0] + 0.01f;
    }
    const float *mapa = maps, *mapb = maps + 4;
    float pd[GP_NP] = {0};
    pd[GP_DT] = 0.02f; pd[GP_NSUB] = NSUBC; pd[GP_MAPN] = 61; pd[GP_MAPRES] = 0.04f; pd[GP_KN] = 8000; pd[GP_BN] = 30; pd[GP_MU] = 0.6f;
    pd[GP_VEPS] = 0.3f; pd[GP_GFREQ] = 2; pd[GP_DUTY] = 0.45f; pd[GP_AMP] = 0.08f; pd[GP_HBODY] = 0.28f; pd[GP_VX] = 0.5f; pd[GP_HC] = 1;
    pd[GP_WGAIT] = 0.1f; pd[GP_WUP] = 0.5f; pd[GP_WYAW] = 0.3f; pd[GP_WVEL] = 1; pd[GP_WW] = 1; pd[GP_WH] = 25; pd[GP_WFH] = 0.5f;
    pd[GP_JLO0] = -0.5f; pd[GP_JHI0] = 0.5f; pd[GP_JLO1] = 0.2f; pd[GP_JHI1] = 1.6f; pd[GP_JLO2] = -2.6f; pd[GP_JHI2] = -1.0f;
    pd[GP_IMPKD] = 1; pd[GP_PH1] = 0.5f; pd[GP_PH2] = 0.5f; pd[GP_T0] = 0.13f;
    memcpy(P, pd, sizeof P);
    float x[37] = {0.01f, 0.02f, 0.29f, 0.999f, 0.02f, -0.03f, 0.01f, 0.1f, 0.9f, -1.8f, -0.1f, 0.9f, -1.8f, 0.1f, 0.9f, -1.8f, -0.1f, 0.9f, -1.8f,
                   0.3f, 0.05f, -0.1f, 0.2f, -0.3f, 0.1f};
    for (int i = 25; i < 37; i++) x[i] = 0.5f * ((i * 7) % 5 - 2);
    { float s = 0; for (int i = 3; i < 7; i++) s += x[i] * x[i]; s = sqrtf(s); for (int i = 3; i < 7; i++) x[i] /= s; }
    float tgt[12] = {0.2f, 1.0f, -1.7f, -0.1f, 0.7f, -1.9f, 0.0f, 0.8f, -1.6f, -0.2f, 1.1f, -2.0f};
    /* reference: array model */
    float xr[37]; memcpy(xr, x, sizeof x);
    /* generated: 4 lanes */
    float lane_q[4][3], lane_qd[4][3];
    for (int L = 0; L < 4; L++) for (int c = 0; c < 3; c++) { lane_q[L][c] = x[7 + 3 * L + c]; lane_qd[L][c] = x[25 + 3 * L + c]; }
    float bpL[4][3], bqL[4][4], bvL[4][3], bwL[4][3];
    for (int L = 0; L < 4; L++) { for (int i = 0; i < 3; i++) { bpL[L][i] = x[i]; bvL[L][i] = x[19 + i]; bwL[L][i] = x[22 + i]; } for (int i = 0; i < 4; i++) bqL[L][i] = x[3 + i]; }
    float xch[4 * 28];
    const float DTS = 0.02f / NSUBC;
    for (int k = 0; k < 8; k++) {
        for (int s = 0; s < NSUBC; s++) {
            /* reference step */
            {
                Base B; for (int i = 0; i < 3; i++) { B.p[i] = xr[i]; B.v[i] = xr[19 + i]; B.w[i] = xr[22 + i]; } for (int i = 0; i < 4; i++) B.q[i] = xr[3 + i];
                float R[9], v0[6], IA[21], pA[6], a0[6], qdd[12]; LegW W[4];
                fo_base_frame(&B, R, v0); fo_trunk_init(v0, IA, pA);
                for (int L = 0; L < 4; L++) { float IAo[21], pAo[6]; fo_leg_phase1(L, P, maps, R, B.p, v0, xr + 7 + 3 * L, xr + 25 + 3 * L, tgt + 3 * L, DTS, &W[L], IAo, pAo);
                    for (int i = 0; i < 21; i++) IA[i] += IAo[i]; for (int i = 0; i < 6; i++) pA[i] += pAo[i]; }
                fo_trunk_solve(IA, pA, a0);
                for (int L = 0; L < 4; L++) fo_leg_phase2(L, &W[L], a0, qdd + 3 * L);
                fo_base_integrate(&B, R, v0 + 3, a0, DTS);
                for (int i = 0; i < 3; i++) { xr[i] = B.p[i]; xr[19 + i] = B.v[i]; xr[22 + i] = B.w[i]; } for (int i = 0; i < 4; i++) xr[3 + i] = B.q[i];
                for (int j = 0; j < 12; j++) { xr[25 + j] += DTS * qdd[j]; xr[7 + j] += DTS * xr[25 + j]; }
            }
            /* generated, lane by lane */
            float wsave[4][48];
            for (int L = 0; L < 4; L++) {
                const float SX = L >= 2 ? -1.0f : 1.0f, SY = (L & 1) ? -1.0f : 1.0f;
                float bp0 = bpL[L][0], bp1 = bpL[L][1], bp2 = bpL[L][2], bq0 = bqL[L][0], bq1 = bqL[L][1], bq2 = bqL[L][2], bq3 = bqL[L][3];
                float bv0 = bvL[L][0], bv1 = bvL[L][1], bv2 = bvL[L][2], bw0 = bwL[L][0], bw1 = bwL[L][1], bw2 = bwL[L][2];
                float q0 = lane_q[L][0], q1 = lane_q[L][1], q2 = lane_q[L][2], qd0 = lane_qd[L][0], qd1 = lane_qd[L][1], qd2 = lane_qd[L][2];
                float tg0 = tgt[3 * L], tg1 = tgt[3 * L + 1], tg2 = tgt[3 * L + 2];
                float wc0, wc1, wc2, ws0, ws1, ws2, wDi0, wDi1, wDi2, wu0, wu1, wu2;
                float wU0_0, wU0_1, wU0_2, wU0_3, wU0_4, wU0_5, wU1_0, wU1_1, wU1_2, wU1_3, wU1_4, wU1_5, wU2_0, wU2_1, wU2_2, wU2_3, wU2_4, wU2_5;
                float wcb0_0, wcb0_1, wcb0_2, wcb0_3, wcb0_4, wcb0_5, wcb1_0, wcb1_1, wcb1_2, wcb1_3, wcb1_4, wcb1_5, wcb2_0, wcb2_1, wcb2_2, wcb2_3, wcb2_4, wcb2_5;
                const int XB = L * 28;
                (void)bp0; (void)tg0; (void)SX; (void)SY;
                GEN_FO_P1
                float w[48] = {wc0, wc1, wc2, ws0, ws1, ws2, wDi0, wDi1, wDi2, wu0, wu1, wu2, wU0_0, wU0_1, wU0_2, wU0_3, wU0_4, wU0_5, wU1_0, wU1_1, wU1_2, wU1_3, wU1_4, wU1_5,
                               wU2_0, wU2_1, wU2_2, wU2_3, wU2_4, wU2_5, wcb0_0, wcb0_1, wcb0_2, wcb0_3, wcb0_4, wcb0_5, wcb1_0, wcb1_1, wcb1_2, wcb1_3, wcb1_4, wcb1_5,
                               wcb2_0, wcb2_1, wcb2_2, wcb2_3, wcb2_4, wcb2_5};
                memcpy(wsave[L], w, sizeof w);
            }
            for (int L = 0; L < 4; L++) {
                const float SX = L >= 2 ? -1.0f : 1.0f, SY = (L & 1) ? -1.0f : 1.0f;
                float *w = wsave[L];
                float wc0 = w[0], wc1 = w[1], wc2 = w[2], ws0 = w[3], ws1 = w[4], ws2 = w[5], wDi0 = w[6], wDi1 = w[7], wDi2 = w[8], wu0 = w[9], wu1 = w[10], wu2 = w[11];
                float wU0_0 = w[12], wU0_1 = w[13], wU0_2 = w[14], wU0_3 = w[15], wU0_4 = w[16], wU0_5 = w[17], wU1_0 = w[18], wU1_1 = w[19], wU1_2 = w[20], wU1_3 = w[21], wU1_4 = w[22], wU1_5 = w[23];
                float wU2_0 = w[24], wU2_1 = w[25], wU2_2 = w[26], wU2_3 = w[27], wU2_4 = w[28], wU2_5 = w[29];
                float wcb0_0 = w[30], wcb0_1 = w[31], wcb0_2 = w[32], wcb0_3 = w[33], wcb0_4 = w[34], wcb0_5 = w[35], wcb1_0 = w[36], wcb1_1 = w[37], wcb1_2 = w[38], wcb1_3 = w[39], wcb1_4 = w[40], wcb1_5 = w[41];
                float wcb2_0 = w[42], wcb2_1 = w[43], wcb2_2 = w[44], wcb2_3 = w[45], wcb2_4 = w[46], wcb2_5 = w[47];
                float bp0 = bpL[L][0], bp1 = bpL[L][1], bp2 = bpL[L][2], bq0 = bqL[L][0], bq1 = bqL[L][1], bq2 = bqL[L][2], bq3 = bqL[L][3];
                float bv0 = bvL[L][0], bv1 = bvL[L][1], bv2 = bvL[L][2], bw0 = bwL[L][0], bw1 = bwL[L][1], bw2 = bwL[L][2];
                float q0 = lane_q[L][0], q1 = lane_q[L][1], q2 = lane_q[L][2], qd0 = lane_qd[L][0], qd1 = lane_qd[L][1], qd2 = lane_qd[L][2];
#define XSUMC(i) const float IS##i = xch[i] + xch[28 + i] + xch[56 + i] + xch[84 + i]
#define PSUMC(i) const float PS##i = xch[21 + i] + xch[49 + i] + xch[77 + i] + xch[105 + i]
                XSUMC(0); XSUMC(1); XSUMC(2); XSUMC(3); XSUMC(4); XSUMC(5); XSUMC(6); XSUMC(7); XSUMC(8); XSUMC(9); XSUMC(10);
                XSUMC(11); XSUMC(12); XSUMC(13); XSUMC(14); XSUMC(15); XSUMC(16); XSUMC(17); XSUMC(18); XSUMC(19); XSUMC(20);
                PSUMC(0); PSUMC(1); PSUMC(2); PSUMC(3); PSUMC(4); PSUMC(5);
                (void)SX; (void)SY;
                GEN_FO_P2
                bpL[L][0] = bp0; bpL[L][1] = bp1; bpL[L][2] = bp2; bqL[L][0] = bq0; bqL[L][1] = bq1; bqL[L][2] = bq2; bqL[L][3] = bq3;
                bvL[L][0] = bv0; bvL[L][1] = bv1; bvL[L][2] = bv2; bwL[L][0] = bw0; bwL[L][1] = bw1; bwL[L][2] = bw2;
                lane_q[L][0] = q0; lane_q[L][1] = q1; lane_q[L][2] = q2; lane_qd[L][0] = qd0; lane_qd[L][1] = qd1; lane_qd[L][2] = qd2;
            }
        }
        /* compare */
        float e = 0, eq = 0;
        for (int i = 0; i < 3; i++) { e = fmaxf(e, fabsf(bpL[0][i] - xr[i])); e = fmaxf(e, fabsf(bvL[0][i] - xr[19 + i])); e = fmaxf(e, fabsf(bwL[0][i] - xr[22 + i])); }
        for (int L = 0; L < 4; L++) for (int c = 0; c < 3; c++) { eq = fmaxf(eq, fabsf(lane_q[L][c] - xr[7 + 3 * L + c])); eq = fmaxf(eq, fabsf(lane_qd[L][c] - xr[25 + 3 * L + c])); }
        /* rewards */
        float rref = 0, rgen = 0;
        {
            Base B; for (int i = 0; i < 3; i++) { B.p[i] = xr[i]; B.v[i] = xr[19 + i]; B.w[i] = xr[22 + i]; } for (int i = 0; i < 4; i++) B.q[i] = xr[3 + i];
            float R[9]; quat2mat(B.q, R);
            rref = fo_reward_base(P, maps + 4, &B);
            if (k == 0) printf("  ref base %.6f\n", rref);
            for (int L = 0; L < 4; L++) { float foot[3]; fo_foot_world(L, R, B.p, xr + 7 + 3 * L, foot); float rl = fo_reward_leg(L, P, maps, foot, 0.13f + (k + 1) * 0.02f); rref += rl;
                if (k == 0) printf("  ref leg %d %.6f foot %.5f %.5f %.5f\n", L, rl, foot[0], foot[1], foot[2]); }
        }
        for (int L = 0; L < 4; L++) {
            const float SX = L >= 2 ? -1.0f : 1.0f, SY = (L & 1) ? -1.0f : 1.0f, PHS = (L == 1 || L == 2) ? 0.5f : 0.0f, TT = 0.13f + (k + 1) * 0.02f;
            float bp0 = bpL[L][0], bp1 = bpL[L][1], bp2 = bpL[L][2], bq0 = bqL[L][0], bq1 = bqL[L][1], bq2 = bqL[L][2], bq3 = bqL[L][3];
            float bv0 = bvL[L][0], bv1 = bvL[L][1], bv2 = bvL[L][2], bw0 = bwL[L][0], bw1 = bwL[L][1], bw2 = bwL[L][2];
            float q0 = lane_q[L][0], q1 = lane_q[L][1], q2 = lane_q[L][2];
            float RL, RB;
            (void)SX; (void)SY; (void)PHS; (void)bv0;
            GEN_FO_RW
            rgen += RL + (L == 0 ? RB : 0);
            if (k == 0) printf("  gen lane %d RL %.6f RB %.6f\n", L, RL, RB);
        }
        printf("tick %d: base err %.3g joint err %.3g reward ref %.6f gen %.6f\n", k, e, eq, rref, rgen);
    }
    return 0;
}
