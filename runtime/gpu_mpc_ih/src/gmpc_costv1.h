/* gmpc_costv1.h (loco-hybrid copy): the current dial_go1 reward (studies/loco_hybrid/dial_go1.py _reward, round 1),
 * CPU backend only, selected by P[GP_COSTV1] > 0:
 *  - swing target above the 0.2 m max-filtered map (map B .x), stance on the raw map;
 *  - roll-only upright term; trunk height as a per-hip mean of (hip z - filled(hip) - h_body)^2 (pitch follows terrain);
 *  - clearance cost 400 * sum max(h(p) + r - z_p, 0)^2 over head, trunk-bottom corners, knees, mid-calves. */
#define GP_COSTV1 63

INL void fo_knee_foot_world(int L, const PRIV V *R, const PRIV V *pb, const PRIV V *q, PRIV V *knee, PRIV V *foot)
{
    V c[3], s[3], b0[13], b1[13], b2[13];
    UNR for (int k = 0; k < 3; k++) sincos_v(q[k], &s[k], &c[k]);
    legp(L, 0, b0); legp(L, 1, b1); legp(L, 2, b2);
    V fz = VS(G_FOOT_Z);
    V c12 = c[1] * c[2] - s[1] * s[2], s12 = s[1] * c[2] + c[1] * s[2];
    V kx = b1[0] + c[1] * b2[0] + s[1] * b2[2], ky = b1[1] + b2[1], kz = b1[2] - s[1] * b2[0] + c[1] * b2[2];
    V fx = kx + s12 * fz, fy = ky, fzz = kz + c12 * fz;
    V hx = kx + b0[0], hy = c[0] * ky - s[0] * kz + b0[1], hz = s[0] * ky + c[0] * kz + b0[2];
    UNR for (int i = 0; i < 3; i++) knee[i] = pb[i] + R[3 * i] * hx + R[3 * i + 1] * hy + R[3 * i + 2] * hz;
    hx = fx + b0[0]; hy = c[0] * fy - s[0] * fzz + b0[1]; hz = s[0] * fy + c[0] * fzz + b0[2];
    UNR for (int i = 0; i < 3; i++) foot[i] = pb[i] + R[3 * i] * hx + R[3 * i + 1] * hy + R[3 * i + 2] * hz;
}
INL V clr_pen(CP float *P, MAPT maps, V x, V y, V z, V r)
{
    H4 h = hmap(maps, P, x, y);
    V p = VMAX(h.x + r - z, VS(0));
    return p * p;
}
/* whole-tick reward, v1 */
INL V fo_reward_v1(CP float *P, MAPT maps, MAPT mapb, const PRIV Base *B, const PRIV V *q, V t)
{
    V R[9];
    quat2mat(B->q, R);
    V rup = -(R[7] * R[7]);
    V hc = VS(PRM(GP_HC)), hs = VS(PRM(GP_HS));
    V dy = atan2_v(hc * R[3] - hs * R[0], hc * R[0] + hs * R[3]);
    V vbx = R[0] * B->v[0] + R[3] * B->v[1] + R[6] * B->v[2];
    V vby = R[1] * B->v[0] + R[4] * B->v[1] + R[7] * B->v[2];
    V rvel = -((vbx - VS(PRM(GP_VX))) * (vbx - VS(PRM(GP_VX))) + vby * vby);
    V rw = -(B->w[2] - VS(PRM(GP_WZ))) * (B->w[2] - VS(PRM(GP_WZ)));
    V rh = VS(0), rl = VS(0), clr = VS(0);
    UNR for (int L = 0; L < 4; L++) {
        V b[13];
        legp(L, 0, b);
        V hx = B->p[0] + R[0] * b[0] + R[1] * b[1] + R[2] * b[2];
        V hy = B->p[1] + R[3] * b[0] + R[4] * b[1] + R[5] * b[2];
        V hz = B->p[2] + R[6] * b[0] + R[7] * b[1] + R[8] * b[2];
        V hh = hmap(mapb, P, hx, hy).x;
        V dz = hz - hh - VS(PRM(GP_HBODY));
        rh += dz * dz;
        V knee[3], foot[3];
        fo_knee_foot_world(L, R, B->p, q + 3 * L, knee, foot);
        H4 ha = hmap(maps, P, foot[0], foot[1]);
        V hff = hmap(mapb, P, foot[0], foot[1]).x;
        V phs = VS(L == 0 ? PRM(GP_PH0) : (L == 1 ? PRM(GP_PH1) : (L == 2 ? PRM(GP_PH2) : PRM(GP_PH3))));
        V ph = t * VS(PRM(GP_GFREQ)) - phs;
        ph = ph - VFLOOR(ph);
        V duty = VS(PRM(GP_DUTY));
        V swing = VSEL(ph >= duty, VS(1), VS(0));
        V sp = VSEL(ph >= duty, (ph - duty) / (VS(1) - duty), VS(0));
        V sn, cs;
        sincos_v(VS(3.1415926535897931) * sp, &sn, &cs);
        V zt = swing * (hff - ha.x) + VS(PRM(GP_AMP)) * sn;
        V zf = foot[2] - VS(G_FOOT_R) - ha.x;
        V e = (zt - zf) * VS(20);
        rl -= VS(PRM(GP_WGAIT)) * e * e;
        rl -= VS(PRM(GP_WFH)) * VSEL(zf < VS(0.02), ha.w, VS(0));
        clr += clr_pen(P, maps, knee[0], knee[1], knee[2], VS(0.03));
        clr += clr_pen(P, maps, VS(0.5) * (knee[0] + foot[0]), VS(0.5) * (knee[1] + foot[1]), VS(0.5) * (knee[2] + foot[2]), VS(0.02));
    }
    /* head (0.24, 0, 0) r 0.06; trunk bottom corners (+-0.13, +-0.09, -0.05) r 0.01 */
    const float bp[5][4] = {{0.24f, 0, 0, 0.06f}, {0.13f, 0.09f, -0.05f, 0.01f}, {0.13f, -0.09f, -0.05f, 0.01f}, {-0.13f, 0.09f, -0.05f, 0.01f}, {-0.13f, -0.09f, -0.05f, 0.01f}};
    UNR for (int i = 0; i < 5; i++) {
        V x = B->p[0] + R[0] * VS(bp[i][0]) + R[1] * VS(bp[i][1]) + R[2] * VS(bp[i][2]);
        V y = B->p[1] + R[3] * VS(bp[i][0]) + R[4] * VS(bp[i][1]) + R[5] * VS(bp[i][2]);
        V z = B->p[2] + R[6] * VS(bp[i][0]) + R[7] * VS(bp[i][1]) + R[8] * VS(bp[i][2]);
        clr += clr_pen(P, maps, x, y, z, VS(bp[i][3]));
    }
    return rl + VS(PRM(GP_WUP)) * rup - VS(PRM(GP_WYAW)) * dy * dy + VS(PRM(GP_WVEL)) * rvel + VS(PRM(GP_WW)) * rw
           - VS(PRM(GP_WH)) * rh * VS(0.25) - VS(400) * VS(PRM(GP_COSTV1)) * clr;   /* clearance weight = 400 x P[GP_COSTV1] */
}
