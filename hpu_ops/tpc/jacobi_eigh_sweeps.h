/* Shared one-sided Jacobi rotations. Each caller supplies its row reduction and local u array. */
static inline float64 inv_sqrt_unit(float64 c2)
{
    // Degree-4 relative-error minimax polynomial on [0.5, 1.0] + 1 NR step (8.2e-9 theoretical, <= 1.52e-7 / <= 1.3 ULP in IEEE float32)
    float64 p = 1.1498469f;
    p = v_f32_mac_b(c2, p, -4.40869479f);
    p = v_f32_mac_b(c2, p, 6.8050256f);
    p = v_f32_mac_b(c2, p, -5.47635557f);
    p = v_f32_mac_b(c2, p, 2.9302518f);
    float64 half_c2 = v_f32_mul_b(-0.5f, c2);
    float64 p2 = v_f32_mul_b(p, p);
    float64 nr = v_f32_mac_b(half_c2, p2, 1.5f);
    return v_f32_mul_b(p, nr);
}

#define RR_PAIR(r, k, m, p, q)          \
    do                                  \
    {                                   \
        if ((k) == 0)                   \
        {                               \
            (p) = (r);                  \
            (q) = (m);                  \
        }                               \
        else                            \
        {                               \
            int a_ = (r) + (k);         \
            if (a_ >= (m)) a_ -= (m);   \
            int b_ = (r) - (k);         \
            if (b_ < 0) b_ += (m);      \
            (p) = (a_ < b_) ? a_ : b_;  \
            (q) = (a_ < b_) ? b_ : a_;  \
        }                               \
    } while (0)

static inline void run_jacobi_sweeps(int m, int half_n, int k_start, int sweeps)
{
    for (int sweep = 0; sweep < sweeps; sweep++)
    {
        for (int r = 0; r < m; r++)
        {
            int k = k_start;
            for (; k + 2 < half_n; k += 3)
            {
                int p0, q0, p1, q1, p2, q2;
                RR_PAIR(r, k, m, p0, q0);
                RR_PAIR(r, k + 1, m, p1, q1);
                RR_PAIR(r, k + 2, m, p2, q2);

                float64 up0 = u[p0], uq0 = u[q0];
                float64 up1 = u[p1], uq1 = u[q1];
                float64 up2 = u[p2], uq2 = u[q2];

                float64 alpha0 = reduce_add_row(v_f32_mul_b(up0, up0));
                float64 beta0 = reduce_add_row(v_f32_mul_b(uq0, uq0));
                float64 gamma0 = reduce_add_row(v_f32_mul_b(up0, uq0));
                float64 alpha1 = reduce_add_row(v_f32_mul_b(up1, up1));
                float64 beta1 = reduce_add_row(v_f32_mul_b(uq1, uq1));
                float64 gamma1 = reduce_add_row(v_f32_mul_b(up1, uq1));
                float64 alpha2 = reduce_add_row(v_f32_mul_b(up2, up2));
                float64 beta2 = reduce_add_row(v_f32_mul_b(uq2, uq2));
                float64 gamma2 = reduce_add_row(v_f32_mul_b(up2, uq2));

                float64 d0 = v_f32_sub_b(beta0, alpha0);
                float64 d1 = v_f32_sub_b(beta1, alpha1);
                float64 d2 = v_f32_sub_b(beta2, alpha2);
                float64 g20 = v_f32_add_b(gamma0, gamma0);
                float64 g21 = v_f32_add_b(gamma1, gamma1);
                float64 g22 = v_f32_add_b(gamma2, gamma2);
                float64 r20 = v_f32_mac_b(g20, g20, v_f32_mul_b(d0, d0));
                float64 r21 = v_f32_mac_b(g21, g21, v_f32_mul_b(d1, d1));
                float64 r22 = v_f32_mac_b(g22, g22, v_f32_mul_b(d2, d2));
                float64 sr20 = v_f32_sel_eq_f32_b(r20, 0.0f, 1.0f, r20);
                float64 sr21 = v_f32_sel_eq_f32_b(r21, 0.0f, 1.0f, r21);
                float64 sr22 = v_f32_sel_eq_f32_b(r22, 0.0f, 1.0f, r22);

                float64 inv_r0 = v_rsqrt_f32(sr20);
                float64 inv_r1 = v_rsqrt_f32(sr21);
                float64 inv_r2 = v_rsqrt_f32(sr22);

                float64 c20 = v_f32_mul_b(0.5f, v_f32_mac_b(v_f32_abs_b(d0), inv_r0, 1.0f));
                float64 c21 = v_f32_mul_b(0.5f, v_f32_mac_b(v_f32_abs_b(d1), inv_r1, 1.0f));
                float64 c22 = v_f32_mul_b(0.5f, v_f32_mac_b(v_f32_abs_b(d2), inv_r2, 1.0f));

                float64 inv_c0 = inv_sqrt_unit(c20);
                float64 inv_c1 = inv_sqrt_unit(c21);
                float64 inv_c2 = inv_sqrt_unit(c22);

                float64 c0 = v_f32_mul_b(c20, inv_c0);
                float64 c1 = v_f32_mul_b(c21, inv_c1);
                float64 c2 = v_f32_mul_b(c22, inv_c2);
                float64 s0 = v_f32_mul_b(gamma0, v_f32_mul_b(inv_r0, inv_c0));
                float64 s1 = v_f32_mul_b(gamma1, v_f32_mul_b(inv_r1, inv_c1));
                float64 s2 = v_f32_mul_b(gamma2, v_f32_mul_b(inv_r2, inv_c2));
                s0 = v_f32_sel_less_f32_b(d0, 0.0f, v_f32_sub_b(0.0f, s0), s0);
                s1 = v_f32_sel_less_f32_b(d1, 0.0f, v_f32_sub_b(0.0f, s1), s1);
                s2 = v_f32_sel_less_f32_b(d2, 0.0f, v_f32_sub_b(0.0f, s2), s2);

                c0 = v_f32_sel_eq_f32_b(gamma0, 0.0f, 1.0f, c0);
                s0 = v_f32_sel_eq_f32_b(gamma0, 0.0f, 0.0f, s0);
                c0 = v_f32_sel_eq_f32_b(r20, 0.0f, 1.0f, c0);
                s0 = v_f32_sel_eq_f32_b(r20, 0.0f, 0.0f, s0);

                c1 = v_f32_sel_eq_f32_b(gamma1, 0.0f, 1.0f, c1);
                s1 = v_f32_sel_eq_f32_b(gamma1, 0.0f, 0.0f, s1);
                c1 = v_f32_sel_eq_f32_b(r21, 0.0f, 1.0f, c1);
                s1 = v_f32_sel_eq_f32_b(r21, 0.0f, 0.0f, s1);

                c2 = v_f32_sel_eq_f32_b(gamma2, 0.0f, 1.0f, c2);
                s2 = v_f32_sel_eq_f32_b(gamma2, 0.0f, 0.0f, s2);
                c2 = v_f32_sel_eq_f32_b(r22, 0.0f, 1.0f, c2);
                s2 = v_f32_sel_eq_f32_b(r22, 0.0f, 0.0f, s2);

                float64 ns0 = v_f32_sub_b(0.0f, s0);
                float64 ns1 = v_f32_sub_b(0.0f, s1);
                float64 ns2 = v_f32_sub_b(0.0f, s2);
                u[p0] = v_f32_mac_b(uq0, ns0, v_f32_mul_b(up0, c0));
                u[q0] = v_f32_mac_b(up0, s0, v_f32_mul_b(uq0, c0));
                u[p1] = v_f32_mac_b(uq1, ns1, v_f32_mul_b(up1, c1));
                u[q1] = v_f32_mac_b(up1, s1, v_f32_mul_b(uq1, c1));
                u[p2] = v_f32_mac_b(uq2, ns2, v_f32_mul_b(up2, c2));
                u[q2] = v_f32_mac_b(up2, s2, v_f32_mul_b(uq2, c2));
            }
            if (k + 1 < half_n)
            {
                int p0, q0, p1, q1;
                RR_PAIR(r, k, m, p0, q0);
                RR_PAIR(r, k + 1, m, p1, q1);
                k += 2;

                float64 up0 = u[p0], uq0 = u[q0];
                float64 up1 = u[p1], uq1 = u[q1];

                float64 alpha0 = reduce_add_row(v_f32_mul_b(up0, up0));
                float64 beta0 = reduce_add_row(v_f32_mul_b(uq0, uq0));
                float64 gamma0 = reduce_add_row(v_f32_mul_b(up0, uq0));
                float64 alpha1 = reduce_add_row(v_f32_mul_b(up1, up1));
                float64 beta1 = reduce_add_row(v_f32_mul_b(uq1, uq1));
                float64 gamma1 = reduce_add_row(v_f32_mul_b(up1, uq1));

                float64 d0 = v_f32_sub_b(beta0, alpha0);
                float64 d1 = v_f32_sub_b(beta1, alpha1);
                float64 g20 = v_f32_add_b(gamma0, gamma0);
                float64 g21 = v_f32_add_b(gamma1, gamma1);
                float64 r20 = v_f32_mac_b(g20, g20, v_f32_mul_b(d0, d0));
                float64 r21 = v_f32_mac_b(g21, g21, v_f32_mul_b(d1, d1));
                float64 sr20 = v_f32_sel_eq_f32_b(r20, 0.0f, 1.0f, r20);
                float64 sr21 = v_f32_sel_eq_f32_b(r21, 0.0f, 1.0f, r21);

                float64 inv_r0 = v_rsqrt_f32(sr20);
                float64 inv_r1 = v_rsqrt_f32(sr21);

                float64 c20 = v_f32_mul_b(0.5f, v_f32_mac_b(v_f32_abs_b(d0), inv_r0, 1.0f));
                float64 c21 = v_f32_mul_b(0.5f, v_f32_mac_b(v_f32_abs_b(d1), inv_r1, 1.0f));

                float64 inv_c0 = inv_sqrt_unit(c20);
                float64 inv_c1 = inv_sqrt_unit(c21);

                float64 c0 = v_f32_mul_b(c20, inv_c0);
                float64 c1 = v_f32_mul_b(c21, inv_c1);
                float64 s0 = v_f32_mul_b(gamma0, v_f32_mul_b(inv_r0, inv_c0));
                float64 s1 = v_f32_mul_b(gamma1, v_f32_mul_b(inv_r1, inv_c1));
                s0 = v_f32_sel_less_f32_b(d0, 0.0f, v_f32_sub_b(0.0f, s0), s0);
                s1 = v_f32_sel_less_f32_b(d1, 0.0f, v_f32_sub_b(0.0f, s1), s1);

                c0 = v_f32_sel_eq_f32_b(gamma0, 0.0f, 1.0f, c0);
                s0 = v_f32_sel_eq_f32_b(gamma0, 0.0f, 0.0f, s0);
                c0 = v_f32_sel_eq_f32_b(r20, 0.0f, 1.0f, c0);
                s0 = v_f32_sel_eq_f32_b(r20, 0.0f, 0.0f, s0);

                c1 = v_f32_sel_eq_f32_b(gamma1, 0.0f, 1.0f, c1);
                s1 = v_f32_sel_eq_f32_b(gamma1, 0.0f, 0.0f, s1);
                c1 = v_f32_sel_eq_f32_b(r21, 0.0f, 1.0f, c1);
                s1 = v_f32_sel_eq_f32_b(r21, 0.0f, 0.0f, s1);

                float64 ns0 = v_f32_sub_b(0.0f, s0);
                float64 ns1 = v_f32_sub_b(0.0f, s1);
                u[p0] = v_f32_mac_b(uq0, ns0, v_f32_mul_b(up0, c0));
                u[q0] = v_f32_mac_b(up0, s0, v_f32_mul_b(uq0, c0));
                u[p1] = v_f32_mac_b(uq1, ns1, v_f32_mul_b(up1, c1));
                u[q1] = v_f32_mac_b(up1, s1, v_f32_mul_b(uq1, c1));
            }
            if (k < half_n)
            {
                int p, q;
                RR_PAIR(r, k, m, p, q);
                float64 up = u[p], uq = u[q];
                float64 alpha = reduce_add_row(v_f32_mul_b(up, up));
                float64 beta = reduce_add_row(v_f32_mul_b(uq, uq));
                float64 gamma = reduce_add_row(v_f32_mul_b(up, uq));

                float64 d = v_f32_sub_b(beta, alpha);
                float64 g2 = v_f32_add_b(gamma, gamma);
                float64 r2 = v_f32_mac_b(g2, g2, v_f32_mul_b(d, d));
                float64 sr2 = v_f32_sel_eq_f32_b(r2, 0.0f, 1.0f, r2);
                float64 inv_r = v_rsqrt_f32(sr2);
                float64 c2 = v_f32_mul_b(0.5f, v_f32_mac_b(v_f32_abs_b(d), inv_r, 1.0f));
                float64 inv_c = inv_sqrt_unit(c2);
                float64 c = v_f32_mul_b(c2, inv_c);
                float64 s = v_f32_mul_b(gamma, v_f32_mul_b(inv_r, inv_c));
                s = v_f32_sel_less_f32_b(d, 0.0f, v_f32_sub_b(0.0f, s), s);

                c = v_f32_sel_eq_f32_b(gamma, 0.0f, 1.0f, c);
                s = v_f32_sel_eq_f32_b(gamma, 0.0f, 0.0f, s);
                c = v_f32_sel_eq_f32_b(r2, 0.0f, 1.0f, c);
                s = v_f32_sel_eq_f32_b(r2, 0.0f, 0.0f, s);

                float64 ns = v_f32_sub_b(0.0f, s);
                u[p] = v_f32_mac_b(uq, ns, v_f32_mul_b(up, c));
                u[q] = v_f32_mac_b(up, s, v_f32_mul_b(uq, c));
            }
        }
    }
}

static inline void normalize_u_rows(int n)
{
    int j = 0;
    for (; j + 1 < n; j += 2)
    {
        float64 u0 = u[j], u1 = u[j + 1];
        float64 sq0 = reduce_add_row(v_f32_mul_b(u0, u0));
        float64 sq1 = reduce_add_row(v_f32_mul_b(u1, u1));
        float64 rn0 = v_rsqrt_f32(sq0);
        float64 rn1 = v_rsqrt_f32(sq1);
        rn0 = v_f32_mul_b(rn0, v_f32_mac_b(v_f32_mul_b(-0.5f, sq0), v_f32_mul_b(rn0, rn0), 1.5f));
        rn1 = v_f32_mul_b(rn1, v_f32_mac_b(v_f32_mul_b(-0.5f, sq1), v_f32_mul_b(rn1, rn1), 1.5f));
        u[j] = v_f32_mul_b(u0, rn0);
        u[j + 1] = v_f32_mul_b(u1, rn1);
    }
    if (j < n)
    {
        float64 u0 = u[j];
        float64 sq0 = reduce_add_row(v_f32_mul_b(u0, u0));
        float64 rn0 = v_rsqrt_f32(sq0);
        rn0 = v_f32_mul_b(rn0, v_f32_mac_b(v_f32_mul_b(-0.5f, sq0), v_f32_mul_b(rn0, rn0), 1.5f));
        u[j] = v_f32_mul_b(u0, rn0);
    }
}

