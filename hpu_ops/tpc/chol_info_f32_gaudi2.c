/* Packed input and output columns are contiguous. Keep the trailing lower
 * triangle in local vector rows, updating one entire column across lanes.
 * info is the one-based first nonpositive or NaN pivot as a float32 integer.
 */
#define MAXN 64
__local__ float64 columns[MAXN];

static inline float64 element(float64 x, int i)
{
    return as_float64(v_broadcast_element_i32(as_int64(x), i));
}

/* Keep small positive diagonals in the arithmetic range of the Gaudi2
 * sqrt and reciprocal instructions by a symmetric power-of-two scaling.
 * A subnormal x has |x| = (mantissa / 2^23) * 2^-126. Construct the
 * fractional part from its bits before any floating operation can flush x.
 */
static inline float64 scale_entry(float64 x, uint64 levels)
{
    uint64 bits = as_uint64(x);
    uint64 abs_bits = v_u32_and_b(bits, 0x7fffffffu);
    uint64 mantissa = v_u32_and_b(bits, 0x007fffffu);
    float64 frac = v_f32_sub_b(as_float64(v_u32_or_b(mantissa, 0x3f800000u)), 1.f);
    frac = as_float64(v_u32_or_b(as_uint64(frac), v_u32_and_b(bits, 0x80000000u)));
    float64 from_sub = v_f32_sel_eq_u32_b(levels, 1u,
                       v_f32_mul_b(frac, 0x1p-62f), v_f32_mul_b(frac, 4.f));
    float64 once = v_f32_mul_b(x, 0x1p64f);
    float64 scaled = v_f32_sel_eq_u32_b(levels, 1u, once, v_f32_mul_b(once, 0x1p64f));
    scaled = v_f32_sel_less_u32_b(abs_bits, 0x00800000u, from_sub, scaled);
    return v_f32_sel_eq_u32_b(levels, 0u, x, scaled);
}

void main(tensor A, tensor L, tensor Info)
{
    const int n = get_dim_size(A,0);
    const int5 off = get_index_space_offset();
    const int5 size = get_index_space_size();
    const uint64 lane = read_lane_id_4b_b();
    for (int b=off[0];b<off[0]+size[0];++b) {
        const int5 status_pos = {0,b,0,0,0};
        uint64 small = 0u;
        for (int j=0;j<n;++j) {
            int5 p = {0,j,b,0,0};
            columns[j] = v_f32_ld_tnsr_b(p,A);
            uint64 magnitudes = v_u32_and_b(as_uint64(columns[j]), 0x7fffffffu);
            uint64 scale = v_u32_sel_less_u32_b(magnitudes, 0x17800000u, 1u, 0u);
            small = v_u32_sel_eq_u32_b(lane, (unsigned)j, scale, small);
        }
        float64 unscale = v_f32_sel_eq_u32_b(small, 0u, 1.f, 0x1p-64f);
        for (int j=0;j<n;++j) {
            uint64 col_small = as_uint64(element(as_float64(small), j));
            columns[j] = scale_entry(columns[j], v_u32_add_b(small, col_small));
        }
        float64 info=0.f;
        for (int k=0;k<n;++k) {
            float64 col=columns[k];
            float64 pivot=element(col,k);
            float64 good=v_f32_sel_grt_f32_b(pivot,0.f,1.f,0.f);
            float64 code=v_f32_sel_grt_f32_b(good,0.f,0.f,(float)(k+1));
            info=v_f32_sel_eq_f32_b(info,0.f,code,info);
            float64 safe=v_f32_sel_grt_f32_b(good,0.f,pivot,1.f);
            float64 root=v_sqrt_f32(safe);
            float64 inv=v_reciprocal_f32(root);
            // Infinite positive pivots are valid. One Newton iteration on infinity
            // would evaluate inf*0 and lose the finite off-diagonal zeros.
            float64 finite=v_f32_sel_grt_f32_b(root,3.4028234e38f,0.f,1.f);
            float64 t=v_f32_sel_eq_f32_b(finite,0.f,1.f,root);
            inv=v_f32_mul_b(inv,v_f32_mac_b(v_f32_sub_b(0.f,t),inv,2.f));
            float64 raw_col = col;
            float64 next=v_f32_mul_b(col,inv);
            // The Schur complement uses A[:,k] * (A[j,k] / pivot).
            // When A[j,k] is exactly +/-pivot the quotient is exact. This
            // prevents a spurious positive pivot in repeated rows/columns.
            float64 unit = v_f32_mul_b(next, inv);
            unit = v_f32_sel_eq_f32_b(raw_col, pivot, 1.f, unit);
            unit = v_f32_sel_eq_f32_b(raw_col, v_f32_sub_b(0.f, pivot), -1.f, unit);
            next=v_f32_sel_eq_u32_b(lane,(unsigned)k,root,next);
            col=v_f32_sel_eq_f32_b(info,0.f,next,col);
            col=v_f32_sel_less_u32_b(lane,(unsigned)k,0.f,col);
            int5 outpos={0,k,b,0,0};
            float64 output = v_f32_mul_b(col, unscale);
            v_f32_st_tnsr_partial(outpos,L,output,n-1,0);
            for (int j=k+1;j<n;++j) {
                float64 mult=v_f32_sub_b(0.f,element(unit,j));
                float64 update=v_f32_mac_b(raw_col,mult,columns[j]);
                columns[j]=v_f32_sel_eq_f32_b(info,0.f,update,columns[j]);
            }
        }
        v_f32_st_tnsr_partial(status_pos,Info,info,0,0);
    }
}
