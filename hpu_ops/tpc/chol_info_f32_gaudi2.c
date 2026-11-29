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

void main(tensor A, tensor L, tensor Info)
{
    const int n = get_dim_size(A,0);
    const int5 off = get_index_space_offset();
    const int5 size = get_index_space_size();
    const uint64 lane = read_lane_id_4b_b();
    for (int b=off[0];b<off[0]+size[0];++b) {
        const int5 status_pos = {0,b,0,0,0};
        for (int j=0;j<n;++j) {
            int5 p = {0,j,b,0,0};
            columns[j] = v_f32_ld_tnsr_b(p,A);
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
            float64 next=v_f32_mul_b(col,inv);
            next=v_f32_sel_eq_u32_b(lane,(unsigned)k,root,next);
            col=v_f32_sel_eq_f32_b(info,0.f,next,col);
            col=v_f32_sel_less_u32_b(lane,(unsigned)k,0.f,col);
            int5 outpos={0,k,b,0,0};
            v_f32_st_tnsr_partial(outpos,L,col,n-1,0);
            for (int j=k+1;j<n;++j) {
                float64 mult=v_f32_sub_b(0.f,element(col,j));
                float64 update=v_f32_mac_b(col,mult,columns[j]);
                columns[j]=v_f32_sel_eq_f32_b(info,0.f,update,columns[j]);
            }
        }
        v_f32_st_tnsr_partial(status_pos,Info,info,0,0);
    }
}
