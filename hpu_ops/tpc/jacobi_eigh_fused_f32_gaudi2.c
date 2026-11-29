/* Run both Jacobi passes on four independent rows of up to 16 elements.
 * u, scaled_input and first_vectors use 12 KiB of Gaudi2 vector local memory.
 * The input and the final eigenpairs are the only tensors read or written.
 */
#define ROW_WIDTH 16
#define PACKED_MATRICES (64 / ROW_WIDTH)
#define MAXN ROW_WIDTH

__local__ float64 u[MAXN];

__local__ float64 scaled_input[MAXN];
__local__ float64 first_vectors[MAXN];

static inline float64 reduce_add_row(float64 p)
{
    p = v_f32_add_b(p, as_float64(v_element_shift_xor_i32(as_int64(p), 8)));
    p = v_f32_add_b(p, as_float64(v_element_shift_xor_i32(as_int64(p), 4)));
    p = v_f32_add_b(p, as_float64(v_element_shift_xor_i32(as_int64(p), 2)));
    p = v_f32_add_b(p, as_float64(v_element_shift_xor_i32(as_int64(p), 1)));
    return p;
}

static inline float64 reduce_max_row(float64 p)
{
    p = v_f32_max_b(p, as_float64(v_element_shift_xor_i32(as_int64(p), 8)));
    p = v_f32_max_b(p, as_float64(v_element_shift_xor_i32(as_int64(p), 4)));
    p = v_f32_max_b(p, as_float64(v_element_shift_xor_i32(as_int64(p), 2)));
    p = v_f32_max_b(p, as_float64(v_element_shift_xor_i32(as_int64(p), 1)));
    return p;
}

// Vectors hold independent rows of the same length. In a tail tile only the
// matrices before end belong to this TPC's index-space slice.
static inline float64 load_rows(tensor input, int row, int first, int end, int n)
{
    int5 pos = {0, row, first, 0, 0};
    float64 packed = v_f32_ld_tnsr_b(pos, input);
    pos[2]++;
    float64 next = v_f32_ld_tnsr_b(pos, input, 0, 0.0f, first + 1 < end);
    packed = v_f32_mov_dual_group_b(next, 0xFFFFFFFF, 0, 1, MkWr(1, 1), packed);
    pos[2]++;
    next = v_f32_ld_tnsr_b(pos, input, 0, 0.0f, first + 2 < end);
    packed = v_f32_mov_dual_group_b(next, 0xFFFFFFFF, 0, 2, MkWr(1, 1), packed);
    pos[2]++;
    next = v_f32_ld_tnsr_b(pos, input, 0, 0.0f, first + 3 < end);
    packed = v_f32_mov_dual_group_b(next, 0xFFFFFFFF, 0, 3, MkWr(1, 1), packed);
    const uint64 row_lane = read_lane_id_4b_b() & (ROW_WIDTH - 1);
    return v_f32_sel_geq_u32_b(row_lane, (unsigned)n, 0.0f, packed);
}

static inline float64 broadcast_row_element(float64 rows, int index)
{
    // SHUFFLE selects bytes independently within each 64-byte dual group, which
    // is one 16-float matrix row. Replicate the four bytes of the chosen value.
    uchar256 byte_in_float = v_u8_and_b(read_lane_id_1b_b(), 3);
    uchar256 selectors = v_u8_or_b(byte_in_float, (unsigned char)(0x80 + 4 * index));
    return as_float64(v_u8_shuffle_b(as_uchar256(rows), selectors, 0, as_uchar256(rows)));
}

static inline void store_rows(tensor output, int5 pos, int batch_dim, int count, int n, float64 rows)
{
    v_f32_st_tnsr_partial(pos, output, rows, n - 1, 0);
    pos[batch_dim]++;
    float64 next = v_f32_mov_dual_group_b(rows, 0xFFFFFFFF, 1, 0, MkWr(1, 1), rows);
    v_f32_st_tnsr_partial(pos, output, next, n - 1, 0, 0, count >= 2);
    pos[batch_dim]++;
    next = v_f32_mov_dual_group_b(rows, 0xFFFFFFFF, 2, 0, MkWr(1, 1), rows);
    v_f32_st_tnsr_partial(pos, output, next, n - 1, 0, 0, count >= 3);
    pos[batch_dim]++;
    next = v_f32_mov_dual_group_b(rows, 0xFFFFFFFF, 3, 0, MkWr(1, 1), rows);
    v_f32_st_tnsr_partial(pos, output, next, n - 1, 0, 0, count >= 4);
}

#include "jacobi_eigh_sweeps.h"

// A packed column is a vector of four independent columns. Multiply each by
// the matrix whose columns occupy local rows; each lane accumulates in row order.
static inline float64 local_product(__local__ float64* columns, float64 v, int n)
{
    float64 result = 0.0f;
    for (int k = 0; k < n; ++k)
        result = v_f32_mac_b(columns[k], broadcast_row_element(v, k), result);
    return result;
}

void main(tensor A, tensor W, tensor V)
{
    const int n = get_dim_size(A, 0);
    const uint64 lane = read_lane_id_4b_b();
    const uint64 row_lane = lane & (ROW_WIDTH - 1);
    const int5 off = get_index_space_offset();
    const int5 size = get_index_space_size();
    const int n_even = (n + 1) & ~1;
    const int m = n_even - 1;
    const int half_n = n_even >> 1;
    const int k_start = n & 1;  // when n is odd, k==0 has q == m == n (padding) and is skipped
    const int end = off[0] + size[0];
    for (int bt = off[0]; bt < end; bt += PACKED_MATRICES)
    {
        float64 max_abs = 0.0f;
        for (int i = 0; i < n; i++)
        {
            float64 packed = load_rows(A, i, bt, end, n);
            u[i] = packed;
            max_abs = v_f32_max_b(max_abs, v_f32_abs_b(packed));
        }
        max_abs = reduce_max_row(max_abs);
        // Per-matrix branchless overflow/subnormal prescaling from max_abs
        float64 prescale = v_f32_sel_grt_f32_b(max_abs, 1e33f, 0x1p-20f, 1.0f);
        float64 inv_prescale = v_f32_sel_grt_f32_b(max_abs, 1e33f, 0x1p+20f, 1.0f);
        float64 sub_prescale = v_f32_sel_eq_f32_b(max_abs, 0.0f, prescale, 0x1p+40f);
        float64 sub_inv_prescale = v_f32_sel_eq_f32_b(max_abs, 0.0f, inv_prescale, 0x1p-40f);
        prescale = v_f32_sel_less_f32_b(max_abs, 1e-20f, sub_prescale, prescale);
        inv_prescale = v_f32_sel_less_f32_b(max_abs, 1e-20f, sub_inv_prescale, inv_prescale);

        {
            // Tight prescaled Gershgorin bound sigma_p
            float64 sigma_p = 0.0f;
            int ip = 0;
            for (; ip + 1 < n; ip += 2)
            {
                float64 r0 = v_f32_mul_b(u[ip], prescale);
                float64 r1 = v_f32_mul_b(u[ip + 1], prescale);
                u[ip] = r0;
                scaled_input[ip] = r0;
                u[ip + 1] = r1;
                scaled_input[ip + 1] = r1;
                float64 s0 = reduce_add_row(v_f32_abs_b(r0));
                float64 s1 = reduce_add_row(v_f32_abs_b(r1));
                sigma_p = v_f32_max_b(sigma_p, v_f32_max_b(s0, s1));
            }
            if (ip < n)
            {
                float64 r0 = v_f32_mul_b(u[ip], prescale);
                u[ip] = r0;
                scaled_input[ip] = r0;
                sigma_p = v_f32_max_b(sigma_p, reduce_add_row(v_f32_abs_b(r0)));
            }

            float64 safe_sigma = v_f32_sel_eq_f32_b(sigma_p, 0.0f, 1.0f, sigma_p);
            safe_sigma = v_f32_sel_grt_f32_b(safe_sigma, 1e35f, 1.0f, safe_sigma);
            safe_sigma = v_f32_sel_less_f32_b(safe_sigma, 1e-37f, 1.0f, safe_sigma);
            float64 inv_sigma = v_reciprocal_f32(safe_sigma);
            inv_sigma = v_f32_mul_b(inv_sigma, v_f32_sub_b(2.0f, v_f32_mul_b(safe_sigma, inv_sigma)));
            for (int i = 0; i < n; i++)
            {
                float64 row = v_f32_mul_b(u[i], inv_sigma);
                u[i] = v_f32_sel_eq_u32_b(row_lane, (unsigned)i, v_f32_add_b(row, 1.001f), row);
            }

            run_jacobi_sweeps(m, half_n, k_start, n <= 4 ? 4 : 8);
            normalize_u_rows(n);
        }

        for (int i = 0; i < n; ++i) first_vectors[i] = u[i];
        {
            // The j-th projected row is V1^T A v_j, where V1 stores its vectors as rows.
            for (int j = 0; j < n; ++j)
            {
                float64 av = local_product(scaled_input, first_vectors[j], n);
                float64 projected = 0.0f;
                for (int k = 0; k < n; ++k)
                {
                    float64 coefficient = reduce_add_row(v_f32_mul_b(first_vectors[k], av));
                    projected = v_f32_sel_eq_u32_b(row_lane, (unsigned)k, coefficient, projected);
                }
                u[j] = projected;
            }

            // Compute tight Gershgorin bound sigma_T and lower bound g_min of T, normalize, and apply adaptive shift
            float64 sigma_p = 0.0f;
            float64 g_min = 0.0f;
            for (int i = 0; i < n; i++)
            {
                float64 row = u[i];
                float64 row_sum = reduce_add_row(v_f32_abs_b(row));
                sigma_p = v_f32_max_b(sigma_p, row_sum);
                float64 diag_i = broadcast_row_element(row, i);
                float64 g_i = v_f32_sub_b(v_f32_add_b(diag_i, v_f32_abs_b(diag_i)), row_sum);
                g_min = (i == 0) ? g_i : v_f32_min_b(g_min, g_i);
            }
            float64 safe_sigma = v_f32_sel_eq_f32_b(sigma_p, 0.0f, 1.0f, sigma_p);
            safe_sigma = v_f32_sel_grt_f32_b(safe_sigma, 1e36f, 1.0f, safe_sigma);
            safe_sigma = v_f32_sel_less_f32_b(safe_sigma, 1e-37f, 1.0f, safe_sigma);
            float64 inv_sigma = v_reciprocal_f32(safe_sigma);
            inv_sigma = v_f32_mul_b(inv_sigma, v_f32_sub_b(2.0f, v_f32_mul_b(safe_sigma, inv_sigma)));
            float64 g_norm = v_f32_mul_b(g_min, inv_sigma);
            float64 shift_norm = v_f32_max_b(0.0f, v_f32_sub_b(0.01f, g_norm));
            for (int i = 0; i < n; i++)
            {
                float64 row = v_f32_mul_b(u[i], inv_sigma);
                u[i] = v_f32_sel_eq_u32_b(row_lane, (unsigned)i, v_f32_add_b(row, shift_norm), row);
            }

            run_jacobi_sweeps(m, half_n, k_start, n <= 4 ? 2 : 4);
            normalize_u_rows(n);

            for (int j = 0; j < n; ++j)
                u[j] = local_product(first_vectors, u[j], n);
            normalize_u_rows(n);
        }

        float64 w_packed = 0.0f;
        for (int j = 0; j < n; ++j)
        {
            float64 v = u[j];
            int5 pos = {0, j, bt, 0, 0};
            store_rows(V, pos, 2, end - bt, n, v);
            float64 av = local_product(scaled_input, v, n);
            float64 w = reduce_add_row(v_f32_mul_b(v, av));
            w_packed = v_f32_sel_eq_u32_b(row_lane, (unsigned)j, w, w_packed);
        }
        w_packed = v_f32_mul_b(w_packed, inv_prescale);
        int5 cwa = {0, bt, 0, 0, 0};
        store_rows(W, cwa, 1, end - bt, n, w_packed);
    }
}
