/* Divide IEEE 16-bit encodings using integer significands. The fixed-point
 * quotient retains one guard bit and the remainder supplies the sticky bit. */
#ifdef HALF
#define FRACTION_BITS 10
#define EXPONENT_BIAS 15
#define MAX_EXPONENT 31
#else
#define FRACTION_BITS 7
#define EXPONENT_BIAS 127
#define MAX_EXPONENT 255
#endif
#define HIDDEN (1u << FRACTION_BITS)
#define INF_WORD (MAX_EXPONENT << FRACTION_BITS)
#define QNAN_WORD (INF_WORD + (HIDDEN >> 1))

typedef struct {
    ushort128 mantissa;
    short128 exponent;
} normalized;

static inline normalized normalize(ushort128 magnitude)
{
    ushort128 exponent = v_u16_shr_b(magnitude, FRACTION_BITS);
    ushort128 leading = v_u16_sel_eq_u16_b(exponent, 0, 0, HIDDEN);
    ushort128 mantissa = v_u16_or_b(v_u16_and_b(magnitude, HIDDEN - 1), leading);
    short128 power = as_short128(v_u16_max_b(exponent, 1));
    /* Shift a subnormal's highest set bit into the hidden-bit position. */
#ifdef HALF
    ushort128 eight = v_u16_sel_less_u16_b(mantissa, HIDDEN >> 7, 8, 0);
    mantissa = v_u16_shl_b(mantissa, as_short128(eight));
    power -= as_short128(eight);
#endif
    ushort128 four = v_u16_sel_less_u16_b(mantissa, HIDDEN >> 3, 4, 0);
    mantissa = v_u16_shl_b(mantissa, as_short128(four));
    ushort128 two = v_u16_sel_less_u16_b(mantissa, HIDDEN >> 1, 2, 0);
    mantissa = v_u16_shl_b(mantissa, as_short128(two));
    ushort128 one = v_u16_sel_less_u16_b(mantissa, HIDDEN, 1, 0);
    normalized result = {v_u16_shl_b(mantissa, as_short128(one)), power - as_short128(four + two + one)};
    return result;
}

static inline ushort128 divide(ushort128 numerator, ushort128 denominator)
{
    ushort128 a = v_u16_and_b(numerator, 32767), b = v_u16_and_b(denominator, 32767);
    normalized x = normalize(a), y = normalize(b);
    ushort128 adjust = v_u16_sel_less_u16_b(x.mantissa, y.mantissa, 1, 0);
    short128 exponent = x.exponent - y.exponent + EXPONENT_BIAS - as_short128(adjust);
    ushort128 remainder = v_u16_shl_b(x.mantissa, as_short128(adjust)) - y.mantissa;
    ushort128 quotient = 1;
#pragma clang loop unroll(full)
    for (int bit = 0; bit < FRACTION_BITS + 1; ++bit) {
        remainder += remainder;
        quotient = quotient + quotient + v_u16_sel_geq_u16_b(remainder, y.mantissa, 1, 0);
        remainder = v_u16_sel_geq_u16_b(remainder, y.mantissa, remainder - y.mantissa, remainder);
    }

    /* A subnormal result uses the fixed exponent of the smallest normal. */
    short128 shift = v_i16_min_b(v_i16_max_b(2 - exponent, 1), FRACTION_BITS + 3);
    ushort128 unit = v_u16_shl_b((ushort128)1, shift);
    ushort128 retained = v_u16_shr_b(quotient, shift);
    ushort128 discarded = v_u16_and_b(quotient, unit - 1);
    ushort128 midpoint = v_u16_shr_b(unit, 1);
    ushort128 tie_up = v_u16_sel_neq_u16_b(v_u16_or_b(v_u16_and_b(retained, 1), remainder), 0, 1, 0);
    ushort128 round_up = v_u16_sel_grt_u16_b(discarded, midpoint, 1,
                                             v_u16_sel_eq_u16_b(discarded, midpoint, tie_up, 0));
    ushort128 field = as_ushort128(v_i16_max_b(exponent - 1, 0));
    ushort128 out = retained + round_up + v_u16_shl_b(field, FRACTION_BITS);
    out = v_u16_sel_geq_i16_b(exponent, MAX_EXPONENT, INF_WORD, out);
    out = v_u16_sel_eq_u16_b(a, 0, 0, out);
    out = v_u16_sel_eq_u16_b(b, INF_WORD, 0, out);
    out = v_u16_sel_eq_u16_b(a, INF_WORD, INF_WORD, out);
    out = v_u16_sel_eq_u16_b(b, 0, INF_WORD, out);
    out = v_u16_sel_eq_u16_b(v_u16_or_b(a, b), 0, QNAN_WORD, out);
    out = v_u16_sel_eq_u16_b(a, INF_WORD, v_u16_sel_eq_u16_b(b, INF_WORD, QNAN_WORD, out), out);
    out = v_u16_sel_grt_u16_b(v_u16_max_b(a, b), INF_WORD, QNAN_WORD, out);
    return v_u16_or_b(out, v_u16_and_b(v_u16_xor_b(numerator, denominator), 32768));
}

static inline ushort128 load_input(tensor input, int5 position, bool broadcast_inner)
{
    if (broadcast_inner) {
        position[0] = 0;
        return s_u16_ld_g((__global__ unsigned short*)gen_addr(position, input));
    }
    return v_u16_ld_tnsr_b(position, input);
}

void main(tensor numerator, tensor denominator, tensor output)
{
    const int5 begin = get_index_space_offset(), end = begin + get_index_space_size();
    const bool a_scalar = get_dim_size(numerator, 0) == 1;
    const bool b_scalar = get_dim_size(denominator, 0) == 1;
    int5 a = {0, 0, 0, 0, 0}, b = {0, 0, 0, 0, 0}, pos = {0, 0, 0, 0, 0};
    for (int i4 = begin[4]; i4 < end[4]; ++i4) {
        pos[4] = i4;
        a[4] = get_dim_size(numerator, 4) == 1 ? 0 : i4;
        b[4] = get_dim_size(denominator, 4) == 1 ? 0 : i4;
        for (int i3 = begin[3]; i3 < end[3]; ++i3) {
            pos[3] = i3;
            a[3] = get_dim_size(numerator, 3) == 1 ? 0 : i3;
            b[3] = get_dim_size(denominator, 3) == 1 ? 0 : i3;
            for (int i2 = begin[2]; i2 < end[2]; ++i2) {
                pos[2] = i2;
                a[2] = get_dim_size(numerator, 2) == 1 ? 0 : i2;
                b[2] = get_dim_size(denominator, 2) == 1 ? 0 : i2;
                for (int i1 = begin[1]; i1 < end[1]; ++i1) {
                    pos[1] = i1;
                    a[1] = get_dim_size(numerator, 1) == 1 ? 0 : i1;
                    b[1] = get_dim_size(denominator, 1) == 1 ? 0 : i1;
                    for (int i0 = begin[0]; i0 < end[0]; ++i0) {
                        pos[0] = i0 * 128;
                        a[0] = pos[0];
                        b[0] = pos[0];
                        v_u16_st_tnsr(pos, output, divide(load_input(numerator, a, a_scalar),
                                                         load_input(denominator, b, b_scalar)));
                    }
                }
            }
        }
    }
}
