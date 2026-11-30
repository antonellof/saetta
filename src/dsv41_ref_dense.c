// Scalar references of DeepSeek-V4.1's Q5_K / Q8_0 dense linears (see dsv41_ref_dense.h).
#include "dsv41_ref_dense.h"

#include <math.h>

size_t dsv41_row_bytes(DType dtype, size_t in) {
    return in / dtype_block_elems(dtype) * dtype_block_bytes(dtype);
}

static float h2f(const uint8_t *p) {
    _Float16 h;
    memcpy(&h, p, 2);
    return (float)h;
}

// ggml get_scale_min_k4
static void scale_min_k4(int j, const uint8_t *q, uint8_t *d, uint8_t *m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (uint8_t)((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t)((q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4));
    }
}

void dsv41_ref_dequant_row(DType dtype, const uint8_t *row, size_t in, float *y) {
    if (dtype == DTYPE_Q8_0) {
        for (size_t i = 0; i < in / 32; i++, row += 34) {
            const float d = h2f(row);
            for (int j = 0; j < 32; j++) *y++ = (float)(int8_t)row[2 + j] * d;
        }
        return;
    }
    // Q5_K: dequantize_row_q5_K
    for (size_t i = 0; i < in / 256; i++, row += 176) {
        const uint8_t *scales = row + 4, *qh = row + 16, *ql = row + 48;
        const float d = h2f(row), min = h2f(row + 2);
        int is = 0;
        uint8_t sc, m, u1 = 1, u2 = 2;
        for (int j = 0; j < 256; j += 64) {
            scale_min_k4(is + 0, scales, &sc, &m);
            const float d1 = d * sc, m1 = min * m;
            scale_min_k4(is + 1, scales, &sc, &m);
            const float d2 = d * sc, m2 = min * m;
            for (int l = 0; l < 32; ++l) *y++ = d1 * (float)((ql[l] & 0xF) + (qh[l] & u1 ? 16 : 0)) - m1;
            for (int l = 0; l < 32; ++l) *y++ = d2 * (float)((ql[l] >> 4) + (qh[l] & u2 ? 16 : 0)) - m2;
            ql += 32;
            is += 2;
            u1 = (uint8_t)(u1 << 2);
            u2 = (uint8_t)(u2 << 2);
        }
    }
}

static void linear(DType dtype, const uint8_t *w, size_t N, size_t K, size_t rpg, const float *x, size_t ldx,
                   size_t T, size_t n_lo, size_t n_hi, double *y, size_t ldy, float *wr, bool half_w, bool half_x) {
    const size_t rb = dsv41_row_bytes(dtype, K);
    for (size_t n = n_lo; n < n_hi && n < N; n++) {
        dsv41_ref_dequant_row(dtype, w + n * rb, K, wr);
        if (half_w)
            for (size_t k = 0; k < K; k++) wr[k] = (float)(_Float16)wr[k];
        const size_t xo = (n / rpg) * K;
        for (size_t t = 0; t < T; t++) {
            const float *xr = x + t * ldx + xo;
            double s = 0;
            if (half_x)
                for (size_t k = 0; k < K; k++) s += (double)wr[k] * (double)(_Float16)xr[k];
            else
                for (size_t k = 0; k < K; k++) s += (double)wr[k] * (double)xr[k];
            y[t * ldy + n] = s;
        }
    }
}

void dsv41_ref_linear(DType dtype, const uint8_t *w, size_t N, size_t K, size_t rpg, const float *x, size_t ldx,
                      size_t T, size_t n_lo, size_t n_hi, double *y, size_t ldy, float *scratch) {
    linear(dtype, w, N, K, rpg, x, ldx, T, n_lo, n_hi, y, ldy, scratch, false, false);
}

void dsv41_ref_linear_half(DType dtype, const uint8_t *w, size_t N, size_t K, size_t rpg, const float *x, size_t ldx,
                           size_t T, size_t n_lo, size_t n_hi, double *y, size_t ldy, float *scratch) {
    linear(dtype, w, N, K, rpg, x, ldx, T, n_lo, n_hi, y, ldy, scratch, true, true);
}

double dsv41_ref_swiglu(double g, double u, double lim) {
    if (lim > 1e-6) {
        g = fmin(g, lim);
        u = fmax(fmin(u, lim), -lim);
    }
    return g / (1.0 + exp(-g)) * u;
}
