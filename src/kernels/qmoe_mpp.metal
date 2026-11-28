// Routed experts of a prompt chunk on the M5 neural accelerators: grouped matmuls over
// moe_group's tile table (tiles[i] = (expert, first row, end row), at most 64 rows of one expert),
// half activations and weights, f32 sums. Compiled after qgen_common.metal (src/qgen.c:
// qgen_moe_src). They replace qmmh_gu_g_* and qmmh_g_* of qmm_mpp.metal / qgen_mpp.metal for
// prompt chunks: same inputs, same tiles, same dequantization; the sums run in another order.
//
// Each threadgroup is 2 x 2 simdgroups over 64 rows of the tile and 64 rows of the weight tile;
// each simdgroup owns a 32 x 32 block of the product as 2 x 2 fragments of 16 x 16 and multiplies
// them with 16 x 32 x 16 tensor ops (matmul2d on one simdgroup) whose operands it holds in
// registers: the activations read straight from device memory, the weights from the dequantized
// tile in threadgroup memory (rows padded to 72 halves). The weight tile of a 64-deep K step is
// unpacked once into one of two buffers (one barrier per step); the next step's packed words,
// scale and bias are read into registers before the step's products and unpacked after them.
// Bits and group are template constants (one kernel per format). The former kernels ran
// four-simdgroup 64 x 64 x 64 matmul2d operations on tensors (25-30 TFLOP/s on these shapes;
// these 34-36 at 4,096 tokens: SAETTA_QGEN_BENCH=experts saetta qgen-bench).
//
// Adapted from MLX v0.32.2 (github.com/ml-explore/mlx, MIT, Copyright 2023-2025 Apple Inc.):
// steel/gemm/nax.h (the 16 x 16 fragment lane layout of BaseNAXFrag::get_coord and the
// register-operand matmul2d call of BaseNAXFrag::mma) and quantized_nax.h
// (qmm_t_nax_staged_impl: 32-row simdgroup blocks reading activations from device memory, the
// fetch / store weight loader with two tile buffers and one barrier per K step, padded tile
// rows); and from oMLX (github.com/jundot/omlx, Apache-2.0, Copyright 2025 oMLX contributors,
// cf6abf1; omlx/patches/m5_gather_qmm_nax.py, which runs those MLX tiles for MoE): single-expert
// row tiles, the gate / up pairing (16-row blocks of gate and up rows of the same 16 output
// columns alternating in one 64-row weight tile, so each lane holds the gate and the up sum of
// the same outputs) and SwiGLU in the epilogue. Changed for saetta (a rewrite, not a copy):
// saetta's tile table and buffers, unaligned pack tensors (words read aligned and funnel-shifted)
// with bf16 scales read bytewise, saetta's half dequantization (as qg_chunk_half), 4 / 5 / 6 / 8
// bits with one 32-value chunk per loader thread, half output.
// Not exact: half weights and inputs (quality gate in `saetta verify`).
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

// One 32-value chunk of a packed row: its BITS words, scale and bias.
template <int BITS>
struct qx_chunk {
    uint wd[BITS];
    half s, b;
};

// Chunk of row `row` from column k (k % 32 == 0).
template <int BITS, int GS>
inline void qx_load(device const uchar *w, device const uchar *scales, device const uchar *biases, uint K, uint row,
                    uint k, thread qx_chunk<BITS> &c) {
    const uint g = row * (K / GS) + k / GS;
    c.s = half(qg_bf16(scales, g));
    c.b = half(qg_bf16(biases, g));
    qg_words<BITS>(w + row * (K * BITS / 8) + k * BITS / 8, c.wd);
}

// The chunk dequantized to 8 half4 at dst, as qg_chunk_half computes them.
template <int BITS>
inline void qx_store(thread const qx_chunk<BITS> &c, threadgroup half4 *dst) {
    dst[0] = half4(qg_val4<BITS, 0>(c.wd)) * c.s + c.b;
    dst[1] = half4(qg_val4<BITS, 4>(c.wd)) * c.s + c.b;
    dst[2] = half4(qg_val4<BITS, 8>(c.wd)) * c.s + c.b;
    dst[3] = half4(qg_val4<BITS, 12>(c.wd)) * c.s + c.b;
    dst[4] = half4(qg_val4<BITS, 16>(c.wd)) * c.s + c.b;
    dst[5] = half4(qg_val4<BITS, 20>(c.wd)) * c.s + c.b;
    dst[6] = half4(qg_val4<BITS, 24>(c.wd)) * c.s + c.b;
    dst[7] = half4(qg_val4<BITS, 28>(c.wd)) * c.s + c.b;
}

inline float qx_silu(float x) { return x / (1.0f + exp(-x)); }

typedef vec<half, 8> qn_hf;
typedef vec<float, 8> qn_ff;

// Lane coordinates in a 16 x 16 fragment as (column, row): the lane holds rows y and y + 8,
// columns x .. x + 3 (8 values, row-major).
inline short2 qn_coord(ushort lane) {
    const short qid = lane >> 2;
    return short2(((qid & 2) | (lane & 1)) * 4, (qid & 4) | ((lane >> 1) & 3));
}

// c0 (output columns 0-15) and c1 (16-31) += a [16 rows x 16 of K] times b0 and b1 (16 output
// columns x 16 of K each). Every loop over fragment values must be fully unrolled: an indexed
// fragment left in a loop goes through memory and runs the tensor ops several times slower.
inline __attribute__((always_inline)) void qn_mma(thread qn_ff &c0, thread qn_ff &c1, thread const qn_hf &a,
                                                  thread const qn_hf &b0, thread const qn_hf &b1) {
    constexpr auto desc = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto ca = op.template get_left_input_cooperative_tensor<half, half, float>();
    auto cb = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto cc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ca)>,
                                                             metal::remove_addrspace_t<decltype(cb)>, float>();
#pragma clang loop unroll(full)
    for (short i = 0; i < 8; i++) {
        ca[i] = a[i];
        cb[i] = b0[i];
        cb[8 + i] = b1[i];
        cc[i] = c0[i];
        cc[8 + i] = c1[i];
    }
    op.run(ca, cb, cc);
#pragma clang loop unroll(full)
    for (short i = 0; i < 8; i++) {
        c0[i] = cc[i];
        c1[i] = cc[8 + i];
    }
}

// The 8 values of a fragment: 4 at p (fragment row y) and 4 at p + 8 * ld (row y + 8).
template <typename P>
inline void qn_frag(thread qn_hf &f, P p, uint ld) {
    const half4 u = p[0], v = p[8 * ld];
    f[0] = u[0], f[1] = u[1], f[2] = u[2], f[3] = u[3];
    f[4] = v[0], f[5] = v[1], f[6] = v[2], f[7] = v[3];
}

// One threadgroup (128 threads): rows m0 .. m_end (at most 64) of X [rows][K] half against a
// 64-row weight tile. GU: w0 gate, w1 up, output columns n0 .. n0 + 31 of Y [rows][NOUT] =
// silu(X W_g^T) * (X W_u^T); else w0 only, output columns n0 .. n0 + 63 of X W^T. K % 64 == 0.
// MAP: row i of the product is row tok[i] of X (the token rows, read in place, instead of a
// gathered copy).
// A down output in OutT: half saturates at the half range (an f32 sum past 65504 would become
// inf before moe_combine_gh weighs it), f32 is stored as is.
template <typename OutT> inline OutT qn_out(float v) { return OutT(v); }
template <> inline half qn_out<half>(float v) { return half(clamp(v, -65504.0f, 65504.0f)); }

template <int BITS, int GS, bool GU, typename OutT, bool MAP = false>
inline void qn_tile(device const uchar *w0, device const uchar *s0, device const uchar *b0, device const uchar *w1,
                    device const uchar *s1, device const uchar *b1, device const half *X, device OutT *Y, uint K,
                    uint NOUT, uint m0, uint m_end, uint n0, ushort sg, ushort lane, threadgroup half *Ws,
                    device const uint *tok = nullptr) {
    constexpr int BK = 64, LD = BK + 8, TILE = 64 * LD;
    const uint tid = sg * 32 + lane;
    // loader: tile row r (weight row wrow of w0 or w1), 32-value chunk c of the step
    const uint r = tid / 2, c = tid % 2;
    device const uchar *lw = w0, *ls = s0, *lb = b0;
    uint wrow = n0 + r;
    if (GU) {
        if ((r >> 4) & 1) lw = w1, ls = s1, lb = b1;
        wrow = n0 + ((r >> 5) << 4) + (r & 15);
    }
    qx_chunk<BITS> ch;
    qx_load<BITS, GS>(lw, ls, lb, K, wrow, c * 32, ch);
    threadgroup half4 *dst0 = (threadgroup half4 *)(Ws + r * LD + c * 32), *dst1 = (threadgroup half4 *)(Ws + TILE + r * LD + c * 32);
    // this simdgroup's block: rows sr .. sr + 31 of the tile against weight-tile rows sc .. sc + 31
    const uint sr = (sg / 2) * 32, sc = (sg % 2) * 32;
    const int rows = int(m_end) - int(m0 + sr);
    const short2 fc = qn_coord(lane);
    // the lane's activation rows (fragment rows y and y + 8 of each 16-row half); rows past the
    // tile read its last row (computed, not written)
    device const half *xa[2][2];
#pragma clang loop unroll(full)
    for (short mm = 0; mm < 2; mm++)
#pragma clang loop unroll(full)
        for (short h = 0; h < 2; h++) {
            const uint row = min(m0 + sr + mm * 16 + fc.y + h * 8, m_end - 1);
            xa[mm][h] = X + (ulong)(MAP ? tok[row] : row) * K + fc.x;
        }
    qn_ff acc[2][2];
    acc[0][0] = 0, acc[0][1] = 0, acc[1][0] = 0, acc[1][1] = 0;
    qx_store<BITS>(ch, dst0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint it = 0;
    for (uint k0 = 0; k0 < K; k0 += BK, it++) {
        const bool more = k0 + BK < K;
        if (more) qx_load<BITS, GS>(lw, ls, lb, K, wrow, k0 + BK + c * 32, ch);
        if (rows > 0) {
            const threadgroup half *wb = Ws + (it & 1) * TILE + (sc + fc.y) * LD + fc.x;
#pragma clang loop unroll(full)
            for (short s = 0; s < BK / 32; s++) {
                qn_hf a[2][2], b[2][2];
#pragma clang loop unroll(full)
                for (short mm = 0; mm < 2; mm++)
#pragma clang loop unroll(full)
                    for (short kk = 0; kk < 2; kk++) {
                        const half4 u = *(device const half4 *)(xa[mm][0] + k0 + s * 32 + kk * 16);
                        const half4 v = *(device const half4 *)(xa[mm][1] + k0 + s * 32 + kk * 16);
                        a[mm][kk][0] = u[0], a[mm][kk][1] = u[1], a[mm][kk][2] = u[2], a[mm][kk][3] = u[3];
                        a[mm][kk][4] = v[0], a[mm][kk][5] = v[1], a[mm][kk][6] = v[2], a[mm][kk][7] = v[3];
                    }
#pragma clang loop unroll(full)
                for (short nn = 0; nn < 2; nn++)
#pragma clang loop unroll(full)
                    for (short kk = 0; kk < 2; kk++)
                        qn_frag(b[nn][kk], (const threadgroup half4 *)(wb + nn * 16 * LD + s * 32 + kk * 16), LD / 4);
#pragma clang loop unroll(full)
                for (short mm = 0; mm < 2; mm++)
#pragma clang loop unroll(full)
                    for (short kk = 0; kk < 2; kk++) qn_mma(acc[mm][0], acc[mm][1], a[mm][kk], b[0][kk], b[1][kk]);
            }
        }
        if (more) qx_store<BITS>(ch, (it & 1) ? dst0 : dst1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (rows <= 0) return;
#pragma clang loop unroll(full)
    for (short mm = 0; mm < 2; mm++)
#pragma clang loop unroll(full)
        for (short h = 0; h < 2; h++) {
            const int rr = mm * 16 + fc.y + h * 8;
            if (rr >= rows) continue;
            device OutT *y = Y + (ulong)(m0 + sr + rr) * NOUT;
            if (GU) {
                vec<OutT, 4> o;
#pragma clang loop unroll(full)
                for (short j = 0; j < 4; j++) o[j] = OutT(qx_silu(acc[mm][0][h * 4 + j]) * acc[mm][1][h * 4 + j]);
                *(device vec<OutT, 4> *)(y + n0 + (sc >> 1) + fc.x) = o;
            } else {
#pragma clang loop unroll(full)
                for (short nn = 0; nn < 2; nn++) {
                    vec<OutT, 4> o;
#pragma clang loop unroll(full)
                    for (short j = 0; j < 4; j++) o[j] = qn_out<OutT>(acc[mm][nn][h * 4 + j]);
                    *(device vec<OutT, 4> *)(y + n0 + sc + nn * 16 + fc.x) = o;
                }
            }
        }
}

// qn_gu_<bits>_<group>: gate, up and SwiGLU of the routed experts, gate and up of one format,
// Hh [rows][N] half; grid (N / 32, tiles) x 128. Buffers as qmmh_gu_g_gen (qgen_mpp.metal)
// without its q: shift = the six tensors' byte offsets, stride = (gate w, gate s/b, up w, up s/b)
// bytes per expert, dims = (K, N, rows).
#define QN_GU(B, G)                                                                                                      \
    kernel void qn_gu_##B##_##G(                                                                                       \
        device const uchar *wg [[buffer(0)]], device const uchar *sg [[buffer(1)]], device const uchar *bg [[buffer(2)]], \
        device const uchar *wu [[buffer(3)]], device const uchar *su [[buffer(4)]], device const uchar *bu [[buffer(5)]], \
        device const half *X [[buffer(6)]], device half *Hh [[buffer(7)]], constant uint3 &dims [[buffer(8)]],          \
        constant uint *shift [[buffer(9)]], device const uint4 *tiles [[buffer(10)]],                                   \
        device const uint *ntiles [[buffer(11)]], constant uint4 &stride [[buffer(12)]],                                \
        uint2 tg [[threadgroup_position_in_grid]], ushort sgi [[simdgroup_index_in_threadgroup]],                       \
        ushort lane [[thread_index_in_simdgroup]]) {                                                                    \
        if (tg.y >= ntiles[0]) return;                                                                                  \
        threadgroup half Ws[2 * 64 * 72];                                                                               \
        const uint4 t = tiles[tg.y];                                                                                    \
        qn_tile<B, G, true, half>(wg + shift[0] + ulong(t.x) * stride.x, sg + shift[1] + ulong(t.x) * stride.y,         \
                                  bg + shift[2] + ulong(t.x) * stride.y, wu + shift[3] + ulong(t.x) * stride.z,         \
                                  su + shift[4] + ulong(t.x) * stride.w, bu + shift[5] + ulong(t.x) * stride.w, X, Hh,  \
                                  dims.x, dims.y, t.y, t.z, tg.x * 32, sgi, lane, Ws);                                  \
    }

// qn_gu_map_<bits>_<group>: qn_gu with X the chunk's token rows [T][K] half and buffer 13 the
// grouped row -> token map (moe_group's tok); the same values as qn_gu on the gathered rows.
#define QN_GU_MAP(B, G)                                                                                                  \
    kernel void qn_gu_map_##B##_##G(                                                                                   \
        device const uchar *wg [[buffer(0)]], device const uchar *sg [[buffer(1)]], device const uchar *bg [[buffer(2)]], \
        device const uchar *wu [[buffer(3)]], device const uchar *su [[buffer(4)]], device const uchar *bu [[buffer(5)]], \
        device const half *X [[buffer(6)]], device half *Hh [[buffer(7)]], constant uint3 &dims [[buffer(8)]],          \
        constant uint *shift [[buffer(9)]], device const uint4 *tiles [[buffer(10)]],                                   \
        device const uint *ntiles [[buffer(11)]], constant uint4 &stride [[buffer(12)]],                                \
        device const uint *tok [[buffer(13)]], uint2 tg [[threadgroup_position_in_grid]],                               \
        ushort sgi [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {                     \
        if (tg.y >= ntiles[0]) return;                                                                                  \
        threadgroup half Ws[2 * 64 * 72];                                                                               \
        const uint4 t = tiles[tg.y];                                                                                    \
        qn_tile<B, G, true, half, true>(wg + shift[0] + ulong(t.x) * stride.x, sg + shift[1] + ulong(t.x) * stride.y,   \
                                        bg + shift[2] + ulong(t.x) * stride.y, wu + shift[3] + ulong(t.x) * stride.z,   \
                                        su + shift[4] + ulong(t.x) * stride.w, bu + shift[5] + ulong(t.x) * stride.w,   \
                                        X, Hh, dims.x, dims.y, t.y, t.z, tg.x * 32, sgi, lane, Ws, tok);                \
    }

// qn_mm_<bits>_<group>_<h|f>: one grouped matmul, Y [rows][N] half (h) or float (f); grid
// (N / 64, tiles) x 128. Buffers as qmmh_g_gen without its q.
#define QN_MM(B, G, SUF, OUT)                                                                                            \
    kernel void qn_mm_##B##_##G##_##SUF(                                                                               \
        device const uchar *w [[buffer(0)]], device const uchar *scales [[buffer(1)]],                                  \
        device const uchar *biases [[buffer(2)]], device const half *X [[buffer(3)]], device OUT *Y [[buffer(4)]],       \
        constant uint3 &dims [[buffer(5)]], constant uint *shift [[buffer(6)]], device const uint4 *tiles [[buffer(7)]], \
        device const uint *ntiles [[buffer(8)]], constant uint2 &stride [[buffer(9)]],                                  \
        uint2 tg [[threadgroup_position_in_grid]], ushort sgi [[simdgroup_index_in_threadgroup]],                       \
        ushort lane [[thread_index_in_simdgroup]]) {                                                                    \
        if (tg.y >= ntiles[0]) return;                                                                                  \
        threadgroup half Ws[2 * 64 * 72];                                                                               \
        const uint4 t = tiles[tg.y];                                                                                    \
        device const uchar *w0 = w + shift[0] + ulong(t.x) * stride.x, *s0 = scales + shift[1] + ulong(t.x) * stride.y, \
                           *b0 = biases + shift[2] + ulong(t.x) * stride.y;                                             \
        qn_tile<B, G, false, OUT>(w0, s0, b0, w0, s0, b0, X, Y, dims.x, dims.y, t.y, t.z, tg.x * 64, sgi, lane, Ws);    \
    }

// the expert formats of the Flash-Next packs: the full pack's 4-bit group 32, the Coder's 4- and
// 5-bit group 64, and 5 / 6 / 8 bits for other conversions
#define QN_FORMAT(B, G) QN_GU(B, G) QN_GU_MAP(B, G) QN_MM(B, G, h, half) QN_MM(B, G, f, float)
QN_FORMAT(4, 32)
QN_FORMAT(4, 64)
QN_FORMAT(5, 32)
QN_FORMAT(5, 64)
QN_FORMAT(6, 64)
QN_FORMAT(8, 64)
