// mulmat microtile kernels

#include "tiled-kernel.h"

#include "ggml.h"

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <mutex>

#if defined(__AVX512VNNI__) || defined(__AVX2__) || defined(__AVX__)
#include <immintrin.h>
#endif


// Reference implementation, slower than existing vec_dot approach
template <int SUBBLK, bool HAS_MIN, int BIAS, int NK, bool FPSCALE = false>
static void tiled_run_microtile_scalar(const tiled_tile_src0 & src0, const tiled_tile_src1 & src1,
                                       int i0, int j0, int num_k, int slab, float * buf, int buf_stride, int nb) {
    constexpr int NB = TILED_TILE_K / SUBBLK;    // subblocks per 256-K block
    constexpr int NS = SUBBLK / 16; // per-16 bsums per subblock

    // num_k/slab: the narrow path holds num_k slabs at row stride num_k*256 (num_k=1, slab=0 = standard)
    // NK: 1 = standard single-slab (offsets 0, strides compile-time); 0 = runtime
    // (num_k/slab from the args). The narrow path is memory-bound, so one runtime
    // version serves all of it.
    const int nkr  = (NK > 0) ? NK : num_k;
    const int seff = (NK > 0) ? 0 : slab;
    const int qk_stride = nkr * TILED_TILE_K;
    const int qk_off = seff * TILED_TILE_K;
    const int nb_stride = NB * nkr;
    const int nb_off = seff * NB;
    const int bs_stride = (nkr == 1) ? TILED_TILE_ROWS : TILED_MICRO;
    const int bs_off = seff * TILED_MICRO;
    const int nb_eff = (FPSCALE && nb > 0) ? nb : NB;

    float acc[TILED_MICRO][TILED_MICRO];
    memset(acc, 0, sizeof(acc));

    // subdots at subblock granularity over the 256-K block, exact integer math
    for (int s = 0; s < nb_eff; s++) {
        for (int j = 0; j < TILED_MICRO; j++) {
            const int br = j0 + j;
            const int8_t * q1 = &src1.q[br * qk_stride + qk_off + s * SUBBLK];
            int32_t bsum = 0;
            for (int u = 0; u < NS; u++) {
                bsum += src1.bsums[(bs_off + s * NS + u) * bs_stride + br];
            }

            for (int i = 0; i < TILED_MICRO; i++) {
                const int ar = i0 + i;
                const int d_off = seff * TILED_MICRO + ar;
                const uint8_t * q0 = &src0.q[ar * qk_stride + qk_off + s * SUBBLK];

                int32_t raw = 0;
                for (int e = 0; e < SUBBLK; e++) {
                    raw += (int32_t) q0[e] * (int32_t) q1[e];
                }

                // BIAS: subtract BIAS*bsum (src1's per-subblock code sum) from the exact int raw
                int32_t corr = raw;
                if constexpr (BIAS != 0) {
                    corr -= BIAS * bsum;
                }
                if constexpr (FPSCALE) {
                    // q2_0: weight scale (per 64) * activation scale (per 32)
                    constexpr int NH = SUBBLK / 32;
                    float sum = 0.0f;
                    for (int h = 0; h < NH; h++) {
                        int32_t raw_h = 0;
                        for (int e = 0; e < 32; e++) {
                            raw_h += (int32_t) q0[h*32 + e] * (int32_t) q1[h*32 + e];
                        }
                        int32_t bs_h = 0;
                        for (int u = 0; u < NS / NH; u++) {
                            bs_h += src1.bsums[(bs_off + s*NS + h*(NS/NH) + u) * bs_stride + br];
                        }
                        if constexpr (BIAS != 0) { raw_h -= BIAS * bs_h; }
                        sum += src1.d32[(seff * (TILED_TILE_K/32) + s*NH + h) * bs_stride + br] * (float) raw_h;
                    }
                    acc[i][j] += (float) src0.d[d_off] * src0.fscales[ar * nb_stride + nb_off + s] * sum;
                } else {
                    const int32_t scales_raw = (int32_t) src0.scales[ar * nb_stride + nb_off + s] * corr;
                    // d is NOT applied here: it is constant over the s-loop, so we apply it last before write-out
                    if constexpr (HAS_MIN) {
                        const int32_t mins_bsum = (int32_t) src0.mins[ar * nb_stride + nb_off + s] * bsum;
                        acc[i][j] += (float) src0.d[d_off] * (float) scales_raw
                                  - (float) src0.dmin[d_off] * (float) mins_bsum;
                    } else {
                        acc[i][j] += (float) src0.d[d_off] * (float) scales_raw;
                    }
                }
            }
        }
    }

    // Apply d and write out to buf
    for (int i = 0; i < TILED_MICRO; i++) {
        for (int j = 0; j < TILED_MICRO; j++) {
            buf[(i0 + i) * buf_stride + (j0 + j)] += src1.d[seff * TILED_MICRO + j0 + j] * acc[i][j];
        }
    }
}

#if defined(__AVX512VNNI__) && defined(__AVX512VL__) && defined(__AVX512DQ__)


// VNNI microkernel
// 8x16 band pass: 8 src0 rows (i0, i0+8) x 16 src1 cols (j0, j0+16)
// Math: s1_acc += scales_s*raw_s, s2_acc += mins_s*bsums_s per subblock; the row result
// is d0*s1_acc - dmin*s2_acc (f32, exact in range), applied once per row.
//
// Register pressure: the band pass holds acc16 + s1_acc = 16 zmm for the
// 8-row band (s2_acc has no dpbusd dependency, so it is computed after the
// band pass and adds no register pressure);
template <int SUBBLK, bool HAS_MIN, int BIAS, int NK, bool FPSCALE = false>
static void tiled_run_micro_vnni_8x16(const tiled_tile_src0 & src0, const tiled_tile_src1 & src1,
                                          int i0, int j0, int num_k, int slab, float * buf, int buf_stride, int nb) {
    constexpr int NB = TILED_TILE_K / SUBBLK;
    constexpr int NS = SUBBLK / 16;
    constexpr int NG = SUBBLK / 4;

    // band width, see the register-pressure note above
    constexpr int NUM_ROWS = 8;

    // num_k = K-blocks per row (the narrow path holds num_k slabs at row stride num_k*256 so
    // each weight row is one long stream); slab = this call's slab. num_k=1, slab=0 = standard.
    // NK: 1 = standard single-slab (offsets 0, strides compile-time); 0 = runtime
    // (num_k/slab from the args). The narrow path is memory-bound, so one runtime
    // version serves all of it.
    const int nkr  = (NK > 0) ? NK : num_k;
    const int seff = (NK > 0) ? 0 : slab;
    const int qk_stride = nkr * TILED_TILE_K;
    const int qk_off = seff * TILED_TILE_K;
    const int nb_stride = NB * nkr;
    const int nb_off = seff * NB;
    const int bs_stride = (nkr == 1) ? TILED_TILE_ROWS : TILED_MICRO;
    const int bs_off = seff * TILED_MICRO;
    const int nb_eff = (FPSCALE && nb > 0) ? nb : NB;

    // FPSCALE folds the activation scale (per 32) into the weight scale, so d1 is not used
    const __m512 d1_vec = FPSCALE ? _mm512_set1_ps(1.0f) : _mm512_load_ps(&src1.d[seff * TILED_MICRO + j0]);

    __m512i s1_acc[NUM_ROWS];
    __m512  s1_f[NUM_ROWS];
    if constexpr (FPSCALE) {
        for (int t = 0; t < NUM_ROWS; t++) { s1_f[t] = _mm512_setzero_ps(); }
    } else {
        for (int t = 0; t < NUM_ROWS; t++) { s1_acc[t] = _mm512_setzero_si512(); }
    }
    __m512i s2_acc[NUM_ROWS];
    if constexpr (HAS_MIN) {
        for (int t = 0; t < NUM_ROWS; t++) { s2_acc[t] = _mm512_setzero_si512(); }
    }

    // NH: scale groups per subblock. FPSCALE takes activations with one d per 32 elements,
    // so a 64-wide subblock is split in two; 32-wide and 16-wide subblocks are not.
    constexpr int NH  = FPSCALE ? (SUBBLK >= 32 ? SUBBLK / 32 : 1) : 1;
    constexpr int NGH = NG / NH;
    static_assert(!(FPSCALE && HAS_MIN), "fp-scale formats have no mins");

    const int32_t * bsums = src1.bsums; // int32 per-16 sums; NS > 1 combines NS lanes per subblock
    for (int s = 0; s < nb_eff; s++) {
      for (int h = 0; h < NH; h++) {
        __m512i bias32 = _mm512_setzero_si512();
        if constexpr (BIAS != 0) {
            if constexpr (NK == 1 && !HAS_MIN) {
                bias32 = _mm512_load_si512((const __m512i *) &src1.bias[(s*NH + h)*TILED_TILE_ROWS + j0]);
            } else {
                const int b0 = s * NS + h * (NS / NH);
                __m512i bsums32 = _mm512_load_si512((const __m512i *) &bsums[(bs_off + b0) * bs_stride + j0]);
                for (int u = 1; u < NS / NH; u++) {
                    bsums32 = _mm512_add_epi32(bsums32, _mm512_load_si512((const __m512i *) &bsums[(bs_off + b0 + u) * bs_stride + j0]));
                }
                bias32 = _mm512_mullo_epi32(bsums32, _mm512_set1_epi32(BIAS));
            }
        }

        __m512i acc16[NUM_ROWS];
        for (int t = 0; t < NUM_ROWS; t++) { acc16[t] = _mm512_setzero_si512(); }

#ifdef __GNUC__
        #pragma GCC unroll 8 // pragma unrolled justified by measuing with/without
#endif
        for (int g = h * NGH; g < (h + 1) * NGH; g++) {
            const int kg = s * NG + g;
            // in-place interleave layout: [kg%16 @ TILED_TILE_K][kg/16 @ 64][row @ 4]
            const __m512i codes = _mm512_load_si512((const __m512i *) &src1.q[(j0 / TILED_MICRO) * (TILED_MICRO * qk_stride)
                + qk_off + (kg % TILED_MICRO) * qk_stride + (kg / TILED_MICRO) * (TILED_MICRO * 4)]);
            for (int t = 0; t < NUM_ROWS; t++) {
                const uint32_t u4 = *(const uint32_t *) &src0.q[(i0 + t) * qk_stride + qk_off + kg * 4];
                const __m512i u4b = _mm512_set1_epi32((int) u4);
                acc16[t] = _mm512_dpbusd_epi32(acc16[t], u4b, codes);
            }
        }

        // int correction: s1_acc += scales*(raw-BIAS*bsums)
        if constexpr (FPSCALE) {
            // weight scale (per subblock) * activation scale (per 32, one per column lane)
            const int d32_idx = (SUBBLK == 16) ? (s / 2) : (s * NH + h);
            const __m512 d32v = _mm512_loadu_ps(&src1.d32[(seff * (TILED_TILE_K / 32) + d32_idx) * bs_stride + j0]);
            for (int t = 0; t < NUM_ROWS; t++) {
                const int ar = i0 + t;
                __m512i rawi = acc16[t];
                if constexpr (BIAS != 0) {
                    rawi = _mm512_sub_epi32(rawi, bias32);
                }
                const __m512 fsv = _mm512_mul_ps(_mm512_set1_ps(src0.fscales[ar * nb_stride + nb_off + s]), d32v);
                s1_f[t] = _mm512_fmadd_ps(fsv, _mm512_cvtepi32_ps(rawi), s1_f[t]);
            }
        } else {
            for (int t = 0; t < NUM_ROWS; t++) {
                const int ar = i0 + t;
                __m512i rawi = acc16[t];
                if constexpr (BIAS != 0) {
                    rawi = _mm512_sub_epi32(rawi, bias32);
                }
                s1_acc[t] = _mm512_add_epi32(s1_acc[t],
                    _mm512_mullo_epi32(rawi, _mm512_set1_epi32(src0.scales[ar * nb_stride + nb_off + s])));
            }
        }
      }
    }

    // s2_acc += mins*bsums; independent of the dpbusd results, so it runs here instead of in the
    // band pass: the band pass keeps the register budget for the 8-row band
    if constexpr (HAS_MIN) {
        for (int s = 0; s < nb_eff; s++) {
            __m512i bsums32 = _mm512_load_si512((const __m512i *) &bsums[(bs_off + s * NS) * bs_stride + j0]);
            for (int u = 1; u < NS; u++) {
                bsums32 = _mm512_add_epi32(bsums32, _mm512_load_si512((const __m512i *) &bsums[(bs_off + s * NS + u) * bs_stride + j0]));
            }
            for (int t = 0; t < NUM_ROWS; t++) {
                s2_acc[t] = _mm512_add_epi32(s2_acc[t],
                    _mm512_mullo_epi32(bsums32, _mm512_set1_epi32(src0.mins[(i0 + t) * nb_stride + nb_off + s])));
            }
        }
    }

    // epilogue: int->float, apply per-row scales, store to buf
    for (int t = 0; t < NUM_ROWS; t++) {
        const int ar = i0 + t;
        const int d_off = seff * TILED_MICRO + ar;
        __m512 result;
        if constexpr (FPSCALE) {
            result = s1_f[t];
        } else {
            __m512 f1 = _mm512_cvtepi32_ps(s1_acc[t]);
            result = _mm512_mul_ps(f1, _mm512_set1_ps(src0.d[d_off]));
            if constexpr (HAS_MIN) {
                __m512 f2 = _mm512_cvtepi32_ps(s2_acc[t]);
                result = _mm512_fnmadd_ps(_mm512_set1_ps(src0.dmin[d_off]), f2, result);
            }
        }
        float * p = &buf[(i0 + t) * buf_stride + j0];
        if constexpr (FPSCALE) {
            _mm512_store_ps(p, _mm512_add_ps(_mm512_load_ps(p), result));
        } else {
            _mm512_store_ps(p, _mm512_add_ps(_mm512_load_ps(p), _mm512_mul_ps(result, d1_vec)));
        }
    }
}

// 16x16 microtile as two explicit 8x16 band passes
template <int SUBBLK, bool HAS_MIN, int BIAS, int NK, bool FPSCALE = false>
static void tiled_run_microtile_vnni(const tiled_tile_src0 & src0, const tiled_tile_src1 & src1,
                                         int i0, int j0, int num_k, int slab, float * buf, int buf_stride, int nb) {
    tiled_run_micro_vnni_8x16<SUBBLK, HAS_MIN, BIAS, NK, FPSCALE>(src0, src1, i0,      j0, num_k, slab, buf, buf_stride, nb);
    tiled_run_micro_vnni_8x16<SUBBLK, HAS_MIN, BIAS, NK, FPSCALE>(src0, src1, i0 + 8,  j0, num_k, slab, buf, buf_stride, nb);
}

#endif // __AVX512VNNI__ && __AVX512VL__

#if defined(__AVXVNNI__) && defined(__AVX2__) && !defined(__AVX512VNNI__)

// 256-bit AVX-VNNI microkernel: 4 src0 rows x 8 src1 cols band pass.
// Same math and src1 interleave as the AVX512 path, at half the vector width: the 16-column
// groups hold columns 0..7 in the low 32 bytes and 8..15 in the high 32 bytes, so a 256-bit
// load at coff = 0 or 32 picks the half. Kept for the HAS_MIN formats (q4_K/q5_K/q2_K): the
// s2_acc registers push an 8-row band past the 32-register budget.
template <int SUBBLK, bool HAS_MIN, int BIAS, int NK, bool FPSCALE = false>
static void tiled_run_micro_vnni256_4x8(const tiled_tile_src0 & src0, const tiled_tile_src1 & src1,
                                        int i0, int j0, int half, int num_k, int slab, float * buf, int buf_stride, int nb) {
    constexpr int NB = TILED_TILE_K / SUBBLK;
    constexpr int NS = SUBBLK / 16;
    constexpr int NG = SUBBLK / 4;

    constexpr int NUM_ROWS = 4;
    static_assert(!FPSCALE, "the 4x8 band is HAS_MIN-only, q2_0 uses the 8x8 band");
    (void) nb;

    const int nkr  = (NK > 0) ? NK : num_k;
    const int seff = (NK > 0) ? 0 : slab;
    const int qk_stride = nkr * TILED_TILE_K;
    const int qk_off = seff * TILED_TILE_K;
    const int nb_stride = NB * nkr;
    const int nb_off = seff * NB;
    const int bs_stride = (nkr == 1) ? TILED_TILE_ROWS : TILED_MICRO;
    const int bs_off = seff * TILED_MICRO;

    const int coff = half * 32;    // byte offset of the 8-column half in the 64-byte group
    const int jc   = j0 + half * 8; // src1 row (column) base for this half

    const __m256 d1_vec = _mm256_loadu_ps(&src1.d[seff * TILED_MICRO + jc]);

    __m256i s1_acc[NUM_ROWS];
    for (int t = 0; t < NUM_ROWS; t++) { s1_acc[t] = _mm256_setzero_si256(); }
    __m256i s2_acc[NUM_ROWS];
    if constexpr (HAS_MIN) {
        for (int t = 0; t < NUM_ROWS; t++) { s2_acc[t] = _mm256_setzero_si256(); }
    }

    const int32_t * bsums = src1.bsums;
    for (int s = 0; s < NB; s++) {
        __m256i bsums32 = _mm256_loadu_si256((const __m256i *) &bsums[(bs_off + s * NS) * bs_stride + jc]);
        for (int u = 1; u < NS; u++) {
            bsums32 = _mm256_add_epi32(bsums32, _mm256_loadu_si256((const __m256i *) &bsums[(bs_off + s * NS + u) * bs_stride + jc]));
        }

        __m256i bias32 = _mm256_setzero_si256();
        if constexpr (BIAS != 0) {
            bias32 = _mm256_mullo_epi32(bsums32, _mm256_set1_epi32(BIAS));
        }

        __m256i acc16[NUM_ROWS];
        for (int t = 0; t < NUM_ROWS; t++) { acc16[t] = _mm256_setzero_si256(); }

#ifdef __GNUC__
        #pragma GCC unroll 8
#endif
        for (int g = 0; g < NG; g++) {
            const int kg = s * NG + g;
            // same interleave as the AVX512 path: [kg%16 @ TILED_TILE_K][kg/16 @ 64][row @ 4]
            const __m256i codes = _mm256_loadu_si256((const __m256i *) &src1.q[(j0 / TILED_MICRO) * (TILED_MICRO * qk_stride)
                + qk_off + (kg % TILED_MICRO) * qk_stride + (kg / TILED_MICRO) * (TILED_MICRO * 4) + coff]);
            for (int t = 0; t < NUM_ROWS; t++) {
                const uint32_t u4 = *(const uint32_t *) &src0.q[(i0 + t) * qk_stride + qk_off + kg * 4];
                const __m256i u4b = _mm256_set1_epi32((int) u4);
                acc16[t] = _mm256_dpbusd_epi32(acc16[t], u4b, codes);
            }
        }

        // int correction: s1_acc += scales*(raw-BIAS*bsums)
        for (int t = 0; t < NUM_ROWS; t++) {
            const int ar = i0 + t;
            __m256i rawi = acc16[t];
            if constexpr (BIAS != 0) {
                rawi = _mm256_sub_epi32(rawi, bias32);
            }
            s1_acc[t] = _mm256_add_epi32(s1_acc[t],
                _mm256_mullo_epi32(rawi, _mm256_set1_epi32(src0.scales[ar * nb_stride + nb_off + s])));
        }
    }

    if constexpr (HAS_MIN) {
        for (int s = 0; s < NB; s++) {
            __m256i bsums32 = _mm256_loadu_si256((const __m256i *) &bsums[(bs_off + s * NS) * bs_stride + jc]);
            for (int u = 1; u < NS; u++) {
                bsums32 = _mm256_add_epi32(bsums32, _mm256_loadu_si256((const __m256i *) &bsums[(bs_off + s * NS + u) * bs_stride + jc]));
            }
            for (int t = 0; t < NUM_ROWS; t++) {
                s2_acc[t] = _mm256_add_epi32(s2_acc[t],
                    _mm256_mullo_epi32(bsums32, _mm256_set1_epi32(src0.mins[(i0 + t) * nb_stride + nb_off + s])));
            }
        }
    }

    for (int t = 0; t < NUM_ROWS; t++) {
        const int ar = i0 + t;
        const int d_off = seff * TILED_MICRO + ar;
        __m256 f1 = _mm256_cvtepi32_ps(s1_acc[t]);
        __m256 result = _mm256_mul_ps(f1, _mm256_set1_ps(src0.d[d_off]));
        if constexpr (HAS_MIN) {
            __m256 f2 = _mm256_cvtepi32_ps(s2_acc[t]);
            result = _mm256_fnmadd_ps(_mm256_set1_ps(src0.dmin[d_off]), f2, result);
        }
        float * p = &buf[(i0 + t) * buf_stride + jc];
        _mm256_storeu_ps(p, _mm256_add_ps(_mm256_loadu_ps(p), _mm256_mul_ps(result, d1_vec)));
    }
}

// 256-bit AVX-VNNI microkernel: 8 src0 rows x 8 src1 cols band pass.
// Same interleave as the AVX512 path: the 16-column group holds columns 0..7 in the low 32
// bytes and 8..15 in the high 32 bytes, so a 256-bit load at coff = 0 or 32 picks the half.
// 8-row bands double the dpbusd chains for the two VNNI ports and halve the code/bsum loads
// per band compared to a 4-row band. FPSCALE (q2_0) swaps the per-row int accumulator for a
// float one that takes the per-subblock fp16 scale.
template <int SUBBLK, bool HAS_MIN, int BIAS, int NK, bool FPSCALE = false>
static void tiled_run_micro_vnni256_8x8(const tiled_tile_src0 & src0, const tiled_tile_src1 & src1,
                                        int i0, int j0, int half, int num_k, int slab, float * buf, int buf_stride, int nb) {
    constexpr int NB = TILED_TILE_K / SUBBLK;
    constexpr int NS = SUBBLK / 16;
    constexpr int NG = SUBBLK / 4;

    constexpr int NUM_ROWS = 8;

    const int nkr  = (NK > 0) ? NK : num_k;
    const int seff = (NK > 0) ? 0 : slab;
    const int qk_stride = nkr * TILED_TILE_K;
    const int qk_off = seff * TILED_TILE_K;
    const int nb_stride = NB * nkr;
    const int nb_off = seff * NB;
    const int bs_stride = (nkr == 1) ? TILED_TILE_ROWS : TILED_MICRO;
    const int bs_off = seff * TILED_MICRO;

    const int coff = half * 32;    // byte offset of the 8-column half in the 64-byte group
    const int jc   = j0 + half * 8; // src1 row (column) base for this half

    const __m256 d1_vec = FPSCALE ? _mm256_set1_ps(1.0f) : _mm256_loadu_ps(&src1.d[seff * TILED_MICRO + jc]);

    __m256i s1_acc[NUM_ROWS];
    __m256  s1_f[NUM_ROWS];
    if constexpr (FPSCALE) {
        for (int t = 0; t < NUM_ROWS; t++) { s1_f[t] = _mm256_setzero_ps(); }
    } else {
        for (int t = 0; t < NUM_ROWS; t++) { s1_acc[t] = _mm256_setzero_si256(); }
    }
    __m256i s2_acc[NUM_ROWS];
    if constexpr (HAS_MIN) {
        for (int t = 0; t < NUM_ROWS; t++) { s2_acc[t] = _mm256_setzero_si256(); }
    }

    // NH: scale groups per subblock (FPSCALE: one activation d per 32 elements)
    constexpr int NH  = FPSCALE ? (SUBBLK >= 32 ? SUBBLK / 32 : 1) : 1;
    constexpr int NGH = NG / NH;
    static_assert(!(FPSCALE && HAS_MIN), "fp-scale formats have no mins");
    const int nb_eff = (FPSCALE && nb > 0) ? nb : NB;

    const int32_t * bsums = src1.bsums;
    for (int s = 0; s < nb_eff; s++) {
      for (int h = 0; h < NH; h++) {
        __m256i bias32 = _mm256_setzero_si256();
        if constexpr (BIAS != 0) {
            if constexpr (NK == 1 && !HAS_MIN) {
                bias32 = _mm256_loadu_si256((const __m256i *) &src1.bias[(s*NH + h)*TILED_TILE_ROWS + jc]);
            } else {
                const int b0 = s * NS + h * (NS / NH);
                __m256i bsums32 = _mm256_loadu_si256((const __m256i *) &bsums[(bs_off + b0) * bs_stride + jc]);
                for (int u = 1; u < NS / NH; u++) {
                    bsums32 = _mm256_add_epi32(bsums32, _mm256_loadu_si256((const __m256i *) &bsums[(bs_off + b0 + u) * bs_stride + jc]));
                }
                bias32 = _mm256_mullo_epi32(bsums32, _mm256_set1_epi32(BIAS));
            }
        }

        __m256i acc16[NUM_ROWS];
        for (int t = 0; t < NUM_ROWS; t++) { acc16[t] = _mm256_setzero_si256(); }

#ifdef __GNUC__
        #pragma GCC unroll 8
#endif
        for (int g = h * NGH; g < (h + 1) * NGH; g++) {
            const int kg = s * NG + g;
            // same interleave as the AVX512 path: [kg%16 @ TILED_TILE_K][kg/16 @ 64][row @ 4]
            const __m256i codes = _mm256_loadu_si256((const __m256i *) &src1.q[(j0 / TILED_MICRO) * (TILED_MICRO * qk_stride)
                + qk_off + (kg % TILED_MICRO) * qk_stride + (kg / TILED_MICRO) * (TILED_MICRO * 4) + coff]);
            for (int t = 0; t < NUM_ROWS; t++) {
                const uint32_t u4 = *(const uint32_t *) &src0.q[(i0 + t) * qk_stride + qk_off + kg * 4];
                const __m256i u4b = _mm256_set1_epi32((int) u4);
                acc16[t] = _mm256_dpbusd_epi32(acc16[t], u4b, codes);
            }
        }

        // int correction: s1_acc += scales*(raw - BIAS*bsums)
        if constexpr (FPSCALE) {
            // weight scale (per subblock) * activation scale (per 32, one per column lane)
            const int d32_idx = (SUBBLK == 16) ? (s / 2) : (s * NH + h);
            const __m256 d32v = _mm256_loadu_ps(&src1.d32[(seff * (TILED_TILE_K / 32) + d32_idx) * bs_stride + jc]);
            for (int t = 0; t < NUM_ROWS; t++) {
                const int ar = i0 + t;
                __m256i rawi = acc16[t];
                if constexpr (BIAS != 0) {
                    rawi = _mm256_sub_epi32(rawi, bias32);
                }
                const __m256 fsv = _mm256_mul_ps(_mm256_set1_ps(src0.fscales[ar * nb_stride + nb_off + s]), d32v);
                s1_f[t] = _mm256_fmadd_ps(fsv, _mm256_cvtepi32_ps(rawi), s1_f[t]);
            }
        } else {
            for (int t = 0; t < NUM_ROWS; t++) {
                const int ar = i0 + t;
                __m256i rawi = acc16[t];
                if constexpr (BIAS != 0) {
                    rawi = _mm256_sub_epi32(rawi, bias32);
                }
                s1_acc[t] = _mm256_add_epi32(s1_acc[t],
                    _mm256_mullo_epi32(rawi, _mm256_set1_epi32(src0.scales[ar * nb_stride + nb_off + s])));
            }
        }
      }
    }

    if constexpr (HAS_MIN) {
        for (int s = 0; s < nb_eff; s++) {
            __m256i bsums32 = _mm256_loadu_si256((const __m256i *) &bsums[(bs_off + s * NS) * bs_stride + jc]);
            for (int u = 1; u < NS; u++) {
                bsums32 = _mm256_add_epi32(bsums32, _mm256_loadu_si256((const __m256i *) &bsums[(bs_off + s * NS + u) * bs_stride + jc]));
            }
            for (int t = 0; t < NUM_ROWS; t++) {
                s2_acc[t] = _mm256_add_epi32(s2_acc[t],
                    _mm256_mullo_epi32(bsums32, _mm256_set1_epi32(src0.mins[(i0 + t) * nb_stride + nb_off + s])));
            }
        }
    }

    for (int t = 0; t < NUM_ROWS; t++) {
        const int ar = i0 + t;
        const int d_off = seff * TILED_MICRO + ar;
        __m256 result;
        if constexpr (FPSCALE) {
            result = s1_f[t];
        } else {
            __m256 f1 = _mm256_cvtepi32_ps(s1_acc[t]);
            result = _mm256_mul_ps(f1, _mm256_set1_ps(src0.d[d_off]));
            if constexpr (HAS_MIN) {
                __m256 f2 = _mm256_cvtepi32_ps(s2_acc[t]);
                result = _mm256_fnmadd_ps(_mm256_set1_ps(src0.dmin[d_off]), f2, result);
            }
        }
        float * p = &buf[(i0 + t) * buf_stride + jc];
        if constexpr (FPSCALE) {
            _mm256_storeu_ps(p, _mm256_add_ps(_mm256_loadu_ps(p), result));
        } else {
            _mm256_storeu_ps(p, _mm256_add_ps(_mm256_loadu_ps(p), _mm256_mul_ps(result, d1_vec)));
        }
    }
}

// 16x16 microtile as bands: HAS_MIN stays on 4x8 bands (register budget), the rest use 8x8
// (two row bands x two column halves, halving the band passes of the old 4-row path)
template <int SUBBLK, bool HAS_MIN, int BIAS, int NK, bool FPSCALE = false>
static void tiled_run_microtile_vnni256(const tiled_tile_src0 & src0, const tiled_tile_src1 & src1,
                                        int i0, int j0, int num_k, int slab, float * buf, int buf_stride, int nb) {
    if constexpr (HAS_MIN) {
        for (int r = 0; r < TILED_MICRO; r += 4) {
            tiled_run_micro_vnni256_4x8<SUBBLK, HAS_MIN, BIAS, NK, FPSCALE>(src0, src1, i0 + r, j0, 0, num_k, slab, buf, buf_stride, nb);
            tiled_run_micro_vnni256_4x8<SUBBLK, HAS_MIN, BIAS, NK, FPSCALE>(src0, src1, i0 + r, j0, 1, num_k, slab, buf, buf_stride, nb);
        }
    } else {
        for (int r = 0; r < TILED_MICRO; r += 8) {
            tiled_run_micro_vnni256_8x8<SUBBLK, HAS_MIN, BIAS, NK, FPSCALE>(src0, src1, i0 + r, j0, 0, num_k, slab, buf, buf_stride, nb);
            tiled_run_micro_vnni256_8x8<SUBBLK, HAS_MIN, BIAS, NK, FPSCALE>(src0, src1, i0 + r, j0, 1, num_k, slab, buf, buf_stride, nb);
        }
    }
}

#endif // __AVXVNNI__ && __AVX2__ && !__AVX512VNNI__

#if defined(__AVX2__)

// horizontal sum of 8 int32 lanes
static inline int32_t tiled_hsum_i32_8(__m256i v) {
    const __m128i t = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    const __m128i h = _mm_hadd_epi32(t, t);
    return _mm_cvtsi128_si32(_mm_hadd_epi32(h, h));
}

// AVX2 kernel.
// We're effectively applying the existing vec_dot algorithms to an 8x16 block here.
// Different paths based on subblock size as it affects when/where we multiply in scales and apply mins
// SUBBLK=32: one 256-bit maddubs per (s, column), a 256-bit set1 scale,
// one 8-lane i32 accumulator per column.
// SUBBLK=16: two subblocks per 32B load. The 256-bit maddubs product
// still gives 16 i16 lanes (0..7 = subblock sp, 8..15 = sp+1), but the
// scale is applied per 128-bit half.
// With BIAS != 0 the q0 codes are biased (up to 241) and a maddubs i16 pair
// overflows, so the weight is debiased (w = q0 - BIAS, small). Two MACs:
//   ACTBIAS: activation pre-biased (+128) by repack, one maddubs(q1b, w); the +128 is
//     corrected out in the epilogue (128*sum_s scales[s]*w_bsum[s], precomputed in repack_src0).
//     Fits only when the debiased weight magnitude Wmax <= 64 (2*255*Wmax < 32767).
//   else (iq4_xs, Wmax = 127): the signed-int8 sign trick, ax = |w|, sy = q1*sign(w),
//     one maddubs (2*127*127 < 32767) so it always fits.
template <int SUBBLK, bool HAS_MIN, int BIAS, int NK, bool ACTBIAS, bool FPSCALE = false>
static void tiled_run_microtile_avx2(const tiled_tile_src0 & src0, const tiled_tile_src1 & src1,
                                     int i0, int j0, int num_k, int slab, float * buf, int buf_stride, int nb) {
    constexpr int NB = TILED_TILE_K / SUBBLK;
    constexpr int GROUP = 8; // Process 8 src1 columns concurrently (1 YMM vector)

    static_assert(SUBBLK == 16 || SUBBLK == 32 || (FPSCALE && SUBBLK == 64), "unsupported SUBBLK");
    const int nb_eff = (FPSCALE && nb > 0) ? nb : NB;

    // num_k/slab: the narrow path holds num_k slabs at row stride num_k*256 (num_k=1, slab=0 = standard)
    // NK: 1 = standard single-slab (offsets 0, strides compile-time); 0 = runtime
    // (num_k/slab from the args). The narrow path is memory-bound, so one runtime
    // version serves all of it.
    const int nkr  = (NK > 0) ? NK : num_k;
    const int seff = (NK > 0) ? 0 : slab;
    const int qk_stride = nkr * TILED_TILE_K;
    const int qk_off = seff * TILED_TILE_K;
    const int nb_stride = NB * nkr;
    const int nb_off = seff * NB;
    const int bs_stride = (nkr == 1) ? TILED_TILE_ROWS : TILED_MICRO;
    const int bs_off = seff * TILED_MICRO;

    for (int i = 0; i < TILED_MICRO; i++) {
        const int ar = i0 + i;
        const int d_off = seff * TILED_MICRO + ar;
        const float d0 = src0.d[d_off];
        const float dmin0 = src0.dmin[d_off];
        const uint8_t * q0 = &src0.q[ar * qk_stride + qk_off];
        const int32_t * scales_row = &src0.scales[ar * nb_stride + nb_off];
        const int32_t * mins_row = &src0.mins[ar * nb_stride + nb_off];
        (void) scales_row; (void) mins_row; // fp-scale instantiation reads fscales, not these

        for (int g = 0; g < TILED_MICRO; g += GROUP) {
            // Pre-calculate weight pointers for this column group
            const int8_t * q1_ptr[GROUP];
            for (int t = 0; t < GROUP; t++) {
                q1_ptr[t] = &src1.q[(j0 + g + t) * qk_stride + qk_off];
            }

            __m256i s2   = _mm256_setzero_si256();

            __m256i acc[GROUP];
            for (int t = 0; t < GROUP; t++) {
                acc[t] = _mm256_setzero_si256();
            }
            (void) s2; (void) acc; // fp-scale instantiation accumulates in s1f only

            float s1f[GROUP];
            for (int t = 0; t < GROUP; t++) { s1f[t] = 0.0f; }

            if constexpr (FPSCALE) {
                // per-subblock fp scale (q2_0): exact int dot via the sign trick on the
                // debiased codes (w = q0 - BIAS). One int accumulator per column; the
                // 32-wide halves of a subblock each reduce to a scalar and take their own
                // activation scale (q8_0: one d per 32), folded into the weight scale.
                for (int s = 0; s < nb_eff; s++) {
                    const float fsc = src0.fscales[ar * nb_stride + nb_off + s];
                    for (int c = 0; c < SUBBLK; c += 32) {
                        const int h = c / 32;
                        __m256i accs[GROUP];
                        for (int t = 0; t < GROUP; t++) { accs[t] = _mm256_setzero_si256(); }
                        const __m256i q0_32 = _mm256_load_si256((const __m256i *) &q0[s * SUBBLK + c]);
                        const __m256i w = _mm256_sub_epi8(q0_32, _mm256_set1_epi8((int8_t) BIAS));
                        const __m256i ax = _mm256_sign_epi8(w, w);
                        #pragma GCC unroll 8
                        for (int t = 0; t < GROUP; t++) {
                            const __m256i q1_32 = _mm256_load_si256((const __m256i *) &q1_ptr[t][s * SUBBLK + c]);
                            accs[t] = _mm256_add_epi32(accs[t],
                                _mm256_madd_epi16(_mm256_set1_epi16(1), _mm256_maddubs_epi16(ax, _mm256_sign_epi8(q1_32, w))));
                        }
                        const int d32_base = (seff * (TILED_TILE_K / 32) + s * (SUBBLK / 32) + h) * bs_stride + j0 + g;
                        for (int t = 0; t < GROUP; t++) {
                            s1f[t] += fsc * src1.d32[d32_base + t] * (float) tiled_hsum_i32_8(accs[t]);
                        }
                    }
                }
            } else if constexpr (SUBBLK == 32) {
                for (int s = 0; s < NB; s++) {
                    // OPTIMIZATION 1: Use aligned loads (_mm256_load_si256)
                    const __m256i q0_32 = _mm256_load_si256((const __m256i *) &q0[s * SUBBLK]);
                    const __m256i scales16 = _mm256_set1_epi16(scales_row[s]);

                    if constexpr (BIAS != 0) {
                        const __m256i w = _mm256_sub_epi8(q0_32, _mm256_set1_epi8((int8_t) BIAS)); // debiased weight
                        if constexpr (ACTBIAS) {
                            // activation pre-biased (+128) by repack; q1b unsigned, w signed
                            #pragma GCC unroll 8
                            for (int t = 0; t < GROUP; t++) {
                                const __m256i q1b_32 = _mm256_load_si256((const __m256i *) &q1_ptr[t][s * SUBBLK]);
                                acc[t] = _mm256_add_epi32(acc[t],
                                    _mm256_madd_epi16(scales16, _mm256_maddubs_epi16(q1b_32, w)));
                            }
                        } else {
                            // iq4_xs (Wmax > 64 overflows act-bias): sign trick, both operands <= 127
                            const __m256i ax = _mm256_sign_epi8(w, w);
                            #pragma GCC unroll 8
                            for (int t = 0; t < GROUP; t++) {
                                const __m256i q1_32 = _mm256_load_si256((const __m256i *) &q1_ptr[t][s * SUBBLK]);
                                acc[t] = _mm256_add_epi32(acc[t],
                                    _mm256_madd_epi16(scales16, _mm256_maddubs_epi16(ax, _mm256_sign_epi8(q1_32, w))));
                            }
                        }
                    } else {
                        #pragma GCC unroll 8
                        for (int t = 0; t < GROUP; t++) {
                            const __m256i q1_32 = _mm256_load_si256((const __m256i *) &q1_ptr[t][s * SUBBLK]);
                            acc[t] = _mm256_add_epi32(acc[t],
                                _mm256_madd_epi16(scales16, _mm256_maddubs_epi16(q0_32, q1_32)));
                        }
                    }

                    if constexpr (HAS_MIN) {
                        const __m256i bsums_v = _mm256_add_epi32(
                            _mm256_load_si256((const __m256i *) &src1.bsums[(bs_off + s * 2) * bs_stride + j0 + g]),
                            _mm256_load_si256((const __m256i *) &src1.bsums[(bs_off + s * 2 + 1) * bs_stride + j0 + g]));
                        s2 = _mm256_add_epi32(s2, _mm256_mullo_epi32(bsums_v, _mm256_set1_epi32(mins_row[s])));
                    }
                }
            } else { // SUBBLK == 16
                for (int sp = 0; sp < NB; sp += 2) {
                    const __m256i q0_32 = _mm256_load_si256((const __m256i *) &q0[sp * SUBBLK]);
                    const __m256i scalesv = _mm256_set_m128i(_mm_set1_epi16(scales_row[sp + 1]), _mm_set1_epi16(scales_row[sp]));
                    if constexpr (BIAS != 0) {
                        const __m256i w = _mm256_sub_epi8(q0_32, _mm256_set1_epi8((int8_t) BIAS)); // debiased weight
                        if constexpr (ACTBIAS) {
                            // activation pre-biased (+128) by repack; q1b unsigned, w signed
                            #pragma GCC unroll 8
                            for (int t = 0; t < GROUP; t++) {
                                const __m256i q1b_32 = _mm256_load_si256((const __m256i *) &q1_ptr[t][sp * SUBBLK]);
                                acc[t] = _mm256_add_epi32(acc[t], _mm256_madd_epi16(
                                    scalesv, _mm256_maddubs_epi16(q1b_32, w)));
                            }
                        } else {
                            // iq4_xs (Wmax > 64 overflows act-bias): sign trick, both operands <= 127
                            const __m256i ax = _mm256_sign_epi8(w, w);
                            #pragma GCC unroll 8
                            for (int t = 0; t < GROUP; t++) {
                                const __m256i q1_32 = _mm256_load_si256((const __m256i *) &q1_ptr[t][sp * SUBBLK]);
                                acc[t] = _mm256_add_epi32(acc[t], _mm256_madd_epi16(
                                    scalesv, _mm256_maddubs_epi16(ax, _mm256_sign_epi8(q1_32, w))));
                            }
                        }
                    } else {
                        #pragma GCC unroll 8
                        for (int t = 0; t < GROUP; t++) {
                            const __m256i q1_32 = _mm256_load_si256((const __m256i *) &q1_ptr[t][sp * SUBBLK]);
                            acc[t] = _mm256_add_epi32(acc[t], _mm256_madd_epi16(
                                scalesv, _mm256_maddubs_epi16(q0_32, q1_32)));
                        }
                    }

                    if constexpr (HAS_MIN) {
                        const __m256i bsums0_v = _mm256_load_si256((const __m256i *) &src1.bsums[(bs_off + sp) * bs_stride + j0 + g]);
                        const __m256i bsums1_v = _mm256_load_si256((const __m256i *) &src1.bsums[(bs_off + sp + 1) * bs_stride + j0 + g]);
                        s2 = _mm256_add_epi32(s2, _mm256_add_epi32(
                            _mm256_mullo_epi32(bsums0_v, _mm256_set1_epi32(mins_row[sp])),
                            _mm256_mullo_epi32(bsums1_v, _mm256_set1_epi32(mins_row[sp + 1]))));
                    }
                }
            }

            // Reduce the eight accumulators to column sums in acc[0]..acc[7] order, with additions modulo 2^32.
            const __m256i ab = _mm256_hadd_epi32(acc[0], acc[1]);
            const __m256i cd = _mm256_hadd_epi32(acc[2], acc[3]);
            const __m256i ef = _mm256_hadd_epi32(acc[4], acc[5]);
            const __m256i gh = _mm256_hadd_epi32(acc[6], acc[7]);

            // Each 128-bit half now holds four column sums over input lanes 0..3 or 4..7.
            const __m256i abcd = _mm256_hadd_epi32(ab, cd);
            const __m256i efgh = _mm256_hadd_epi32(ef, gh);
            const __m256i lo = _mm256_permute2x128_si256(abcd, efgh, 0x20);
            const __m256i hi = _mm256_permute2x128_si256(abcd, efgh, 0x31);
            __m256i s1_vec = _mm256_add_epi32(lo, hi);

            // OPTIMIZATION 2: Vectorized Epilogue with FMA3 gating
            const __m256 src1_d_vec = _mm256_load_ps(&src1.d[seff * TILED_MICRO + j0 + g]);
            if constexpr (FPSCALE) {
                // fp-scale path: s1f already carries the per-subblock fp scales, no dmin
                for (int t = 0; t < GROUP; t++) {
                    buf[ar * buf_stride + j0 + g + t] += s1f[t];
                }
                continue;
            }
            if constexpr (BIAS != 0 && ACTBIAS) {
                // act-bias correction: raw = desired + 128*sum_s scales[s]*w_bsum[s]; corr precomputed in repack_src0
                s1_vec = _mm256_sub_epi32(s1_vec, _mm256_set1_epi32(mins_row[0]));
            }

            __m256 res_vec = _mm256_mul_ps(_mm256_set1_ps(d0), _mm256_cvtepi32_ps(s1_vec));

            if constexpr (HAS_MIN) {
#if defined(__FMA__)
                // FMA3 implementation: res_vec = res_vec - (dmin0 * s2)
                res_vec = _mm256_fnmadd_ps(_mm256_set1_ps(dmin0), _mm256_cvtepi32_ps(s2), res_vec);
#else
                // Non-FMA fallback
                res_vec = _mm256_sub_ps(res_vec, _mm256_mul_ps(_mm256_set1_ps(dmin0), _mm256_cvtepi32_ps(s2)));
#endif
            }

            float * buf_ptr = &buf[ar * buf_stride + j0 + g];
            __m256 current_buf = _mm256_loadu_ps(buf_ptr);

#if defined(__FMA__)
            // FMA3 accumulation: current_buf + (res_vec * src1_d_vec)
            __m256 updated_buf = _mm256_fmadd_ps(res_vec, src1_d_vec, current_buf);
#else
            __m256 updated_buf = _mm256_add_ps(current_buf, _mm256_mul_ps(res_vec, src1_d_vec));
#endif

            _mm256_storeu_ps(buf_ptr, updated_buf);
        }
    }
}

#endif // __AVX2__

#if defined(__AVX__) && !defined(__AVX2__)
template <int SUBBLK, bool HAS_MIN, int BIAS, int NK, bool FPSCALE = false>
static void tiled_run_microtile_avx(const tiled_tile_src0 & src0, const tiled_tile_src1 & src1,
                                    int i0, int j0, int num_k, int slab, float * buf, int buf_stride, int nb) {
    constexpr int NB = TILED_TILE_K / SUBBLK;
    constexpr int NS = SUBBLK / 16;
    constexpr int GROUP = 4; // src1 columns per group: one acc32 per column
    (void) nb;

    // num_k/slab: the narrow path holds num_k slabs at row stride num_k*256 (num_k=1, slab=0 = standard)
    // NK: 1 = standard single-slab (offsets 0, strides compile-time); 0 = runtime
    // (num_k/slab from the args). The narrow path is memory-bound, so one runtime
    // version serves all of it.
    const int nkr  = (NK > 0) ? NK : num_k;
    const int seff = (NK > 0) ? 0 : slab;
    const int qk_stride = nkr * TILED_TILE_K;
    const int qk_off = seff * TILED_TILE_K;
    const int nb_stride = NB * nkr;
    const int nb_off = seff * NB;
    const int bs_stride = (nkr == 1) ? TILED_TILE_ROWS : TILED_MICRO;
    const int bs_off = seff * TILED_MICRO;

    for (int i = 0; i < TILED_MICRO; i++) {
        const int ar = i0 + i;
        const int d_off = seff * TILED_MICRO + ar;
        const float d0 = src0.d[d_off];
        const float dmin0 = src0.dmin[d_off];
        const uint8_t * q0 = &src0.q[ar * qk_stride + qk_off];
        const int32_t * scales_row = &src0.scales[ar * nb_stride + nb_off];
        const int32_t * mins_row = &src0.mins[ar * nb_stride + nb_off];
        (void) scales_row; (void) mins_row; // fp-scale instantiation reads fscales, not these

        for (int g = 0; g < TILED_MICRO; g += GROUP) {
            const int8_t * q1g[GROUP];
            __m128i acc[GROUP];
            __m128i s2 = _mm_setzero_si128();   // sum_s mins_s * bsums_s
            for (int t = 0; t < GROUP; t++) {
                q1g[t] = &src1.q[(j0 + g + t) * qk_stride + qk_off];
                acc[t] = _mm_setzero_si128();
            }

            if constexpr (!FPSCALE) {
            for (int s = 0; s < NB; s++) {
                const __m128i scales16 = _mm_set1_epi16(scales_row[s]);
                if constexpr (HAS_MIN) {
                    __m128i bsums_v = _mm_setzero_si128(); // per-col bsums as a 4-lane i32 vector
                    for (int u = 0; u < NS; u++) {
                        bsums_v = _mm_add_epi32(bsums_v, _mm_loadu_si128(
                            (const __m128i *) &src1.bsums[(bs_off + s * NS + u) * bs_stride + j0 + g]));
                    }
                    s2 = _mm_add_epi32(s2, _mm_mullo_epi32(bsums_v, _mm_set1_epi32(mins_row[s])));
                }
                for (int u = 0; u < NS; u++) {
                    const __m128i a16 = _mm_loadu_si128((const __m128i *) &q0[s * SUBBLK + u * 16]);
                    if constexpr (BIAS != 0) {
                        // debiased weight w = a16 - BIAS; signed dot via the sign trick (see header)
                        const __m128i a16s = _mm_sub_epi8(a16, _mm_set1_epi8((int8_t) BIAS));
                        const __m128i ax    = _mm_sign_epi8(a16s, a16s);
                        for (int t = 0; t < GROUP; t++) {
                            const __m128i q1_16 = _mm_loadu_si128((const __m128i *) &q1g[t][s * SUBBLK + u * 16]);
                            acc[t] = _mm_add_epi32(acc[t],
                                _mm_madd_epi16(scales16, _mm_maddubs_epi16(ax, _mm_sign_epi8(q1_16, a16s))));
                        }
                    } else {
                        for (int t = 0; t < GROUP; t++) {
                            acc[t] = _mm_add_epi32(acc[t], _mm_madd_epi16(scales16,
                                _mm_maddubs_epi16(a16,
                                    _mm_loadu_si128((const __m128i *) &q1g[t][s * SUBBLK + u * 16]))));
                        }
                    }
                }
            }

            int32_t s2_s[GROUP] = { 0, 0, 0, 0 };
            if constexpr (HAS_MIN) {
                _mm_storeu_si128((__m128i *) s2_s, s2);
            }

            for (int t = 0; t < GROUP; t++) {
                // 4 i32 lanes -> scalar
                __m128i v = _mm_shuffle_epi32(acc[t], _MM_SHUFFLE(2, 3, 0, 1));
                acc[t] = _mm_add_epi32(acc[t], v);
                v = _mm_shuffle_epi32(acc[t], _MM_SHUFFLE(1, 0, 3, 2));
                acc[t] = _mm_add_epi32(acc[t], v);
                const int32_t s1 = _mm_cvtsi128_si32(acc[t]);

                float res = d0 * (float) s1;
                if constexpr (HAS_MIN) {
                    res -= dmin0 * (float) s2_s[t];
                }
                buf[ar * buf_stride + j0 + g + t] += src1.d[seff * TILED_MICRO + j0 + g + t] * res;
            }
            } else {
                // fp-scale path (q2_0): weight scale (per 64) * activation scale (per 32)
                constexpr int NH = SUBBLK / 32;
                float s1f[GROUP] = { 0.0f, 0.0f, 0.0f, 0.0f };
                for (int s = 0; s < NB; s++) {
                    const float fsc = src0.fscales[ar * nb_stride + nb_off + s];
                    for (int h = 0; h < NH; h++) {
                        __m128i accs[GROUP];
                        for (int t = 0; t < GROUP; t++) { accs[t] = _mm_setzero_si128(); }
                        for (int u = h * (NS/NH); u < (h + 1) * (NS/NH); u++) {
                            const __m128i a16 = _mm_loadu_si128((const __m128i *) &q0[s * SUBBLK + u * 16]);
                            const __m128i a16s = _mm_sub_epi8(a16, _mm_set1_epi8((int8_t) BIAS));
                            const __m128i ax = _mm_sign_epi8(a16s, a16s);
                            for (int t = 0; t < GROUP; t++) {
                                const __m128i q1_16 = _mm_loadu_si128((const __m128i *) &q1g[t][s * SUBBLK + u * 16]);
                                accs[t] = _mm_add_epi32(accs[t],
                                    _mm_madd_epi16(_mm_set1_epi16(1), _mm_maddubs_epi16(ax, _mm_sign_epi8(q1_16, a16s))));
                            }
                        }
                        const int d32_base = (seff * (TILED_TILE_K/32) + s*NH + h) * bs_stride + j0 + g;
                        for (int t = 0; t < GROUP; t++) {
                            __m128i v = _mm_shuffle_epi32(accs[t], _MM_SHUFFLE(2, 3, 0, 1));
                            v = _mm_add_epi32(accs[t], v);
                            v = _mm_add_epi32(v, _mm_shuffle_epi32(v, _MM_SHUFFLE(1, 0, 3, 2)));
                            s1f[t] += fsc * src1.d32[d32_base + t] * (float) _mm_cvtsi128_si32(v);
                        }
                    }
                }
                for (int t = 0; t < GROUP; t++) {
                    buf[ar * buf_stride + j0 + g + t] += d0 * s1f[t];
                }
            }
        }
    }
}

#endif // __AVX__ && !__AVX2__

// main microtile entry point. num_k = K-blocks per row (the narrow path reads num_k slabs at row
// stride num_k*256 so each weight row is one long stream); slab = this call's slab. num_k=1,
// slab=0 is the standard single-slab path.
// num_k==1 dispatches to the NK=1 instantiation, whose strides/offsets are compile-time
// constants (shifts/scaled-leas). num_k>1 (the narrow path) uses the NK=0 runtime-strided
// version; it is memory-bound, so one version serves all of it.
#if defined(__AVXVNNI__) && defined(__AVX2__) && !defined(__AVX512VNNI__)
// escape hatch for benchmarking: GGML_TILED_VNNI256=0 forces the AVX2 path
// this is read on every microtile call, so resolve it into a plain atomic: a std::call_once
// guard here costs the TLS dance of the once machinery in the kernel's inner loop
static bool tiled_vnni256_enabled(void) {
    static std::atomic<int> state{-1}; // -1 unknown, 0 off, 1 on
    int s = state.load(std::memory_order_relaxed);
    if (s < 0) {
        const char * env = getenv("GGML_TILED_VNNI256");
        s = (env == NULL || atoi(env) != 0) ? 1 : 0;
        state.store(s, std::memory_order_relaxed);
    }
    return s != 0;
}
#endif

bool tiled_vnni_active(void) {
#if defined(__AVX512VNNI__) && defined(__AVX512VL__) && defined(__AVX512DQ__)
    return true;
#elif defined(__AVXVNNI__) && defined(__AVX2__) && !defined(__AVX512VNNI__)
    return tiled_vnni256_enabled();
#else
    return false;
#endif
}

template <int SUBBLK, bool HAS_MIN, int BIAS, bool ACTBIAS, bool FPSCALE>
void tiled_run_microtile(const tiled_tile_src0 & src0, const tiled_tile_src1 & src1,
                         int i0, int j0, int num_k, int slab, float * buf, int buf_stride, int nb) {
    const bool standard = (num_k == 1);
#if defined(__AVX512VNNI__) && defined(__AVX512VL__) && defined(__AVX512DQ__)
    if (standard) {
        tiled_run_microtile_vnni<SUBBLK, HAS_MIN, BIAS, 1, FPSCALE>(src0, src1, i0, j0, num_k, slab, buf, buf_stride, nb);
    } else {
        tiled_run_microtile_vnni<SUBBLK, HAS_MIN, BIAS, 0, FPSCALE>(src0, src1, i0, j0, num_k, slab, buf, buf_stride, nb);
    }
#elif defined(__AVXVNNI__) && defined(__AVX2__)
    if constexpr (FPSCALE && SUBBLK == 16) {
        // the 16-wide fp-scale path has no AVX2 fallback
        if (standard) {
            tiled_run_microtile_vnni256<SUBBLK, HAS_MIN, BIAS, 1, FPSCALE>(src0, src1, i0, j0, num_k, slab, buf, buf_stride, nb);
        } else {
            tiled_run_microtile_vnni256<SUBBLK, HAS_MIN, BIAS, 0, FPSCALE>(src0, src1, i0, j0, num_k, slab, buf, buf_stride, nb);
        }
    } else if (tiled_vnni256_enabled()) {
        if (standard) {
            tiled_run_microtile_vnni256<SUBBLK, HAS_MIN, BIAS, 1, FPSCALE>(src0, src1, i0, j0, num_k, slab, buf, buf_stride, nb);
        } else {
            tiled_run_microtile_vnni256<SUBBLK, HAS_MIN, BIAS, 0, FPSCALE>(src0, src1, i0, j0, num_k, slab, buf, buf_stride, nb);
        }
    } else {
        if (standard) {
            tiled_run_microtile_avx2<SUBBLK, HAS_MIN, BIAS, 1, ACTBIAS, FPSCALE>(src0, src1, i0, j0, num_k, slab, buf, buf_stride, nb);
        } else {
            tiled_run_microtile_avx2<SUBBLK, HAS_MIN, BIAS, 0, ACTBIAS, FPSCALE>(src0, src1, i0, j0, num_k, slab, buf, buf_stride, nb);
        }
    }
#elif defined(__AVX2__)
    if (standard) {
        tiled_run_microtile_avx2<SUBBLK, HAS_MIN, BIAS, 1, ACTBIAS, FPSCALE>(src0, src1, i0, j0, num_k, slab, buf, buf_stride, nb);
    } else {
        tiled_run_microtile_avx2<SUBBLK, HAS_MIN, BIAS, 0, ACTBIAS, FPSCALE>(src0, src1, i0, j0, num_k, slab, buf, buf_stride, nb);
    }
#elif defined(__AVX__)
    if (standard) {
        tiled_run_microtile_avx<SUBBLK, HAS_MIN, BIAS, 1, FPSCALE>(src0, src1, i0, j0, num_k, slab, buf, buf_stride, nb);
    } else {
        tiled_run_microtile_avx<SUBBLK, HAS_MIN, BIAS, 0, FPSCALE>(src0, src1, i0, j0, num_k, slab, buf, buf_stride, nb);
    }
#else
    if (standard) {
        tiled_run_microtile_scalar<SUBBLK, HAS_MIN, BIAS, 1, FPSCALE>(src0, src1, i0, j0, num_k, slab, buf, buf_stride, nb);
    } else {
        tiled_run_microtile_scalar<SUBBLK, HAS_MIN, BIAS, 0, FPSCALE>(src0, src1, i0, j0, num_k, slab, buf, buf_stride, nb);
    }
#endif
}

// explicit instantiations for the in-use formats (q4_K and q5_K share the constants)
// ACTBIAS selects the act-bias MAC (Wmax <= 64); iq4_xs (Wmax 127) keeps the sign trick
// q4_K / q5_K: BIAS = 0
 template void tiled_run_microtile<32, true, 0, false>(const tiled_tile_src0 & src0, const tiled_tile_src1 & src1,
                                               int i0, int j0, int num_k, int slab, float * buf, int buf_stride, int nb);
// iq4_xs: sign trick (Wmax 127 overflows act-bias)
template void tiled_run_microtile<32, false, 128, false>(const tiled_tile_src0 & src0, const tiled_tile_src1 & src1,
                                                  int i0, int j0, int num_k, int slab, float * buf, int buf_stride, int nb);
// iq2_xxs, iq3_xxs, iq3_s, iq1_s: act-bias (Wmax <= 62)
template void tiled_run_microtile<32, false, 128, true>(const tiled_tile_src0 & src0, const tiled_tile_src1 & src1,
                                                  int i0, int j0, int num_k, int slab, float * buf, int buf_stride, int nb);
// iq2_xs, iq2_s, iq1_m: act-bias
template void tiled_run_microtile<16, false, 128, true>(const tiled_tile_src0 & src0, const tiled_tile_src1 & src1,
                                                  int i0, int j0, int num_k, int slab, float * buf, int buf_stride, int nb);
// q6_K: act-bias (Wmax 32)
template void tiled_run_microtile<16, false, 32, true>(const tiled_tile_src0 & src0, const tiled_tile_src1 & src1,
                                                 int i0, int j0, int num_k, int slab, float * buf, int buf_stride, int nb);
// q3_K: act-bias (Wmax 4)
template void tiled_run_microtile<16, false, 4, true>(const tiled_tile_src0 & src0, const tiled_tile_src1 & src1,
                                                int i0, int j0, int num_k, int slab, float * buf, int buf_stride, int nb);
// q2_K: BIAS = 0
template void tiled_run_microtile<16, true, 0, false>(const tiled_tile_src0 & src0, const tiled_tile_src1 & src1,
                                               int i0, int j0, int num_k, int slab, float * buf, int buf_stride, int nb);
// q8_0: per-32-block fp16 scale (fp-scale path), codes biased by 128 with BIAS=128
template void tiled_run_microtile<32, false, 128, false, true>(const tiled_tile_src0 & src0, const tiled_tile_src1 & src1,
                                                       int i0, int j0, int num_k, int slab, float * buf, int buf_stride, int nb);
// q2_0: per-64-block fp16 scale (fp-scale path), exact int codes with BIAS=1
template void tiled_run_microtile<64, false, 1, false, true>(const tiled_tile_src0 & src0, const tiled_tile_src1 & src1,
                                                      int i0, int j0, int num_k, int slab, float * buf, int buf_stride, int nb);
#if defined(__AVX512VNNI__) || defined(__AVXVNNI__)
// nvfp4: per-16-block UE4M3 scale (fp-scale path), 4-bit codes with BIAS=128
template void tiled_run_microtile<16, false, 128, false, true>(const tiled_tile_src0 & src0, const tiled_tile_src1 & src1,
                                                       int i0, int j0, int num_k, int slab, float * buf, int buf_stride, int nb);
#endif


#define MIN(a, b) ((a) < (b) ? (a) : (b))

// block_q8_K in 4-byte words, for the int32 gather indices
static_assert(sizeof(block_q8_K) == 292 && offsetof(block_q8_K, qs) == 4,
              "block_q8_K layout changed, fix the src1 repack");

// VNNI: interleave the natural [row][k] codes in-place into the group-local
// [kg%16][kg/16][row][4] layout. base points at row 0 (row r at base + r*row_stride);
// n_tiles 16x16 int32 tiles are transposed to the right (tile t occupies bytes
// [t*64, t*64+64) per row). Each 16-row group is self-contained in row_stride*16 bytes.
#if defined(__AVX512VNNI__) && defined(__AVX512VL__) && defined(__AVX512DQ__)
void tiled_repack_src1(tiled_tile_src1 * src1, int row0, int num_k, bool bias) {
    GGML_UNUSED(bias);
    const int n_tiles = num_k * (TILED_TILE_K / (TILED_MICRO * 4));
    const int row_stride = num_k * TILED_TILE_K;
    uint8_t * base = (uint8_t *) src1->q + row0 * row_stride;
    for (int t = 0; t < n_tiles; t++) {
        uint8_t * cbase = base + t * (TILED_MICRO * 4);
        __m512i v[16];
        for (int r = 0; r < 16; r++) {
            v[r] = _mm512_load_si512((const __m512i *) (cbase + r * row_stride));
        }

        // 16x16 int32 transpose, 4 butterfly phases
        // Phase 1: 1-element interleave, pairs (0,1), (2,3), ..., (14,15)
        {
            const __m512i idx_a = _mm512_setr_epi32(0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
            const __m512i idx_b = _mm512_setr_epi32(8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31);
            for (int i = 0; i < 16; i += 2) {
                __m512i a = v[i], b = v[i+1];
                v[i]   = _mm512_permutex2var_epi32(a, idx_a, b);
                v[i+1] = _mm512_permutex2var_epi32(a, idx_b, b);
            }
        }
        // Phase 2: 2-element interleave, pairs (0,2), (1,3), (4,6), (5,7), ...
        {
            const __m512i idx_a = _mm512_setr_epi32(0, 1, 16, 17, 4, 5, 20, 21, 8, 9, 24, 25, 12, 13, 28, 29);
            const __m512i idx_b = _mm512_setr_epi32(2, 3, 18, 19, 6, 7, 22, 23, 10, 11, 26, 27, 14, 15, 30, 31);
            for (int i = 0; i < 16; i += 4) {
                __m512i a = v[i],   b = v[i+2];
                v[i]   = _mm512_permutex2var_epi32(a, idx_a, b);
                v[i+2] = _mm512_permutex2var_epi32(a, idx_b, b);
                a = v[i+1], b = v[i+3];
                v[i+1] = _mm512_permutex2var_epi32(a, idx_a, b);
                v[i+3] = _mm512_permutex2var_epi32(a, idx_b, b);
            }
        }
        // Phase 3: 4-element interleave, pairs (0,4), (1,5), ..., (7,11), (8,12), ...
        {
            const __m512i idx_a = _mm512_setr_epi32(0, 1, 2, 3, 16, 17, 18, 19, 4, 5, 6, 7, 20, 21, 22, 23);
            const __m512i idx_b = _mm512_setr_epi32(8, 9, 10, 11, 24, 25, 26, 27, 12, 13, 14, 15, 28, 29, 30, 31);
            for (int i = 0; i < 16; i += 8) {
                for (int j = 0; j < 4; j++) {
                    __m512i a = v[i+j], b = v[i+4+j];
                    v[i+j]   = _mm512_permutex2var_epi32(a, idx_a, b);
                    v[i+4+j] = _mm512_permutex2var_epi32(a, idx_b, b);
                }
            }
        }
        // Phase 4: 8-element interleave, pairs (0,8), (1,9), ..., (7,15)
        {
            const __m512i idx_a = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23);
            const __m512i idx_b = _mm512_setr_epi32(8, 9, 10, 11, 12, 13, 14, 15, 24, 25, 26, 27, 28, 29, 30, 31);
            for (int i = 0; i < 8; i++) {
                __m512i a = v[i], b = v[i+8];
                v[i]   = _mm512_permutex2var_epi32(a, idx_a, b);
                v[i+8] = _mm512_permutex2var_epi32(a, idx_b, b);
            }
        }

        // store: v[g] holds 16 int32s for k-group col_order[g], rows 0..15
        static const int col_order[16] = {0, 8, 1, 9, 4, 12, 5, 13, 2, 10, 3, 11, 6, 14, 7, 15};
        for (int g = 0; g < 16; g++) {
            _mm512_store_si512((void *) (cbase + col_order[g] * row_stride), v[g]);
        }
    }
}
#elif defined(__AVXVNNI__) && defined(__AVX2__)
// 8x8 int32 transpose in place: r[0..7] in, columns out
static inline void tiled_transpose8x8_epi32(__m256i r[8]) {
    __m256i t[8];
    t[0] = _mm256_unpacklo_epi32(r[0], r[1]);
    t[1] = _mm256_unpackhi_epi32(r[0], r[1]);
    t[2] = _mm256_unpacklo_epi32(r[2], r[3]);
    t[3] = _mm256_unpackhi_epi32(r[2], r[3]);
    t[4] = _mm256_unpacklo_epi32(r[4], r[5]);
    t[5] = _mm256_unpackhi_epi32(r[4], r[5]);
    t[6] = _mm256_unpacklo_epi32(r[6], r[7]);
    t[7] = _mm256_unpackhi_epi32(r[6], r[7]);

    r[0] = _mm256_unpacklo_epi64(t[0], t[2]);
    r[1] = _mm256_unpackhi_epi64(t[0], t[2]);
    r[2] = _mm256_unpacklo_epi64(t[1], t[3]);
    r[3] = _mm256_unpackhi_epi64(t[1], t[3]);
    r[4] = _mm256_unpacklo_epi64(t[4], t[6]);
    r[5] = _mm256_unpackhi_epi64(t[4], t[6]);
    r[6] = _mm256_unpacklo_epi64(t[5], t[7]);
    r[7] = _mm256_unpackhi_epi64(t[5], t[7]);

    t[0] = _mm256_permute2x128_si256(r[0], r[4], 0x20);
    t[1] = _mm256_permute2x128_si256(r[1], r[5], 0x20);
    t[2] = _mm256_permute2x128_si256(r[2], r[6], 0x20);
    t[3] = _mm256_permute2x128_si256(r[3], r[7], 0x20);
    t[4] = _mm256_permute2x128_si256(r[0], r[4], 0x31);
    t[5] = _mm256_permute2x128_si256(r[1], r[5], 0x31);
    t[6] = _mm256_permute2x128_si256(r[2], r[6], 0x31);
    t[7] = _mm256_permute2x128_si256(r[3], r[7], 0x31);

    for (int i = 0; i < 8; i++) {
        r[i] = t[i];
    }
}

// AVX-VNNI (256-bit): same [kg%16][kg/16][row][4] interleave as the AVX512 path, so the 256-bit
// microkernel reads the low/high 32 bytes of each 64-byte group. Four 8x8 int32 transposes per
// 16x16 tile, two rows per register. The off-diagonal quadrants swap places, so the tile is read
// through a copy.
void tiled_repack_src1(tiled_tile_src1 * src1, int row0, int num_k, bool bias) {
    GGML_UNUSED(bias);
    const int n_tiles = num_k * (TILED_TILE_K / (TILED_MICRO * 4));
    const int row_stride = num_k * TILED_TILE_K;
    uint8_t * base = (uint8_t *) src1->q + row0 * row_stride;
    for (int t = 0; t < n_tiles; t++) {
        uint8_t * cbase = base + t * (TILED_MICRO * 4);
        alignas(32) uint8_t src[TILED_MICRO][TILED_MICRO * 4];
        for (int r = 0; r < TILED_MICRO; r++) {
            memcpy(src[r], cbase + r * row_stride, TILED_MICRO * 4);
        }
        // the tile is 16 rows x 64B; quadrants are (row half, kg half)
        for (int rh = 0; rh < 2; rh++) {
            for (int kh = 0; kh < 2; kh++) {
                __m256i r[8];
                for (int i = 0; i < 8; i++) {
                    r[i] = _mm256_load_si256((const __m256i *) (src[8 * rh + i] + kh * 32));
                }
                tiled_transpose8x8_epi32(r);
                for (int i = 0; i < 8; i++) {
                    _mm256_storeu_si256((__m256i *) (cbase + (8 * kh + i) * row_stride + rh * 32), r[i]);
                }
            }
        }
    }
}
#elif defined(__AVX2__)
// act-bias: pre-bias the activation in place (+128) so the MAC's maddubs(q1b, w) sees unsigned bytes;
// no transpose on AVX2 (natural layout). 16 rows x n_tiles*64 bytes, row r at base + r*row_stride
void tiled_repack_src1(tiled_tile_src1 * src1, int row0, int num_k, bool bias) {
    if (!bias) {
        return;
    }
    const int row_stride = num_k * TILED_TILE_K;
    uint8_t * base = (uint8_t *) src1->q + row0 * row_stride;
    const int nbytes = row_stride; // full row width
    const __m256i b128 = _mm256_set1_epi8((int8_t) 0x80);
    for (int r = 0; r < TILED_MICRO; r++) {
        uint8_t * row = base + r * row_stride;
        for (int off = 0; off < nbytes; off += 32) {
            const __m256i v = _mm256_loadu_si256((const __m256i *) (row + off));
            _mm256_storeu_si256((__m256i *) (row + off), _mm256_xor_si256(v, b128));
        }
    }
}
#else
void tiled_repack_src1(tiled_tile_src1 * src1, int row0, int num_k, bool bias) {
    GGML_UNUSED(src1); GGML_UNUSED(row0); GGML_UNUSED(num_k); GGML_UNUSED(bias);
}
#endif

void tiled_repack_src1_bias(tiled_tile_src1 * src1, int row0, int num_k, bool actbias,
                            int subblk, int bias_val, bool fpscale) {
    tiled_repack_src1(src1, row0, num_k, actbias);

    // the narrow path keeps several slabs in one row, its bsums layout is not the standard one
    if (num_k != 1 || bias_val == 0 || subblk <= 0) {
        return;
    }

    const int ns = subblk / 16;
    const int nh = fpscale && subblk >= 32 ? subblk / 32 : 1;
    const int nb = TILED_TILE_K / subblk;
    const int ns_h = ns / nh;

    for (int s = 0; s < nb; ++s) {
        for (int h = 0; h < nh; ++h) {
            const int g = s * nh + h;
            for (int r = 0; r < TILED_MICRO; ++r) {
                int32_t sum = 0;
                for (int u = 0; u < ns_h; ++u) {
                    sum += src1->bsums[(s * ns + h * ns_h + u) * TILED_TILE_ROWS + row0 + r];
                }
                src1->bias[g * TILED_TILE_ROWS + row0 + r] = bias_val * sum;
            }
        }
    }
}

#if defined(__AVX2__)
// sum 32 unsigned bytes to int32 (via maddubs -> int16 pairs -> hsum)
static int32_t tiled_byte_sum_32(const uint8_t * p) {
    const __m256i dot = _mm256_maddubs_epi16(_mm256_loadu_si256((const __m256i *) p), _mm256_set1_epi8(1));
    const __m256i sum = _mm256_madd_epi16(_mm256_set1_epi16(1), dot); // 8 int32
    // reduce 8 lanes: lo+hi -> 4 lanes, hadd -> 2, hadd -> 1 (a single hadd pair only folds 4 lanes)
    const __m128i t = _mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1));
    const __m128i h = _mm_hadd_epi32(t, t);
    return _mm_cvtsi128_si32(_mm_hadd_epi32(h, h));
}
// sum 16 unsigned bytes to int32
static int32_t tiled_byte_sum_16(const uint8_t * p) {
    const __m128i dot = _mm_maddubs_epi16(_mm_loadu_si128((const __m128i *) p), _mm_set1_epi8(1));
    const __m128i sum = _mm_madd_epi16(_mm_set1_epi16(1), dot); // 4 int32
    const __m128i h = _mm_hadd_epi32(sum, sum);
    return _mm_cvtsi128_si32(_mm_hadd_epi32(h, h));
}
#endif

// act-bias: precompute the per-weight-row correction corr = 128*sum_s scales[s]*w_bsum[s] where
// w_bsum[s] = sum of the debiased weight bytes in subblock s. Stored in mins[r][0] (unused for
// HAS_MIN = false, which is exactly the act-bias case). Reused across all act bands and weight groups.
// No-op off AVX2 (the act-bias MAC is AVX2-only) and when corr is false (iq4_xs / BIAS = 0).
template <int SUBBLK>
void tiled_repack_src0(tiled_tile_src0 * tile, int n_rows, int num_k, int BIAS, bool corr) {
#if defined(__AVX2__)
    if (!corr) {
        return;
    }
    constexpr int NB = TILED_TILE_K / SUBBLK;
    const int nb_stride = NB * num_k;
    for (int slab = 0; slab < num_k; slab++) {
        for (int r = 0; r < n_rows; r++) {
            const uint8_t * q = &tile->q[r * (num_k * TILED_TILE_K) + slab * TILED_TILE_K];
            const int32_t * scales = &tile->scales[r * nb_stride + slab * NB];
            int32_t corr_val = 0;
            for (int s = 0; s < NB; s++) {
                const int32_t qsum = (SUBBLK == 32) ? tiled_byte_sum_32(&q[s * SUBBLK]) : tiled_byte_sum_16(&q[s * SUBBLK]);
                corr_val += 128 * scales[s] * (qsum - SUBBLK * BIAS);
            }
            tile->mins[r * nb_stride + slab * NB] = corr_val;
        }
    }
#else
    GGML_UNUSED(tile); GGML_UNUSED(n_rows); GGML_UNUSED(num_k); GGML_UNUSED(BIAS); GGML_UNUSED(corr);
#endif
}

template void tiled_repack_src0<16>(tiled_tile_src0 * tile, int n_rows, int num_k, int BIAS, bool corr);
template void tiled_repack_src0<32>(tiled_tile_src0 * tile, int n_rows, int num_k, int BIAS, bool corr);
template void tiled_repack_src0<64>(tiled_tile_src0 * tile, int n_rows, int num_k, int BIAS, bool corr);


