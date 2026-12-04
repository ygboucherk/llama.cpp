#include "tiled.h"
#include "tiled-kernel.h"

#include "ggml-cpu-impl.h"
#include "simd-mappings.h"
#include "ggml-cpu.h"
#include "ggml.h"
#include "vec.h"

// kvalues table (impl section) for the iq4_xs unpack
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"

#include <cassert>
#include <cstdlib>
#include <cstring>

#include <fstream>
#include <mutex>
#include <set>
#include <string>
#include <type_traits>

#if defined(__SSE__)
#include <xmmintrin.h>
#endif

#if defined(__linux__)
#include <unistd.h>
#endif

#define UNUSED GGML_UNUSED

// Per-thread speed weights for the MUL_MAT_ID row split. The weighted path gives
// each thread one contiguous row range, so on a hybrid CPU the range sizes must
// follow the core speed or the slow cores set the pace for every expert.
#if defined(__linux__)
struct tiled_cpu_topology {
    int    n_cpu      = 0;
    int    n_physical = 0;
    int8_t sibling[GGML_MAX_N_THREADS] = {};
};

// thread_siblings_list is "a", "a-b" or "a,b,..."; return the first CPU other than cpu
static int tiled_parse_sibling(const std::string & line, int cpu) {
    size_t i = 0;
    while (i < line.size()) {
        while (i < line.size() && (line[i] < '0' || line[i] > '9')) {
            i++;
        }
        if (i >= line.size()) {
            break;
        }
        int v = 0;
        while (i < line.size() && line[i] >= '0' && line[i] <= '9') {
            v = v * 10 + (line[i] - '0');
            i++;
        }
        if (v != cpu) {
            return v;
        }
    }
    return -1;
}

static const tiled_cpu_topology & tiled_topology(void) {
    static tiled_cpu_topology topo;
    static std::once_flag flag;
    std::call_once(flag, []() {
        topo.n_cpu = (int) sysconf(_SC_NPROCESSORS_ONLN);
        if (topo.n_cpu > GGML_MAX_N_THREADS) {
            topo.n_cpu = GGML_MAX_N_THREADS;
        }
        std::set<std::string> siblings;
        for (int cpu = 0; cpu < topo.n_cpu; cpu++) {
            std::ifstream f("/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/thread_siblings_list");
            std::string line;
            if (!std::getline(f, line)) {
                continue;
            }
            topo.sibling[cpu] = (int8_t) tiled_parse_sibling(line, cpu);
            siblings.insert(line);
        }
        topo.n_physical = (int) siblings.size();
    });
    return topo;
}
#endif

struct tiled_weight_params {
    float p;
    float e;
    float smt;
};

static const tiled_weight_params & tiled_weights(void) {
    static tiled_weight_params w;
    static std::once_flag flag;
    std::call_once(flag, []() {
        const char * env_p   = getenv("GGML_TILED_P_WEIGHT");
        const char * env_e   = getenv("GGML_TILED_E_WEIGHT");
        const char * env_smt = getenv("GGML_TILED_SMT_WEIGHT");
        w.p   = env_p   ? (float) atof(env_p)   : 1.0f;
        w.e   = env_e   ? (float) atof(env_e)   : 0.5f;
        w.smt = env_smt ? (float) atof(env_smt) : 0.65f;
    });
    return w;
}

float ggml_tiled_thread_weight(int core_type, bool smt) {
#if defined(__linux__)
    if (core_type == 0x20) { // E-core
        return tiled_weights().e;
    }
    if (core_type == 0x40) { // P-core
        if (smt) {
            return tiled_weights().smt;
        }
    }
#else
    UNUSED(core_type);
    UNUSED(smt);
#endif
    return tiled_weights().p;
}

int ggml_tiled_cpu_sibling(int cpu) {
#if defined(__linux__)
    const tiled_cpu_topology & topo = tiled_topology();
    if (cpu < 0 || cpu >= topo.n_cpu) {
        return -1;
    }
    return topo.sibling[cpu];
#else
    UNUSED(cpu);
    return -1;
#endif
}

int ggml_tiled_cpu_n_physical(void) {
#if defined(__linux__)
    return tiled_topology().n_physical;
#else
    return 0;
#endif
}

// equal windows with the dynamic queue are the default; set GGML_TILED_MMID_WEIGHTED=1 for fixed ranges.
// GGML_TILED_MMID_GROUP also selects the equal-window path.
static bool tiled_mmid_weighted_enabled(void) {
    static const bool enabled = []() {
        if (getenv("GGML_TILED_MMID_GROUP") != NULL) {
            return false;
        }
        const char * env = getenv("GGML_TILED_MMID_WEIGHTED");
        return env != NULL && atoi(env) != 0;
    }();
    return enabled;
}

// unpack routines for various quant types src0
static void tiled_unpack_src0(const block_q4_K * rows, int64_t row_stride, int n_rows, tiled_tile_src0 * tile, int num_k) {
    GGML_ASSERT(n_rows <= TILED_TILE_ROWS);
    constexpr int NB = 8; // 32-wide subblocks
    // 12-byte packed scale/min decode, same extraction as the reference kernels
    static const uint32_t kmask1 = 0x3f3f3f3f;
    static const uint32_t kmask2 = 0x0f0f0f0f;
    static const uint32_t kmask3 = 0x03030303;

    const int qk_stride = num_k * TILED_TILE_K;
    const int nb_stride = NB * num_k;
    for (int slab = 0; slab < num_k; slab++) {
        for (int r = 0; r < n_rows; r++) {
            const int d_off = slab * TILED_MICRO + r;
            const int q_off = r * qk_stride + slab * TILED_TILE_K;
            const int s_off = r * nb_stride + slab * NB;
            const block_q4_K & x = rows[r * row_stride + slab];

            tile->d[d_off]    = GGML_CPU_FP16_TO_FP32(x.data.data.d);
            tile->dmin[d_off] = GGML_CPU_FP16_TO_FP32(x.data.data.dmin);

            uint32_t utmp[4];
            memcpy(utmp, x.scales, 12);
            utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
            const uint32_t uaux = utmp[1] & kmask1;
            utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
            utmp[2] = uaux;
            utmp[0] &= kmask1;

            const uint8_t * scales = (const uint8_t *) &utmp[0];
            const uint8_t * mins = (const uint8_t *) &utmp[2];
            for (int s = 0; s < NB; s++) {
                tile->scales[s_off + s] = (int32_t) scales[s];
                tile->mins[s_off + s] = (int32_t) mins[s];
            }

            // extract the 4-bit codes (low 4 + high 4), same extraction as the reference kernels
            uint8_t * q = &tile->q[q_off];
            tiled_unpk_nib4(x.qs + 0,  q + 0,   q + 32);
            tiled_unpk_nib4(x.qs + 32, q + 64,  q + 96);
            tiled_unpk_nib4(x.qs + 64, q + 128, q + 160);
            tiled_unpk_nib4(x.qs + 96, q + 192, q + 224);
        }
    }
}

static void tiled_unpack_src0(const block_q5_K * rows, int64_t row_stride, int n_rows, tiled_tile_src0 * tile, int num_k) {
    GGML_ASSERT(n_rows <= TILED_TILE_ROWS);
    constexpr int NB = 8; // 32-wide subblocks
    // 12-byte packed scale/min decode, same extraction as the reference kernels
    static const uint32_t kmask1 = 0x3f3f3f3f;
    static const uint32_t kmask2 = 0x0f0f0f0f;
    static const uint32_t kmask3 = 0x03030303;

    const int qk_stride = num_k * TILED_TILE_K;
    const int nb_stride = NB * num_k;
    for (int slab = 0; slab < num_k; slab++) {
        for (int r = 0; r < n_rows; r++) {
            const int d_off = slab * TILED_MICRO + r;
            const int q_off = r * qk_stride + slab * TILED_TILE_K;
            const int s_off = r * nb_stride + slab * NB;
            const block_q5_K & x = rows[r * row_stride + slab];

            tile->d[d_off]    = GGML_CPU_FP16_TO_FP32(x.data.data.d);
            tile->dmin[d_off] = GGML_CPU_FP16_TO_FP32(x.data.data.dmin);

            uint32_t utmp[4];
            memcpy(utmp, x.scales, 12);
            utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
            const uint32_t uaux = utmp[1] & kmask1;
            utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
            utmp[2] = uaux;
            utmp[0] &= kmask1;

            const uint8_t * scales = (const uint8_t *) &utmp[0];
            const uint8_t * mins = (const uint8_t *) &utmp[2];
            for (int s = 0; s < NB; s++) {
                tile->scales[s_off + s] = (int32_t) scales[s];
                tile->mins[s_off + s] = (int32_t) mins[s];
            }

            // extract the 5-bit codes (4 low bits + 1 high bit), same as the generic kernels:
            // 64-element chunk j uses qh bits 2j (low 32) and 2j+1 (high 32); OR adds the 5th bit
            // (no overlap with the 4-bit codes, identical to the reference ADD)
            uint8_t * q = &tile->q[q_off];
            tiled_unpk_nib4(x.qs + 0,  q + 0,   q + 32);
            tiled_unpk_nib4(x.qs + 32, q + 64,  q + 96);
            tiled_unpk_nib4(x.qs + 64, q + 128, q + 160);
            tiled_unpk_nib4(x.qs + 96, q + 192, q + 224);
            tiled_unpk_or<0, 4, 1>(q + 0,   x.qh);
            tiled_unpk_or<1, 4, 1>(q + 32,  x.qh);
            tiled_unpk_or<2, 4, 1>(q + 64,  x.qh);
            tiled_unpk_or<3, 4, 1>(q + 96,  x.qh);
            tiled_unpk_or<4, 4, 1>(q + 128, x.qh);
            tiled_unpk_or<5, 4, 1>(q + 160, x.qh);
            tiled_unpk_or<6, 4, 1>(q + 192, x.qh);
            tiled_unpk_or<7, 4, 1>(q + 224, x.qh);
        }
    }
}

static void tiled_unpack_src0(const block_q6_K * rows, int64_t row_stride, int n_rows, tiled_tile_src0 * tile, int num_k) {
    GGML_ASSERT(n_rows <= TILED_TILE_ROWS);
    constexpr int NB = 16; // 16-wide subblocks
    const int qk_stride = num_k * TILED_TILE_K;
    const int nb_stride = NB * num_k;
    for (int slab = 0; slab < num_k; slab++) {
        for (int r = 0; r < n_rows; r++) {
            const int d_off = slab * TILED_MICRO + r;
            const int q_off = r * qk_stride + slab * TILED_TILE_K;
            const int s_off = r * nb_stride + slab * NB;
            const block_q6_K & x = rows[r * row_stride + slab];
            tile->d[d_off] = GGML_CPU_FP16_TO_FP32(x.d);

            // 6-bit code = 4 low bits (ql) | 2 high bits (qh); see ggml_vec_dot_q6_K_q8_K_generic
            // per half the lanes are [ql lo(0:32)] [ql lo(32:64)] [ql hi(0:32)] [ql hi(32:64)]
            uint8_t * q = &tile->q[q_off];
            for (int half = 0; half < 2; half++) {
                uint8_t * out = q + 128 * half;
                tiled_unpk_nib4(x.ql + 64 * half + 0,  out + 0,  out + 64);
                tiled_unpk_nib4(x.ql + 64 * half + 32, out + 32, out + 96);
                tiled_unpk_or<0, 4, 3>(out + 0,  x.qh + 32 * half);
                tiled_unpk_or<2, 4, 3>(out + 32, x.qh + 32 * half);
                tiled_unpk_or<4, 4, 3>(out + 64, x.qh + 32 * half);
                tiled_unpk_or<6, 4, 3>(out + 96, x.qh + 32 * half);
            }
            // scale is a plain int8 per 16-element subblock (16 per 256-K)
            for (int s = 0; s < NB; s++) { tile->scales[s_off + s] = (int32_t) (int8_t) x.scales[s]; }
        }
    }
}

static void tiled_unpack_src0(const block_q3_K * rows, int64_t row_stride, int n_rows, tiled_tile_src0 * tile, int num_k) {
    GGML_ASSERT(n_rows <= TILED_TILE_ROWS);
    constexpr int NB = 16; // 16-wide subblocks
    const int qk_stride = num_k * TILED_TILE_K;
    const int nb_stride = NB * num_k;
    for (int slab = 0; slab < num_k; slab++) {
        for (int r = 0; r < n_rows; r++) {
            const int d_off = slab * TILED_MICRO + r;
            const int q_off = r * qk_stride + slab * TILED_TILE_K;
            const int s_off = r * nb_stride + slab * NB;
            const block_q3_K & x = rows[r * row_stride + slab];
            tile->d[d_off] = GGML_CPU_FP16_TO_FP32(x.d);

            // 3-bit code = 2 low bits (qs) | (1 high bit from hmask << 2)
            // element e (0..255): half=e>>7, el=e&127, group=el>>5, l=el&31
            //   low2 = (qs[half*32 + l] >> 2*group) & 3
            //   high = (hmask[l] >> (half*4 + group)) & 1
            // see ggml_vec_dot_q3_K_q8_K_generic
            uint8_t * q = &tile->q[q_off];
            const uint8_t * s0 = x.qs;
            const uint8_t * s1 = x.qs + 32;
            uint8_t * o0 = q;
            uint8_t * o1 = q + 128;
            tiled_unpk_2bit<0>(s0, o0);      tiled_unpk_or<0, 2, 1>(o0,      x.hmask);
            tiled_unpk_2bit<2>(s0, o0 + 32); tiled_unpk_or<1, 2, 1>(o0 + 32, x.hmask);
            tiled_unpk_2bit<4>(s0, o0 + 64); tiled_unpk_or<2, 2, 1>(o0 + 64, x.hmask);
            tiled_unpk_2bit<6>(s0, o0 + 96); tiled_unpk_or<3, 2, 1>(o0 + 96, x.hmask);
            tiled_unpk_2bit<0>(s1, o1);      tiled_unpk_or<4, 2, 1>(o1,      x.hmask);
            tiled_unpk_2bit<2>(s1, o1 + 32); tiled_unpk_or<5, 2, 1>(o1 + 32, x.hmask);
            tiled_unpk_2bit<4>(s1, o1 + 64); tiled_unpk_or<6, 2, 1>(o1 + 64, x.hmask);
            tiled_unpk_2bit<6>(s1, o1 + 96); tiled_unpk_or<7, 2, 1>(o1 + 96, x.hmask);
            // 6-bit scale decode (same kmask trick as the reference), stored as (scales - 32)
            static const uint32_t kmask1 = 0x03030303;
            static const uint32_t kmask2 = 0x0f0f0f0f;
            uint32_t auxs[4];
            memcpy(auxs, x.scales, 12);
            const uint32_t tmp = auxs[2];
            auxs[2] = ((auxs[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
            auxs[3] = ((auxs[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
            auxs[0] = (auxs[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
            auxs[1] = (auxs[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
            const int8_t * scales = (const int8_t *) &auxs[0];
            for (int s = 0; s < NB; s++) { tile->scales[s_off + s] = (int32_t) scales[s] - 32; }
        }
    }
}

static void tiled_unpack_src0(const block_q2_K * rows, int64_t row_stride, int n_rows, tiled_tile_src0 * tile, int num_k) {
    GGML_ASSERT(n_rows <= TILED_TILE_ROWS);
    constexpr int NB = 16; // 16-wide subblocks
    const int qk_stride = num_k * TILED_TILE_K;
    const int nb_stride = NB * num_k;
    for (int slab = 0; slab < num_k; slab++) {
        for (int r = 0; r < n_rows; r++) {
            const int d_off = slab * TILED_MICRO + r;
            const int q_off = r * qk_stride + slab * TILED_TILE_K;
            const int s_off = r * nb_stride + slab * NB;
            const block_q2_K & x = rows[r * row_stride + slab];
            tile->d[d_off]    = GGML_CPU_FP16_TO_FP32(x.data.data.d);
            tile->dmin[d_off] = GGML_CPU_FP16_TO_FP32(x.data.data.dmin);

            // 2-bit code: element e -> half=e>>7, el=e&127
            //   byte = half*32 + (el & 31), shift = 2*(el >> 5)
            // see ggml_vec_dot_q2_K_q8_K_generic
            uint8_t * q = &tile->q[q_off];
            for (int half = 0; half < 2; half++) {
                const uint8_t * s = x.qs + 32 * half;
                uint8_t * out = q + 128 * half;
                tiled_unpk_2bit<0>(s, out + 0);
                tiled_unpk_2bit<2>(s, out + 32);
                tiled_unpk_2bit<4>(s, out + 64);
                tiled_unpk_2bit<6>(s, out + 96);
            }
            // scale/min packed in one byte per 16-element subblock: low 4 bits = scale, high 4 = min
            for (int s = 0; s < NB; s++) {
                tile->scales[s_off + s] = (int32_t) (x.scales[s] & 0xF);
                tile->mins[s_off + s] = (int32_t) (x.scales[s] >> 4);
            }
        }
    }
}

// iq4_xs: 4-bit codes through the kvalues_iq4nl LUT, 6-bit scales per 32, no min.
// LUT values are stored as kvalues + 128 so the +128 shift the kernel applies to
// the activations cancels against the bsums correction (BIAS = 128); the +128 is
// folded into the table up front so the expansion is a plain lookup
static void tiled_unpack_src0(const block_iq4_xs * rows, int64_t row_stride, int n_rows, tiled_tile_src0 * tile, int num_k) {
    GGML_ASSERT(n_rows <= TILED_TILE_ROWS);
    constexpr int NB = 8; // 32-wide subblocks

    static const uint8_t lut[16] = {
        (uint8_t) (kvalues_iq4nl[0] + 128),  (uint8_t) (kvalues_iq4nl[1] + 128),
        (uint8_t) (kvalues_iq4nl[2] + 128),  (uint8_t) (kvalues_iq4nl[3] + 128),
        (uint8_t) (kvalues_iq4nl[4] + 128),  (uint8_t) (kvalues_iq4nl[5] + 128),
        (uint8_t) (kvalues_iq4nl[6] + 128),  (uint8_t) (kvalues_iq4nl[7] + 128),
        (uint8_t) (kvalues_iq4nl[8] + 128),  (uint8_t) (kvalues_iq4nl[9] + 128),
        (uint8_t) (kvalues_iq4nl[10] + 128), (uint8_t) (kvalues_iq4nl[11] + 128),
        (uint8_t) (kvalues_iq4nl[12] + 128), (uint8_t) (kvalues_iq4nl[13] + 128),
        (uint8_t) (kvalues_iq4nl[14] + 128), (uint8_t) (kvalues_iq4nl[15] + 128),
    };

    const int qk_stride = num_k * TILED_TILE_K;
    const int nb_stride = NB * num_k;
    for (int slab = 0; slab < num_k; slab++) {
        for (int r = 0; r < n_rows; r++) {
            const int d_off = slab * TILED_MICRO + r;
            const int q_off = r * qk_stride + slab * TILED_TILE_K;
            const int s_off = r * nb_stride + slab * NB;
            const block_iq4_xs & x = rows[r * row_stride + slab];
            tile->d[d_off] = GGML_CPU_FP16_TO_FP32(x.d);

            // 6-bit scale per 32, stored as (ls - 32); same extraction as dequantize_row_iq4_xs
            for (int s = 0; s < NB; s++) {
                const int ls = ((x.scales_l[s / 2] >> 4 * (s % 2)) & 0xf) | (((x.scales_h >> 2 * s) & 3) << 4);
                tile->scales[s_off + s] = (int32_t) ls - 32;
            }

            // 4-bit codes through the LUT: low nibbles of a byte pair come first
            uint8_t * q = &tile->q[q_off];
            uint8_t lo[32], hi[32];
            for (int u = 0; u < 4; u++) {
                tiled_unpk_nib4(x.qs + 32 * u, lo, hi);
                tiled_lut8(lut, lo + 0,  q + 64 * u + 0);
                tiled_lut8(lut, hi + 0,  q + 64 * u + 16);
                tiled_lut8(lut, lo + 16, q + 64 * u + 32);
                tiled_lut8(lut, hi + 16, q + 64 * u + 48);
            }
        }
    }
}

// iq2_xxs: 2-bit grids through the iq2xxs_grid LUT, 4-bit scale per 32, no min
// codes stored as (value + 128), matching BIAS = 128
static void tiled_unpack_src0(const block_iq2_xxs * rows, int64_t row_stride, int n_rows, tiled_tile_src0 * tile, int num_k) {
    GGML_ASSERT(n_rows <= TILED_TILE_ROWS);
    constexpr int NB = 8; // 32-wide subblocks

    const int qk_stride = num_k * TILED_TILE_K;
    const int nb_stride = NB * num_k;
    for (int slab = 0; slab < num_k; slab++) {
        for (int r = 0; r < n_rows; r++) {
            const int d_off = slab * TILED_MICRO + r;
            const int q_off = r * qk_stride + slab * TILED_TILE_K;
            const int s_off = r * nb_stride + slab * NB;
            const block_iq2_xxs & x = rows[r * row_stride + slab];
            tile->d[d_off] = GGML_CPU_FP16_TO_FP32(x.d) * 0.125f;

            uint32_t aux32[2];
            const uint8_t * aux8 = (const uint8_t *) aux32;
            uint64_t g[4];
            uint8_t signs4[4];
            for (int ib32 = 0; ib32 < NB; ib32++) {
                memcpy(aux32, x.qs + 4 * ib32, 2 * sizeof(uint32_t));
                tile->scales[s_off + ib32] = (int32_t) (2 * (aux32[1] >> 28) + 1);
                for (int l = 0; l < 4; l++) {
                    g[l] = iq2xxs_grid[aux8[l]];
                    signs4[l] = ksigns_iq2xs[(aux32[1] >> (7 * l)) & 127];
                }
                tiled_unpk_sign32(g[0], g[1], g[2], g[3], signs4, &tile->q[q_off + 32 * ib32]);
            }
        }
    }
}

// iq2_xs: 2-bit grids through the iq2xs_grid LUT, 4-bit scale per 16 (two per 32), no min
// codes stored as (value + 128), matching BIAS = 128
static void tiled_unpack_src0(const block_iq2_xs * rows, int64_t row_stride, int n_rows, tiled_tile_src0 * tile, int num_k) {
    GGML_ASSERT(n_rows <= TILED_TILE_ROWS);
    constexpr int NB = 16; // 16-wide subblocks

    const int qk_stride = num_k * TILED_TILE_K;
    const int nb_stride = NB * num_k;
    for (int slab = 0; slab < num_k; slab++) {
        for (int r = 0; r < n_rows; r++) {
            const int d_off = slab * TILED_MICRO + r;
            const int q_off = r * qk_stride + slab * TILED_TILE_K;
            const int s_off = r * nb_stride + slab * NB;
            const block_iq2_xs & x = rows[r * row_stride + slab];
            tile->d[d_off] = GGML_CPU_FP16_TO_FP32(x.d) * 0.125f;

            uint64_t g[4];
            uint8_t signs4[4];
            for (int ib32 = 0; ib32 < QK_K / 32; ib32++) {
                tile->scales[s_off + 2 * ib32 + 0] = (int32_t) (2 * (x.scales[ib32] & 0xf) + 1);
                tile->scales[s_off + 2 * ib32 + 1] = (int32_t) (2 * (x.scales[ib32] >> 4) + 1);
                const uint16_t * q = x.qs + 4 * ib32;
                for (int l = 0; l < 4; l++) {
                    g[l] = iq2xs_grid[q[l] & 511];
                    signs4[l] = ksigns_iq2xs[q[l] >> 9];
                }
                tiled_unpk_sign32(g[0], g[1], g[2], g[3], signs4, &tile->q[q_off + 32 * ib32]);
            }
        }
    }
}

// iq2_s: 2-bit grids through the iq2s_grid LUT, 4-bit scale per 16 (two per 32), no min
// codes stored as (value + 128), matching BIAS = 128
static void tiled_unpack_src0(const block_iq2_s * rows, int64_t row_stride, int n_rows, tiled_tile_src0 * tile, int num_k) {
    GGML_ASSERT(n_rows <= TILED_TILE_ROWS);
    constexpr int NB = 16; // 16-wide subblocks

    const int qk_stride = num_k * TILED_TILE_K;
    const int nb_stride = NB * num_k;
    for (int slab = 0; slab < num_k; slab++) {
        for (int r = 0; r < n_rows; r++) {
            const int d_off = slab * TILED_MICRO + r;
            const int q_off = r * qk_stride + slab * TILED_TILE_K;
            const int s_off = r * nb_stride + slab * NB;
            const block_iq2_s & x = rows[r * row_stride + slab];
            tile->d[d_off] = GGML_CPU_FP16_TO_FP32(x.d) * 0.125f;

            const uint8_t * qs = x.qs;
            const uint8_t * signs = x.qs + QK_K / 8; // packed sign bytes share the qs array, same as the reference
            uint64_t g[4];
            for (int ib32 = 0; ib32 < QK_K / 32; ib32++) {
                tile->scales[s_off + 2 * ib32 + 0] = (int32_t) (2 * (x.scales[ib32] & 0xf) + 1);
                tile->scales[s_off + 2 * ib32 + 1] = (int32_t) (2 * (x.scales[ib32] >> 4) + 1);
                for (int l = 0; l < 4; l++) {
                    g[l] = iq2s_grid[qs[l] | (x.qh[ib32] << (8 - 2 * l) & 0x300)];
                }
                tiled_unpk_sign32(g[0], g[1], g[2], g[3], signs, &tile->q[q_off + 32 * ib32]);
                qs += 4;
                signs += 4;
            }
        }
    }
}

// iq3_xxs: 3-bit grids through the iq3xxs_grid LUT, 4-bit scale per 32, no min
// codes stored as (value + 128), matching BIAS = 128
static void tiled_unpack_src0(const block_iq3_xxs * rows, int64_t row_stride, int n_rows, tiled_tile_src0 * tile, int num_k) {
    GGML_ASSERT(n_rows <= TILED_TILE_ROWS);
    constexpr int NB = 8; // 32-wide subblocks

    const int qk_stride = num_k * TILED_TILE_K;
    const int nb_stride = NB * num_k;
    for (int slab = 0; slab < num_k; slab++) {
        for (int r = 0; r < n_rows; r++) {
            const int d_off = slab * TILED_MICRO + r;
            const int q_off = r * qk_stride + slab * TILED_TILE_K;
            const int s_off = r * nb_stride + slab * NB;
            const block_iq3_xxs & x = rows[r * row_stride + slab];
            tile->d[d_off] = GGML_CPU_FP16_TO_FP32(x.d) * 0.25f;

            const uint8_t * qs = x.qs;
            const uint8_t * scales_and_signs = x.qs + QK_K / 4; // 4 bytes per 32: code bits in the top nibble, signs in 7-bit chunks
            uint64_t g[4];
            uint8_t signs4[4];
            for (int ib32 = 0; ib32 < QK_K / 32; ib32++) {
                const uint32_t aux32 = *(const uint32_t *) (scales_and_signs + 4 * ib32);
                tile->scales[s_off + ib32] = (int32_t) (2 * (aux32 >> 28) + 1);
                for (int l = 0; l < 4; l++) {
                    // bytes 8*l .. 8*l+7: low entry e1 (4 values) then high entry e2 (4 values)
                    g[l] = (uint64_t) iq3xxs_grid[qs[2 * l + 1]] << 32 | iq3xxs_grid[qs[2 * l + 0]];
                    signs4[l] = ksigns_iq2xs[(aux32 >> (7 * l)) & 127];
                }
                tiled_unpk_sign32(g[0], g[1], g[2], g[3], signs4, &tile->q[q_off + 32 * ib32]);
                qs += 8;
            }
        }
    }
}

// iq3_s: 3-bit grids through the iq3s_grid LUT, 4-bit scale per 32 (two per scale byte), no min
// codes stored as (value + 128), matching BIAS = 128
static void tiled_unpack_src0(const block_iq3_s * rows, int64_t row_stride, int n_rows, tiled_tile_src0 * tile, int num_k) {
    GGML_ASSERT(n_rows <= TILED_TILE_ROWS);
    constexpr int NB = 8; // 32-wide subblocks

    const int qk_stride = num_k * TILED_TILE_K;
    const int nb_stride = NB * num_k;
    for (int slab = 0; slab < num_k; slab++) {
        for (int r = 0; r < n_rows; r++) {
            const int d_off = slab * TILED_MICRO + r;
            const int q_off = r * qk_stride + slab * TILED_TILE_K;
            const int s_off = r * nb_stride + slab * NB;
            const block_iq3_s & x = rows[r * row_stride + slab];
            tile->d[d_off] = GGML_CPU_FP16_TO_FP32(x.d);

            const uint8_t * qs = x.qs;
            const uint8_t * qh = x.qh;
            const uint8_t * signs = x.signs;
            for (int ib32 = 0; ib32 < QK_K / 32; ib32 += 2) {
                tile->scales[s_off + ib32 + 0] = (int32_t) (1 + 2 * (x.scales[ib32 / 2] & 0xf));
                tile->scales[s_off + ib32 + 1] = (int32_t) (1 + 2 * (x.scales[ib32 / 2] >> 4));
                for (int h = 0; h < 2; h++) {
                    uint64_t g[4];
                    for (int l = 0; l < 4; l++) {
                        // bytes 8*l .. 8*l+7: low entry e1 (4 values) then high entry e2 (4 values)
                        g[l] = (uint64_t) iq3s_grid[qs[2 * l + 1] | ((qh[h] << (7 - 2 * l)) & 256)] << 32
                             |  iq3s_grid[qs[2 * l + 0] | ((qh[h] << (8 - 2 * l)) & 256)];
                    }
                    tiled_unpk_sign32(g[0], g[1], g[2], g[3], signs, &tile->q[q_off + (ib32 + h) * 32]);
                    qs += 8;
                    signs += 4;
                }
                qh += 2;
            }
        }
    }
}

// iq1s_grid pre-expanded to the kernel code layout: 128 + 8 * grid value, one byte per value.
// The unpack then only needs a table load and the +-1 delta instead of a shift and pack per pair.
struct tiled_iq1s_exp_t {
    uint64_t v[NGRID_IQ1S];

    tiled_iq1s_exp_t() {
        for (int i = 0; i < NGRID_IQ1S; i++) {
            uint64_t e = 0;
            for (int b = 0; b < 8; b++) {
                const int code = 128 + 8 * (int) (int8_t) (iq1s_grid[i] >> (8 * b));
                e |= (uint64_t) (uint8_t) code << (8 * b);
            }
            v[i] = e;
        }
    }
};

static const uint64_t * tiled_iq1s_exp(void) {
    static const tiled_iq1s_exp_t table;
    return table.v;
}

// iq1_s: ternary grid (values +-1/0) scaled by 8 to leave room for the +-1 delta offset,
// the /8 folds into d; 3-bit scale per 32, no min
// codes stored as (8 * grid + delta + 128), matching BIAS = 128
static void tiled_unpack_src0(const block_iq1_s * rows, int64_t row_stride, int n_rows, tiled_tile_src0 * tile, int num_k) {
    GGML_ASSERT(n_rows <= TILED_TILE_ROWS);
    constexpr int NB = 8; // 32-wide subblocks

    const uint64_t * gridexp = tiled_iq1s_exp();

    const int qk_stride = num_k * TILED_TILE_K;
    const int nb_stride = NB * num_k;
    for (int slab = 0; slab < num_k; slab++) {
        for (int r = 0; r < n_rows; r++) {
            const int d_off = slab * TILED_MICRO + r;
            const int q_off = r * qk_stride + slab * TILED_TILE_K;
            const int s_off = r * nb_stride + slab * NB;
            const block_iq1_s & x = rows[r * row_stride + slab];
            tile->d[d_off] = GGML_CPU_FP16_TO_FP32(x.d) * 0.125f;

            const uint8_t * qs = x.qs;
            for (int ib = 0; ib < QK_K / 32; ib++) {
                const uint16_t hw = x.qh[ib];
                tile->scales[s_off + ib] = (int32_t) (2 * ((hw >> 12) & 7) + 1);
                const int8_t delta = (hw & 0x8000) ? -1 : 1;
                // the 3 high bits of each grid index land at bits 8..10 of the table index
#if defined(__BMI2__)
                const uint64_t packed = _pdep_u64(*(const uint32_t *) qs, 0x00ff00ff00ff00ffULL) |
                                        _pdep_u64(hw, 0x700070007000700ULL);
                const uint16_t * idx = (const uint16_t *) &packed;
                const int i0 = idx[0];
                const int i1 = idx[1];
                const int i2 = idx[2];
                const int i3 = idx[3];
#else
                const int i0 = qs[0] | ((hw << 8) & 0x700);
                const int i1 = qs[1] | ((hw << 5) & 0x700);
                const int i2 = qs[2] | ((hw << 2) & 0x700);
                const int i3 = qs[3] | ((hw >> 1) & 0x700);
#endif
#if defined(__AVX2__)
                // 4 grid entries fill one 256-bit register: 32 contiguous codes
                const __m256i e = _mm256_set_epi64x(gridexp[i3], gridexp[i2], gridexp[i1], gridexp[i0]);
                _mm256_storeu_si256((__m256i *) &tile->q[q_off + 32 * ib],
                                    _mm256_add_epi8(e, _mm256_set1_epi8(delta)));
#else
                const int idx[4] = { i0, i1, i2, i3 };
                for (int l = 0; l < 4; l++) {
                    const uint64_t e = gridexp[idx[l]];
                    for (int b = 0; b < 8; b++) {
                        (&tile->q[q_off + 32 * ib + 8 * l])[b] = (uint8_t) ((int) ((e >> (8 * b)) & 0xFF) + delta);
                    }
                }
#endif
                qs += 4;
            }
        }
    }
}

// iq1_m: like iq1_s but the fp16 scale is packed across the 4 scale bytes (no d field) and the
// delta offset is per 8, giving one scale per 16; 3-bit scale per 16, no min
// codes stored as (8 * grid + delta + 128), matching BIAS = 128
static void tiled_unpack_src0(const block_iq1_m * rows, int64_t row_stride, int n_rows, tiled_tile_src0 * tile, int num_k) {
    GGML_ASSERT(n_rows <= TILED_TILE_ROWS);
    constexpr int NB = 16; // 16-wide subblocks

    const int qk_stride = num_k * TILED_TILE_K;
    const int nb_stride = NB * num_k;
    for (int slab = 0; slab < num_k; slab++) {
        for (int r = 0; r < n_rows; r++) {
            const int d_off = slab * TILED_MICRO + r;
            const int q_off = r * qk_stride + slab * TILED_TILE_K;
            const int s_off = r * nb_stride + slab * NB;
            const block_iq1_m & x = rows[r * row_stride + slab];

            const uint16_t * sc = (const uint16_t *) x.scales;
            iq1m_scale_t scale;
            scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
            tile->d[d_off] = GGML_CPU_FP16_TO_FP32(scale.f16) * 0.125f;

            const uint8_t * qs = x.qs;
            const uint8_t * qh = x.qh;
            for (int ib = 0; ib < QK_K / 32; ib++) {
                const uint16_t hw = sc[ib / 2];
                const int sh = 6 * (ib % 2);
                tile->scales[s_off + 2 * ib + 0] = (int32_t) (2 * ((hw >> sh) & 7) + 1);
                tile->scales[s_off + 2 * ib + 1] = (int32_t) (2 * ((hw >> (sh + 3)) & 7) + 1);

                const uint16_t idx[4] = {
                    (uint16_t) (qs[0] | ((qh[0] << 8) & 0x700)),
                    (uint16_t) (qs[1] | ((qh[0] << 4) & 0x700)),
                    (uint16_t) (qs[2] | ((qh[1] << 8) & 0x700)),
                    (uint16_t) (qs[3] | ((qh[1] << 4) & 0x700)),
                };
                const int8_t delta[4] = {
                    (int8_t) ((qh[0] & 0x08) ? -1 : 1), (int8_t) ((qh[0] & 0x80) ? -1 : 1),
                    (int8_t) ((qh[1] & 0x08) ? -1 : 1), (int8_t) ((qh[1] & 0x80) ? -1 : 1),
                };
                for (int l = 0; l < 4; l++) {
                    const uint64_t entry = iq1s_grid[idx[l]];
                    tiled_unpk_tern8((const uint8_t *) &entry, delta[l], &tile->q[q_off + 32 * ib + 8 * l]);
                }
                qs += 4;
                qh += 2;
            }
        }
    }
}

// q2_0: 64-wide blocks, one fp16 scale per block. The scale goes to fscales (per-subblock
// float); the row d stays 1.0 (the fp-scale microkernel applies d*fscales). k_rem (0 = full
// 256) is the number of real elements in the window's last 256-slab: partial slabs zero the
// missing blocks so ragged K (e.g. down_exps with ne00 = 1152) accumulates zeros instead of
// reading across row boundaries.
static void tiled_unpack_src0(const block_q2_0 * rows, int64_t row_stride, int n_rows, tiled_tile_src0 * tile, int num_k, int k_rem = 0, int nb = 0) {
    constexpr int NB = TILED_TILE_K / QK2_0; // 4 blocks per 256-slab
    const int qk_stride = num_k * TILED_TILE_K;
    const int nb_stride = NB * num_k;
    const int n_real = (k_rem > 0 ? k_rem : TILED_TILE_K) / QK2_0; // last-slab real blocks
    for (int slab = 0; slab < num_k; slab++) {
        const int slab_real = (slab == num_k - 1) ? n_real : NB;
        // the microkernel skips the zero subblocks of a ragged last slab, do not write them
        const int nb_eff = (slab == num_k - 1 && nb > 0) ? nb : NB;
        for (int r = 0; r < n_rows; r++) {
            const int d_off = slab * TILED_MICRO + r;
            const int q_off = r * qk_stride + slab * TILED_TILE_K;
            const int s_off = r * nb_stride + slab * NB;
            tile->d[d_off] = 1.0f;
            for (int s = 0; s < nb_eff; s++) {
                uint8_t * dst = &tile->q[q_off + s * QK2_0];
                if (s < slab_real) {
                    // one 64-wide q2_0 block per subblock: 16 packed bytes -> 64 codes
                    const block_q2_0 & x = rows[r * row_stride + slab * NB + s];
#if defined(__AVX2__)
                    for (int h = 0; h < 2; h++) {
                        const __m256i v = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *) (x.qs + 8*h)));
                        const __m256i w = _mm256_or_si256(v, _mm256_slli_epi32(v, 12));
                        const __m256i w2 = _mm256_or_si256(w, _mm256_slli_epi32(w, 6));
                        _mm256_storeu_si256((__m256i *) (dst + 32*h), _mm256_and_si256(w2, _mm256_set1_epi32(0x03030303)));
                    }
#else
                    for (int k = 0; k < QK2_0; k++) {
                        dst[k] = (x.qs[k >> 2] >> (2 * (k & 3))) & 3;
                    }
#endif
                    tile->fscales[s_off + s] = GGML_CPU_FP16_TO_FP32(x.d);
                } else {
                    memset(dst, 0, QK2_0);
                    tile->fscales[s_off + s] = 0.0f;
                }
            }
        }
    }
}

// nvfp4: 4-bit E2M1 codes, four UE4M3 scales per 64-wide block, no min.
// codes stored as (kvalues_fp4 + 128), matching BIAS = 128.
static void tiled_unpack_src0(const block_nvfp4 * rows, int64_t row_stride, int n_rows, tiled_tile_src0 * tile, int num_k, int k_rem = 0, int nb = 0) {
    GGML_ASSERT(n_rows <= TILED_TILE_ROWS);
    GGML_UNUSED(nb);
    constexpr int NB  = TILED_TILE_K / QK_NVFP4;      // 4 blocks per 256-slab
    constexpr int NBS = TILED_TILE_K / QK_NVFP4_SUB;  // 16 subblocks per 256-slab
    constexpr int NSB = QK_NVFP4 / QK_NVFP4_SUB;      // 4 subblocks per block

    static const uint8_t lut[16] = {
        128, 129, 130, 131, 132, 134, 136, 140,
        128, 127, 126, 125, 124, 122, 120, 116,
    };

#if defined(__AVX2__)
    const __m128i lut128 = _mm_loadu_si128((const __m128i *) lut);
    const __m128i m4 = _mm_set1_epi8(0x0F);
#endif

    const int qk_stride = num_k * TILED_TILE_K;
    const int nb_stride = NBS * num_k;
    const int n_real = (k_rem > 0 ? k_rem : TILED_TILE_K) / QK_NVFP4;

    for (int slab = 0; slab < num_k; slab++) {
        const int slab_real = (slab == num_k - 1) ? n_real : NB;
        for (int r = 0; r < n_rows; r++) {
            const int d_off = slab * TILED_MICRO + r;
            const int q_off = r * qk_stride + slab * TILED_TILE_K;
            const int s_off = r * nb_stride + slab * NBS;
            tile->d[d_off] = 1.0f;
            for (int b = 0; b < NB; b++) {
                uint8_t * dst = &tile->q[q_off + b * QK_NVFP4];
                if (b < slab_real) {
                    const block_nvfp4 & x = rows[r * row_stride + slab * NB + b];
                    for (int s = 0; s < NSB; s++) {
                        tile->fscales[s_off + b * NSB + s] = GGML_CPU_UE4M3_TO_FP32(x.d[s]);
                        const uint8_t * qs = x.qs + s * (QK_NVFP4_SUB / 2);
#if defined(__AVX2__)
                        const __m128i v = _mm_loadl_epi64((const __m128i *) qs);
                        const __m128i lo = _mm_and_si128(v, m4);
                        const __m128i hi = _mm_and_si128(_mm_srli_epi16(v, 4), m4);
                        const __m128i out = _mm_unpacklo_epi64(_mm_shuffle_epi8(lut128, lo), _mm_shuffle_epi8(lut128, hi));
                        _mm_storeu_si128((__m128i *) (dst + s * QK_NVFP4_SUB), out);
#else
                        for (int j = 0; j < QK_NVFP4_SUB / 2; j++) {
                            dst[s * QK_NVFP4_SUB + j] = lut[qs[j] & 0x0F];
                            dst[s * QK_NVFP4_SUB + j + QK_NVFP4_SUB / 2] = lut[qs[j] >> 4];
                        }
#endif
                    }
                } else {
                    memset(dst, 128, QK_NVFP4);
                    for (int s = 0; s < NSB; s++) {
                        tile->fscales[s_off + b * NSB + s] = 0.0f;
                    }
                }
            }
        }
    }
}

// q8_0: 32-wide blocks, one fp16 scale per block. Codes are stored biased by 128 so the
// FPSCALE kernel can use the unsigned*signed bias trick; the per-block scale goes to
// fscales and the row d stays 1.0.
static void tiled_unpack_src0(const block_q8_0 * rows, int64_t row_stride, int n_rows, tiled_tile_src0 * tile, int num_k) {
    constexpr int NB = TILED_TILE_K / QK8_0; // 8 blocks per 256-slab
    const int qk_stride = num_k * TILED_TILE_K;
    const int nb_stride = NB * num_k;
    for (int slab = 0; slab < num_k; slab++) {
        for (int r = 0; r < n_rows; r++) {
            const int d_off = slab * TILED_MICRO + r;
            const int q_off = r * qk_stride + slab * TILED_TILE_K;
            const int s_off = r * nb_stride + slab * NB;
            tile->d[d_off] = 1.0f;
            for (int s = 0; s < NB; s++) {
                const block_q8_0 & x = rows[r * row_stride + slab * NB + s];
                uint8_t * dst = &tile->q[q_off + s * QK8_0];
#if defined(__AVX2__)
                const __m256i v = _mm256_loadu_si256((const __m256i *) x.qs);
                _mm256_storeu_si256((__m256i *) dst, _mm256_add_epi8(v, _mm256_set1_epi8((int8_t) 128)));
#else
                for (int k = 0; k < QK8_0; k++) { dst[k] = (uint8_t) (x.qs[k] + 128); }
#endif
                tile->fscales[s_off + s] = GGML_CPU_FP16_TO_FP32(x.d);
            }
        }
    }
}

// unpack src1 tile from q8_K rows. num_k = K-blocks per row: each row decodes num_k consecutive
// source blocks (rows[r][kblk + slab]) into the tile at row stride num_k*256, so each activation
// row is one long stream. num_k=1 is the standard single-slab path (byte-identical to before).
static void tiled_unpack_src1_q8_K(const block_q8_K * const * rows, int n_rows, tiled_tile_src1 * tile,
                                   int kblk, int num_k) {
    GGML_ASSERT(n_rows <= TILED_TILE_ROWS);
    const int n_padded = (n_rows + TILED_MICRO - 1) & ~(TILED_MICRO - 1);
    const int bs_stride = (num_k == 1) ? TILED_TILE_ROWS : TILED_MICRO;
    const int n16 = TILED_TILE_K / TILED_MICRO;
    // natural [row][k] fill, zero-pad ragged tail; codes stay natural here, the driver
    // repacks them just-in-time via tiled_repack_src1 (per 16-row band on the standard path,
    // the whole chunk on the narrow path) so each repacked region is L1-hot for its uses
    for (int slab = 0; slab < num_k; slab++) {
        const int q_off = slab * TILED_TILE_K;
        for (int r = 0; r < n_padded; r++) {
            if (r < n_rows) {
                memcpy(&tile->q[r * (num_k * TILED_TILE_K) + q_off], rows[r][kblk + slab].qs, TILED_TILE_K);
            } else {
                memset(&tile->q[r * (num_k * TILED_TILE_K) + q_off], 0, TILED_TILE_K);
            }
        }
        // d and bsums (ISA-independent)
        for (int r = 0; r < n_padded; r++) {
            if (r < n_rows) {
                const block_q8_K & x = rows[r][kblk + slab];
                for (int s = 0; s < n16; s++) { tile->bsums[(slab * n16 + s) * bs_stride + r] = (int32_t) x.bsums[s]; }
                tile->d[slab * TILED_MICRO + r] = x.d;
            } else {
                for (int s = 0; s < n16; s++) { tile->bsums[(slab * n16 + s) * bs_stride + r] = 0; }
                tile->d[slab * TILED_MICRO + r] = 0.0f;
            }
        }
    }
}

// sum 16 signed bytes to int32
#if defined(__AVX2__)
static inline int32_t tiled_sum_i8_16(const int8_t * p) {
    const __m128i v = _mm_loadu_si128((const __m128i *) p);
    const __m128i dot = _mm_maddubs_epi16(_mm_set1_epi8(1), v);
    const __m128i sum = _mm_madd_epi16(_mm_set1_epi16(1), dot);
    const __m128i h = _mm_hadd_epi32(sum, sum);
    return _mm_cvtsi128_si32(_mm_hadd_epi32(h, h));
}
#else
static inline int32_t tiled_sum_i8_16(const int8_t * p) {
    int32_t sum = 0;
    for (int k = 0; k < 16; k++) {
        sum += p[k];
    }
    return sum;
}
#endif

// unpack src1 tile from q8_0 rows. Same natural [row][k] fill as the q8_K path, but q8_0 has one
// scale per 32 elements, so the 8 scales of a 256-slab go to d32 and the per-16 code sums are
// derived here (q8_0 stores none). The FPSCALE kernels fold d32 into the weight subblock scale.
// k_rem (0 = full 256) is the number of real elements in the last slab; missing blocks are zeroed.
static void tiled_unpack_src1_q8_0(const block_q8_0 * const * rows, int n_rows, tiled_tile_src1 * tile,
                                   int kblk, int num_k, int k_rem = 0) {
    GGML_ASSERT(n_rows <= TILED_TILE_ROWS);
    GGML_ASSERT(k_rem >= 0 && k_rem <= TILED_TILE_K && k_rem % 32 == 0);
    const int n_padded = (n_rows + TILED_MICRO - 1) & ~(TILED_MICRO - 1);
    const int bs_stride = (num_k == 1) ? TILED_TILE_ROWS : TILED_MICRO;
    const int nb32 = TILED_TILE_K / 32;  // q8_0 blocks per 256-slab
    const int n16  = TILED_TILE_K / 16;  // per-16 sums per 256-slab
    for (int slab = 0; slab < num_k; slab++) {
        const int q_off = slab * TILED_TILE_K;
        const int n_real = (slab == num_k - 1 && k_rem > 0) ? k_rem / 32 : nb32;
        for (int r = 0; r < n_padded; r++) {
            int8_t * q = &tile->q[r * (num_k * TILED_TILE_K) + q_off];
            if (r >= n_rows) {
                memset(q, 0, TILED_TILE_K);
                for (int b = 0; b < nb32; b++) {
                    tile->d32[(slab * nb32 + b) * bs_stride + r] = 0.0f;
                    for (int h = 0; h < 2; h++) { tile->bsums[(slab * n16 + 2*b + h) * bs_stride + r] = 0; }
                }
                continue;
            }
            const block_q8_0 * src = rows[r] + (kblk + slab) * nb32;
            for (int b = 0; b < nb32; b++) {
                if (b < n_real) {
                    memcpy(q + b*32, src[b].qs, 32);
                    tile->d32[(slab * nb32 + b) * bs_stride + r] = GGML_CPU_FP16_TO_FP32(src[b].d);
                    tile->bsums[(slab * n16 + 2*b + 0) * bs_stride + r] = tiled_sum_i8_16(src[b].qs + 0);
                    tile->bsums[(slab * n16 + 2*b + 1) * bs_stride + r] = tiled_sum_i8_16(src[b].qs + 16);
                } else {
                    memset(q + b*32, 0, 32);
                    tile->d32[(slab * nb32 + b) * bs_stride + r] = 0.0f;
                    tile->bsums[(slab * n16 + 2*b + 0) * bs_stride + r] = 0;
                    tile->bsums[(slab * n16 + 2*b + 1) * bs_stride + r] = 0;
                }
            }
        }
        // d stays 1.0: the FPSCALE kernels take the scale from d32
        for (int r = 0; r < n_padded; r++) { tile->d[slab * TILED_MICRO + r] = 1.0f; }
    }
}

// GGML_CPU_TILED_MM: master switch, on by default. If off, we fast return false and normal vec_dot mul_mat resumes
bool ggml_tiled_matmul_enabled(void) {
    static bool enabled = true;
    static std::once_flag flag;
    std::call_once(flag, []() {
        const char * env = getenv("GGML_CPU_TILED_MM");
        enabled = env == NULL || atoi(env) != 0;
    });
    return enabled;
}

// GGML_CPU_TILED_MM_FORCE: test/bench only, take the tiled path even when unprofitable
static bool ggml_tiled_matmul_forced(void) {
    static bool forced = false;
    static std::once_flag flag;
    std::call_once(flag, []() {
        const char * env = getenv("GGML_CPU_TILED_MM_FORCE");
        forced = env != NULL && atoi(env) == 1;
    });
    return forced;
}

// hard constraints shared by the MUL_MAT and MUL_MAT_ID entries; the src0 type gate is the
// entries' type switch

#if !defined(__AVX512VNNI__) && !defined(__AVX2__) && !defined(__AVX__)
static bool ggml_tiled_supported(const struct ggml_tensor * src0,
                                 const struct ggml_tensor * src1) {
    UNUSED(src0);
    UNUSED(src1);
    return false;
}
#else
static bool ggml_tiled_supported(const struct ggml_tensor * src0,
                                 const struct ggml_tensor * src1) {
    if (!ggml_tiled_matmul_enabled()) {
        return false;
    }

    // repack-buffer weights hold a repacked layout, let that kernel handle
    if (src0->extra != NULL) {
        return false;
    }
    // Supported quant types for src0
    switch (src0->type) {
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
            break;
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q2_0:
#if defined(__AVX2__)
            break; // fp-scale path only exists on AVX2+; elsewhere fall back to vec_dot
#else
            return false;
#endif
#if defined(__AVX512VNNI__) || defined(__AVXVNNI__)
        case GGML_TYPE_NVFP4:
            break; // 16-wide fp-scale path only exists on VNNI
#endif
        default:
            return false;
    }
    // q2_0 and nvfp4 use 64-wide blocks; their unpack handles a ragged last slab
    if (src0->type == GGML_TYPE_Q2_0 || src0->type == GGML_TYPE_NVFP4) {
        if (src0->ne[0] % ggml_blck_size(src0->type) != 0) {
            return false;
        }
    } else if (src0->ne[0] % TILED_TILE_K != 0) {
        return false;
    }
    if (src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_Q8_K &&
        !(src1->type == GGML_TYPE_Q8_0 && ggml_get_type_traits_cpu(src0->type)->vec_dot_type == GGML_TYPE_Q8_0)) {
        return false;
    }

    if (src1->type == GGML_TYPE_Q8_K && !ggml_is_contiguous(src1)) {
        // We can handle noncontiguous floats because we're repacking to q8_k anyways
        return false;
    }
    return true;
}
#endif

// per-thread workspace slot size (0 when tiled is disabled or unsupported on this arch)
static size_t ggml_tiled_ws_size(void) {
    if (!ggml_tiled_matmul_enabled()) {
        return 0;
    }
    return TILED_WS_SLOT; // exact per-thread workspace, rounded up to 64B
}

size_t ggml_tiled_wdata_size(int n_tasks, struct ggml_tensor * dst) {
    if (! ggml_tiled_supported(dst->src[0], dst->src[1])) {
        return 0; // unsupported, don't allocate
    }
    if (dst->op == GGML_OP_MUL_MAT && (dst->src[0]->type == GGML_TYPE_Q2_0 || dst->src[0]->type == GGML_TYPE_NVFP4)) {
        return 0; // dense q2_0/nvfp4 still use the vec_dot path
    }
    return 64 + n_tasks * ggml_tiled_ws_size();  // 64 for alignment plus one workspace slot per thread
}


// narrow-path K chunk: how many K's worth of weights to read contiguously into long/skinny tiles
// Assumes 32kb L1 cache budget
static int ggml_tiled_narrow_k_extent(int64_t n_rows, int64_t ne00) {
    int l1 = 31 * 1024;  // fit weights in 31k to leave room for scales

    int rows = (int) n_rows;
    if (rows < TILED_MICRO) rows = TILED_MICRO;
    int ke = l1 / (TILED_MICRO + rows);
    ke &= ~(TILED_TILE_K - 1);  // floor to a multiple of 256
    const int ke_max = TILED_TILE_ROWS * TILED_TILE_K / TILED_MICRO; // buffer ceiling
    if (ke > ke_max) ke = ke_max;
    while (ke >= TILED_TILE_K && ne00 % ke != 0) {
        ke -= TILED_TILE_K;
    }
    // no exact divisor (ragged K, e.g. q2_0 down_exps with ne00 = 1152): fall back to one slab
    // per window; the last window is partial and the q2_0 unpack pads it via k_rem
    return ke < TILED_TILE_K ? TILED_TILE_K : ke;
}

// Writeback of the 256x256 window: buf is j-major (row stride buf_stride), dst is i-major (column stride dst_stride).
static void tiled_store_window(const float * buf, int n_src0, int n_src1, int buf_stride,
                               float * dst, size_t dst_stride) {
    int ri = 0;
    for (; ri + 16 <= n_src0; ri += 16) {
        int rj = 0;
        for (; rj + 8 <= n_src1; rj += 8) {
#if defined(__SSE__)
            // 16x8 transpose as four 4x4 blocks, then one 16B store per dst column
            for (int t = 0; t < 16; t += 4) {
                for (int u = 0; u < 8; u += 4) {
                    __m128 r0 = _mm_loadu_ps(&buf[(ri + t + 0) * buf_stride + rj + u]);
                    __m128 r1 = _mm_loadu_ps(&buf[(ri + t + 1) * buf_stride + rj + u]);
                    __m128 r2 = _mm_loadu_ps(&buf[(ri + t + 2) * buf_stride + rj + u]);
                    __m128 r3 = _mm_loadu_ps(&buf[(ri + t + 3) * buf_stride + rj + u]);
                    _MM_TRANSPOSE4_PS(r0, r1, r2, r3);
                    _mm_storeu_ps(&dst[(ri + t) + (size_t) (rj + u + 0) * dst_stride], r0);
                    _mm_storeu_ps(&dst[(ri + t) + (size_t) (rj + u + 1) * dst_stride], r1);
                    _mm_storeu_ps(&dst[(ri + t) + (size_t) (rj + u + 2) * dst_stride], r2);
                    _mm_storeu_ps(&dst[(ri + t) + (size_t) (rj + u + 3) * dst_stride], r3);
                }
            }
#else
            float r[16][8];
            for (int t = 0; t < 16; t++) {
                for (int u = 0; u < 8; u++) {
                    r[t][u] = buf[(ri + t) * buf_stride + rj + u];
                }
            }
            for (int u = 0; u < 8; u++) {
                for (int t = 0; t < 16; t++) {
                    dst[(ri + t) + (size_t) (rj + u) * dst_stride] = r[t][u];
                }
            }
#endif
        }
        // ragged j tail
        for (; rj < n_src1; rj++) {
            for (int t = 0; t < 16; t++) {
                dst[(ri + t) + (size_t) rj * dst_stride] = buf[(ri + t) * buf_stride + rj];
            }
        }
    }
    // ragged i tail
    for (; ri < n_src0; ri++) {
        for (int j = 0; j < n_src1; j++) {
            dst[ri + (size_t) j * dst_stride] = buf[ri * buf_stride + j];
        }
    }
}

// MUL_MAT_ID (MoE): src1 rows are gathered per output row (expert dispatch) and dst rows are
// scattered back. The expert's cne1 gathered q8_K rows are staged once per expert into
// thread-local scratch (contiguous rows, plus the [k/4][row][4] interleave on VNNI) so the
// unpack and microtile are reused unchanged from mul_mat.

// src0 rows per window; escape hatch GGML_TILED_MMID_GROUP overrides (finer = more queue tasks)
static int tiled_mmid_group_override(void) {
    static int group = -1;
    static std::once_flag flag;
    std::call_once(flag, []() {
        const char * env = getenv("GGML_TILED_MMID_GROUP");
        group = env ? atoi(env) : -1;
        if (group >= 0 && group < 16) { group = 16; }
        if (group > TILED_TILE_ROWS) { group = TILED_TILE_ROWS; }
    });
    return group;
}

// The window is unpacked per task and the activation tile is rebuilt once per window, so wider
// windows cut that rebuild; they also make each task longer. Aim for one window per thread: the
// staging of the routed activation rows is then paid once per thread instead of once per task.
static int tiled_mmid_group(int64_t ne01, int nth) {
    const int group = tiled_mmid_group_override();
    if (group > 0) {
        return group;
    }

    int64_t g = (ne01 + nth - 1) / nth;
    g = (g + TILED_MICRO - 1) & ~(int64_t)(TILED_MICRO - 1);
    g = std::min<int64_t>(std::max<int64_t>(g, 32), TILED_TILE_ROWS);

    return (int) g;
}

// like tiled_store_window, but the dst columns are not contiguous: col_ptrs[j] points at the
// start of dst column j, whose rows are contiguous (dim 0, nb0 == 4 bytes).
#if defined(__AVX2__)
static inline void tiled_transpose8_ps(const float * src, int src_stride, float * const * dst) {
    const __m256 r0 = _mm256_loadu_ps(src + 0*src_stride);
    const __m256 r1 = _mm256_loadu_ps(src + 1*src_stride);
    const __m256 r2 = _mm256_loadu_ps(src + 2*src_stride);
    const __m256 r3 = _mm256_loadu_ps(src + 3*src_stride);
    const __m256 r4 = _mm256_loadu_ps(src + 4*src_stride);
    const __m256 r5 = _mm256_loadu_ps(src + 5*src_stride);
    const __m256 r6 = _mm256_loadu_ps(src + 6*src_stride);
    const __m256 r7 = _mm256_loadu_ps(src + 7*src_stride);

    const __m256 t0 = _mm256_unpacklo_ps(r0, r1);
    const __m256 t1 = _mm256_unpackhi_ps(r0, r1);
    const __m256 t2 = _mm256_unpacklo_ps(r2, r3);
    const __m256 t3 = _mm256_unpackhi_ps(r2, r3);
    const __m256 t4 = _mm256_unpacklo_ps(r4, r5);
    const __m256 t5 = _mm256_unpackhi_ps(r4, r5);
    const __m256 t6 = _mm256_unpacklo_ps(r6, r7);
    const __m256 t7 = _mm256_unpackhi_ps(r6, r7);

    const __m256 s0 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0));
    const __m256 s1 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2));
    const __m256 s2 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0));
    const __m256 s3 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 2, 3, 2));
    const __m256 s4 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(1, 0, 1, 0));
    const __m256 s5 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(3, 2, 3, 2));
    const __m256 s6 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(1, 0, 1, 0));
    const __m256 s7 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(3, 2, 3, 2));

    _mm256_storeu_ps(dst[0], _mm256_permute2f128_ps(s0, s4, 0x20));
    _mm256_storeu_ps(dst[1], _mm256_permute2f128_ps(s1, s5, 0x20));
    _mm256_storeu_ps(dst[2], _mm256_permute2f128_ps(s2, s6, 0x20));
    _mm256_storeu_ps(dst[3], _mm256_permute2f128_ps(s3, s7, 0x20));
    _mm256_storeu_ps(dst[4], _mm256_permute2f128_ps(s0, s4, 0x31));
    _mm256_storeu_ps(dst[5], _mm256_permute2f128_ps(s1, s5, 0x31));
    _mm256_storeu_ps(dst[6], _mm256_permute2f128_ps(s2, s6, 0x31));
    _mm256_storeu_ps(dst[7], _mm256_permute2f128_ps(s3, s7, 0x31));
}
#endif

static void tiled_store_window_scatter(const float * buf, int n_src0, int n_src1, int buf_stride,
                                       float * const * col_ptrs) {
    int ri = 0;
#if defined(__AVX2__)
    for (; ri + 8 <= n_src0; ri += 8) {
        int rj = 0;
        for (; rj + 8 <= n_src1; rj += 8) {
            float * dst8[8];
            for (int k = 0; k < 8; k++) {
                dst8[k] = col_ptrs[rj + k] + ri;
            }
            tiled_transpose8_ps(&buf[ri * buf_stride + rj], buf_stride, dst8);
        }
        for (; rj < n_src1; rj++) {
            for (int t = 0; t < 8; t++) {
                col_ptrs[rj][ri + t] = buf[(ri + t) * buf_stride + rj];
            }
        }
    }
#endif
    for (; ri + 16 <= n_src0; ri += 16) {
        int rj = 0;
        for (; rj + 8 <= n_src1; rj += 8) {
#if defined(__SSE__)
            // 16x8 transpose as four 4x4 blocks, then one 16B store per dst column
            for (int t = 0; t < 16; t += 4) {
                for (int u = 0; u < 8; u += 4) {
                    __m128 r0 = _mm_loadu_ps(&buf[(ri + t + 0) * buf_stride + rj + u]);
                    __m128 r1 = _mm_loadu_ps(&buf[(ri + t + 1) * buf_stride + rj + u]);
                    __m128 r2 = _mm_loadu_ps(&buf[(ri + t + 2) * buf_stride + rj + u]);
                    __m128 r3 = _mm_loadu_ps(&buf[(ri + t + 3) * buf_stride + rj + u]);
                    _MM_TRANSPOSE4_PS(r0, r1, r2, r3);
                    _mm_storeu_ps(&col_ptrs[rj + u + 0][ri + t], r0);
                    _mm_storeu_ps(&col_ptrs[rj + u + 1][ri + t], r1);
                    _mm_storeu_ps(&col_ptrs[rj + u + 2][ri + t], r2);
                    _mm_storeu_ps(&col_ptrs[rj + u + 3][ri + t], r3);
                }
            }
#else
            float r[16][8];
            for (int t = 0; t < 16; t++) {
                for (int u = 0; u < 8; u++) {
                    r[t][u] = buf[(ri + t) * buf_stride + rj + u];
                }
            }
            for (int u = 0; u < 8; u++) {
                for (int t = 0; t < 16; t++) {
                    col_ptrs[rj + u][ri + t] = r[t][u];
                }
            }
#endif
        }
        // ragged j tail
        for (; rj < n_src1; rj++) {
            for (int t = 0; t < 16; t++) {
                col_ptrs[rj][ri + t] = buf[(ri + t) * buf_stride + rj];
            }
        }
    }
    // ragged i tail
    for (; ri < n_src0; ri++) {
        for (int j = 0; j < n_src1; j++) {
            col_ptrs[j][ri] = buf[ri * buf_stride + j];
        }
    }
}


// rms_norm + from_float in one pass over a raw row: the normalized F32 row is never stored
static void tiled_rms_quantize_row(const float * x, void * y, int64_t k, float eps,
                                   enum ggml_type type, ggml_from_float_t from_float) {
    const ggml_float sum = ggml_vec_sum_sq_f32(k, x);
    const float scale = 1.0f/sqrtf((float) (sum/k) + eps);
    const int64_t bs = ggml_blck_size(type);
    const size_t  ts = ggml_type_size(type);

    GGML_ASSERT(bs <= QK_K);
    GGML_ASSERT(k % bs == 0);

    float tmp[QK_K];
    for (int64_t i = 0; i < k; i += bs) {
        for (int64_t j = 0; j < bs; ++j) {
            tmp[j] = x[i + j]*scale;
        }
        from_float(tmp, (char *) y + (i/bs)*ts, bs);
    }
}

// one (g, k) macrotile: zero the acc window, sweep K in 256 element slabs, scatter the result rows
// rows points at this k window's routed src1 rows, row r at its base block
template <typename B, int SUBBLK, bool HAS_MIN, int BIAS, bool ACTBIAS, bool FPSCALE = false>
static void tiled_mmid_gemm_window(struct ggml_tensor * dst, const struct ggml_tensor * src0,
                                   const char * src0_cur, int64_t r, int64_t k, int64_t nrows,
                                   int64_t group,
                                   const int32_t * expert_rows,
                                   const block_q8_K * const * rows,
                                   tiled_ws * ws,
                                   float escale) {
    const int64_t ne00 = src0->ne[0];
    const int64_t ne01 = src0->ne[1];

    const int64_t r_end = MIN(r + group, ne01);
    const int n_src0 = (int) (r_end - r);

    // compact acc row stride: a full TILED_TILE_ROWS stride aliases the live columns into a few
    // L1 sets, so the accumulator misses L1 between K slabs
    const int acc_stride = (int) ((nrows + TILED_MICRO - 1) & ~(int64_t)(TILED_MICRO - 1));

    const size_t src0_bs = ggml_type_size(src0->type);
    const size_t src0_slab_bs = (TILED_TILE_K / ggml_blck_size(src0->type)) * src0_bs;
    const int64_t src0_stride = src0->nb[1] / src0_bs;

    // the window is at most group x nrows, so zero only that region of acc
    for (int64_t i = 0; i < n_src0; i++) {
        memset(&ws->acc[i * acc_stride], 0, nrows * sizeof(float));
    }

    // scattered writeback: column m goes to its routed dst row; r * nb[0] is the window row offset
    float * col_ptrs[TILED_TILE_ROWS];
    for (int64_t m = 0; m < nrows; m++) {
        col_ptrs[m] = (float *) ((char *) dst->data + r * dst->nb[0] + expert_rows[2 * (k + m) + 0] * dst->nb[1] +
                                 expert_rows[2 * (k + m) + 1] * dst->nb[2]);
    }

    // q2_0 consumes q8_0 activations (the same format the vec_dot fallback uses); every other
    // format consumes q8_K. Selected per format below with if constexpr.

    // narrow path (small nrows): we're memory bound in this case so do longer, skinny tiled in order
    // to have contiguous reads and improve memory bandwidth
    if (nrows <= TILED_MICRO) {
        const int k_extent = ggml_tiled_narrow_k_extent(nrows, ne00);
        const int num_k = k_extent / TILED_TILE_K;
        for (int64_t k0 = 0; k0 < ne00; k0 += k_extent) {
            const int kstart = (int) (k0 / TILED_TILE_K);
            const int k_rem = (int) MIN(TILED_TILE_K, ne00 - (k0 + (int64_t) (num_k - 1) * TILED_TILE_K));
            const int nb_last = (k_rem < TILED_TILE_K) ? k_rem / SUBBLK : 0;
            // activation: one 16-row band (nrows <= 16). Unpack the whole k_extent chunk (all
            // slabs) so each activation row is a long stream, then repack each slab in place
            if constexpr (std::is_same_v<B, block_q2_0> || std::is_same_v<B, block_q8_0> || std::is_same_v<B, block_nvfp4>) {
                tiled_unpack_src1_q8_0((const block_q8_0 * const *) rows, nrows, &ws->src1, kstart, num_k, k_rem);
            } else {
                tiled_unpack_src1_q8_K(rows, nrows, &ws->src1, kstart, num_k);
            }
            // repack the whole k_extent chunk in place: num_k slabs x 4 tiles, 16 rows, row stride num_k*256
            tiled_repack_src1_bias(&ws->src1, 0, num_k, ACTBIAS, SUBBLK, BIAS, FPSCALE);
            // weight groups (16 at a time): unpack the k_extent chunk of the group (the long per-row
            // read), then one standard MAC per slab accumulating into the same acc rows
            for (int64_t ir0 = r; ir0 < r_end; ir0 += TILED_MICRO) {
                const int n0 = (int) MIN(TILED_MICRO, r_end - ir0);
                const B * wbase = (const B *) (src0_cur + ir0 * src0->nb[1] + kstart * src0_slab_bs);
                if constexpr (std::is_same_v<B, block_q2_0> || std::is_same_v<B, block_nvfp4>) {
                    tiled_unpack_src0(wbase, src0_stride, n0, &ws->src0, num_k, k_rem, nb_last);
                } else {
                    tiled_unpack_src0(wbase, src0_stride, n0, &ws->src0, num_k);
                }
                tiled_repack_src0<SUBBLK>(&ws->src0, n0, num_k, BIAS, ACTBIAS && !tiled_vnni_active());
                float * buf = ws->acc + (ir0 - r) * acc_stride;
                for (int slab = 0; slab < num_k; slab++) {
                    const int nb = (slab == num_k - 1 && k_rem < TILED_TILE_K) ? k_rem / SUBBLK : 0;
                    tiled_run_microtile<SUBBLK, HAS_MIN, BIAS, ACTBIAS, FPSCALE>(ws->src0, ws->src1, 0, 0, num_k, slab, buf, acc_stride, nb);
                }
            }
        }
    } else {
        // standard per-slab path: K is stepped in 256-element slabs
        for (int64_t ib = 0; ib < ne00; ib += TILED_TILE_K) {
            const int kblk = (int) (ib / TILED_TILE_K);
            const int k_rem = (int) MIN(TILED_TILE_K, ne00 - ib);
            const int nb = (k_rem < TILED_TILE_K) ? k_rem / SUBBLK : 0;
            if constexpr (std::is_same_v<B, block_q2_0> || std::is_same_v<B, block_nvfp4>) {
                tiled_unpack_src0((const B *) (src0_cur + r * src0->nb[1] + kblk * src0_slab_bs), src0_stride, n_src0, &ws->src0, 1, k_rem, nb);
            } else {
                tiled_unpack_src0((const B *) (src0_cur + r * src0->nb[1] + kblk * src0_slab_bs), src0_stride, n_src0, &ws->src0, 1);
            }
            tiled_repack_src0<SUBBLK>(&ws->src0, n_src0, 1, BIAS, ACTBIAS && !tiled_vnni_active());
            if constexpr (std::is_same_v<B, block_q2_0> || std::is_same_v<B, block_q8_0> || std::is_same_v<B, block_nvfp4>) {
                tiled_unpack_src1_q8_0((const block_q8_0 * const *) rows, nrows, &ws->src1, kblk, 1, k_rem);
            } else {
                tiled_unpack_src1_q8_K(rows, nrows, &ws->src1, kblk, 1);
            }
            // 32x32 blocks: each weight and activation half-band is reused by the four
            // 16x16 microtiles of the block before moving on, halving the L2 re-reads
            // 16x16 microtiles sweeping the window; repack each src1 band just-in-time
            // (j0-outer) so only the bands actually used are repacked and each is L1-hot
            for (int64_t ir1 = 0; ir1 < nrows; ir1 += TILED_MICRO) {
                tiled_repack_src1_bias(&ws->src1, (int) ir1, 1, ACTBIAS, SUBBLK, BIAS, FPSCALE);
                for (int64_t ir0 = r; ir0 < r_end; ir0 += TILED_MICRO) {
                    tiled_run_microtile<SUBBLK, HAS_MIN, BIAS, ACTBIAS, FPSCALE>(ws->src0, ws->src1,
                        (int) (ir0 - r), (int) ir1, 1, 0,
                        ws->acc, acc_stride, nb);
                }
            }
        }
    }

    // the per-expert scale (if any) is folded here: every column of this window belongs to
    // the same expert, so a single scalar multiply over the accumulator equals the separate
    // output-scale pass while keeping the vectorized scatter untouched
    if (escale != 1.0f) {
        for (int64_t i = 0; i < n_src0; i++) {
            float * a = ws->acc + i * acc_stride;
            for (int64_t m = 0; m < nrows; m++) {
                a[m] *= escale;
            }
        }
    }

    tiled_store_window_scatter(ws->acc, n_src0, nrows, acc_stride, col_ptrs);
}

// one expert of MUL_MAT_ID: each k window's dispatched rows are pointed at by a per-window
// row pointer list and swept over the thread's row windows, the dst rows are scattered back
// per window
template <typename B, int SUBBLK, bool HAS_MIN, int BIAS, bool ACTBIAS, bool FPSCALE = false>
static void ggml_compute_forward_mul_mat_id_tiled_one_expert(
        const struct ggml_compute_params * params,
              struct ggml_tensor *         dst,
        const struct ggml_tensor *         src0,
        const struct ggml_tensor *         src1,
        int64_t                            cur_a,
        int64_t                            cne1,
        const int32_t *                    expert_rows,
        int *                              chunk_ctr,
        char *                             scratch,
        float                              escale) {

    GGML_TENSOR_BINARY_OP_LOCALS

    const int ith = params->ith;
    const int nth = params->nth;

    // q2_0 keeps its natural q8_0 activations, so the same wdata rows serve the tiled kernel
    // and the vec_dot fallback
    const enum ggml_type vec_dot_type = ggml_get_type_traits_cpu(src0->type)->vec_dot_type;
    const size_t nbw1 = (src1->type == vec_dot_type) ? nb11 : ggml_row_size(vec_dot_type, ne10);
    const void * wdata = (src1->type == vec_dot_type) ? src1->data : params->wdata;

    const char * src0_cur = (const char *) src0->data + cur_a * nb02;

    // this thread's workspace
    tiled_ws * ws = (tiled_ws *) (scratch + (size_t) ith * ggml_tiled_ws_size());

    const int64_t nkwin = (cne1 + TILED_TILE_K - 1) / TILED_TILE_K;

    // MUL_MAT_ID scatters the src1 rows per routed row: point each k window's rows
    // at the routed src1 rows, then sweep the row windows. The row pointer list is
    // rebuilt only when the k window changes.
    const block_q8_K * rows[TILED_TILE_ROWS];
    int64_t rows_kidx = -1;

    auto build_rows = [&](int64_t kidx, int64_t nrows) {
        if (kidx == rows_kidx) {
            return;
        }
        const int64_t k = kidx * TILED_TILE_K;
        for (int64_t i = 0; i < nrows; i++) {
            const int64_t i11 = expert_rows[2 * (k + i) + 0] % ne11;
            const int64_t i12 = expert_rows[2 * (k + i) + 1];
            rows[i] = (const block_q8_K *) ((const char *) wdata + (i11 + i12 * ne11) * nbw1);
        }
        rows_kidx = kidx;
    };

    // weighted windows: one row range per thread, sized by the core type
    if (tiled_mmid_weighted_enabled() && nth > 1 && params->threadpool != NULL) {
        const float * weights = ggml_threadpool_get_thread_weights(params->threadpool);
        float wsum = 0.0f;
        for (int i = 0; i < nth; i++) {
            wsum += weights[i];
        }

        if (wsum > 0.0f) {
            float prefix = 0.0f;
            for (int i = 0; i < ith; i++) {
                prefix += weights[i];
            }

            int64_t r0 = (int64_t) ((double) ne01 * prefix / wsum);
            int64_t r1 = (int64_t) ((double) ne01 * (prefix + weights[ith]) / wsum);
            r0 = (r0 / TILED_MICRO) * TILED_MICRO;
            r1 = (r1 / TILED_MICRO) * TILED_MICRO;
            if (ith == nth - 1) {
                r1 = ne01;
            }
            r0 = MIN(r0, ne01);
            r1 = MIN(r1, ne01);
            if (r0 >= r1) {
                return;
            }

            for (int64_t kidx = 0; kidx < nkwin; kidx++) {
                const int64_t k     = kidx * TILED_TILE_K;
                const int64_t nrows = MIN(TILED_TILE_K, cne1 - k);
                build_rows(kidx, nrows);
                for (int64_t r = r0; r < r1; r += TILED_TILE_ROWS) {
                    const int64_t n = MIN(TILED_TILE_ROWS, r1 - r);
                    tiled_mmid_gemm_window<B, SUBBLK, HAS_MIN, BIAS, ACTBIAS, FPSCALE>(
                        dst, src0, src0_cur, r, k, nrows, n, expert_rows, rows, ws, escale);
                }
            }
            return;
        }
    }

    // equal windows; rounded up, the window tail is clamped in the gemm
    const int64_t group   = tiled_mmid_group(ne01, nth);
    const int64_t ngroups = (ne01 + group - 1) / group;
    const int64_t ntasks  = nkwin * ngroups;

    // dynamic (k window, row group) queue: threads pull tasks from the per-expert counter,
    // so uneven group counts and slower cores do not leave the fast ones idle
    for (int64_t task = ith; task < ntasks; ) {
        const int64_t kidx  = task / ngroups;
        const int64_t g     = task % ngroups;
        const int64_t k     = kidx * TILED_TILE_K;
        const int64_t nrows = MIN(TILED_TILE_K, cne1 - k);

        build_rows(kidx, nrows);

        tiled_mmid_gemm_window<B, SUBBLK, HAS_MIN, BIAS, ACTBIAS, FPSCALE>(dst, src0, src0_cur, g * group, k, nrows, group, expert_rows, rows, ws, escale);

        if (ntasks <= nth) {
            break;
        }
        task = __atomic_fetch_add(chunk_ctr, 1, __ATOMIC_RELAXED);
    }
}

template <typename B, int SUBBLK, bool HAS_MIN, int BIAS, bool ACTBIAS, bool FPSCALE = false>
static void ggml_compute_forward_mul_mat_tiled_one_chunk(
    const struct ggml_compute_params * params,
    struct ggml_tensor * dst,
    const int64_t ir0_start,
    const int64_t ir0_end,
    const int64_t ir1_start,
    const int64_t ir1_end,
    tiled_ws * ws) {

    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS

    const enum ggml_type vec_dot_type = ggml_get_type_traits_cpu(src0->type)->vec_dot_type;

    // broadcast factors
    const int64_t r2 = ne12 / ne02;
    const int64_t r3 = ne13 / ne03;

    if (ir0_start >= ir0_end || ir1_start >= ir1_end) {
        return;
    }

    const void * wdata = (src1->type == vec_dot_type) ? src1->data : params->wdata;
    const size_t row_size = ggml_row_size(vec_dot_type, ne10);
    const size_t src0_bs  = ggml_type_size(src0->type);
    const size_t src0_slab_bs = (TILED_TILE_K / ggml_blck_size(src0->type)) * src0_bs;
    const size_t src1_bs  = ggml_type_size(vec_dot_type);

    GGML_ASSERT(ne00 % 256 == 0);
    assert(ne12 % ne02 == 0);
    assert(ne13 % ne03 == 0);

    const int64_t src0_stride = nb01 / src0_bs;  // blocks between src0 rows
    const int64_t src1_stride = (src1->type == vec_dot_type ? src1->nb[1] : row_size) / src1_bs;

    const int64_t TILE = 256;
    const int64_t MICRO = 16;

    // 256-wide windows over the chunk. The iir1 window is additionally clamped at the
    // src1 batch (ne11) boundary: the tiles require a constant batch index (i12/i13)
    // within a window, so advance by the clamped end, not a fixed 256.
    for (int64_t iir1 = ir1_start; iir1 < ir1_end; ) {
        int64_t iir1_end = MIN(iir1 + TILE, ir1_end);
        const int64_t bnd = (iir1 / ne11 + 1) * ne11;
        if (bnd < iir1_end) {
            iir1_end = bnd;
        }

        const int n_src1 = (int) (iir1_end - iir1);

        // batch coords, constant within the clamped window
        const int64_t i13 = iir1 / (ne12 * ne11);
        const int64_t i12 = (iir1 - i13 * ne12 * ne11) / ne11;
        // within-batch row; dst_col below holds the i12/i13 batch offset, so the store
        // applies i11 * nb1 (not the flattened iir1, which spans all batch dims)
        const int64_t i11 = iir1 - i13 * ne12 * ne11 - i12 * ne11;

        // dst batches == src1 batches (ggml_mul_mat), so the loop batch coords are in
        // src1 space; src0 batches are broadcast over them, map down into src0's batch
        const int64_t i02 = i12 / r2;
        const int64_t i03 = i13 / r3;

        const char * src0_row = (const char *) src0->data + i02 * src0->nb[2] + i03 * src0->nb[3];
        char * dst_col = (char *) dst->data + i12 * nb2 + i13 * nb3;

        // rows[r] is the window's row r base block; the k-slab offset is applied in the unpack
        const block_q8_K * rows[TILED_TILE_ROWS];
        for (int r = 0; r < n_src1; r++) {
            rows[r] = (const block_q8_K *) ((const char *) wdata + (iir1 + r) * src1_stride * src1_bs);
        }

        for (int64_t iir0 = ir0_start; iir0 < ir0_end; iir0 += TILE) {
            int64_t iir0_end = MIN(iir0 + TILE, ir0_end);
            const int n_src0 = (int) (iir0_end - iir0);

            // result buffer zeroed once per macrotile, only the rows that can be written
            const int n_acc = (n_src0 + TILED_MICRO - 1) & ~(TILED_MICRO - 1);
            memset(ws->acc, 0, (size_t)n_acc * TILED_TILE_ROWS * sizeof(float));

            if (n_src1 <= TILED_MICRO) {
                // narrow path: if we have few enough rows, we're memory bound
                // Do longer, skinner tiles so we have longer contiguous reads and improve bandwidth
                const int k_extent = ggml_tiled_narrow_k_extent(n_src1, ne00);
                const int num_k = k_extent / TILED_TILE_K;
                for (int64_t k0 = 0; k0 < ne00; k0 += k_extent) {
                    const int kstart = (int) (k0 / TILED_TILE_K);
                    const int k_rem = (int) MIN(TILED_TILE_K, ne00 - (k0 + (int64_t) (num_k - 1) * TILED_TILE_K));
                    // activation: one 16-row band (n_src1 <= 16). Unpack the whole k_extent chunk
                    // (all slabs) so each activation row is a long stream, then repack each slab in place
                    if constexpr (std::is_same_v<B, block_q2_0> || std::is_same_v<B, block_q8_0> || std::is_same_v<B, block_nvfp4>) {
                        tiled_unpack_src1_q8_0((const block_q8_0 * const *) rows, n_src1, &ws->src1, kstart, num_k, k_rem);
                    } else {
                        tiled_unpack_src1_q8_K(rows, n_src1, &ws->src1, kstart, num_k);
                    }
                    // repack the whole k_extent chunk in place, if kernel wants to: num_k slabs x 4 tiles, 16 rows, row stride num_k*256
                    tiled_repack_src1_bias(&ws->src1, 0, num_k, ACTBIAS, SUBBLK, BIAS, FPSCALE);
                    // weight groups: unpack the k_extent chunk of each 16-row group (the long per-row
                    // read), then one standard MAC per slab accumulating into the same acc rows
                    for (int64_t ir0 = iir0; ir0 < iir0_end; ir0 += MICRO) {
                        const int n0 = (int) MIN(MICRO, iir0_end - ir0);
                        const B * wbase = (const B *) (src0_row + ir0 * nb01 + kstart * src0_slab_bs);
                        tiled_unpack_src0(wbase, src0_stride, n0, &ws->src0, num_k);
                        tiled_repack_src0<SUBBLK>(&ws->src0, n0, num_k, BIAS, ACTBIAS && !tiled_vnni_active());
                        float * buf = ws->acc + (ir0 - iir0) * TILED_TILE_ROWS;
                        for (int slab = 0; slab < num_k; slab++) {
                            tiled_run_microtile<SUBBLK, HAS_MIN, BIAS, ACTBIAS, FPSCALE>(ws->src0, ws->src1, 0, 0, num_k, slab, buf, TILED_TILE_ROWS);
                        }
                    }
                }
            } else {
                // standard per-slab path: K is stepped in 256-element chunks
                for (int64_t ib = 0; ib < ne00; ib += TILE) {
                    const int kblk = (int) (ib / TILE);
                    const int k_rem = (int) MIN(TILE, ne00 - ib);
                    const int nb = (k_rem < TILE) ? k_rem / SUBBLK : 0;
                    tiled_unpack_src0((const B *) (src0_row + iir0 * nb01 + kblk * src0_slab_bs), src0_stride, n_src0, &ws->src0, 1);
                    tiled_repack_src0<SUBBLK>(&ws->src0, n_src0, 1, BIAS, ACTBIAS && !tiled_vnni_active());
                    if constexpr (std::is_same_v<B, block_q2_0> || std::is_same_v<B, block_q8_0> || std::is_same_v<B, block_nvfp4>) {
                        tiled_unpack_src1_q8_0((const block_q8_0 * const *) rows, n_src1, &ws->src1, kblk, 1, k_rem);
                    } else {
                        tiled_unpack_src1_q8_K(rows, n_src1, &ws->src1, kblk, 1);
                    }

                    // 32x32 blocks: each weight and activation half-band is reused by the four
                    // 16x16 microtiles of the block before moving on, halving the L2 re-reads
                    // 16x16 microtiles sweeping the window; repack each src1 band before first use
                    for (int64_t ir1 = iir1; ir1 < iir1_end; ir1 += MICRO) {
                        tiled_repack_src1_bias(&ws->src1, (int) (ir1 - iir1), 1, ACTBIAS, SUBBLK, BIAS, FPSCALE);
                        for (int64_t ir0 = iir0; ir0 < iir0_end; ir0 += MICRO) {
                            tiled_run_microtile<SUBBLK, HAS_MIN, BIAS, ACTBIAS, FPSCALE>(ws->src0, ws->src1,
                                (int) (ir0 - iir0), (int) (ir1 - iir1), 1, 0,
                                ws->acc, TILED_TILE_ROWS, nb);
                        }
                    }
                }
            }
            // write acc back out from L2 to main memory
            tiled_store_window(ws->acc, n_src0, n_src1, TILED_TILE_ROWS,
                               (float *) (dst_col + iir0 * nb0 + i11 * nb1), nb1 / nb0);
        }
        iir1 = iir1_end;
    }
}

template <typename B, int SUBBLK, bool HAS_MIN, int BIAS, bool ACTBIAS, bool FPSCALE = false>
static void ggml_compute_forward_mul_mat_tiled_driver(
        const struct ggml_compute_params * params,
              struct ggml_tensor * dst) {

    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS

    const int ith = params->ith;
    const int nth = params->nth;

    enum ggml_type      const vec_dot_type = ggml_get_type_traits_cpu(src0->type)->vec_dot_type;
    ggml_from_float_t   const from_float   = ggml_get_type_traits_cpu(vec_dot_type)->from_float;

    GGML_ASSERT(ne0 == ne01);
    GGML_ASSERT(ne1 == ne11);
    GGML_ASSERT(ne2 == ne12);
    GGML_ASSERT(ne3 == ne13);

    // we don't support permuted src0 or src1
    GGML_ASSERT(nb10 == ggml_type_size(src1->type));

    // dst cannot be transposed or permuted
    GGML_ASSERT(nb0 == sizeof(float));
    GGML_ASSERT(nb0 <= nb1);
    GGML_ASSERT(nb1 <= nb2);
    GGML_ASSERT(nb2 <= nb3);

    const bool src1_rms = src1->op == GGML_OP_RMS_NORM && src1->src[0] != NULL;

    if (src1->type != vec_dot_type) {
        char * wdata = (char *) params->wdata;

        const size_t nbw0 = ggml_type_size(vec_dot_type);
        const size_t nbw1 = ggml_row_size(vec_dot_type, ne10);
        const size_t nbw2 = nbw1*ne11;
        const size_t nbw3 = nbw2*ne12;

        assert(params->wsize >= ne13*nbw3);
        GGML_ASSERT(src1->type == GGML_TYPE_F32);

        if (src1_rms) {
            float eps = 0.0f;
            memcpy(&eps, src1->op_params, sizeof(eps));
            const struct ggml_tensor * rms_src = src1->src[0];
            const int64_t n_rows = ne11*ne12*ne13;
            for (int64_t row = ith; row < n_rows; row += nth) {
                const int64_t i13 = row / (ne12*ne11);
                const int64_t i12 = (row - i13*ne12*ne11) / ne11;
                const int64_t i11 = row - i13*ne12*ne11 - i12*ne11;
                const float * x = (const float *) ((const char *) rms_src->data + i11*rms_src->nb[1] + i12*rms_src->nb[2] + i13*rms_src->nb[3]);
                void        * y = wdata + i13*nbw3 + i12*nbw2 + i11*nbw1;
                tiled_rms_quantize_row(x, y, ne10, eps, vec_dot_type, from_float);
            }
        } else {
            for (int64_t i13 = 0; i13 < ne13; ++i13) {
                for (int64_t i12 = 0; i12 < ne12; ++i12) {
                    for (int64_t i11 = 0; i11 < ne11; ++i11) {
                        size_t bs = ggml_blck_size(vec_dot_type);
                        int64_t ne10_block_start = (ith * ne10/bs) / nth;
                        int64_t ne10_block_end   = ((ith + 1) * ne10/bs) / nth;
                        from_float((float *)((char *) src1->data + i13*src1->nb[3] + i12*src1->nb[2] + i11*src1->nb[1] + ne10_block_start*bs*src1->nb[0]),
                                   (void *)               (wdata + i13*nbw3 + i12*nbw2 + i11*nbw1 + ne10_block_start*nbw0),
                                   (ne10_block_end - ne10_block_start) * bs);
                    }
                }
            }
        }
    }

    if (ith == 0) {
        // Every thread starts at ith, so the first unprocessed chunk is nth. This saves a bit of coordination right at the start.
        ggml_threadpool_chunk_set(params->threadpool, nth);
    }

    ggml_barrier(params->threadpool);

    // This is the size of the first dimension of the result, so we can iterate that way. (see the ASSERT above, these are the same numbers)
    const int64_t nr0 = ne0;

    // This is the size of the rest of the dimensions of the result
    const int64_t nr1 = ne1 * ne2 * ne3;

    // Now select a reasonable chunk size.
    int chunk_size = 256; //TILED_TILE_ROWS;

    // distribute the work across the inner or outer loop based on which one is larger
    // The number of chunks in the 0/1 dim. CEIL(nr/chunk_size)
    int64_t nchunk0 = (nr0 + chunk_size - 1) / chunk_size;
    int64_t nchunk1 = (nr1 + chunk_size - 1) / chunk_size;

    // escape hatch for benchmarking: GGML_TILED_SPLIT_TOK=1 keeps the old 2D split
    static const bool split_tok = []() {
        const char * env = getenv("GGML_TILED_SPLIT_TOK");
        return env != NULL && atoi(env) != 0;
    }();

    // Step down chunk size only when the chunks cannot fill the threads, minimum is microtile size
    const int64_t nchunk_target = split_tok ? (int64_t) nth * 4 : nth;
    while (nchunk0 * nchunk1 < nchunk_target && chunk_size > 16) {
        chunk_size = chunk_size / 2;
        nchunk0 = (nr0 + chunk_size - 1) / chunk_size;
        nchunk1 = (nr1 + chunk_size - 1) / chunk_size;
    }

    // Every src1 chunk re-reads and re-unpacks the whole src0 window. Prefer one src1 chunk
    // and add only the token chunks needed to fill the threads.
    if (!split_tok) {
        if (nchunk0 >= nth) {
            nchunk1 = 1;
        } else {
            nchunk1 = (nth + nchunk0 - 1) / nchunk0;
            const int64_t nchunk1_max = (nr1 + chunk_size - 1) / chunk_size;
            if (nchunk1 > nchunk1_max) {
                nchunk1 = nchunk1_max;
            }
        }
    }

    // The number of elements in each chunk
    const int64_t dr0 = (nr0 + nchunk0 - 1) / nchunk0;
    const int64_t dr1 = (nr1 + nchunk1 - 1) / nchunk1;

    // The first chunk comes from our thread_id, the rest will get auto-assigned.
    int current_chunk = ith;

    // per-thread workspace: after any converted src1 data in wdata, aligned to 64
    char * ws_base = (char *) params->wdata;
    if (src1->type != vec_dot_type) {
        ws_base += GGML_PAD(ggml_row_size(vec_dot_type, ggml_nelements(src1)), 64);
    }
    ws_base = (char *) (((uintptr_t) ws_base + 63) & ~(uintptr_t) 63);
    tiled_ws * ws = (tiled_ws *) (ws_base + (size_t) ith * ggml_tiled_ws_size());

    // TODO:  if we KNOW we're on a machine where all cores are equal, we could skip the coordination/work-stealing and just assign chunks deterministically
    while (current_chunk < nchunk0 * nchunk1) {
        const int64_t ith0 = current_chunk % nchunk0;
        const int64_t ith1 = current_chunk / nchunk0;

        const int64_t ir0_start = dr0 * ith0;
        const int64_t ir0_end = MIN(ir0_start + dr0, nr0);

        const int64_t ir1_start = dr1 * ith1;
        const int64_t ir1_end = MIN(ir1_start + dr1, nr1);

        ggml_compute_forward_mul_mat_tiled_one_chunk<B, SUBBLK, HAS_MIN, BIAS, ACTBIAS, FPSCALE>(params, dst, ir0_start, ir0_end, ir1_start, ir1_end, ws);

        if (nth >= nchunk0 * nchunk1) {
            break;
        }

        current_chunk = ggml_threadpool_chunk_add(params->threadpool, 1);
    }
}

// src0 type dispatch, shared by the MUL_MAT and MUL_MAT_ID entries: one expert for
// MUL_MAT_ID (expert_rows != NULL), the full op for MUL_MAT
template <typename B, int SUBBLK, bool HAS_MIN, int BIAS, bool ACTBIAS, bool FPSCALE = false>
static bool tiled_matmul_dispatch(const struct ggml_compute_params * params,
                                  struct ggml_tensor * dst,
                                  const struct ggml_tensor * src0,
                                  const struct ggml_tensor * src1,
                                  const int32_t * expert_rows,
                                  int64_t cur_a,
                                  int64_t cne1,
                                  int * chunk_ctr,
                                  char * scratch,
                                  float escale) {
    if (expert_rows == NULL) {
        ggml_compute_forward_mul_mat_tiled_driver<B, SUBBLK, HAS_MIN, BIAS, ACTBIAS, FPSCALE>(params, dst);
    } else {
        ggml_compute_forward_mul_mat_id_tiled_one_expert<B, SUBBLK, HAS_MIN, BIAS, ACTBIAS, FPSCALE>(params, dst, src0, src1, cur_a, cne1, expert_rows, chunk_ctr, scratch, escale);
    }
    return true;
}

// the supported src0 types, one list for both ops; false to fall through to vec_dot
static bool ggml_tiled_matmul_type_dispatch(const struct ggml_compute_params * params,
                                            struct ggml_tensor * dst,
                                            const struct ggml_tensor * src0,
                                            const struct ggml_tensor * src1,
                                            const int32_t * expert_rows = NULL,
                                            int64_t cur_a = 0,
                                            int64_t cne1 = 0,
                                            int * chunk_ctr = NULL,
                                            char * scratch = NULL,
                                            float escale = 1.0f) {
    switch (src0->type) {
        case GGML_TYPE_Q6_K:
            return tiled_matmul_dispatch<block_q6_K, 16, false, 32, true>(params, dst, src0, src1, expert_rows, cur_a, cne1, chunk_ctr, scratch, escale);
        case GGML_TYPE_Q5_K:
            return tiled_matmul_dispatch<block_q5_K, 32, true,  0, false>(params, dst, src0, src1, expert_rows, cur_a, cne1, chunk_ctr, scratch, escale);
        case GGML_TYPE_Q4_K:
            return tiled_matmul_dispatch<block_q4_K, 32, true,  0, false>(params, dst, src0, src1, expert_rows, cur_a, cne1, chunk_ctr, scratch, escale);
        case GGML_TYPE_Q3_K:
            return tiled_matmul_dispatch<block_q3_K, 16, false,  4, true>(params, dst, src0, src1, expert_rows, cur_a, cne1, chunk_ctr, scratch, escale);
        case GGML_TYPE_Q2_K:
            return tiled_matmul_dispatch<block_q2_K, 16, true,  0, false>(params, dst, src0, src1, expert_rows, cur_a, cne1, chunk_ctr, scratch, escale);
        case GGML_TYPE_IQ4_XS:
            return tiled_matmul_dispatch<block_iq4_xs, 32, false, 128, false>(params, dst, src0, src1, expert_rows, cur_a, cne1, chunk_ctr, scratch, escale);
        case GGML_TYPE_IQ2_XXS:
            return tiled_matmul_dispatch<block_iq2_xxs, 32, false, 128, true>(params, dst, src0, src1, expert_rows, cur_a, cne1, chunk_ctr, scratch, escale);
        case GGML_TYPE_IQ2_XS:
            return tiled_matmul_dispatch<block_iq2_xs, 16, false, 128, true>(params, dst, src0, src1, expert_rows, cur_a, cne1, chunk_ctr, scratch, escale);
        case GGML_TYPE_IQ2_S:
            return tiled_matmul_dispatch<block_iq2_s, 16, false, 128, true>(params, dst, src0, src1, expert_rows, cur_a, cne1, chunk_ctr, scratch, escale);
        case GGML_TYPE_IQ3_XXS:
            return tiled_matmul_dispatch<block_iq3_xxs, 32, false, 128, true>(params, dst, src0, src1, expert_rows, cur_a, cne1, chunk_ctr, scratch, escale);
        case GGML_TYPE_IQ3_S:
            return tiled_matmul_dispatch<block_iq3_s, 32, false, 128, true>(params, dst, src0, src1, expert_rows, cur_a, cne1, chunk_ctr, scratch, escale);
        case GGML_TYPE_IQ1_S:
            return tiled_matmul_dispatch<block_iq1_s, 32, false, 128, true>(params, dst, src0, src1, expert_rows, cur_a, cne1, chunk_ctr, scratch, escale);
        case GGML_TYPE_IQ1_M:
            return tiled_matmul_dispatch<block_iq1_m, 16, false, 128, true>(params, dst, src0, src1, expert_rows, cur_a, cne1, chunk_ctr, scratch, escale);
        case GGML_TYPE_Q8_0:
            return tiled_matmul_dispatch<block_q8_0, 32, false, 128, false, true>(params, dst, src0, src1, expert_rows, cur_a, cne1, chunk_ctr, scratch, escale);
        case GGML_TYPE_Q2_0:
            return tiled_matmul_dispatch<block_q2_0, 64, false, 1, false, true>(params, dst, src0, src1, expert_rows, cur_a, cne1, chunk_ctr, scratch, escale);
#if defined(__AVX512VNNI__) || defined(__AVXVNNI__)
        case GGML_TYPE_NVFP4:
            return tiled_matmul_dispatch<block_nvfp4, 16, false, 128, false, true>(params, dst, src0, src1, expert_rows, cur_a, cne1, chunk_ctr, scratch, escale);
#endif
        default:
            return false;
    }
}

static bool ggml_tiled_min_batch(int64_t rows) {
    static int min_rows = -1;
    if (min_rows < 0) {
        const char * env = getenv("GGML_CPU_TILED_MIN_BATCH");
        min_rows = env ? atoi(env) : 4;
    }
    return rows >= min_rows || ggml_tiled_matmul_forced();
}

// tiled K-quant matmul; returns true if the op was computed here,
// false to fall through to the stock path
bool ggml_compute_forward_mul_mat_tiled(
        const struct ggml_compute_params * params,
              struct ggml_tensor * dst) {
    // --use-ref means bail out and go back to vec_dot reference impl
    if (params->use_ref) {
        return false;
    }
    if (!ggml_tiled_supported(dst->src[0], dst->src[1])) {
        return false;
    }
    // q2_0/nvfp4 tiled needs the padded activation copy that only MUL_MAT_ID prepares
    if (dst->src[0]->type == GGML_TYPE_Q2_0 || dst->src[0]->type == GGML_TYPE_NVFP4) {
        return false;
    }
    if (!ggml_tiled_min_batch(dst->src[1]->ne[1])) {
        return false;
    }
    return ggml_tiled_matmul_type_dispatch(params, dst, dst->src[0], dst->src[1]);
}

// MUL_MAT_ID (MoE), one expert; returns true if the expert was computed here,
// per expert eligibility (type gate, batch floor) is decided here
bool ggml_compute_forward_mul_mat_id_tiled(
        const struct ggml_compute_params * params,
              struct ggml_tensor *         dst,
        const struct ggml_tensor *         src0,
        const struct ggml_tensor *         src1,
        int64_t                            cur_a,
        int64_t                            cne1,
        const int32_t *                    expert_rows,
        int *                              chunk_ctr,
        char *                             scratch,
        float                              escale) {
    if (params->use_ref) {
        return false;
    }
    if (!ggml_tiled_supported(src0, src1)) {
        return false;
    }
    // profitability is per expert: the rows routed to this expert
    if (!ggml_tiled_min_batch(cne1)) {
        return false;
    }
    return ggml_tiled_matmul_type_dispatch(params, dst, src0, src1, expert_rows, cur_a, cne1, chunk_ctr, scratch, escale);
}
