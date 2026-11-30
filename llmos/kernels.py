"""Native CPU kernels, compiled on first use for *this* machine.

The kernels are compiled with ``-march=native`` and use integer SIMD
(AVX2 maddubs / ARM dotprod) on whatever the CPU has, parallelized with OpenMP
across output rows. Activations are quantized to int8 on the fly so the inner
loop is int8 x int8 -> int32, with one float multiply per 32 weights. Weights
are never expanded in memory, so a q4 model streams 6.4x fewer bytes from RAM
than f32: on a bandwidth-bound CPU that ratio is roughly the decode speedup.

If no C compiler is available everything falls back to NumPy transparently.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

import numpy as np

_C_SOURCE = r"""
#include <stdint.h>
#include <stdlib.h>
#include <math.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#if defined(__AVX2__)
#include <immintrin.h>
#endif
#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#define QK 32  /* weights per quantization block */

void llmos_set_threads(int n) {
#ifdef _OPENMP
    if (n > 0) omp_set_num_threads(n);
#endif
}

int llmos_get_threads(void) {
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

const char *llmos_simd(void) {
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__) && !defined(LLMOS_NO_512)
    return "avx512+vnni";
#elif defined(__AVX2__) && defined(__FMA__) && (defined(__AVXVNNI__) || \
    (defined(__AVX512VNNI__) && defined(__AVX512VL__)))
    return "avx2+vnni";
#elif defined(__AVX2__) && defined(__FMA__)
    return "avx2";
#elif defined(__ARM_FEATURE_DOTPROD)
    return "neon-dotprod";
#elif defined(__ARM_NEON)
    return "neon";
#else
    return "generic";
#endif
}

/* Activations are quantized to int8 per 32-block so the inner products run as
   int8 x int8 -> int32 in integer SIMD, converting to float once per block. */
static void quantize_row(const float *x, int8_t *q, float *s, float *ssum, int64_t n) {
    for (int64_t b = 0; b < n / QK; b++) {
        const float *xb = x + b * QK;
        float amax = 0.0f;
        for (int g = 0; g < QK; g++) { float a = fabsf(xb[g]); amax = a > amax ? a : amax; }
        const float d = amax / 127.0f, id = d > 0.0f ? 1.0f / d : 0.0f;
        int32_t sum = 0;
        for (int g = 0; g < QK; g++) {
            const int v = (int)lrintf(xb[g] * id);
            q[b * QK + g] = (int8_t)v;
            sum += v;
        }
        s[b] = d;
        ssum[b] = d * (float)sum;  /* lets q4 use unsigned weights: w*x = (w+8)*x - 8*x */
    }
}

#if defined(__AVX2__) && defined(__FMA__)
static inline float hsum256(__m256 v) {
    __m128 r = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    r = _mm_add_ss(r, _mm_movehdup_ps(r));
    return _mm_cvtss_f32(r);
}
/* unsigned int8 x signed int8 (32 lanes) -> 8 x int32 partial sums as float.
   VNNI does this in one instruction; plain AVX2 needs maddubs + madd. */
static inline __m256 dot32_u8i8(__m256i u, __m256i s) {
#if defined(__AVXVNNI__)
    return _mm256_cvtepi32_ps(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), u, s));
#elif defined(__AVX512VNNI__) && defined(__AVX512VL__)
    return _mm256_cvtepi32_ps(_mm256_dpbusd_epi32(_mm256_setzero_si256(), u, s));
#else
    const __m256i p16 = _mm256_maddubs_epi16(u, s);
    return _mm256_cvtepi32_ps(_mm256_madd_epi16(p16, _mm256_set1_epi16(1)));
#endif
}
/* signed x signed via the sign trick: |w| * (x * sign(w)) */
static inline __m256 dot32_i8(__m256i w, __m256i x) {
    return dot32_u8i8(_mm256_sign_epi8(w, w), _mm256_sign_epi8(x, w));
}
#endif

static float dot_q8(const int8_t *w, const float *ws, const int8_t *x, const float *xs,
                    int64_t nb) {
#if defined(__AVX2__) && defined(__FMA__)
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    int64_t b = 0;
    for (; b + 2 <= nb; b += 2) {
        __m256i w0 = _mm256_loadu_si256((const __m256i *)(w + b * QK));
        __m256i x0 = _mm256_loadu_si256((const __m256i *)(x + b * QK));
        __m256i w1 = _mm256_loadu_si256((const __m256i *)(w + b * QK + QK));
        __m256i x1 = _mm256_loadu_si256((const __m256i *)(x + b * QK + QK));
        acc0 = _mm256_fmadd_ps(_mm256_set1_ps(ws[b] * xs[b]), dot32_i8(w0, x0), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_set1_ps(ws[b + 1] * xs[b + 1]), dot32_i8(w1, x1), acc1);
    }
    for (; b < nb; b++) {
        __m256i wv = _mm256_loadu_si256((const __m256i *)(w + b * QK));
        __m256i xv = _mm256_loadu_si256((const __m256i *)(x + b * QK));
        acc0 = _mm256_fmadd_ps(_mm256_set1_ps(ws[b] * xs[b]), dot32_i8(wv, xv), acc0);
    }
    return hsum256(_mm256_add_ps(acc0, acc1));
#elif defined(__ARM_FEATURE_DOTPROD)
    float sum = 0.0f;
    for (int64_t b = 0; b < nb; b++) {
        int32x4_t a = vdupq_n_s32(0);
        a = vdotq_s32(a, vld1q_s8(w + b * QK), vld1q_s8(x + b * QK));
        a = vdotq_s32(a, vld1q_s8(w + b * QK + 16), vld1q_s8(x + b * QK + 16));
        sum += (float)vaddvq_s32(a) * ws[b] * xs[b];
    }
    return sum;
#else
    float sum = 0.0f;
    for (int64_t b = 0; b < nb; b++) {
        int32_t a = 0;
        for (int g = 0; g < QK; g++) a += (int32_t)w[b * QK + g] * (int32_t)x[b * QK + g];
        sum += (float)a * ws[b] * xs[b];
    }
    return sum;
#endif
}

/* q4 block: 16 bytes; byte j = (w[j] + 8) | ((w[j + 16] + 8) << 4) */
static float dot_q4(const uint8_t *w, const float *ws, const int8_t *x, const float *xs,
                    const float *xsum, int64_t nb) {
#if defined(__AVX2__) && defined(__FMA__)
    const __m256i lowmask = _mm256_set1_epi8(0x0F);
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    float corr = 0.0f;
    int64_t b = 0;
    for (; b + 2 <= nb; b += 2) {
        /* 32 bytes = two blocks; split each 16-byte half into low/high nibbles */
        __m256i p = _mm256_loadu_si256((const __m256i *)(w + b * (QK / 2)));
        __m256i lo = _mm256_and_si256(p, lowmask);
        __m256i hi = _mm256_and_si256(_mm256_srli_epi16(p, 4), lowmask);
        __m256i w0 = _mm256_permute2x128_si256(lo, hi, 0x20);
        __m256i w1 = _mm256_permute2x128_si256(lo, hi, 0x31);
        __m256i x0 = _mm256_loadu_si256((const __m256i *)(x + b * QK));
        __m256i x1 = _mm256_loadu_si256((const __m256i *)(x + b * QK + QK));
        acc0 = _mm256_fmadd_ps(_mm256_set1_ps(ws[b] * xs[b]), dot32_u8i8(w0, x0), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_set1_ps(ws[b + 1] * xs[b + 1]), dot32_u8i8(w1, x1), acc1);
        corr += ws[b] * xsum[b] + ws[b + 1] * xsum[b + 1];
    }
    for (; b < nb; b++) {
        __m128i p = _mm_loadu_si128((const __m128i *)(w + b * (QK / 2)));
        __m256i wv = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(p, 4), p), lowmask);
        __m256i xv = _mm256_loadu_si256((const __m256i *)(x + b * QK));
        acc0 = _mm256_fmadd_ps(_mm256_set1_ps(ws[b] * xs[b]), dot32_u8i8(wv, xv), acc0);
        corr += ws[b] * xsum[b];
    }
    return hsum256(_mm256_add_ps(acc0, acc1)) - 8.0f * corr;
#elif defined(__ARM_FEATURE_DOTPROD)
    const uint8x16_t m = vdupq_n_u8(0x0F);
    const int8x16_t eight = vdupq_n_s8(8);
    float sum = 0.0f;
    for (int64_t b = 0; b < nb; b++) {
        uint8x16_t p = vld1q_u8(w + b * (QK / 2));
        int8x16_t lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(p, m)), eight);
        int8x16_t hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(p, 4)), eight);
        int32x4_t a = vdotq_s32(vdupq_n_s32(0), lo, vld1q_s8(x + b * QK));
        a = vdotq_s32(a, hi, vld1q_s8(x + b * QK + 16));
        sum += (float)vaddvq_s32(a) * ws[b] * xs[b];
    }
    return sum;
#else
    float sum = 0.0f;
    for (int64_t b = 0; b < nb; b++) {
        const uint8_t *wb = w + b * (QK / 2);
        const int8_t *xb = x + b * QK;
        int32_t a = 0;
        for (int j = 0; j < QK / 2; j++) {
            a += ((int32_t)(wb[j] & 0x0F) - 8) * (int32_t)xb[j];
            a += ((int32_t)(wb[j] >> 4) - 8) * (int32_t)xb[j + QK / 2];
        }
        sum += (float)a * ws[b] * xs[b];
    }
    return sum;
#endif
}

#if defined(__AVX2__) && defined(__FMA__)
/* Token tiling for batches (prefill, speculative verification): each weight
   block is loaded and unpacked once and applied to TT tokens whose accumulators
   stay in registers. Decode (T = 1) keeps the single-token path. */
#define TT 4
static void tile_q8(const int8_t *w, const float *ws, const int8_t *const *x,
                    const float *const *xs, int64_t nb, float *out) {
    __m256 acc[TT];
    for (int t = 0; t < TT; t++) acc[t] = _mm256_setzero_ps();
    for (int64_t b = 0; b < nb; b++) {
        const __m256i wv = _mm256_loadu_si256((const __m256i *)(w + b * QK));
        const __m256i aw = _mm256_sign_epi8(wv, wv);
        const float s = ws[b];
        for (int t = 0; t < TT; t++) {
            const __m256i xv = _mm256_loadu_si256((const __m256i *)(x[t] + b * QK));
            const __m256 d = dot32_u8i8(aw, _mm256_sign_epi8(xv, wv));
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(s * xs[t][b]), d, acc[t]);
        }
    }
    for (int t = 0; t < TT; t++) out[t] = hsum256(acc[t]);
}

static void tile_q4(const uint8_t *w, const float *ws, const int8_t *const *x,
                    const float *const *xs, const float *const *xsum, int64_t nb, float *out) {
    const __m256i lowmask = _mm256_set1_epi8(0x0F);
    __m256 acc[TT];
    float corr[TT];
    for (int t = 0; t < TT; t++) { acc[t] = _mm256_setzero_ps(); corr[t] = 0.0f; }
    for (int64_t b = 0; b < nb; b++) {
        const __m128i p = _mm_loadu_si128((const __m128i *)(w + b * (QK / 2)));
        const __m256i wv = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(p, 4), p), lowmask);
        const float s = ws[b];
        for (int t = 0; t < TT; t++) {
            const __m256i xv = _mm256_loadu_si256((const __m256i *)(x[t] + b * QK));
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(s * xs[t][b]), dot32_u8i8(wv, xv), acc[t]);
            corr[t] += s * xsum[t][b];
        }
    }
    for (int t = 0; t < TT; t++) out[t] = hsum256(acc[t]) - 8.0f * corr[t];
}
#endif

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__) && !defined(LLMOS_NO_512)
#define HAVE_512 1
/* AVX-512 VNNI path: 64 weights (two blocks) per instruction. The per-block
   corrections are folded into the dpbusd accumulator's starting value:
     q8: activations offset to unsigned (x + 128); start = -128 * sum(w), once per row
     q4: weights used unsigned (w + 8);           start = -8 * sum(x), once per token
   so the per-token inner loop is load, dpbusd, cvt, mul, fma. */
static inline __m512 pair_bcast(const float *p) {  /* [p0 x 8, p1 x 8] */
    const __m512i idx = _mm512_set_epi32(1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0);
    return _mm512_permutexvar_ps(idx, _mm512_castps128_ps512(
        _mm_castpd_ps(_mm_load_sd((const double *)p))));
}

#define DEF_TILE512_Q8(N)                                                                  \
static void tile512_q8_##N(const int8_t *w, const float *ws, const uint8_t *const *xu,    \
                           const float *const *xsv, int64_t nbp, float *out) {             \
    __m512 acc[N];                                                                         \
    for (int t = 0; t < N; t++) acc[t] = _mm512_setzero_ps();                              \
    const __m512i ones = _mm512_set1_epi8(1);                                              \
    for (int64_t bp = 0; bp < nbp; bp++) {                                                 \
        const __m512i wv = _mm512_loadu_si512((const void *)(w + bp * 64));               \
        const __m512i sw = _mm512_dpbusd_epi32(_mm512_setzero_si512(), ones, wv);          \
        const __m512i start = _mm512_sub_epi32(_mm512_setzero_si512(),                     \
                                               _mm512_slli_epi32(sw, 7));                  \
        const __m512 s = pair_bcast(ws + 2 * bp);                                          \
        for (int t = 0; t < N; t++) {                                                      \
            const __m512i d = _mm512_dpbusd_epi32(                                         \
                start, _mm512_loadu_si512((const void *)(xu[t] + bp * 64)), wv);           \
            acc[t] = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(d),                  \
                                     _mm512_loadu_ps(xsv[t] + bp * 16)), s, acc[t]);       \
        }                                                                                  \
    }                                                                                      \
    for (int t = 0; t < N; t++) out[t] = _mm512_reduce_add_ps(acc[t]);                     \
}

#define DEF_TILE512_Q4(N)                                                                  \
static void tile512_q4_##N(const uint8_t *w, const float *ws, const int8_t *const *xq,    \
                           const float *const *xsv, const int32_t *const *nx8,             \
                           int64_t nbp, float *out) {                                      \
    __m512 acc[N];                                                                         \
    for (int t = 0; t < N; t++) acc[t] = _mm512_setzero_ps();                              \
    const __m256i m = _mm256_set1_epi8(0x0F);                                              \
    for (int64_t bp = 0; bp < nbp; bp++) {                                                 \
        const __m256i p = _mm256_loadu_si256((const __m256i *)(w + bp * 32));             \
        const __m256i lo = _mm256_and_si256(p, m);                                         \
        const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(p, 4), m);                   \
        const __m512i v = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);           \
        const __m512i wv = _mm512_shuffle_i64x2(v, v, _MM_SHUFFLE(3, 1, 2, 0));            \
        const __m512 s = pair_bcast(ws + 2 * bp);                                          \
        for (int t = 0; t < N; t++) {                                                      \
            const __m512i d = _mm512_dpbusd_epi32(                                         \
                _mm512_loadu_si512((const void *)(nx8[t] + bp * 16)), wv,                  \
                _mm512_loadu_si512((const void *)(xq[t] + bp * 64)));                      \
            acc[t] = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(d),                  \
                                     _mm512_loadu_ps(xsv[t] + bp * 16)), s, acc[t]);       \
        }                                                                                  \
    }                                                                                      \
    for (int t = 0; t < N; t++) out[t] = _mm512_reduce_add_ps(acc[t]);                     \
}

DEF_TILE512_Q8(1) DEF_TILE512_Q8(2) DEF_TILE512_Q8(4) DEF_TILE512_Q8(8)
DEF_TILE512_Q4(1) DEF_TILE512_Q4(2) DEF_TILE512_Q4(4) DEF_TILE512_Q4(8)

#endif

/* ---- shared machinery: activations are prepared once, then any number of
   weight rows are applied to them ---------------------------------------- */
typedef struct {
    int64_t T, n_in, nb;
    int8_t *xq;           /* int8 activations (T, n_in) */
    float *xs, *xsum;     /* per-block scale and scale * sum(q), (T, nb) */
#ifdef HAVE_512
    int use512;
    uint8_t *xu;          /* q8: unsigned-offset activations */
    float *xsv;           /* per block pair: [s0 x8, s1 x8] */
    int32_t *nx8;         /* q4: -8 * lane sums of x */
#endif
} prep_t;

static void prep_init(prep_t *p, int kind, const float *X, int64_t T, int64_t n_in) {
    const int64_t nb = n_in / QK;
    p->T = T; p->n_in = n_in; p->nb = nb;
    p->xq = (int8_t *)malloc((size_t)(T * n_in));
    p->xs = (float *)malloc((size_t)(2 * T * nb) * sizeof(float));
    p->xsum = p->xs + T * nb;
    for (int64_t t = 0; t < T; t++)
        quantize_row(X + t * n_in, p->xq + t * n_in, p->xs + t * nb, p->xsum + t * nb, n_in);
#ifdef HAVE_512
    p->use512 = nb % 2 == 0;
    p->xu = NULL; p->xsv = NULL; p->nx8 = NULL;
    if (p->use512) {
        const int64_t nbp = nb / 2;
        p->xsv = (float *)malloc((size_t)(T * nbp * 16) * sizeof(float));
        for (int64_t t = 0; t < T; t++)
            for (int64_t bp = 0; bp < nbp; bp++)
                for (int i = 0; i < 16; i++)
                    p->xsv[(t * nbp + bp) * 16 + i] = p->xs[t * nb + 2 * bp + (i >= 8)];
        if (kind == 8) {
            p->xu = (uint8_t *)malloc((size_t)(T * n_in));
            for (int64_t i = 0; i < T * n_in; i++) p->xu[i] = (uint8_t)(p->xq[i] + 128);
        } else {
            p->nx8 = (int32_t *)malloc((size_t)(T * nbp * 16) * sizeof(int32_t));
            for (int64_t t = 0; t < T; t++)
                for (int64_t l = 0; l < nbp * 16; l++) {
                    const int8_t *q = p->xq + t * n_in + 4 * l;
                    p->nx8[t * nbp * 16 + l] = -8 * ((int32_t)q[0] + q[1] + q[2] + q[3]);
                }
        }
    }
#endif
}

static void prep_free(prep_t *p) {
    free(p->xq);
    free(p->xs);
#ifdef HAVE_512
    free(p->xu);
    free(p->xsv);
    free(p->nx8);
#endif
}

/* One weight row against all T prepared tokens: y[t * y_stride] = w . x_t.
   The weight row is loaded once per tile of tokens. */
static void row_out(int kind, const uint8_t *w, const float *ws, const prep_t *p,
                    float *y, int64_t y_stride) {
    const int64_t T = p->T, n_in = p->n_in, nb = p->nb;
#ifdef HAVE_512
    if (p->use512) {
        const int64_t nbp = nb / 2;
        for (int64_t t0 = 0; t0 < T;) {
            const int64_t r = T - t0;
            /* tiles of 8/4/2/1 tokens; 3 or 7 tokens run as a padded 4 or 8 tile */
            const int n = r >= 7 ? 8 : r >= 3 ? 4 : (int)r;
            const uint8_t *xp[8];
            const float *sp[8];
            const int32_t *cp[8];
            float out[8];
            for (int t = 0; t < n; t++) {
                const int64_t tt = t0 + t < T ? t0 + t : T - 1;
                xp[t] = kind == 8 ? p->xu + tt * n_in : (const uint8_t *)(p->xq + tt * n_in);
                sp[t] = p->xsv + tt * nbp * 16;
                cp[t] = kind == 8 ? NULL : p->nx8 + tt * nbp * 16;
            }
            if (kind == 8) {
                const int8_t *wq = (const int8_t *)w;
                if (n == 8) tile512_q8_8(wq, ws, xp, sp, nbp, out);
                else if (n == 4) tile512_q8_4(wq, ws, xp, sp, nbp, out);
                else if (n == 2) tile512_q8_2(wq, ws, xp, sp, nbp, out);
                else tile512_q8_1(wq, ws, xp, sp, nbp, out);
            } else {
                const int8_t *const *xs8 = (const int8_t *const *)xp;
                if (n == 8) tile512_q4_8(w, ws, xs8, sp, cp, nbp, out);
                else if (n == 4) tile512_q4_4(w, ws, xs8, sp, cp, nbp, out);
                else if (n == 2) tile512_q4_2(w, ws, xs8, sp, cp, nbp, out);
                else tile512_q4_1(w, ws, xs8, sp, cp, nbp, out);
            }
            for (int t = 0; t < n && t0 + t < T; t++) y[(t0 + t) * y_stride] = out[t];
            t0 += n;
        }
        return;
    }
#endif
#if defined(__AVX2__) && defined(__FMA__) && !defined(LLMOS_NO_TILE)
    if (T >= 2) {
        for (int64_t t0 = 0; t0 < T; t0 += TT) {
            const int8_t *xp[TT];
            const float *sp[TT], *mp[TT];
            float out[TT];
            for (int t = 0; t < TT; t++) {  /* pad a short last tile by repeating */
                const int64_t tt = t0 + t < T ? t0 + t : T - 1;
                xp[t] = p->xq + tt * n_in; sp[t] = p->xs + tt * nb; mp[t] = p->xsum + tt * nb;
            }
            if (kind == 8) tile_q8((const int8_t *)w, ws, xp, sp, nb, out);
            else tile_q4(w, ws, xp, sp, mp, nb, out);
            for (int t = 0; t < TT && t0 + t < T; t++) y[(t0 + t) * y_stride] = out[t];
        }
        return;
    }
#endif
    for (int64_t t = 0; t < T; t++)
        y[t * y_stride] = kind == 8
            ? dot_q8((const int8_t *)w, ws, p->xq + t * n_in, p->xs + t * nb, nb)
            : dot_q4(w, ws, p->xq + t * n_in, p->xs + t * nb, p->xsum + t * nb, nb);
}

/* Y[t, o] = W[o, :] . X[t, :] for quantized W (kind 8 = q8, 4 = q4) */
static void qmatmul(int kind, const void *W, const float *S, const float *X, float *Y,
                    int64_t n_out, int64_t n_in, int64_t T) {
    prep_t p;
    prep_init(&p, kind, X, T, n_in);
    const int64_t row_bytes = kind == 8 ? n_in : n_in / 2, nb = n_in / QK;
    #pragma omp parallel for schedule(static)
    for (int64_t o = 0; o < n_out; o++)
        row_out(kind, (const uint8_t *)W + o * row_bytes, S + o * nb, &p, Y + o, n_out);
    prep_free(&p);
}

/* q4 quantization with the MSE-optimal scale search of quant.py, in C.
   For each 32-weight block, try scale = amax / div for each candidate divisor
   and keep the one with the lowest squared error (ties keep the earlier one). */
void llmos_quantize_q4(const float *w, int64_t rows, int64_t n_in, const double *divs,
                       int ndiv, uint8_t *data, float *scales) {
    const int64_t nb = n_in / QK;
    #pragma omp parallel for schedule(static)
    for (int64_t r = 0; r < rows; r++) {
        for (int64_t b = 0; b < nb; b++) {
            const float *x = w + r * n_in + b * QK;
            double amax = 0.0;
            for (int g = 0; g < QK; g++) { double a = fabs((double)x[g]); amax = a > amax ? a : amax; }
            double best_s = 0.0, best_err = 0.0;
            for (int c = 0; c < ndiv; c++) {
                double sc = amax / divs[c];
                if (sc < 1e-30) sc = 1e-30;
                double err = 0.0;
                for (int g = 0; g < QK; g++) {
                    double q = nearbyint((double)x[g] / sc);
                    q = q < -8 ? -8 : q > 7 ? 7 : q;
                    const double d = q * sc - (double)x[g];
                    err += d * d;
                }
                if (c == 0 || err < best_err) { best_err = err; best_s = sc; }
            }
            const float s = amax > 0 ? (float)best_s : 0.0f;
            scales[r * nb + b] = s;
            const float safe = s > 0 ? s : 1.0f;
            uint8_t *o = data + r * (n_in / 2) + b * (QK / 2);
            for (int j = 0; j < QK / 2; j++) {
                int lo = (int)nearbyintf(x[j] / safe), hi = (int)nearbyintf(x[j + QK / 2] / safe);
                lo = lo < -8 ? -8 : lo > 7 ? 7 : lo;
                hi = hi < -8 ? -8 : hi > 7 ? 7 : hi;
                o[j] = (uint8_t)((lo + 8) | ((hi + 8) << 4));
            }
        }
    }
}

/* Grouped matmul: G independent problems Y_g (T_g, n_out) = X_g (T_g, n_in) @ W_g.T
   with equal shapes, in ONE parallel region. Mixture-of-Experts layers use it to
   run every selected expert of a layer at once, instead of one call per expert. */
void llmos_grouped_matmul(int kind, int64_t G, const void *const *W, const float *const *S,
                          const float *const *X, float *const *Y, const int64_t *T,
                          int64_t n_out, int64_t n_in) {
    prep_t *p = (prep_t *)malloc((size_t)G * sizeof(prep_t));
    for (int64_t g = 0; g < G; g++) prep_init(&p[g], kind, X[g], T[g], n_in);
    const int64_t row_bytes = kind == 8 ? n_in : n_in / 2, nb = n_in / QK;
    #pragma omp parallel for collapse(2) schedule(static)
    for (int64_t g = 0; g < G; g++)
        for (int64_t o = 0; o < n_out; o++)
            row_out(kind, (const uint8_t *)W[g] + o * row_bytes, S[g] + o * nb, &p[g],
                    Y[g] + o, n_out);
    for (int64_t g = 0; g < G; g++) prep_free(&p[g]);
    free(p);
}

void llmos_q8_matmul(const int8_t *W, const float *S, const float *X, float *Y,
                     int64_t n_out, int64_t n_in, int64_t T) {
    qmatmul(8, W, S, X, Y, n_out, n_in, T);
}

void llmos_q4_matmul(const uint8_t *W, const float *S, const float *X, float *Y,
                     int64_t n_out, int64_t n_in, int64_t T) {
    qmatmul(4, W, S, X, Y, n_out, n_in, T);
}

void llmos_f32_matmul(const float *W, const float *X, float *Y,
                      int64_t n_out, int64_t n_in, int64_t T) {
    #pragma omp parallel for schedule(static)
    for (int64_t o = 0; o < n_out; o++) {
        const float *w = W + o * n_in;
        for (int64_t t = 0; t < T; t++) {
            const float *x = X + t * n_in;
            float sum = 0.0f;
            #pragma omp simd reduction(+:sum)
            for (int64_t i = 0; i < n_in; i++) sum += w[i] * x[i];
            Y[t * n_out + o] = sum;
        }
    }
}

#if (defined(__AVX2__) && defined(__F16C__) && defined(__FMA__)) || defined(__FLT16_MAX__)
#define LLMOS_HAVE_F16 1
void llmos_f16_matmul(const uint16_t *W, const float *X, float *Y,
                      int64_t n_out, int64_t n_in, int64_t T) {
    #pragma omp parallel for schedule(static)
    for (int64_t o = 0; o < n_out; o++) {
        const uint16_t *w = W + o * n_in;
        for (int64_t t = 0; t < T; t++) {
            const float *x = X + t * n_in;
            int64_t i = 0;
            float sum = 0.0f;
#if defined(__AVX2__) && defined(__F16C__) && defined(__FMA__)
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
            for (; i + 16 <= n_in; i += 16) {
                __m256 w0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w + i)));
                __m256 w1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w + i + 8)));
                a0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x + i), a0);
                a1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x + i + 8), a1);
            }
            sum = hsum256(_mm256_add_ps(a0, a1));
            for (; i < n_in; i++) sum += _cvtsh_ss(w[i]) * x[i];
#else
            const _Float16 *wh = (const _Float16 *)w;
            #pragma omp simd reduction(+:sum)
            for (i = 0; i < n_in; i++) sum += (float)wh[i] * x[i];
#endif
            Y[t * n_out + o] = sum;
        }
    }
}
#endif
"""

_lock = threading.Lock()
_lib = None
_tried = False
_error: str | None = None


def _cache_dir() -> Path:
    base = os.environ.get("LLMOS_CACHE") or os.path.join(
        os.environ.get("XDG_CACHE_HOME", os.path.expanduser("~/.cache")), "llmos")
    return Path(base) / "kernels"


def _compile() -> ctypes.CDLL:
    cc = os.environ.get("CC") or shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if not cc:
        raise RuntimeError("no C compiler found")
    flags_variants = [
        ["-O3", "-march=native", "-fopenmp", "-fopenmp-simd"],
        ["-O3", "-march=native", "-fopenmp"],
        ["-O3", "-mcpu=native", "-fopenmp"],
        ["-O3", "-march=native"],  # e.g. macOS clang without libomp
        ["-O3"],
    ]
    if os.environ.get("LLMOS_KERNEL_FLAGS"):  # e.g. to test the portable code paths
        flags_variants = [os.environ["LLMOS_KERNEL_FLAGS"].split()]
    key = hashlib.sha256((_C_SOURCE + cc + sys.platform + repr(flags_variants))
                         .encode()).hexdigest()[:16]
    out_dir = _cache_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    so = out_dir / f"llmos_kernels_{key}.so"
    if so.exists():
        try:
            return ctypes.CDLL(str(so))
        except OSError:
            so.unlink(missing_ok=True)
    errors = []
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "k.c"
        src.write_text(_C_SOURCE)
        for flags in flags_variants:
            tmp = Path(td) / "k.so"
            cmd = [cc, *flags, "-shared", "-fPIC", str(src), "-o", str(tmp)]
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode == 0:
                try:
                    lib = ctypes.CDLL(str(tmp))
                except OSError as e:
                    errors.append(str(e))
                    continue
                shutil.copy(tmp, so)
                return ctypes.CDLL(str(so))
            errors.append(r.stderr.strip().splitlines()[-1] if r.stderr.strip() else "?")
    raise RuntimeError("kernel compilation failed: " + " | ".join(errors))


def _setup(lib: ctypes.CDLL) -> None:
    p, i64 = ctypes.c_void_p, ctypes.c_int64
    lib.llmos_q8_matmul.argtypes = [p, p, p, p, i64, i64, i64]
    lib.llmos_q4_matmul.argtypes = [p, p, p, p, i64, i64, i64]
    lib.llmos_simd.restype = ctypes.c_char_p
    lib.llmos_set_threads.argtypes = [ctypes.c_int]
    lib.llmos_get_threads.restype = ctypes.c_int
    lib.llmos_f32_matmul.argtypes = [p, p, p, i64, i64, i64]
    lib.llmos_quantize_q4.argtypes = [p, i64, i64, p, ctypes.c_int, p, p]
    lib.llmos_grouped_matmul.argtypes = [ctypes.c_int, i64, p, p, p, p, p, i64, i64]
    if hasattr(lib, "llmos_f16_matmul"):
        lib.llmos_f16_matmul.argtypes = [p, p, p, i64, i64, i64]


def get() -> ctypes.CDLL | None:  # noqa: C901
    """Return the compiled kernel library, or None if unavailable."""
    global _lib, _tried, _error
    if os.environ.get("LLMOS_NO_KERNELS"):
        return None
    with _lock:
        if not _tried:
            _tried = True
            try:
                _lib = _compile()
                _setup(_lib)
            except Exception as e:  # pragma: no cover - environment dependent
                _lib, _error = None, str(e)
    return _lib


def status() -> str:
    lib = get()
    if lib is None:
        return f"numpy fallback ({_error or 'disabled'})"
    f16 = "+f16" if hasattr(lib, "llmos_f16_matmul") else ""
    return (f"native {lib.llmos_simd().decode()} (f32+q8+q4{f16}, "
            f"{lib.llmos_get_threads()} threads)")


def set_threads(n: int) -> None:
    lib = get()
    if lib is not None:
        lib.llmos_set_threads(int(n))


def _ptr(a: np.ndarray) -> int:
    return a.ctypes.data


def matmul(x: np.ndarray, kind: str, data: np.ndarray, scales: np.ndarray | None,
           group: int) -> np.ndarray | None:
    """x (T, in) float32 @ W.T -> (T, out). Returns None if no native kernel applies."""
    lib = get()
    if lib is None:
        return None
    x = np.ascontiguousarray(x, dtype=np.float32)
    T, n_in = x.shape
    n_out = data.shape[0]
    if not data.flags.c_contiguous:
        return None
    y = np.empty((T, n_out), dtype=np.float32)
    if kind in ("q8", "q4"):
        if group != 32 or scales is None or not scales.flags.c_contiguous:
            return None
        fn = lib.llmos_q8_matmul if kind == "q8" else lib.llmos_q4_matmul
        fn(_ptr(data), _ptr(scales), _ptr(x), _ptr(y), n_out, n_in, T)
    elif kind == "f32" and data.dtype == np.float32:
        lib.llmos_f32_matmul(_ptr(data), _ptr(x), _ptr(y), n_out, n_in, T)
    elif kind == "f16" and hasattr(lib, "llmos_f16_matmul"):
        lib.llmos_f16_matmul(_ptr(data), _ptr(x), _ptr(y), n_out, n_in, T)
    else:
        return None
    return y


def grouped_matmul(kind: str, weights: list, scales: list, xs: list) -> list | None:
    """Several independent (T_g, n_in) @ W_g.T products with identical weight
    shapes in one native call. Returns None if no native kernel applies."""
    lib = get()
    if lib is None or kind not in ("q8", "q4") or not weights:
        return None
    G = len(weights)
    n_out = weights[0].shape[0]
    xs = [np.ascontiguousarray(x, dtype=np.float32) for x in xs]
    n_in = xs[0].shape[1]
    if n_in % 32 or any(not w.flags.c_contiguous for w in weights):
        return None
    ys = [np.empty((x.shape[0], n_out), dtype=np.float32) for x in xs]
    arr = lambda items: (ctypes.c_void_p * G)(*[a.ctypes.data for a in items])
    T = (ctypes.c_int64 * G)(*[x.shape[0] for x in xs])
    lib.llmos_grouped_matmul(8 if kind == "q8" else 4, G, arr(weights), arr(scales), arr(xs),
                             arr(ys), T, n_out, n_in)
    return ys


# ---------------------------------------------------------------- BLAS threads
# NumPy's OpenBLAS keeps its own thread pool, whose threads busy-wait after
# each call. During decode those spinning threads steal the cores our OpenMP
# kernels need, so we shrink BLAS to one thread for decode and restore it for
# prefill (where BLAS does the heavy GEMMs).

_blas_setters: list | None = None
_blas_current: int | None = None


def _find_blas_setters() -> list:
    setters = []
    try:
        with open("/proc/self/maps") as f:
            libs = {line.split()[-1] for line in f if "blas" in line.lower() and ".so" in line}
    except OSError:
        return setters
    for path in libs:
        try:
            lib = ctypes.CDLL(path)
        except OSError:
            continue
        for sym in ("scipy_openblas_set_num_threads64_", "scipy_openblas_set_num_threads",
                    "openblas_set_num_threads64_", "openblas_set_num_threads",
                    "MKL_Set_Num_Threads"):
            fn = getattr(lib, sym, None)
            if fn is not None:
                fn.argtypes = [ctypes.c_int]
                setters.append(fn)
                break
    return setters


def set_blas_threads(n: int) -> None:
    global _blas_setters, _blas_current
    if n == _blas_current:
        return
    if _blas_setters is None:
        _blas_setters = _find_blas_setters()
    for fn in _blas_setters:
        try:
            fn(int(n))
        except Exception:  # pragma: no cover
            pass
    _blas_current = n
