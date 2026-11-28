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
#if defined(__AVX2__) && defined(__FMA__) && (defined(__AVXVNNI__) || \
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

/* Y[t, o] = W[o, :] . X[t, :] for quantized W (kind 8 = q8, 4 = q4) */
static void qmatmul(int kind, const void *W, const float *S, const float *X, float *Y,
                    int64_t n_out, int64_t n_in, int64_t T) {
    const int64_t nb = n_in / QK;
    int8_t *xq = (int8_t *)malloc((size_t)(T * n_in));
    float *xs = (float *)malloc((size_t)(2 * T * nb) * sizeof(float));
    float *xsum = xs + T * nb;
    for (int64_t t = 0; t < T; t++)
        quantize_row(X + t * n_in, xq + t * n_in, xs + t * nb, xsum + t * nb, n_in);
    const int64_t row_bytes = kind == 8 ? n_in : n_in / 2;
    #pragma omp parallel for schedule(static)
    for (int64_t o = 0; o < n_out; o++) {
        const uint8_t *w = (const uint8_t *)W + o * row_bytes;
        for (int64_t t = 0; t < T; t++) {
            Y[t * n_out + o] = kind == 8
                ? dot_q8((const int8_t *)w, S + o * nb, xq + t * n_in, xs + t * nb, nb)
                : dot_q4(w, S + o * nb, xq + t * n_in, xs + t * nb, xsum + t * nb, nb);
        }
    }
    free(xq);
    free(xs);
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
