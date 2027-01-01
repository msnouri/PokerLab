/* Matrix products with the matrix unit of newer Intel processors (AMX), shared by fit.c and ranges.c.
 * Matrices are multiplied in 16-bit bfloat and summed in 32 bits. AMX is 1 where all this is available. */
#include <stdint.h>
#include <string.h>

#define MAXH 512 /* widest layer */
#define PAD(n, to) (((n) + (to) - 1) / (to) * (to))
#define ALIGNED __attribute__((aligned(64)))

#if defined(__AMX_BF16__) && defined(__AVX512BF16__) && defined(__linux__)
#define AMX 1
#include <immintrin.h>
#include <sys/syscall.h>
#include <unistd.h>

typedef uint16_t bf;

/* Linux asks every process to request the matrix unit once. */
static int amx_ready(void) { return syscall(SYS_arch_prctl, 0x1023, 18) == 0; }

static inline void tiles_on(void) {
    struct {
        uint8_t palette, start, zero[14];
        uint16_t bytes[16];
        uint8_t rows[16];
    } ALIGNED t;
    memset(&t, 0, sizeof t);
    t.palette = 1;
    for (int k = 0; k < 8; k++) {
        t.bytes[k] = 64;
        t.rows[k] = 16;
    }
    _tile_loadconfig(&t);
}

/* C = A B, or C += A B with `add`. A holds rows of bfloat pairs [m][k], B blocks of 16 columns with two rows
 * interleaved. */
static inline void multiply(float *c, int ldc, const bf *a, const bf *b, int m, int n, int k, int add) {
    for (int i = 0; i < m; i += 32)
        for (int j = 0; j < n; j += 32) {
            int two_i = i + 16 < m, two_j = j + 16 < n;
            if (add) {
                _tile_loadd(0, c + (long)i * ldc + j, ldc * 4);
                if (two_j) _tile_loadd(1, c + (long)i * ldc + j + 16, ldc * 4);
                if (two_i) _tile_loadd(2, c + (long)(i + 16) * ldc + j, ldc * 4);
                if (two_i && two_j) _tile_loadd(3, c + (long)(i + 16) * ldc + j + 16, ldc * 4);
            } else {
                _tile_zero(0);
                _tile_zero(1);
                _tile_zero(2);
                _tile_zero(3);
            }
            for (int p = 0; p < k; p += 32) {
                _tile_loadd(4, a + (long)i * k + p, k * 2);
                if (two_i) _tile_loadd(5, a + (long)(i + 16) * k + p, k * 2);
                _tile_loadd(6, b + (long)j * k + p * 16, 64);
                if (two_j) _tile_loadd(7, b + (long)(j + 16) * k + p * 16, 64);
                _tile_dpbf16ps(0, 4, 6);
                if (two_j) _tile_dpbf16ps(1, 4, 7);
                if (two_i) _tile_dpbf16ps(2, 5, 6);
                if (two_i && two_j) _tile_dpbf16ps(3, 5, 7);
            }
            _tile_stored(0, c + (long)i * ldc + j, ldc * 4);
            if (two_j) _tile_stored(1, c + (long)i * ldc + j + 16, ldc * 4);
            if (two_i) _tile_stored(2, c + (long)(i + 16) * ldc + j, ldc * 4);
            if (two_i && two_j) _tile_stored(3, c + (long)(i + 16) * ldc + j + 16, ldc * 4);
        }
}

/* rows of floats to rows of bfloat; `cols` is a multiple of 16 */
static inline void to_rows(bf *to, const float *from, int rows, int cols) {
    for (long k = 0; k < (long)rows * cols; k += 16)
        _mm256_storeu_si256((__m256i *)(to + k), (__m256i)_mm512_cvtneps_pbh(_mm512_loadu_ps(from + k)));
}

static inline __m512i pair(const bf *r0, const bf *r1) {
    return _mm512_or_si512(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)r0)),
                           _mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)r1)), 16));
}

/* [k][n] rows to the form of B above */
static inline void to_blocks(bf *to, const bf *from, int k, int n) {
    for (int j = 0; j < n; j += 16)
        for (int p = 0; p < k; p += 2)
            _mm512_storeu_si512(to + (long)j * k + p * 16, pair(from + (long)p * n + j, from + (long)(p + 1) * n + j));
}

/* [k][n] rows to the rows of the transposed matrix, [n][k] */
static inline void turn(bf *to, const bf *from, int k, int n) {
    for (int p = 0; p < k; p += 32)
        for (int j = 0; j < n; j += 16) {
            __m512i r[16], t[16];
            for (int q = 0; q < 16; q++)
                r[q] = pair(from + (long)(p + 2 * q) * n + j, from + (long)(p + 2 * q + 1) * n + j);
            for (int q = 0; q < 16; q += 2) {
                t[q] = _mm512_unpacklo_epi32(r[q], r[q + 1]);
                t[q + 1] = _mm512_unpackhi_epi32(r[q], r[q + 1]);
            }
            for (int q = 0; q < 16; q += 4) {
                r[q] = _mm512_unpacklo_epi64(t[q], t[q + 2]);
                r[q + 1] = _mm512_unpackhi_epi64(t[q], t[q + 2]);
                r[q + 2] = _mm512_unpacklo_epi64(t[q + 1], t[q + 3]);
                r[q + 3] = _mm512_unpackhi_epi64(t[q + 1], t[q + 3]);
            }
            for (int q = 0; q < 4; q++) {
                t[q] = _mm512_shuffle_i32x4(r[q], r[q + 4], 0x88);
                t[q + 4] = _mm512_shuffle_i32x4(r[q], r[q + 4], 0xdd);
                t[q + 8] = _mm512_shuffle_i32x4(r[q + 8], r[q + 12], 0x88);
                t[q + 12] = _mm512_shuffle_i32x4(r[q + 8], r[q + 12], 0xdd);
            }
            for (int q = 0; q < 8; q++) {
                _mm512_storeu_si512(to + (long)(j + q) * k + p, _mm512_shuffle_i32x4(t[q], t[q + 8], 0x88));
                _mm512_storeu_si512(to + (long)(j + q + 8) * k + p, _mm512_shuffle_i32x4(t[q], t[q + 8], 0xdd));
            }
        }
}
#endif
