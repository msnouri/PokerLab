/* The fitting step of learner.py for processors with a matrix unit (Intel AMX). It does what
 * `gradients` and `Adam` do there, about six times faster. Without AMX the library reports that it is
 * not ready and numpy does the work. Matrices are multiplied in 16-bit bfloat, sums are kept in
 * 32 bits and so are the weights. tests/test_valuenet.py compares both. */
#include <math.h>
#include <stdint.h>
#include <string.h>

#define MAXH 512                    /* widest layer */
#define PAD(n, to) (((n) + (to) - 1) / (to) * (to))
#define ALIGNED __attribute__((aligned(64)))

#if defined(__AMX_BF16__) && defined(__AVX512BF16__) && defined(__linux__)
#include <immintrin.h>
#include <sys/syscall.h>
#include <unistd.h>

typedef uint16_t bf;

/* Linux asks every process to request the matrix unit once. */
int fit_ready(void) { return syscall(SYS_arch_prctl, 0x1023, 18) == 0; }

static void tiles_on(void) {
    struct { uint8_t palette, start, zero[14]; uint16_t bytes[16]; uint8_t rows[16]; } ALIGNED t;
    memset(&t, 0, sizeof t);
    t.palette = 1;
    for (int k = 0; k < 8; k++) { t.bytes[k] = 64; t.rows[k] = 16; }
    _tile_loadconfig(&t);
}

/* C = A B, or C += A B with `add`. A holds rows of bfloat pairs [m][k], B blocks of 16 columns with two rows
 * interleaved. */
static void multiply(float *c, int ldc, const bf *a, const bf *b, int m, int n, int k, int add) {
    for (int i = 0; i < m; i += 32) for (int j = 0; j < n; j += 32) {
        int two_i = i + 16 < m, two_j = j + 16 < n;
        if (add) {
            _tile_loadd(0, c + (long)i * ldc + j, ldc * 4);
            if (two_j) _tile_loadd(1, c + (long)i * ldc + j + 16, ldc * 4);
            if (two_i) _tile_loadd(2, c + (long)(i + 16) * ldc + j, ldc * 4);
            if (two_i && two_j) _tile_loadd(3, c + (long)(i + 16) * ldc + j + 16, ldc * 4);
        } else { _tile_zero(0); _tile_zero(1); _tile_zero(2); _tile_zero(3); }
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
static void to_rows(bf *to, const float *from, int rows, int cols) {
    for (long k = 0; k < (long)rows * cols; k += 16)
        _mm256_storeu_si256((__m256i *)(to + k), (__m256i)_mm512_cvtneps_pbh(_mm512_loadu_ps(from + k)));
}

static inline __m512i pair(const bf *r0, const bf *r1) {
    return _mm512_or_si512(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)r0)),
                           _mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)r1)), 16));
}

/* [k][n] rows to the form of B above */
static void to_blocks(bf *to, const bf *from, int k, int n) {
    for (int j = 0; j < n; j += 16) for (int p = 0; p < k; p += 2)
        _mm512_storeu_si512(to + (long)j * k + p * 16, pair(from + (long)p * n + j, from + (long)(p + 1) * n + j));
}

/* [k][n] rows to the rows of the transposed matrix, [n][k] */
static void turn(bf *to, const bf *from, int k, int n) {
    for (int p = 0; p < k; p += 32) for (int j = 0; j < n; j += 16) {
        __m512i r[16], t[16];
        for (int q = 0; q < 16; q++) r[q] = pair(from + (long)(p + 2 * q) * n + j, from + (long)(p + 2 * q + 1) * n + j);
        for (int q = 0; q < 16; q += 2) { t[q] = _mm512_unpacklo_epi32(r[q], r[q + 1]); t[q + 1] = _mm512_unpackhi_epi32(r[q], r[q + 1]); }
        for (int q = 0; q < 16; q += 4) {
            r[q] = _mm512_unpacklo_epi64(t[q], t[q + 2]); r[q + 1] = _mm512_unpackhi_epi64(t[q], t[q + 2]);
            r[q + 2] = _mm512_unpacklo_epi64(t[q + 1], t[q + 3]); r[q + 3] = _mm512_unpackhi_epi64(t[q + 1], t[q + 3]);
        }
        for (int q = 0; q < 4; q++) {
            t[q] = _mm512_shuffle_i32x4(r[q], r[q + 4], 0x88); t[q + 4] = _mm512_shuffle_i32x4(r[q], r[q + 4], 0xdd);
            t[q + 8] = _mm512_shuffle_i32x4(r[q + 8], r[q + 12], 0x88); t[q + 12] = _mm512_shuffle_i32x4(r[q + 8], r[q + 12], 0xdd);
        }
        for (int q = 0; q < 8; q++) {
            _mm512_storeu_si512(to + (long)(j + q) * k + p, _mm512_shuffle_i32x4(t[q], t[q + 8], 0x88));
            _mm512_storeu_si512(to + (long)(j + q + 8) * k + p, _mm512_shuffle_i32x4(t[q], t[q + 8], 0xdd));
        }
    }
}

#define N 256                       /* decisions handled at a time, `BLOCK` in learner.py */

typedef struct { bf forward[MAXH * MAXH], back[MAXH * MAXH]; } Packed;

static void pack(Packed *to, const float *w, int rows, int cols, int krows, int kcols) {
    static __thread float full[MAXH * MAXH] ALIGNED;
    static __thread bf flat[MAXH * MAXH] ALIGNED, turned[MAXH * MAXH] ALIGNED;
    memset(full, 0, sizeof(float) * krows * kcols);
    for (int r = 0; r < rows; r++) memcpy(full + (long)r * kcols, w + (long)r * cols, cols * sizeof(float));
    to_rows(flat, full, krows, kcols);
    to_blocks(to->forward, flat, krows, kcols);
    turn(turned, flat, krows, kcols);
    to_blocks(to->back, turned, kcols, krows);
}

static void rectify(float *a, const float *bias, int rows, int cols, int used) {
    __m512 zero = _mm512_setzero_ps();
    float b[MAXH] ALIGNED = {0};
    memcpy(b, bias, used * sizeof(float));
    for (int r = 0; r < rows; r++) for (int c = 0; c < cols; c += 16)
        _mm512_storeu_ps(a + (long)r * cols + c, _mm512_max_ps(zero, _mm512_add_ps(_mm512_loadu_ps(a + (long)r * cols + c), _mm512_loadu_ps(b + c))));
}

static void gate(float *d, const float *a, long count) {
    __m512 zero = _mm512_setzero_ps();
    for (long k = 0; k < count; k += 16)
        _mm512_storeu_ps(d + k, _mm512_maskz_loadu_ps(_mm512_cmp_ps_mask(_mm512_loadu_ps(a + k), zero, _CMP_GT_OQ), d + k));
}

/* Adds the gradients of `n` decisions to `g`, a flat vector in the order w1 wc b1 w2 b2 w3 b3 w4 b4 like `w`.
 * They lie in blocks of N neighbours that begin at `starts`. `total` is the size of the whole batch. Returns the
 * summed loss. */
static double gradients(const float *w, const int *dims, const uint16_t *xs, const uint8_t *cls, const uint8_t *legal,
                        const float *y, const long *starts, int n, int total, int mix, float *g) {
    static __thread Packed p1, p2, p3, p4;
    static __thread float x[N * MAXH] ALIGNED, a1[N * MAXH] ALIGNED, a2[N * MAXH] ALIGNED, a3[N * MAXH] ALIGNED, q[N * 32] ALIGNED,
        e[N * 32] ALIGNED, d1[N * MAXH] ALIGNED, d2[N * MAXH] ALIGNED, d3[N * MAXH] ALIGNED;
    static __thread float g1[MAXH * MAXH] ALIGNED, g2[MAXH * MAXH] ALIGNED, g3[MAXH * MAXH] ALIGNED, g4[MAXH * 32] ALIGNED;
    static __thread bf rows[N * MAXH] ALIGNED, xr[N * MAXH] ALIGNED, tx[N * MAXH] ALIGNED, t1[N * MAXH] ALIGNED, t2[N * MAXH] ALIGNED,
        t3[N * MAXH] ALIGNED, blocks[N * MAXH] ALIGNED;
    int d = dims[0], classes = dims[1], h1 = dims[2], h2 = dims[3], h3 = dims[4], acts = dims[5], kd = PAD(d, 32);
    const float *w1 = w, *wc = w1 + (long)d * h1, *b1 = wc + (long)classes * h1, *w2 = b1 + h1, *b2 = w2 + (long)h1 * h2,
                *w3 = b2 + h2, *b3 = w3 + (long)h2 * h3, *w4 = b3 + h3, *b4 = w4 + (long)h3 * acts;
    float *gw1 = g, *gc = gw1 + (long)d * h1, *gb1 = gc + (long)classes * h1, *gw2 = gb1 + h1, *gb2 = gw2 + (long)h1 * h2,
          *gw3 = gb2 + h2, *gb3 = gw3 + (long)h2 * h3, *gw4 = gb3 + h3, *gb4 = gw4 + (long)h3 * acts;
    tiles_on();
    pack(&p1, w1, d, h1, kd, h1); pack(&p2, w2, h1, h2, h1, h2); pack(&p3, w3, h2, h3, h2, h3); pack(&p4, w4, h3, acts, h3, 32);
    memset(g1, 0, sizeof(float) * kd * h1); memset(g2, 0, sizeof(float) * h1 * h2); memset(g3, 0, sizeof(float) * h2 * h3);
    memset(g4, 0, sizeof(float) * h3 * 32);
    double loss = 0;
    for (int block = 0; block * N < n; block++) {
        int m = n - block * N < N ? n - block * N : N;
        long at = starts[block];
        memset(x, 0, sizeof(float) * N * kd);
        for (int r = 0; r < m; r++) {
            const uint16_t *from = xs + (at + r) * d;
            int c = 0;
            for (; c + 16 <= d; c += 16) _mm512_storeu_ps(x + (long)r * kd + c, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(from + c))));
            for (; c < d; c++) x[(long)r * kd + c] = _cvtsh_ss(from[c]);
        }
        to_rows(xr, x, N, kd);
        for (int r = 0; r < N; r++) if (r < m) memcpy(a1 + (long)r * h1, wc + (long)cls[at + r] * h1, h1 * sizeof(float)); else memset(a1 + (long)r * h1, 0, h1 * sizeof(float));
        multiply(a1, h1, xr, p1.forward, N, h1, kd, 1);
        rectify(a1, b1, N, h1, h1);
        to_rows(rows, a1, N, h1); turn(t1, rows, N, h1);
        multiply(a2, h2, rows, p2.forward, N, h2, h1, 0); rectify(a2, b2, N, h2, h2);
        to_rows(rows, a2, N, h2); turn(t2, rows, N, h2);
        multiply(a3, h3, rows, p3.forward, N, h3, h2, 0); rectify(a3, b3, N, h3, h3);
        to_rows(rows, a3, N, h3); turn(t3, rows, N, h3);
        multiply(q, 32, rows, p4.forward, N, 32, h3, 0);
        memset(e, 0, sizeof e);
        for (int r = 0; r < m; r++) {
            const uint8_t *ok = legal + (at + r) * acts;
            const float *want = y + (at + r) * acts;
            float *out = q + r * 32, *err = e + r * 32;
            for (int a = 0; a < acts; a++) out[a] += b4[a];
            if (mix) {
                float top = -1e30f, sum = 0, p[32];
                for (int a = 0; a < acts; a++) if (ok[a] && out[a] > top) top = out[a];
                for (int a = 0; a < acts; a++) { p[a] = ok[a] ? expf(out[a] - top) : 0; sum += p[a]; }
                for (int a = 0; a < acts; a++) {
                    p[a] /= sum;
                    if (want[a] > 0) loss -= want[a] * logf(p[a] + 1e-9f);
                    err[a] = (p[a] - want[a]) / total;
                }
            } else for (int a = 0; a < acts; a++) if (ok[a]) {
                float off = out[a] - want[a];
                loss += off * off;
                err[a] = off * 2 / total;
            }
        }
        to_rows(rows, e, N, 32); multiply(d3, h3, rows, p4.back, N, h3, 32, 0); gate(d3, a3, (long)N * h3);
        to_blocks(blocks, rows, N, 32); multiply(g4, 32, t3, blocks, h3, 32, N, 1);
        to_rows(rows, d3, N, h3); multiply(d2, h2, rows, p3.back, N, h2, h3, 0); gate(d2, a2, (long)N * h2);
        to_blocks(blocks, rows, N, h3); multiply(g3, h3, t2, blocks, h2, h3, N, 1);
        to_rows(rows, d2, N, h2); multiply(d1, h1, rows, p2.back, N, h1, h2, 0); gate(d1, a1, (long)N * h1);
        to_blocks(blocks, rows, N, h2); multiply(g2, h2, t1, blocks, h1, h2, N, 1);
        to_rows(rows, d1, N, h1); turn(tx, xr, N, kd); to_blocks(blocks, rows, N, h1); multiply(g1, h1, tx, blocks, kd, h1, N, 1);
        for (int r = 0; r < m; r++) {
            float *c = gc + (long)cls[at + r] * h1, *from = d1 + (long)r * h1;
            for (int k = 0; k < h1; k++) { c[k] += from[k]; gb1[k] += from[k]; }
            for (int k = 0; k < h2; k++) gb2[k] += d2[(long)r * h2 + k];
            for (int k = 0; k < h3; k++) gb3[k] += d3[(long)r * h3 + k];
            for (int k = 0; k < acts; k++) gb4[k] += e[r * 32 + k];
        }
    }
    _tile_release();
    for (long k = 0; k < (long)d * h1; k++) gw1[k] += g1[k];
    for (long k = 0; k < (long)h1 * h2; k++) gw2[k] += g2[k];
    for (long k = 0; k < (long)h2 * h3; k++) gw3[k] += g3[k];
    for (int r = 0; r < h3; r++) for (int a = 0; a < acts; a++) gw4[(long)r * acts + a] += g4[(long)r * 32 + a];
    return loss;
}

/* ------------------------------------------------------------- several steps on several threads */
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdlib.h>

#define THREADS 16
typedef struct {
    float *w, *m, *v, *average, *g[THREADS];
    const int *dims;
    const uint16_t *x;
    const uint8_t *cls, *legal;
    const float *y;
    const long *at;
    long count, done;
    int steps, batch, mix, threads;
    double lr, most, rate, loss[THREADS], norm[THREADS];
    atomic_int waiting, turn;
} Job;
typedef struct { Job *job; int id; } Worker;

/* Everybody waits here for the others. Waiting is short, so it does not go through the kernel at first. */
static void meet(Job *j) {
    int turn = atomic_load(&j->turn);
    if (atomic_fetch_add(&j->waiting, 1) == j->threads - 1) { atomic_store(&j->waiting, 0); atomic_fetch_add(&j->turn, 1); return; }
    for (long spins = 0; atomic_load(&j->turn) == turn; spins++) if (spins < 20000) _mm_pause(); else sched_yield();
}

static void *work(void *arg) {
    Worker *me = arg;
    Job *j = me->job;
    int id = me->id, blocks = (j->batch + N - 1) / N, first = blocks * id / j->threads, end = blocks * (id + 1) / j->threads,
        rows = (end * N < j->batch ? end * N : j->batch) - first * N;
    long from = j->count * id / j->threads, to = j->count * (id + 1) / j->threads;
    for (int step = 0; step < j->steps; step++) {
        memset(j->g[id], 0, sizeof(float) * j->count);
        j->loss[id] += gradients(j->w, j->dims, j->x, j->cls, j->legal, j->y, j->at + (long)step * blocks + first, rows,
                                 j->batch, j->mix, j->g[id]);
        meet(j);
        double norm = 0;
        float *restrict g = j->g[0];
        for (int t = 1; t < j->threads; t++) { const float *restrict other = j->g[t]; for (long k = from; k < to; k++) g[k] += other[k]; }
        for (long k = from; k < to; k++) norm += (double)g[k] * g[k];
        j->norm[id] = norm;
        meet(j);
        norm = 0;
        for (int t = 0; t < j->threads; t++) norm += j->norm[t];
        norm = sqrt(norm);
        /* Adam, with the gradient cut to length `most`, and the running average of the weights */
        double t = (double)(j->done + step + 1);
        float cut = norm > j->most ? (float)(j->most / norm) : 1.f, r = (float)j->rate,
              s = (float)(j->lr * sqrt(1 - pow(.999, t)) / (1 - pow(.9, t)));
        float *restrict w = j->w, *restrict m = j->m, *restrict v = j->v, *restrict average = j->average;
        for (long k = from; k < to; k++) {
            float e = g[k] * cut;
            m[k] += .1f * (e - m[k]);
            v[k] += .001f * (e * e - v[k]);
            w[k] -= s * m[k] / (sqrtf(v[k]) + 1e-8f);
            average[k] += r * (w[k] - average[k]);
        }
        meet(j);
    }
    return 0;
}

/* `steps` steps of Adam. `at` holds where the blocks of each batch begin, step after step. Returns the summed
 * loss. */
double fit_run(float *w, float *m, float *v, float *average, long count, const int *dims, const uint16_t *x,
               const uint8_t *cls, const uint8_t *legal, const float *y, const long *at, int steps, int batch, double lr,
               long done, double most, double rate, int mix, int threads) {
    Job j = {.w = w, .m = m, .v = v, .average = average, .dims = dims, .x = x, .cls = cls, .legal = legal, .y = y, .at = at,
             .count = count, .done = done, .steps = steps, .batch = batch, .mix = mix,
             .threads = threads > THREADS ? THREADS : threads, .lr = lr, .most = most, .rate = rate};
    pthread_t thread[THREADS];
    Worker worker[THREADS];
    double loss = 0;
    for (int t = 0; t < j.threads; t++) { j.g[t] = malloc(sizeof(float) * count); worker[t] = (Worker){&j, t}; }
    for (int t = 1; t < j.threads; t++) pthread_create(&thread[t], 0, work, &worker[t]);
    work(&worker[0]);
    for (int t = 1; t < j.threads; t++) pthread_join(thread[t], 0);
    for (int t = 0; t < j.threads; t++) { loss += j.loss[t]; free(j.g[t]); }
    return loss;
}
#else
int fit_ready(void) { return 0; }
#endif
