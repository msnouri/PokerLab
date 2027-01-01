/* The fitting step of learner.py for processors with a matrix unit (Intel AMX). It does what
 * `gradients` and `Adam` do there, about six times faster. Without AMX the library reports that it is
 * not ready and numpy does the work. Matrices are multiplied in 16-bit bfloat, sums are kept in
 * 32 bits and so are the weights. tests/test_valuenet.py compares both. */
#include <math.h>
#include "amx.h"

#ifdef AMX
#define N 256    /* decisions handled at a time, `BLOCK` in learner.py */
#define SEEN 192 /* most public inputs that are stored with a spot */

typedef struct {
    bf forward[MAXH * MAXH], back[MAXH * MAXH];
} Packed;

/* What one thread works with. Big enough to be worth keeping from call to call. */
typedef struct {
    Packed p1, p2, p3, p4, own;
    float full[MAXH * MAXH], x[N * MAXH], a1[N * MAXH], a2[N * MAXH], a3[N * MAXH], q[N * 32], e[N * 32], d1[N * MAXH],
        d2[N * MAXH], d3[N * MAXH], g1[MAXH * MAXH], g2[MAXH * MAXH], g3[MAXH * MAXH], g4[MAXH * 32], go[64 * MAXH],
        xo[N * 64], shared[N * MAXH], seen[SEEN * MAXH], wants[N * 32];
    bf flat[MAXH * MAXH], turned[MAXH * MAXH], rows[N * MAXH], xr[N * MAXH], tx[N * MAXH], t1[N * MAXH], t2[N * MAXH],
        t3[N * MAXH], blocks[N * MAXH], ro[N * 64], to[N * 64];
    uint8_t oks[N * 32];
} ALIGNED Room;

static void pack(Room *room, Packed *to, const float *w, int rows, int cols, int krows, int kcols) {
    float *full = room->full;
    bf *flat = room->flat, *turned = room->turned;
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
    for (int r = 0; r < rows; r++)
        for (int c = 0; c < cols; c += 16)
            _mm512_storeu_ps(a + (long)r * cols + c,
                             _mm512_max_ps(zero, _mm512_add_ps(_mm512_loadu_ps(a + (long)r * cols + c),
                                                               _mm512_loadu_ps(b + c))));
}

static void gate(float *d, const float *a, long count) {
    __m512 zero = _mm512_setzero_ps();
    for (long k = 0; k < count; k += 16)
        _mm512_storeu_ps(d + k,
                         _mm512_maskz_loadu_ps(_mm512_cmp_ps_mask(_mm512_loadu_ps(a + k), zero, _CMP_GT_OQ), d + k));
}

/* Where the labelled decisions are: one row of inputs, starting hand, legal actions and labels for each, or spots with
 * `take` hands each, N hands to a block, as `Spots` in learner.py stores them. All hands of a spot share the public
 * inputs, which are the `count` that `seen` names, and the legal actions. */
#define OWN 180 /* the first of the 44 that depend on the cards */
#define OWNS 44
enum { ADVANTAGES, MIX, WORTH }; /* what is fitted to spots */
static const int MIXED[6] = {0, 1, 3, 5, 7, 8};
typedef struct {
    const uint16_t *x;
    const uint8_t *cls, *legal;
    const float *y;
    const uint8_t *blocks;
    long stride;
    const int *seen;
    int count, take, what;
} Store;

/* Half-precision numbers to floats. `to` has room for the next multiple of 16. */
static void widen(float *to, const uint16_t *from, int count) {
    int c = 0;
    for (; c + 16 <= count; c += 16)
        _mm512_storeu_ps(to + c, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(from + c))));
    for (; c < count; c++) to[c] = _cvtsh_ss(from[c]);
}

/* Starting hands, legal actions and labels of a block of spots in the form that rows have. Returns where its public
 * inputs are, and those of the hands in `own`. */
static const uint16_t *open_block(const Store *s, long at, const uint16_t **own, const uint8_t **cls, uint8_t *ok,
                                  float *want, int acts) {
    int spots = N / s->take;
    const uint8_t *p = s->blocks + at * s->stride;
    const uint16_t *pub = (const uint16_t *)p, *mask = pub + (long)spots * s->count, *mine = mask + spots,
                   *y = mine + (long)N * OWNS, *often = y + N * 6, *worth = often + N * 6;
    memset(ok, 0, (size_t)N * acts);
    memset(want, 0, sizeof(float) * N * acts);
    *own = mine;
    *cls = (const uint8_t *)(worth + N);
    for (int r = 0; r < N; r++) {
        int m = mask[r / s->take];
        if (s->what == WORTH) {
            if (m >> 2 & 1) {
                ok[r * acts + 2] = 1;
                want[r * acts + 2] = _cvtsh_ss(worth[r]);
            }
        } else
            for (int a = 0; a < 6; a++)
                if (m >> MIXED[a] & 1) {
                    ok[r * acts + MIXED[a]] = 1;
                    want[r * acts + MIXED[a]] = _cvtsh_ss((s->what == MIX ? often : y)[r * 6 + a]);
                }
    }
    return pub;
}

/* Adds the gradients of `n` decisions to `g`, a flat vector in the order w1 wc b1 w2 b2 w3 b3 w4 b4 like `w`.
 * They lie in blocks of N neighbours that begin at `starts`, or are the blocks of spots with these numbers. `total` is
 * the size of the whole batch. Returns the summed loss. */
static double gradients(Room *k, const float *w, const int *dims, const Store *store, const long *starts, int n,
                        int total, int mix, float *g) {
    float *x = k->x, *a1 = k->a1, *a2 = k->a2, *a3 = k->a3, *q = k->q, *e = k->e, *d1 = k->d1, *d2 = k->d2, *d3 = k->d3,
          *g1 = k->g1, *g2 = k->g2, *g3 = k->g3, *g4 = k->g4, *go = k->go, *xo = k->xo, *shared = k->shared,
          *seen = k->seen, *wants = k->wants;
    bf *rows = k->rows, *xr = k->xr, *tx = k->tx, *t1 = k->t1, *t2 = k->t2, *t3 = k->t3, *blocks = k->blocks,
       *ro = k->ro, *to = k->to;
    Packed *p1 = &k->p1, *p2 = &k->p2, *p3 = &k->p3, *p4 = &k->p4, *po = &k->own;
    uint8_t *oks = k->oks;
    int d = dims[0], classes = dims[1], h1 = dims[2], h2 = dims[3], h3 = dims[4], acts = dims[5], take = store->take,
        spots = take ? PAD(N / take, 32) : N,
        kd = PAD(take ? store->count : d, 32); /* `spots` may have empty rows at the end */
    const float *w1 = w, *wc = w1 + (long)d * h1, *b1 = wc + (long)classes * h1, *w2 = b1 + h1,
                *b2 = w2 + (long)h1 * h2, *w3 = b2 + h2, *b3 = w3 + (long)h2 * h3, *w4 = b3 + h3,
                *b4 = w4 + (long)h3 * acts;
    float *gw1 = g, *gc = gw1 + (long)d * h1, *gb1 = gc + (long)classes * h1, *gw2 = gb1 + h1,
          *gb2 = gw2 + (long)h1 * h2, *gw3 = gb2 + h2, *gb3 = gw3 + (long)h2 * h3, *gw4 = gb3 + h3,
          *gb4 = gw4 + (long)h3 * acts;
    tiles_on();
    if (take) {
        for (int c = 0; c < store->count; c++)
            memcpy(seen + (long)c * h1, w1 + (long)store->seen[c] * h1, h1 * sizeof(float));
        pack(k, p1, seen, store->count, h1, kd, h1);
        pack(k, po, w1 + (long)OWN * h1, OWNS, h1, 64, h1);
        memset(go, 0, sizeof(float) * 64 * h1);
        memset(xo, 0, sizeof(float) * N * 64);
    } else pack(k, p1, w1, d, h1, kd, h1);
    pack(k, p2, w2, h1, h2, h1, h2);
    pack(k, p3, w3, h2, h3, h2, h3);
    pack(k, p4, w4, h3, acts, h3, 32);
    memset(g1, 0, sizeof(float) * kd * h1);
    memset(g2, 0, sizeof(float) * h1 * h2);
    memset(g3, 0, sizeof(float) * h2 * h3);
    memset(g4, 0, sizeof(float) * h3 * 32);
    double loss = 0;
    for (int block = 0; block * N < n; block++) {
        int m = n - block * N < N ? n - block * N : N;
        long at = starts[block];
        const uint8_t *hands, *legal;
        const float *labels;
        memset(x, 0, sizeof(float) * spots * kd);
        if (take) {
            const uint16_t *own, *pub = open_block(store, at, &own, &hands, oks, wants, acts);
            legal = oks;
            labels = wants;
            for (int r = 0; r < N / take; r++) widen(x + (long)r * kd, pub + (long)r * store->count, store->count);
            for (int r = 0; r < N; r++) widen(xo + r * 64, own + r * OWNS, OWNS);
            to_rows(xr, x, spots, kd);
            to_rows(ro, xo, N, 64);
            multiply(shared, h1, xr, p1->forward, spots, h1, kd, 0);
            for (int r = 0; r < N; r++) {
                const float *restrict c = wc + (long)hands[r] * h1, *restrict all = shared + (long)(r / take) * h1;
                float *restrict out = a1 + (long)r * h1;
                for (int k = 0; k < h1; k++) out[k] = c[k] + all[k];
            }
            multiply(a1, h1, ro, po->forward, N, h1, 64, 1);
        } else {
            hands = store->cls + at;
            legal = store->legal + at * acts;
            labels = store->y + at * acts;
            for (int r = 0; r < m; r++) widen(x + (long)r * kd, store->x + (at + r) * d, d);
            to_rows(xr, x, N, kd);
            for (int r = 0; r < N; r++)
                if (r < m) memcpy(a1 + (long)r * h1, wc + (long)hands[r] * h1, h1 * sizeof(float));
                else memset(a1 + (long)r * h1, 0, h1 * sizeof(float));
            multiply(a1, h1, xr, p1->forward, N, h1, kd, 1);
        }
        rectify(a1, b1, N, h1, h1);
        to_rows(rows, a1, N, h1);
        turn(t1, rows, N, h1);
        multiply(a2, h2, rows, p2->forward, N, h2, h1, 0);
        rectify(a2, b2, N, h2, h2);
        to_rows(rows, a2, N, h2);
        turn(t2, rows, N, h2);
        multiply(a3, h3, rows, p3->forward, N, h3, h2, 0);
        rectify(a3, b3, N, h3, h3);
        to_rows(rows, a3, N, h3);
        turn(t3, rows, N, h3);
        multiply(q, 32, rows, p4->forward, N, 32, h3, 0);
        memset(e, 0, sizeof(float) * N * 32);
        for (int r = 0; r < m; r++) {
            const uint8_t *ok = legal + r * acts;
            const float *want = labels + r * acts;
            float *out = q + r * 32, *err = e + r * 32;
            for (int a = 0; a < acts; a++) out[a] += b4[a];
            if (mix) {
                float top = -1e30f, sum = 0, p[32];
                for (int a = 0; a < acts; a++)
                    if (ok[a] && out[a] > top) top = out[a];
                for (int a = 0; a < acts; a++) {
                    p[a] = ok[a] ? expf(out[a] - top) : 0;
                    sum += p[a];
                }
                for (int a = 0; a < acts; a++) {
                    p[a] /= sum;
                    if (want[a] > 0) loss -= want[a] * logf(p[a] + 1e-9f);
                    err[a] = (p[a] - want[a]) / total;
                }
            } else
                for (int a = 0; a < acts; a++)
                    if (ok[a]) {
                        float off = out[a] - want[a];
                        loss += off * off;
                        err[a] = off * 2 / total;
                    }
        }
        to_rows(rows, e, N, 32);
        multiply(d3, h3, rows, p4->back, N, h3, 32, 0);
        gate(d3, a3, (long)N * h3);
        to_blocks(blocks, rows, N, 32);
        multiply(g4, 32, t3, blocks, h3, 32, N, 1);
        to_rows(rows, d3, N, h3);
        multiply(d2, h2, rows, p3->back, N, h2, h3, 0);
        gate(d2, a2, (long)N * h2);
        to_blocks(blocks, rows, N, h3);
        multiply(g3, h3, t2, blocks, h2, h3, N, 1);
        to_rows(rows, d2, N, h2);
        multiply(d1, h1, rows, p2->back, N, h1, h2, 0);
        gate(d1, a1, (long)N * h1);
        to_blocks(blocks, rows, N, h2);
        multiply(g2, h2, t1, blocks, h1, h2, N, 1);
        to_rows(rows, d1, N, h1);
        if (take) { /* the public inputs of a spot get what all of its hands say */
            turn(to, ro, N, 64);
            to_blocks(blocks, rows, N, h1);
            multiply(go, h1, to, blocks, 64, h1, N, 1);
            memset(shared, 0, sizeof(float) * spots * h1);
            for (int r = 0; r < N; r++) {
                const float *restrict from = d1 + (long)r * h1;
                float *restrict all = shared + (long)(r / take) * h1;
                for (int k = 0; k < h1; k++) all[k] += from[k];
            }
            to_rows(rows, shared, spots, h1);
        }
        turn(tx, xr, spots, kd);
        to_blocks(blocks, rows, spots, h1);
        multiply(g1, h1, tx, blocks, kd, h1, spots, 1);
        for (int r = 0; r < m; r++) {
            float *c = gc + (long)hands[r] * h1, *from = d1 + (long)r * h1;
            for (int k = 0; k < h1; k++) {
                c[k] += from[k];
                gb1[k] += from[k];
            }
            for (int k = 0; k < h2; k++) gb2[k] += d2[(long)r * h2 + k];
            for (int k = 0; k < h3; k++) gb3[k] += d3[(long)r * h3 + k];
            for (int k = 0; k < acts; k++) gb4[k] += e[r * 32 + k];
        }
    }
    _tile_release();
    if (take) {
        for (int k = 0; k < store->count; k++)
            for (int j = 0; j < h1; j++) gw1[(long)store->seen[k] * h1 + j] += g1[(long)k * h1 + j];
        for (int k = 0; k < OWNS; k++)
            for (int j = 0; j < h1; j++) gw1[(long)(OWN + k) * h1 + j] += go[k * h1 + j];
    } else
        for (long k = 0; k < (long)d * h1; k++) gw1[k] += g1[k];
    for (long k = 0; k < (long)h1 * h2; k++) gw2[k] += g2[k];
    for (long k = 0; k < (long)h2 * h3; k++) gw3[k] += g3[k];
    for (int r = 0; r < h3; r++)
        for (int a = 0; a < acts; a++) gw4[(long)r * acts + a] += g4[(long)r * 32 + a];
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
    const Store *store;
    const long *at;
    long count, done;
    int steps, batch, mix, threads;
    double lr, most, rate, loss[THREADS], norm[THREADS];
    atomic_int waiting, turn;
} Job;
typedef struct {
    Job *job;
    int id;
    Room *room;
} Worker;

/* Everybody waits here for the others. Waiting is short, so it does not go through the kernel at first. */
static void meet(Job *j) {
    int turn = atomic_load(&j->turn);
    if (atomic_fetch_add(&j->waiting, 1) == j->threads - 1) {
        atomic_store(&j->waiting, 0);
        atomic_fetch_add(&j->turn, 1);
        return;
    }
    for (long spins = 0; atomic_load(&j->turn) == turn; spins++)
        if (spins < 20000) _mm_pause();
        else sched_yield();
}

static void *work(void *arg) {
    Worker *me = arg;
    Job *j = me->job;
    int id = me->id, blocks = (j->batch + N - 1) / N, first = blocks * id / j->threads,
        end = blocks * (id + 1) / j->threads, rows = (end * N < j->batch ? end * N : j->batch) - first * N;
    long from = j->count * id / j->threads, to = j->count * (id + 1) / j->threads;
    for (int step = 0; step < j->steps; step++) {
        memset(j->g[id], 0, sizeof(float) * j->count);
        j->loss[id] += gradients(me->room, j->w, j->dims, j->store, j->at + (long)step * blocks + first, rows, j->batch,
                                 j->mix, j->g[id]);
        meet(j);
        double norm = 0;
        float *restrict g = j->g[0];
        for (int t = 1; t < j->threads; t++) {
            const float *restrict other = j->g[t];
            for (long k = from; k < to; k++) g[k] += other[k];
        }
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
static double steps_of(float *w, float *m, float *v, float *average, long count, const int *dims, const Store *store,
                       const long *at, int steps, int batch, double lr, long done, double most, double rate, int mix,
                       int threads) {
    Job j = {.w = w,
             .m = m,
             .v = v,
             .average = average,
             .dims = dims,
             .store = store,
             .at = at,
             .count = count,
             .done = done,
             .steps = steps,
             .batch = batch,
             .mix = mix,
             .threads = threads > THREADS ? THREADS : threads,
             .lr = lr,
             .most = most,
             .rate = rate};
    static pthread_mutex_t busy = PTHREAD_MUTEX_INITIALIZER;
    static Room *rooms[THREADS];
    pthread_t thread[THREADS];
    Worker worker[THREADS];
    double loss = 0;
    pthread_mutex_lock(&busy);
    for (int t = 0; t < j.threads; t++) {
        if (!rooms[t] && posix_memalign((void **)&rooms[t], 64, sizeof *rooms[t])) abort();
        j.g[t] = malloc(sizeof(float) * count);
        worker[t] = (Worker){&j, t, rooms[t]};
    }
    for (int t = 1; t < j.threads; t++) pthread_create(&thread[t], 0, work, &worker[t]);
    work(&worker[0]);
    for (int t = 1; t < j.threads; t++) pthread_join(thread[t], 0);
    for (int t = 0; t < j.threads; t++) {
        loss += j.loss[t];
        free(j.g[t]);
    }
    pthread_mutex_unlock(&busy);
    return loss;
}

double fit_run(float *w, float *m, float *v, float *average, long count, const int *dims, const uint16_t *x,
               const uint8_t *cls, const uint8_t *legal, const float *y, const long *at, int steps, int batch,
               double lr, long done, double most, double rate, int mix, int threads) {
    Store s = {.x = x, .cls = cls, .legal = legal, .y = y};
    return steps_of(w, m, v, average, count, dims, &s, at, steps, batch, lr, done, most, rate, mix, threads);
}

/* The same for spots: `what` is ADVANTAGES, MIX or WORTH. */
double fit_spots(float *w, float *m, float *v, float *average, long count, const int *dims, const uint8_t *blocks,
                 long stride, const int *seen, int publics, int take, int what, const long *at, int steps, int batch,
                 double lr, long done, double most, double rate, int threads) {
    Store s = {.blocks = blocks, .stride = stride, .seen = seen, .count = publics, .take = take, .what = what};
    return steps_of(w, m, v, average, count, dims, &s, at, steps, batch, lr, done, most, rate, what == MIX, threads);
}

int fit_ready(void) { return amx_ready(); }
#else
int fit_ready(void) { return 0; }
#endif
