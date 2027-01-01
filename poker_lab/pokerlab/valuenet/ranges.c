/* Labels for self-play, from whole ranges instead of single hands.
 *
 * sim.c deals cards to every seat and plays each action of one hand out. What that says about the action is
 * mostly luck: what the opponents happened to hold. Here nobody holds one hand. Every player has HANDS hands that
 * stand for all he could have, with the chance of each after what he did. A network is asked about many of them at
 * once, so an opponent's answer to a bet is known for his whole range, and one look at a spot gives the worth of
 * every action for many hands of the player to act. Only the cards to come are drawn.
 *
 * The rules, the players and their inputs are those of sim.c. Cards that two opponents of the same player cannot
 * hold at the same time, and the cards of players who have folded, are left out of account.
 */
#include "sim.c"
#include "amx.h"

#define HANDS 128 /* hands that stand for a player's range */
#define MINE 16   /* of the player to act, those that are judged at a spot */
#define THEIRS 64 /* of an opponent's, those that stand for his range while that is done */
#define OWNP 64   /* the 44 inputs about a hand, padded */
#define RUNS 48   /* runouts for an all-in on the flop */
#define PARTS 8   /* most networks of a player, see `part_of` in sim.c */

/* ------------------------------------------------------------- a network for many hands */
#ifdef AMX
typedef bf cell;
static inline cell to_cell(float x) {
    union {
        float f;
        u32 u;
    } v = {x};
    return (cell)((v.u + 0x7FFF + (v.u >> 16 & 1)) >> 16);
}
#else
typedef float cell;
static inline cell to_cell(float x) { return x; }
#endif
typedef struct {
    const Net *net;
    cell w1[OWNP * MAXH] ALIGNED, w2[MAXH * MAXH] ALIGNED, w3[MAXH * MAXH] ALIGNED, w4[MAXH * 32] ALIGNED;
} Fast;

static void prepare_weights(cell *to, const float *w, int rows, int cols, int krows, int kcols) {
    static __thread float full[MAXH * MAXH] ALIGNED;
    memset(full, 0, sizeof(float) * krows * kcols);
    for (int r = 0; r < rows; r++) memcpy(full + (long)r * kcols, w + (long)r * cols, cols * sizeof(float));
#ifdef AMX
    static __thread bf flat[MAXH * MAXH] ALIGNED;
    to_rows(flat, full, krows, kcols);
    to_blocks(to, flat, krows, kcols);
#else
    memcpy(to, full, sizeof(float) * krows * kcols);
#endif
}

/* `f` has room for PARTS networks. */
static void fast_net(Fast *f, const Net *net) {
    for (int k = 0, parts = net->parts; k < parts; k++, f++, net++) {
        f->net = net;
        prepare_weights(f->w1, net->w1 + OWN * net->h1, 44, net->h1, OWNP, net->h1);
        prepare_weights(f->w2, net->w2, net->h1, net->h2, net->h1, net->h2);
        prepare_weights(f->w3, net->w3, net->h2, net->h3, net->h2, net->h3);
        prepare_weights(f->w4, net->w4, net->h3, NACT, net->h3, 16);
    }
}

/* One layer for m hands: to[h] = max(0, bias + extra[row[h]] + from[h] B), with B the prepared weights [k][n] and
 * `extra`, a row for every starting hand, only in the first layer. */
static void layer(cell *to, const cell *from, int m, int k, const cell *b, int n, const float *bias, const float *extra,
                  const uint8_t *row) {
#ifdef AMX
    float sum[32 * 32] ALIGNED;
    __m512 zero = _mm512_setzero_ps();
    for (int i = 0; i < m; i += 32) {
        int two = i + 16 < m, count = two ? 32 : 16;
        for (int j = 0; j < n; j += 32) {
            _tile_zero(0);
            _tile_zero(1);
            _tile_zero(2);
            _tile_zero(3);
            for (int p = 0; p < k; p += 32) {
                _tile_loadd(4, from + (long)i * k + p, k * 2);
                _tile_loadd(6, b + (long)j * k + p * 16, 64);
                _tile_loadd(7, b + (long)(j + 16) * k + p * 16, 64);
                _tile_dpbf16ps(0, 4, 6);
                _tile_dpbf16ps(1, 4, 7);
                if (two) {
                    _tile_loadd(5, from + (long)(i + 16) * k + p, k * 2);
                    _tile_dpbf16ps(2, 5, 6);
                    _tile_dpbf16ps(3, 5, 7);
                }
            }
            _tile_stored(0, sum, 128);
            _tile_stored(1, sum + 16, 128);
            if (two) {
                _tile_stored(2, sum + 512, 128);
                _tile_stored(3, sum + 528, 128);
            }
            __m512 low = _mm512_loadu_ps(bias + j), high = _mm512_loadu_ps(bias + j + 16);
            for (int h = 0; h < count; h++) {
                __m512 x = _mm512_add_ps(low, _mm512_load_ps(sum + h * 32)),
                       y = _mm512_add_ps(high, _mm512_load_ps(sum + h * 32 + 16));
                if (extra) {
                    const float *own = extra + (long)row[i + h] * n + j;
                    x = _mm512_add_ps(x, _mm512_loadu_ps(own));
                    y = _mm512_add_ps(y, _mm512_loadu_ps(own + 16));
                }
                _mm512_storeu_si512(to + (long)(i + h) * n + j,
                                    (__m512i)_mm512_cvtne2ps_pbh(_mm512_max_ps(zero, y), _mm512_max_ps(zero, x)));
            }
        }
    }
#else
    for (int h = 0; h < m; h++) {
        float *restrict sum = to + (long)h * n;
        for (int j = 0; j < n; j++) sum[j] = bias[j] + (extra ? extra[(long)row[h] * n + j] : 0);
        for (int q = 0; q < k; q++) {
            float v = from[(long)h * k + q];
            if (v != 0) {
                const float *restrict w = b + (long)q * n;
                for (int j = 0; j < n; j++) sum[j] += v * w[j];
            }
        }
        for (int j = 0; j < n; j++) sum[j] = sum[j] > 0 ? sum[j] : 0;
    }
#endif
}

/* The network's outputs for m hands, 16 or a multiple of 32, that share the public inputs `x`: q[a * m + h]. */
static void forward_all(const Fast *f, const float *x, int m, const cell *own, const uint8_t *cls, float *q) {
    static __thread cell one[HANDS * MAXH] ALIGNED, two[HANDS * MAXH] ALIGNED; /* too big for the stack of `follow` */
    f += part_of(f->net, x);
    const Net *net = f->net;
    float base[MAXH] ALIGNED;
    int h1 = net->h1, h2 = net->h2, h3 = net->h3;
    memcpy(base, net->b1, h1 * sizeof(float));
    add_rows(base, net->w1, x, OWN, h1, 1);
    layer(one, own, m, OWNP, f->w1, h1, base, net->wc, cls);
    layer(two, one, m, h1, f->w2, h2, net->b2, 0, 0);
    layer(one, two, m, h2, f->w3, h3, net->b3, 0, 0);
#ifdef AMX
    float sum[16 * 16] ALIGNED;
    for (int i = 0; i < m; i += 16) {
        _tile_zero(0);
        for (int p = 0; p < h3; p += 32) {
            _tile_loadd(4, one + (long)i * h3 + p, h3 * 2);
            _tile_loadd(6, f->w4 + p * 16, 64);
            _tile_dpbf16ps(0, 4, 6);
        }
        _tile_stored(0, sum, 64);
        for (int a = 0; a < NACT; a++)
            for (int h = 0; h < 16; h++) q[a * m + i + h] = sum[h * 16 + a] + net->b4[a];
    }
#else
    for (int h = 0; h < m; h++) {
        float sum[16] = {0};
        for (int k = 0; k < h3; k++) {
            float v = one[(long)h * h3 + k];
            for (int a = 0; a < 16; a++) sum[a] += v * f->w4[k * 16 + a];
        }
        for (int a = 0; a < NACT; a++) q[a * m + h] = sum[a] + net->b4[a];
    }
#endif
}

/* ------------------------------------------------------------- one deal */
/* How often one starting hand beats another all-in before the flop, ties counting half. */
static const float *CLASS_EQUITY;
API void api_use_class_equities(const float *table) { CLASS_EQUITY = table; }

/* `boards` random boards for the starting hands `from` to `to` against all others. */
API void api_class_equities(int from, int to, int boards, u64 seed, float *out) {
    static __thread int of[NCLASS][12][2], count[NCLASS];
    Rng r;
    memset(count, 0, sizeof count);
    for (int a = 0; a < 52; a++)
        for (int b = a + 1; b < 52; b++) {
            int k = class_of(a, b);
            of[k][count[k]][0] = a;
            of[k][count[k]++][1] = b;
        }
    for (int i = from; i < to; i++) {
        rseed(&r, seed + (u64)i);
        for (int j = 0; j < NCLASS; j++) {
            double won = 0;
            for (int t = 0; t < boards; t++) {
                int *a, *b;
                u64 used, board = 0;
                do {
                    a = of[i][below(&r, (u32)count[i])];
                    b = of[j][below(&r, (u32)count[j])];
                } while (a[0] == b[0] || a[0] == b[1] || a[1] == b[0] || a[1] == b[1]);
                u64 mine = bit(a[0]) | bit(a[1]), his = bit(b[0]) | bit(b[1]);
                used = mine | his;
                for (int k = 0; k < 5; k++) board |= bit(pick(&r, &used));
                u32 x = ev(board | mine, 7), y = ev(board | his, 7);
                won += x > y ? 1 : x == y ? .5 : 0;
            }
            out[i * NCLASS + j] = (float)(won / boards);
        }
    }
}

typedef struct {
    int n;
    uint8_t board[5];
    u64 bm[4];
    uint8_t hole[MAXP][HANDS][2], cls[MAXP][HANDS];
    u64 hm[MAXP][HANDS];
    float w[MAXP][HANDS]; /* the chance of each hand, not normalized */
    float own[MAXP][4][HANDS * OWNP] ALIGNED;
    cell rows[MAXP][4][HANDS * OWNP] ALIGNED;
    int8_t live[MAXP][4];   /* players in the hand that `rows` counts on, 0 when not made yet */
    u32 value[MAXP][HANDS]; /* on the full board */
    int8_t valued[MAXP];
    Board table[4];
    u32 sorted[1326];
    int ranked;
    Rng rng;
} Deal;

/* Hands by strength before the flop, so that picking every eighth or so covers a range evenly. */
static uint16_t BY_STRENGTH[1326];
static uint8_t PAIR_CARDS[1326][2];
API void api_sort_hands(void) {
    for (int a = 0; a < 52; a++)
        for (int b = a + 1; b < 52; b++) {
            int k = PAIR_AT[a][b];
            PAIR_CARDS[k][0] = (uint8_t)a;
            PAIR_CARDS[k][1] = (uint8_t)b;
        }
    for (int k = 0; k < 1326; k++) {
        int j = k;
        double mine = TOP_FRACTION[class_of(PAIR_CARDS[k][0], PAIR_CARDS[k][1])];
        for (; j > 0 &&
               TOP_FRACTION[class_of(PAIR_CARDS[BY_STRENGTH[j - 1]][0], PAIR_CARDS[BY_STRENGTH[j - 1]][1])] > mine;
             j--)
            BY_STRENGTH[j] = BY_STRENGTH[j - 1];
        BY_STRENGTH[j] = (uint16_t)k;
    }
}

/* A board, and for every player hands that it leaves possible. */
static void deal_ranges(Deal *d, int n, Rng *r) {
    u64 used = 0;
    d->n = n;
    d->ranked = 0;
    rseed(&d->rng, rnext(r));
    for (int k = 0; k < 5; k++) d->board[k] = (uint8_t)pick(&d->rng, &used);
    d->bm[0] = 0;
    d->bm[1] = bit(d->board[0]) | bit(d->board[1]) | bit(d->board[2]);
    d->bm[2] = d->bm[1] | bit(d->board[3]);
    d->bm[3] = d->bm[2] | bit(d->board[4]);
    memset(d->live, 0, sizeof d->live);
    memset(d->valued, 0, sizeof d->valued);
    for (int s = 0; s < 4; s++) d->table[s].ready = 0;
    uint16_t left[1327];
    int m = 0;
    for (int k = 0; k < 1326; k++) {
        left[m] = BY_STRENGTH[k];
        m += !(PAIR_M[BY_STRENGTH[k]] & d->bm[3]);
    }
    for (int i = 0; i < n; i++) {
        double step = (double)m / HANDS, at = uni(&d->rng) * step;
        for (int h = 0; h < HANDS; h++, at += step) {
            int k = left[(int)at < m ? (int)at : m - 1], c1 = PAIR_CARDS[k][0], c2 = PAIR_CARDS[k][1];
            d->hole[i][h][0] = (uint8_t)c1;
            d->hole[i][h][1] = (uint8_t)c2;
            d->hm[i][h] = PAIR_M[k];
            d->cls[i][h] = (uint8_t)class_of(c1, c2);
            d->w[i][h] = 1;
        }
    }
}

/* Percentile and share of better hands on the river. `strength_on` finds the same hand by hand. */
static void river_strength(Deal *d, int c1, int c2, float *s) {
    const Board *t = &d->table[3];
    u32 mine = t->value[PAIR_AT[c1][c2]];
    int lo = 0, hi = d->ranked;
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        if (d->sorted[mid] < mine) lo = mid + 1;
        else hi = mid;
    }
    int less = lo, same = 0;
    while (lo + same < d->ranked && d->sorted[lo + same] == mine) same++;
    int total = d->ranked;
    for (int side = 0; side < 2; side++) {
        const int16_t *at = PAIR_AT[side ? c2 : c1];
        int skip = side ? c2 : c1;
        for (int c = 0; c < 52; c++)
            if (c != skip && !(side && c == c1)) {
                u32 v = t->value[at[c]];
                total -= v > 0;
                same -= v == mine;
                less -= v > 0 && v < mine;
            }
    }
    s[0] = (float)((less + .5 * same) / total);
    s[1] = (float)(total - less - same) / total;
    s[2] = s[0];
    s[3] = s[4] = 0;
}

static int by_value(const void *a, const void *b) {
    u32 x = *(const u32 *)a, y = *(const u32 *)b;
    return x < y ? -1 : x > y;
}

static void look_at_board(Deal *d, int street) {
    static __thread Hand h;
    memcpy(h.bm, d->bm, sizeof h.bm);
    h.rng = d->rng;
    h.table[street].ready = 0;
    prepare_board(&h, street);
    d->table[street] = h.table[street];
    d->rng = h.rng;
    if (street == 3) {
        int m = 0;
        for (int k = 0; k < 1326; k++)
            if (d->table[3].value[k]) d->sorted[m++] = d->table[3].value[k];
        qsort(d->sorted, (size_t)m, sizeof *d->sorted, by_value);
        d->ranked = m;
    }
}

/* Two inputs of a hand depend on how many players are left. */
static inline void count_in(cell *row, const float *own, int cls, int street, int live) {
    float all = own[11];
    row[0] = to_cell((float)PRE_EQ[cls][live - 2]);
    if (street) {
        for (int k = 2; k < live; k++) all *= own[11];
        row[12] = to_cell(all);
    }
}

/* The inputs about player i's hands on this street. */
static const cell *own_rows(Deal *d, int i, int street, int live) {
    float *x = d->own[i][street];
    cell *rows = d->rows[i][street];
    if (d->live[i][street] == live) return rows;
    if (!d->live[i][street]) {
        long at = street && TABLE[street].data ? board_index(d->board, NBOARD[street]) : 0;
        if (street && !TABLE[street].data && !d->table[street].ready) look_at_board(d, street);
        View v;
        view_board(street, d->board, d->bm[street], &v);
        memset(x, 0, sizeof d->own[i][street]);
        for (int h = 0; h < HANDS; h++) {
            int c1 = d->hole[i][h][0], c2 = d->hole[i][h][1];
            float hs[5] = {0};
            if (street && TABLE[street].data) look_up(street, at, c1, c2, hs);
            else if (street == 3) river_strength(d, c1, c2, hs);
            else if (street) strength_on(&d->table[street], street, c1, c2, hs);
            own_features(&v, c1, c2, street, live, d->bm[street], hs, x + h * OWNP);
        }
#ifdef AMX
        to_rows(rows, x, HANDS, OWNP);
#else
        memcpy(rows, x, sizeof d->own[i][street]);
#endif
    } else
        for (int h = 0; h < HANDS; h++) count_in(rows + h * OWNP, x + h * OWNP, d->cls[i][h], street, live);
    d->live[i][street] = (int8_t)live;
    return rows;
}

/* The value of all hands of player i on the full board. */
static const u32 *values(Deal *d, int i) {
    if (!d->valued[i]) {
        for (int h = 0; h < HANDS; h++) d->value[i][h] = ev(d->bm[3] | d->hm[i][h], 7);
        d->valued[i] = 1;
    }
    return d->value[i];
}

/* ------------------------------------------------------------- what players do */
typedef struct {
    Obs o;
    int mask, amounts[NACT];
    float x[DENSE];
    double unit;
} Spot;

static void see(const State *s, Spot *k) {
    observe(s, &k->o);
    k->mask = menu(&k->o, k->amounts);
    k->unit = unit(s, &k->o);
    public_features(s, 0, k->x);
}

typedef struct {
    const Pol *pol;
    Fast policy[PARTS], base[PARTS], critic[PARTS];
} Mind; /* a player and his networks, made fast */

/* to[a * m + h] = exp(q - the best of q) for the actions in `use` */
static void exponents(const float *q, int use, int m, float scale, float *to) {
    float top[HANDS] ALIGNED;
    for (int h = 0; h < m; h++) top[h] = -1e30f;
    for (int a = 0; a < NACT; a++)
        if (use >> a & 1)
            for (int h = 0; h < m; h++) top[h] = q[a * m + h] > top[h] ? q[a * m + h] : top[h];
    for (int a = 0; a < NACT; a++)
        if (use >> a & 1)
            for (int h = 0; h < m; h++) to[a * m + h] = expf((q[a * m + h] - top[h]) * scale);
}

static void shares(float *p, int use, int m, float most) {
    float all[HANDS] ALIGNED;
    for (int h = 0; h < m; h++) all[h] = 0;
    for (int a = 0; a < NACT; a++)
        if (use >> a & 1)
            for (int h = 0; h < m; h++) all[h] += p[a * m + h];
    for (int h = 0; h < m; h++) all[h] = most / all[h];
    for (int a = 0; a < NACT; a++)
        if (use >> a & 1)
            for (int h = 0; h < m; h++) p[a * m + h] *= all[h];
}

/* How often each of m hands of the actor takes each action: p[a * m + h]. `soft_mix`, `average_mix` and `near_best`
 * have it for one hand. Leaves the actions he considers in `k->mask`. */
static void mixes(const Mind *mind, Spot *k, int m, const cell *own, const uint8_t *cls, float *p) {
    const Pol *pol = mind->pol;
    float q[NACT * HANDS] ALIGNED, z[NACT * HANDS] ALIGNED;
    memset(p, 0, sizeof(float) * NACT * m);
    forward_all(mind->policy, k->x, m, own, cls, q);
    if (pol->base) forward_all(mind->base, k->x, m, own, cls, z);
    if (pol->mode != ADVANTAGES) {
        float one[NACT], two[NACT];
        double of[NACT];
        if (k->x[27] > log1p(DEEP) / 3 + 1e-6) k->mask &= ~(1 << 8); /* `not_too_deep` */
        k->mask = without_limp(k->x, k->mask);
        if (pol->mode == AVERAGE) k->mask &= MIXED;
        for (int h = 0; h < m; h++) {
            for (int a = 0; a < NACT; a++) {
                one[a] = q[a * m + h];
                two[a] = pol->base ? z[a * m + h] : 0;
            }
            if (pol->mode == VALUES && !pol->net->fold) one[0] = 0;
            average_mix(pol->mode == AVERAGE ? one : two, k->mask & MIXED, pol->floor, of);
            if (pol->mode == VALUES) near_best(one, k->mask, pol->strange, (k->o.pot + k->o.to_call) / k->unit, of);
            for (int a = 0; a < NACT; a++) p[a * m + h] = (float)of[a];
        }
        return;
    }
    int use = pol->soft ? k->mask : without_limp(k->x, k->mask) & MIXED, raises = __builtin_popcount(use >> 2),
        groups = (use & 1) + (use >> 1 & 1) + (raises > 0);
    k->mask = use;
    exponents(q, use, m, (float)(1 / (pol->heat * exp(-1.5 * k->x[27]))), p);
    if (pol->base) { /* his average mix so far, and a little of everything */
        float y[NACT * HANDS] ALIGNED;
        exponents(z, use, m, 1, y);
        shares(y, use, m, (float)(1 - ANY));
        for (int a = 0; a < NACT; a++)
            if (use >> a & 1)
                for (int h = 0; h < m; h++)
                    p[a * m + h] *= y[a * m + h] + (float)ANY / groups * (a < 2 ? 1.f : 1.f / raises);
    } else
        for (int a = 2; a < NACT; a++)
            if (use >> a & 1)
                for (int h = 0; h < m; h++) p[a * m + h] /= raises;
    shares(p, use, m, 1);
}

static inline float dot(const float *a, const float *b, int m) {
    float s = 0;
    for (int h = 0; h < m; h++) s += a[h] * b[h];
    return s;
}
static inline float total_of(const float *a, int m) {
    float s = 0;
    for (int h = 0; h < m; h++) s += a[h];
    return s;
}

static int draw_from(const float *f, int n, Rng *r) {
    double all = 0;
    int at = -1;
    for (int k = 0; k < n; k++) all += f[k];
    double u = uni(r) * all;
    for (int k = 0; k < n; k++)
        if (f[k] > 0) {
            at = k;
            u -= f[k];
            if (u < 0) break;
        }
    return at;
}

/* ------------------------------------------------------------- what an action is worth */
typedef float Few[MINE] ALIGNED; /* one number for every hand that is judged */
typedef struct {
    Deal *d;
    const Mind *mind, *others; /* the hero and everybody else */
    int hero, base;            /* whose hands are judged, and the chips he has left before the action */
    uint8_t hands[MAXP][THEIRS],
        cls[MAXP][THEIRS]; /* places in the range of each player: of the hero MINE, of others THEIRS */
    int8_t live[MAXP][4];
    cell rows[MAXP][4][THEIRS * OWNP] ALIGNED;
    float w[MAXP][THEIRS] ALIGNED;           /* an opponent's chances on this line */
    Few sum[MAXP];                           /* their sum over the hands that leave the hero his cards */
    float apart[MAXP][THEIRS][MINE] ALIGNED; /* 1 where both hands can be held at once */
    float beats[MAXP][4][THEIRS]
               [MINE] ALIGNED; /* times the hero's chance to win when the betting ends on that street */
    int8_t shown[MAXP][4];
} Look;

/* Let a few hands stand for a range: to[h] holds places in it, out[h] their weights. Exact when that few carry all the
 * weight, otherwise every hand is as likely to be picked as it weighs. */
static void stand_ins(const float *w, uint8_t *to, float *out, Rng *r) {
    float all = total_of(w, HANDS);
    int m = 0, some = 0;
    for (int h = 0; h < HANDS; h++) some += w[h] > 1e-5f * all;
    if (some <= THEIRS) {
        for (int h = 0; h < HANDS; h++)
            if (w[h] > 1e-5f * all) {
                to[m] = (uint8_t)h;
                out[m++] = w[h];
            }
    } else {
        double step = all / THEIRS, at = uni(r) * step, sum = 0;
        for (int h = 0; h < HANDS && m < THEIRS; h++) {
            int times = 0;
            sum += w[h];
            while (sum > at) {
                times++;
                at += step;
            }
            if (times) {
                to[m] = (uint8_t)h;
                out[m++] = (float)(times * step);
            }
        }
    }
    for (; m < THEIRS; m++) {
        to[m] = 0;
        out[m] = 0;
    }
}

static const cell *few_rows(Look *l, int i, int street, int live) {
    Deal *d = l->d;
    int m = i == l->hero ? MINE : THEIRS;
    cell *rows = l->rows[i][street];
    if (l->live[i][street] == live) return rows;
    if (!l->live[i][street]) {
        const cell *all = d->live[i][street] ? d->rows[i][street] : own_rows(d, i, street, live);
        for (int h = 0; h < m; h++) memcpy(rows + h * OWNP, all + l->hands[i][h] * OWNP, sizeof(cell) * OWNP);
    }
    for (int h = 0; h < m; h++)
        count_in(rows + h * OWNP, d->own[i][street] + l->hands[i][h] * OWNP, l->cls[i][h], street, live);
    l->live[i][street] = (int8_t)live;
    return rows;
}

/* to[h] = sum over the opponent's hands v of grid[v][h] w[v] */
static void against(float (*grid)[MINE], const float *w, float *to) {
    Few sum;
    for (int h = 0; h < MINE; h++) sum[h] = 0;
    for (int v = 0; v < THEIRS; v++)
        for (int h = 0; h < MINE; h++) sum[h] += grid[v][h] * w[v];
    memcpy(to, sum, sizeof sum);
}

/* One more board: count wins (two points, one for a tie) and boards that both hands allow. */
static void count_board(const u64 *mine, const u64 *theirs, u64 board, int (*won)[MINE], int (*seen)[MINE]) {
    u32 a[MINE] ALIGNED;
    for (int h = 0; h < MINE; h++) a[h] = mine[h] & board ? 0 : ev(board | mine[h], 7);
    for (int v = 0; v < THEIRS; v++)
        if (!(theirs[v] & board)) {
            u32 b = ev(board | theirs[v], 7);
            for (int h = 0; h < MINE; h++) {
                won[v][h] += a[h] ? 2 * (a[h] > b) + (a[h] == b) : 0;
                seen[v][h] += a[h] > 0;
            }
        }
}

/* The hero's chance to beat each hand of opponent j when the betting ends on `street`, 0 where they share a card. */
static float (*beats(Look *l, int j, int street))[MINE] {
    float(*to)[MINE] = l->beats[j][street], (*ok)[MINE] = l->apart[j];
    Deal *d = l->d;
    int i = l->hero;
    if (l->shown[j][street]) return to;
    l->shown[j][street] = 1;
    if (street == 0) {
        for (int v = 0; v < THEIRS; v++)
            for (int h = 0; h < MINE; h++) to[v][h] = ok[v][h] * CLASS_EQUITY[l->cls[i][h] * NCLASS + l->cls[j][v]];
        return to;
    }
    if (street == 3) {
        const u32 *a = values(d, i), *b = values(d, j);
        for (int v = 0; v < THEIRS; v++)
            for (int h = 0; h < MINE; h++) {
                u32 x = a[l->hands[i][h]], y = b[l->hands[j][v]];
                to[v][h] = ok[v][h] * (x > y ? 1.f : x == y ? .5f : 0.f);
            }
        return to;
    }
    int won[THEIRS][MINE] ALIGNED, seen[THEIRS][MINE] ALIGNED;
    u64 mine[MINE], theirs[THEIRS];
    memset(won, 0, sizeof won);
    memset(seen, 0, sizeof seen);
    for (int h = 0; h < MINE; h++) mine[h] = d->hm[i][l->hands[i][h]];
    for (int v = 0; v < THEIRS; v++) theirs[v] = d->hm[j][l->hands[j][v]];
    if (street == 2) {
        for (int c = 0; c < 52; c++)
            if (!(d->bm[2] & bit(c))) count_board(mine, theirs, d->bm[2] | bit(c), won, seen);
    } else
        for (int t = 0; t < RUNS; t++) {
            u64 used = d->bm[1], board = d->bm[1];
            board |= bit(pick(&d->rng, &used));
            board |= bit(pick(&d->rng, &used));
            count_board(mine, theirs, board, won, seen);
        }
    for (int v = 0; v < THEIRS; v++)
        for (int h = 0; h < MINE; h++) to[v][h] = ok[v][h] * (seen[v][h] ? .5f * won[v][h] / seen[v][h] : .5f);
    return to;
}

/* The betting is over: what the hero ends up with, against all hands the others may still have. */
static void showdown(Look *l, const State *b, const float *prob, float *out) {
    int n = b->n, i = l->hero, put[MAXP], top = 0, second = 0, at = 0, prev = 0, known = 0;
    for (int j = 0; j < n; j++) {
        put[j] = b->start[j] - b->stack[j];
        if (put[j] > top) {
            second = top;
            top = put[j];
            at = j;
        } else if (put[j] > second) second = put[j];
    }
    float gain = (float)(b->stack[i] - l->base + (at == i ? top - second : 0));
    put[at] = second;
    Few e[MAXP], won;
    for (int h = 0; h < MINE; h++) won[h] = gain;
    for (;;) {
        int level = 1 << 30, chips = 0, set = 0;
        for (int j = 0; j < n; j++)
            if (put[j] > prev && put[j] < level) level = put[j];
        if (level == 1 << 30) break;
        for (int j = 0; j < n; j++)
            if (put[j] >= level) {
                chips += level - prev;
                if (!b->folded[j]) set |= 1 << j;
            }
        prev = level;
        if (!(set >> i & 1)) continue;
        Few share;
        for (int h = 0; h < MINE; h++) share[h] = (float)chips;
        for (int j = 0; j < n; j++)
            if (j != i && set >> j & 1) {
                if (!(known >> j & 1)) {
                    against(beats(l, j, b->street), l->w[j], e[j]);
                    for (int h = 0; h < MINE; h++) e[j][h] = l->sum[j][h] > 1e-12f ? e[j][h] / l->sum[j][h] : .5f;
                    known |= 1 << j;
                }
                for (int h = 0; h < MINE; h++) share[h] *= e[j][h];
            }
        for (int h = 0; h < MINE; h++) won[h] += share[h];
    }
    for (int h = 0; h < MINE; h++) out[h] += prob[h] * won[h];
}

static void follow(Look *l, const State *b, const float *prob, float *out, int wide);

/* Multiply opponent j's chances by what he does, p[v] for his hand v. Returns in `to` the chance `prob` of the line for
 * each of the hero's hands after that. */
static void narrow(Look *l, int j, const float *p, const float *prob, float chance, float *to) {
    Few before;
    memcpy(before, l->sum[j], sizeof before);
    for (int v = 0; v < THEIRS; v++) l->w[j][v] *= p[v];
    against(l->apart[j], l->w[j], l->sum[j]);
    for (int h = 0; h < MINE; h++) to[h] = before[h] > 1e-12f ? prob[h] * l->sum[j][h] / (before[h] * chance) : 0;
}

/* Opponent j takes action a: go on from there. `chance` is how often this line is looked at. */
static void branch(Look *l, const State *b, const Spot *k, const float *p, int a, float chance, const float *prob,
                   float *out) {
    int j = k->o.seat;
    float w[THEIRS];
    Few sum, next;
    memcpy(w, l->w[j], sizeof w);
    memcpy(sum, l->sum[j], sizeof sum);
    narrow(l, j, p + a * THEIRS, prob, chance, next);
    State c = *b;
    apply(&c, a < 2 ? a : 2, k->amounts[a]);
    follow(l, &c, next, out, 0);
    memcpy(l->w[j], w, sizeof w);
    memcpy(l->sum[j], sum, sizeof sum);
}

/* An opponent's mix for each of his hands, and for his range as a whole. */
static void answers(Look *l, const State *s, Spot *k, float *p, float *f) {
    int j = actor(s);
    see(s, k);
    mixes(l->others, k, THEIRS, few_rows(l, j, s->street, s->live), l->cls[j], p);
    float all = total_of(l->w[j], THEIRS);
    for (int a = 0; a < NACT; a++) f[a] = k->mask >> a & 1 && all > 0 ? dot(l->w[j], p + a * THEIRS, THEIRS) / all : 0;
}

/* Lines rarer than this are looked at only now and then, and count more when they are. */
#define RARE .04f
static float worth_a_look(float often, Rng *r) {
    return often >= RARE ? 1.f : uni(r) * RARE < often ? often / RARE : 0.f;
}

/* Add what the hero ends up with from here on to `out`, compared with the chips before his action and times the
 * chance `prob` of getting here. At his next decision the critic says what the spot is worth. An opponent's fold
 * that ends the hand counts exactly. Of his other answers a call and one raise are followed, or with `wide` 0
 * only one of them. */
static void follow(Look *l, const State *b, const float *prob, float *out, int wide) {
    int i = l->hero;
    Rng *r = &l->d->rng;
    if (b->over == 1) {
        float won = (float)(b->stack[i] + pot_of(b) - l->base);
        for (int h = 0; h < MINE; h++) out[h] += prob[h] * won;
        return;
    }
    if (b->over) {
        showdown(l, b, prob, out);
        return;
    }
    if (actor(b) == i) {
        Spot k;
        float q[NACT * MINE] ALIGNED;
        see(b, &k);
        forward_all(l->mind->critic, k.x, MINE, few_rows(l, i, b->street, b->live), l->cls[i], q);
        /* No spot is worth more than all that can be won there. Without this bound a critic that learns from its own
         * judgement of later spots can run away. */
        float kept = (float)(b->stack[i] - l->base), scale = (float)k.unit, most = (float)k.o.pot,
              least = (float)-k.o.stack;
        for (int j = 0; j < b->n; j++)
            if (j != i && !b->folded[j]) most += (float)(b->stack[j] < k.o.stack ? b->stack[j] : k.o.stack);
        for (int h = 0; h < MINE; h++) {
            float worth = q[VALUE * MINE + h] * scale;
            out[h] += prob[h] * (kept + (worth > most ? most : worth < least ? least : worth));
        }
        return;
    }
    if (b->live == 2 || !wide) {
        Spot k;
        float p[NACT * THEIRS] ALIGNED, f[NACT], sum = 0, look;
        answers(l, b, &k, p, f);
        if (b->live == 2) {
            if (f[0] > 1e-6f) branch(l, b, &k, p, 0, 1, prob, out);
            f[0] = 0;
            if (wide) {
                if ((look = worth_a_look(f[1], r)) > 0) branch(l, b, &k, p, 1, look, prob, out);
                f[1] = 0;
            }
        }
        for (int a = 0; a < NACT; a++) sum += f[a];
        look = worth_a_look(sum, r);
        if (look > 0) {
            int a = draw_from(f, NACT, r);
            branch(l, b, &k, p, a, look * f[a] / sum, prob, out);
        }
        return;
    }
    /* Several opponents. Follow the line on which everybody folds (or checks) to its end, and one other. */
    struct {
        State s;
        Spot k;
        float p[NACT * THEIRS] ALIGNED, w[THEIRS], f[NACT];
        Few prob, sum;
    } line[MAXP];
    int m = 0, street = b->street;
    float alive = 1, enter[MAXP], other = 0, w[MAXP][THEIRS];
    State c = *b;
    Few now, sum[MAXP];
    memcpy(now, prob, sizeof now);
    memcpy(w, l->w, sizeof w);
    memcpy(sum, l->sum, sizeof sum);
    while (!c.over && c.street == street && actor(&c) != i) {
        int j = actor(&c);
        line[m].s = c;
        answers(l, &c, &line[m].k, line[m].p, line[m].f);
        int pass = line[m].k.mask & 1 ? 0 : 1;
        memcpy(line[m].prob, now, sizeof now);
        memcpy(line[m].w, l->w[j], sizeof line[m].w);
        memcpy(line[m].sum, l->sum[j], sizeof(Few));
        enter[m] = alive * (1 - line[m].f[pass]);
        alive *= line[m].f[pass];
        other += enter[m];
        line[m].f[pass] = 0;
        narrow(l, j, line[m].p + pass * THEIRS, now, 1, now);
        apply(&c, pass, 0);
        m++;
    }
    follow(l, &c, now, out, 0);
    if (other > 1e-6f) {
        int t = draw_from(enter, m, r);
        /* Those who checked before him keep the range they showed by it. */
        for (int u = m - 1; u >= t; u--) {
            int j = line[u].k.o.seat;
            memcpy(l->w[j], line[u].w, sizeof line[u].w);
            memcpy(l->sum[j], line[u].sum, sizeof(Few));
        }
        float leave = 0;
        for (int a = 0; a < NACT; a++) leave += line[t].f[a];
        int a = draw_from(line[t].f, NACT, r);
        if (a >= 0)
            branch(l, &line[t].s, &line[t].k, line[t].p, a, enter[t] / other * line[t].f[a] / leave, line[t].prob, out);
    }
    memcpy(l->w, w, sizeof w);
    memcpy(l->sum, sum, sizeof sum);
}

/* y[a][h]: what hand h of the actor wins with action a compared with folding, in chips. `l->hands` of the actor says
 * which hands. */
static void judge(Look *l, const State *s, const Spot *k, Few *y) {
    Deal *d = l->d;
    int i = k->o.seat;
    Few sure;
    l->hero = i;
    l->base = k->o.stack;
    memset(l->live, 0, sizeof l->live);
    memset(l->shown, 0, sizeof l->shown);
    for (int h = 0; h < MINE; h++) {
        sure[h] = 1;
        l->cls[i][h] = d->cls[i][l->hands[i][h]];
    }
    for (int j = 0; j < s->n; j++)
        if (j != i && !s->folded[j]) {
            stand_ins(d->w[j], l->hands[j], l->w[j], &d->rng);
            for (int v = 0; v < THEIRS; v++) {
                u64 his = d->hm[j][l->hands[j][v]];
                l->cls[j][v] = d->cls[j][l->hands[j][v]];
                for (int h = 0; h < MINE; h++) l->apart[j][v][h] = his & d->hm[i][l->hands[i][h]] ? 0.f : 1.f;
            }
            against(l->apart[j], l->w[j], l->sum[j]);
        }
    for (int a = 0; a < NACT; a++) {
        memset(y[a], 0, sizeof(Few));
        if (!(k->mask >> a & 1) || a == 0) continue;
        State b = *s;
        apply(&b, a < 2 ? a : 2, k->amounts[a]);
        follow(l, &b, sure, y[a], 1);
    }
}

/* ------------------------------------------------------------- self-play */
/* Pick the hands of a range that are judged: most in proportion to their chance to be there, a share `evenly` of them
 * from all hands alike, so that the networks also know what rare hands are worth. */
static void choose(const float *w, float evenly, uint8_t *to, Rng *r) {
    float all = total_of(w, HANDS);
    double at = uni(r) / MINE, sum = 0;
    uint8_t taken[HANDS] = {0};
    int m = 0;
    for (int h = 0; h < HANDS && m < MINE; h++) {
        sum += (1 - evenly) * w[h] / all + evenly / HANDS;
        if (sum < at) continue;
        while (sum >= at) at += 1. / MINE;
        taken[h] = 1;
        to[m++] = (uint8_t)h;
    }
    for (int h = (int)below(r, HANDS); m < MINE; h = (h + 37) % HANDS)
        if (!taken[h]) {
            taken[h] = 1;
            to[m++] = (uint8_t)h;
        }
}

static void make_up(Mind *m, const Pol *pol) {
    m->pol = pol;
    fast_net(m->policy, pol->net);
    if (pol->base) fast_net(m->base, pol->base);
    if (pol->critic) fast_net(m->critic, pol->critic);
}

/* Like api_generate for a player with advantages or an average player, in all seats or with copies of `rival` in the
 * others. Decisions on the way are judged for MINE hands of the player to act, and `take` of them are handed back. The
 * labels say what each action is worth compared with folding, and the place of the smallest raise among the frequencies
 * what the spot is worth to him, which is what the critic learns. At an average player's spots all legal actions are
 * judged, otherwise only those he may take. */
API long api_ranges(const Pol *hero, const Pol *rival, const Config *cfg, u64 seed, long want, int take, uint16_t *xs,
                    uint8_t *classes, uint16_t *masks, float *labels, float *info) {
    struct Room {
        Deal d;
        Look l;
        Mind mind, other;
    } *room;
    Rng r;
    rseed(&r, seed);
    if (posix_memalign((void **)&room, 64, sizeof *room)) return -1;
#ifdef AMX
    if (!amx_ready()) return -1;
    tiles_on();
#endif
    Deal *d = &room->d;
    Look *l = &room->l;
    make_up(&room->mind, hero);
    if (rival) make_up(&room->other, rival);
    l->d = d;
    l->mind = &room->mind;
    l->others = rival ? &room->other : &room->mind;
    long made = 0;
    if (take > MINE) take = MINE;
    while (made < want) {
        int n = cfg->fixed_players           ? cfg->fixed_players
                : uni(&r) < cfg->hu_share    ? 2
                : uni(&r) < cfg->short_share ? 3 + (int)below(&r, 3)
                                             : 6;
        int bb = 20, stacks[MAXP];
        double base = cfg->fixed_depth ? cfg->fixed_depth : exp(log(7.) + uni(&r) * log(250. / 7.));
        if (!cfg->fixed_depth && uni(&r) < .3) base = 100;
        int equal = uni(&r) < cfg->equal_share;
        for (int i = 0; i < n; i++) {
            stacks[i] = (int)((equal ? base : base * (.4 + 1.2 * uni(&r))) * bb);
            if (stacks[i] < 2 * bb) stacks[i] = 2 * bb;
        }
        State s;
        deal_ranges(d, n, &r);
        start_state(&s, n, bb, stacks, 0);
        int curious = (int)below(&r, (u32)n), astray = 0; /* with rivals he is the hero */
        while (!s.over && made < want) {
            Spot k;
            float p[NACT * HANDS] ALIGNED, f[NACT];
            see(&s, &k);
            int i = k.o.seat, full = k.mask;
            mixes(i == curious ? l->mind : l->others, &k, HANDS, own_rows(d, i, s.street, s.live), d->cls[i], p);
            float all = total_of(d->w[i], HANDS);
            if (!(all > 1e-20f)) break;
            for (int h = 0; h < HANDS; h++) d->w[i][h] /= all;
            if ((i == curious || !(astray || rival)) && (s.street > 0 || uni(&r) < cfg->keep_preflop)) {
                Few y[NACT], mean;
                Spot all_of_it = k;
                if (hero->mode == AVERAGE) all_of_it.mask = without_limp(k.x, full);
                choose(d->w[i], (float)cfg->evenly, l->hands[i], &d->rng);
                judge(l, &s, &all_of_it, y);
                for (int h = 0; h < MINE; h++) {
                    mean[h] = 0;
                    for (int a = 0; a < NACT; a++)
                        if (k.mask >> a & 1) mean[h] += p[a * HANDS + l->hands[i][h]] * y[a][h];
                }
                float scale = (float)(1 / k.unit);
                int from = take < MINE ? (int)below(&r, MINE) : 0;
                for (int t = 0; t < take && made < want; t++, made++) {
                    int h = (from + t * (MINE / take)) % MINE, at = l->hands[i][h];
                    uint16_t *row = xs + made * CASH;
                    for (int c = 0; c < CASH; c++)
                        row[c] = half(c >= OWN && c < OWN + 44 ? d->own[i][s.street][at * OWNP + c - OWN] : k.x[c]);
                    row[OWN] = half((float)PRE_EQ[d->cls[i][at]][s.live - 2]);
                    if (s.street) {
                        float even = d->own[i][s.street][at * OWNP + 11], c = even;
                        for (int q = 2; q < s.live; q++) c *= even;
                        row[OWN + 12] = half(c);
                    }
                    float *to = labels + made * NACT, *about = info + made * INFO;
                    for (int a = 0; a < NACT; a++) {
                        to[a] = all_of_it.mask >> a & 1 ? y[a][h] * scale : 0;
                        about[2 + a] = p[a * HANDS + at];
                    }
                    about[2 + VALUE] = mean[h] * scale;
                    classes[made] = d->cls[i][at];
                    masks[made] = (uint16_t)all_of_it.mask;
                    about[0] = (float)(k.unit / bb);
                    about[1] = (float)s.street;
                }
            }
            /* What everybody sees happen next. One player tries things out now and then. What the others think of
             * that is not looked at, because nobody who plays well would have got there like this. */
            for (int a = 0; a < NACT; a++) f[a] = k.mask >> a & 1 ? dot(d->w[i], p + a * HANDS, HANDS) : 0;
            int a = draw_from(f, NACT, &r), limp = s.street == 0 && n > 2 && i > 1, amount;
            for (int j = 2; j < n; j++)
                if (s.bet[j]) limp = 0;
            if (i == curious && uni(&r) < cfg->explore) {
                a = random_action(full, uni(&r));
                if (a == 0) a = 1;
                astray = 1;
            } else if (limp && uni(&r) < cfg->limps) a = 1;
            amount = k.amounts[a];
            /* His hands now count as often as they do this. */
            if (k.mask >> a & 1)
                for (int h = 0; h < HANDS; h++) d->w[i][h] *= p[a * HANDS + h] + (astray ? .1f : 1e-6f);
            if (a > 1 && uni(&r) < cfg->odd) {
                int some[2], m = 0;
                for (int q = a - 1; q > 1; q--)
                    if (full >> q & 1) {
                        some[m++] = k.amounts[q];
                        break;
                    }
                for (int q = a + 1; q < NACT - 1; q++)
                    if (full >> q & 1) {
                        some[m++] = k.amounts[q];
                        break;
                    }
                if (m) amount = some[below(&r, (u32)m)];
            }
            apply(&s, a < 2 ? a : 2, amount);
        }
    }
#ifdef AMX
    _tile_release();
#endif
    free(room);
    return made;
}
