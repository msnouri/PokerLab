/* Fast no-limit hold'em simulator, used only to train and check the value network.
 *
 * The app and the official benchmarks never need this file: PokerKit owns the
 * rules there. This copy exists because learning needs millions of hands.
 * tests/test_valuenet_native.py replays random hands through both engines and
 * compares every legal bound, pot and payoff, and compares each heuristic's
 * decision with the Python agent.
 *
 * Cards are 0..51 = rank * 4 + suit in the order of CARD_TEXT (2c 2d 2h 2s 3c ...).
 * Seats follow the engine: 0 is the small blind and 1 the big blind; heads-up,
 * seat 1 is the button and small blind.
 */
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef uint64_t u64;
typedef uint32_t u32;

#define MAXP 6
#define MAXREC 96
#define NACT 9
#define OPP 22
#define CASH 226      /* inputs of the cash network */
#define DENSE 242     /* the tournament network reads 16 more */
#define NSAMPLE 256
#define VDENSE 32
#define NCLASS 169
#define NRUN 24
#define NCNT 14

#if defined(_WIN32)
#define API __declspec(dllexport)
#else
#define API __attribute__((visibility("default")))
#endif

/* ------------------------------------------------------------------ random */
typedef struct { u64 s[4]; } Rng;
static inline u64 rotl(u64 x, int k) { return (x << k) | (x >> (64 - k)); }
static inline u64 rnext(Rng *r) {
    u64 out = rotl(r->s[1] * 5, 7) * 9, t = r->s[1] << 17;
    r->s[2] ^= r->s[0]; r->s[3] ^= r->s[1]; r->s[1] ^= r->s[2]; r->s[0] ^= r->s[3];
    r->s[2] ^= t; r->s[3] = rotl(r->s[3], 45);
    return out;
}
static void rseed(Rng *r, u64 seed) {
    for (int i = 0; i < 4; i++) {
        seed += 0x9E3779B97F4A7C15ULL;
        u64 z = seed;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        r->s[i] = z ^ (z >> 31);
    }
}
static inline double uni(Rng *r) { return (double)(rnext(r) >> 11) * 0x1.0p-53; }
static inline u32 below(Rng *r, u32 n) { return (u32)(((rnext(r) >> 32) * (u64)n) >> 32); }

/* --------------------------------------------------------------- evaluator */
static uint8_t NB[8192], ST[8192], TC[8192];
static u32 T5[8192];
static double PRE_EQ[NCLASS][7], TOP_FRACTION[NCLASS], ORDERING[NCLASS];
static uint8_t PREMIUM[NCLASS];
static u64 PAIR_M[1326];
static int16_t PAIR_AT[52][52];
static int READY = 0;

static inline u64 bit(int card) { return 1ULL << ((card & 3) * 16 + (card >> 2)); }

API void init_tables(const double *pre_eq, const double *top, const double *ordering, const uint8_t *premium) {
    for (int m = 0; m < 8192; m++) {
        int n = 0, best = 0, top_card = 0;
        u32 five = 0;
        int taken = 0;
        for (int r = 12; r >= 0; r--) if (m >> r & 1) {
            if (!n) top_card = r;
            n++;
            if (taken < 5) { five |= (u32)r << (16 - 4 * taken); taken++; }
        }
        for (int hi = 12; hi >= 4; hi--) if (((m >> (hi - 4)) & 31) == 31) { best = hi; break; }
        if (!best && (m & 0x100F) == 0x100F) best = 3;
        NB[m] = (uint8_t)n; ST[m] = (uint8_t)best; TC[m] = (uint8_t)top_card; T5[m] = five;
    }
    int k = 0;
    for (int a = 0; a < 52; a++) for (int b = a + 1; b < 52; b++) {
        PAIR_AT[a][b] = PAIR_AT[b][a] = (int16_t)k; PAIR_M[k] = bit(a) | bit(b); k++;
    }
    memcpy(PRE_EQ, pre_eq, sizeof PRE_EQ);
    memcpy(TOP_FRACTION, top, sizeof TOP_FRACTION);
    memcpy(ORDERING, ordering, sizeof ORDERING);
    memcpy(PREMIUM, premium, sizeof PREMIUM);
    READY = 1;
}

/* Value of the best five-card hand among n cards (5 to 7). Bigger is better. */
static inline u32 ev(u64 h, int n) {
    u32 a = h & 0x1FFF, b = h >> 16 & 0x1FFF, c = h >> 32 & 0x1FFF, d = h >> 48 & 0x1FFF;
    u32 ranks = a | b | c | d, best = 0;
    int nr = NB[ranks], dup = n - nr;
    if (nr >= 5) {
        u32 f = NB[a] >= 5 ? a : NB[b] >= 5 ? b : NB[c] >= 5 ? c : NB[d] >= 5 ? d : 0;
        if (f) {
            if (ST[f]) return 8u << 24 | (u32)ST[f] << 16;
            best = 5u << 24 | T5[f];
        } else if (ST[ranks]) best = 4u << 24 | (u32)ST[ranks] << 16;
        if (best && dup < 3) return best;
    }
    u32 two = ranks ^ (a ^ b ^ c ^ d);
    if (dup == 0) return T5[ranks];
    if (dup == 1) return 1u << 24 | (u32)TC[two] << 16 | (T5[ranks ^ two] >> 4 & 0xFFF0);
    if (dup == 2) {
        if (two) {
            u32 hi = TC[two], lo = TC[two ^ (1u << hi)];
            return 2u << 24 | hi << 16 | lo << 12 | (u32)TC[ranks ^ two] << 8;
        }
        u32 three = ((a & b) | (c & d)) & ((a & c) | (b & d));
        return 3u << 24 | (u32)TC[three] << 16 | (T5[ranks ^ three] >> 4 & 0xFF00);
    }
    u32 four = a & b & c & d;
    if (four) {
        u32 t = TC[four];
        return 7u << 24 | t << 16 | (u32)TC[ranks ^ (1u << t)] << 12;
    }
    if (NB[two] != dup) {
        u32 three = ((a & b) | (c & d)) & ((a & c) | (b & d));
        u32 t = TC[three], rest = (two | three) ^ (1u << t);
        return 6u << 24 | t << 16 | (u32)TC[rest] << 12;
    }
    if (best) return best;
    u32 hi = TC[two], lo = TC[two ^ (1u << hi)];
    return 2u << 24 | hi << 16 | lo << 12 | (u32)TC[ranks ^ (1u << hi) ^ (1u << lo)] << 8;
}

API u32 api_eval(const uint8_t *cards, int n) {
    u64 h = 0;
    for (int i = 0; i < n; i++) h |= bit(cards[i]);
    return ev(h, n);
}

static int class_of(int c1, int c2) {
    int r1 = 12 - (c1 >> 2), r2 = 12 - (c2 >> 2);
    if (r1 == r2) return r1 * 13 + r1;
    int hi = r1 < r2 ? r1 : r2, lo = r1 < r2 ? r2 : r1;
    return (c1 & 3) == (c2 & 3) ? hi * 13 + lo : lo * 13 + hi;
}

/* ------------------------------------------------------------------- hands */
/* What every seat needs to know about one street's board: the value of all
 * 1326 hands on it, and sampled (runout, random opponent) pairs. */
typedef struct {
    int ready;
    u32 value[1326];
    u64 end_board[NSAMPLE], opp[NSAMPLE];
    u32 now[NSAMPLE], end[NSAMPLE];
} Board;

typedef struct {
    int n;
    uint8_t hole[MAXP][2], board[5], cls[MAXP];
    u64 hm[MAXP], bm[4], dealt;
    float draw[MAXP][40];
    float eq[MAXP][4][MAXP];
    float hs[MAXP][4][5];
    Board table[4];
    u64 run[NRUN];           /* five-card runouts for all-in pots before the flop */
    uint8_t run_cards[NRUN][5];
    Rng rng;
} Hand;

static const int NBOARD[4] = {0, 3, 4, 5};

static int pick(Rng *r, u64 *used) {
    for (;;) {
        int c = (int)below(r, 52);
        u64 m = bit(c);
        if (!(*used & m)) { *used |= m; return c; }
    }
}

static void finish_hand(Hand *h) {
    h->bm[0] = 0;
    h->bm[1] = bit(h->board[0]) | bit(h->board[1]) | bit(h->board[2]);
    h->bm[2] = h->bm[1] | bit(h->board[3]);
    h->bm[3] = h->bm[2] | bit(h->board[4]);
    h->dealt = 0;
    for (int st = 0; st < 4; st++) h->table[st].ready = 0;
    for (int i = 0; i < h->n; i++) {
        h->hm[i] = bit(h->hole[i][0]) | bit(h->hole[i][1]);
        h->cls[i] = (uint8_t)class_of(h->hole[i][0], h->hole[i][1]);
        h->dealt |= h->hm[i];
        for (int s = 0; s < 4; s++) {
            h->hs[i][s][0] = -1.f;
            for (int k = 0; k < MAXP; k++) h->eq[i][s][k] = -1.f;
        }
        for (int k = 0; k < 40; k++) h->draw[i][k] = (float)uni(&h->rng);
    }
    for (int k = 0; k < NRUN; k++) {
        u64 used = h->dealt;
        for (int j = 0; j < 5; j++) h->run_cards[k][j] = (uint8_t)pick(&h->rng, &used);
    }
}

static void deal(Hand *h, int n, Rng *r) {
    u64 used = 0;
    h->n = n;
    rseed(&h->rng, rnext(r));
    for (int i = 0; i < n; i++) for (int j = 0; j < 2; j++) h->hole[i][j] = (uint8_t)pick(&h->rng, &used);
    for (int j = 0; j < 5; j++) h->board[j] = (uint8_t)pick(&h->rng, &used);
    finish_hand(h);
}

/* Same estimate as pokerlab.agent.equity: 48 samples with a two-sample prior. */
static double heuristic_equity(Hand *h, int seat, int street, int opps) {
    if (opps < 1) opps = 1;
    if (opps > 5) opps = 5;
    if (street == 0) return PRE_EQ[h->cls[seat]][opps - 1];
    float *slot = &h->eq[seat][street][opps];
    if (*slot >= 0) return *slot;
    u64 board = h->bm[street], hero = h->hm[seat];
    int missing = 5 - NBOARD[street];
    double win = 0;
    for (int t = 0; t < 48; t++) {
        u64 used = board | hero, b = board;
        for (int j = 0; j < missing; j++) b |= bit(pick(&h->rng, &used));
        u32 mine = ev(b | hero, 7), best = 0;
        int ties = 0;
        for (int j = 0; j < opps; j++) {
            int c1 = pick(&h->rng, &used), c2 = pick(&h->rng, &used);
            u32 v = ev(b | bit(c1) | bit(c2), 7);
            if (v > best) { best = v; ties = 1; } else if (v == best) ties++;
        }
        if (mine > best) win += 1; else if (mine == best) win += 1. / (1 + ties);
    }
    *slot = (float)((win + 1) / 50.);
    return *slot;
}

static void prepare_board(Hand *h, int street) {
    Board *t = &h->table[street];
    u64 board = h->bm[street];
    int nb = NBOARD[street], missing = 5 - nb;
    for (int k = 0; k < 1326; k++) t->value[k] = PAIR_M[k] & board ? 0 : ev(board | PAIR_M[k], nb + 2);
    if (missing) for (int j = 0; j < NSAMPLE; j++) {
        u64 used = board, b = board;
        for (int k = 0; k < missing; k++) b |= bit(pick(&h->rng, &used));
        int c1 = pick(&h->rng, &used), c2 = pick(&h->rng, &used);
        t->end_board[j] = b; t->opp[j] = bit(c1) | bit(c2);
        t->now[j] = t->value[PAIR_AT[c1][c2]]; t->end[j] = ev(b | t->opp[j], 7);
    }
    t->ready = 1;
}

/* ------------------------------------------------------- strength tables
 * Optional: the five strength numbers of every hand on every flop and turn, computed once. They save the
 * sampling in `strength`, which is a third of the work in training. Boards that differ only in the names of
 * the suits share a row, so 1,755 flops and 16,432 turns are enough. */
typedef struct { const uint16_t *id; const uint8_t *turn; const uint16_t *data; } Table;
static Table TABLE[4];
static uint8_t SUITS[24][4];
static int16_t TURNED[24][1326];

static long board_index(const uint8_t *cards, int nb) {
    int c[4];
    for (int i = 0; i < nb; i++) { int k = i; for (; k > 0 && c[k - 1] > cards[i]; k--) c[k] = c[k - 1]; c[k] = cards[i]; }
    long at = c[0] + c[1] * (c[1] - 1) / 2 + (long)c[2] * (c[2] - 1) * (c[2] - 2) / 6;
    return nb < 4 ? at : at + (long)c[3] * (c[3] - 1) * (c[3] - 2) * (c[3] - 3) / 24;
}

/* The cards of board number `at`, the other way round. */
static void board_cards(long at, int nb, uint8_t *cards) {
    for (int k = nb; k > 0; k--) {
        int c = k - 1;
        long under = 0;
        for (;; c++) {  /* the largest card c whose number of smaller k-card boards still fits */
            long next = 1;
            for (int j = 0; j < k; j++) next = next * (c + 1 - j) / (j + 1);
            if (next > at) break;
            under = next;
        }
        cards[k - 1] = (uint8_t)c; at -= under;
    }
}

/* The row of every board of `nb` cards and the renaming of suits that leads there. Returns the number of rows. */
API long api_boards(int nb, uint16_t *id, uint8_t *turn, uint8_t *rows) {
    long boards = nb == 3 ? 22100 : 270725, made = 0;
    int k = 0;
    for (int a = 0; a < 4; a++) for (int b = 0; b < 4; b++) for (int c = 0; c < 4; c++) if (a != b && a != c && b != c) {
        uint8_t names[4] = {(uint8_t)a, (uint8_t)b, (uint8_t)c, (uint8_t)(6 - a - b - c)};
        memcpy(SUITS[k++], names, 4);
    }
    for (int t = 0; t < 24; t++) for (int a = 0; a < 52; a++) for (int b = a + 1; b < 52; b++)
        TURNED[t][PAIR_AT[a][b]] = PAIR_AT[(a & ~3) | SUITS[t][a & 3]][(b & ~3) | SUITS[t][b & 3]];
    /* A board belongs to the lowest number that renaming the suits can give it. That one always comes first. */
    for (long at = 0; at < boards; at++) {
        uint8_t c[4], m[4];
        long least = boards;
        board_cards(at, nb, c);
        for (int t = 0; t < 24; t++) {
            for (int i = 0; i < nb; i++) m[i] = (uint8_t)((c[i] & ~3) | SUITS[t][c[i] & 3]);
            long other = board_index(m, nb);
            if (other < least) { least = other; turn[at] = (uint8_t)t; }
        }
        if (least == at) { memcpy(rows + made * nb, c, (size_t)nb); id[at] = (uint16_t)made++; }
        else id[at] = id[least];
    }
    return made;
}

/* Strength of all hands on the rows `from` to `to`: `runouts` random ones on a flop, every river on a turn. */
API void api_strengths(int nb, const uint8_t *rows, long from, long to, int runouts, u64 seed, uint16_t *out) {
    Rng r;
    for (long row = from; row < to; row++) {
        rseed(&r, seed + (u64)row);
        u64 board = 0;
        u32 v[1326], vv[1326], ee[1326], e[1326], lv[52][64], le[52][64];
        double sum[1326][3];
        int used[1326], cards[1326][2], k = 0;
        for (int i = 0; i < nb; i++) board |= bit(rows[row * nb + i]);
        for (int a = 0; a < 52; a++) for (int b = a + 1; b < 52; b++, k++) {
            cards[k][0] = a; cards[k][1] = b;
            v[k] = PAIR_M[k] & board ? 0 : ev(board | PAIR_M[k], nb + 2);
        }
        memset(sum, 0, sizeof sum); memset(used, 0, sizeof used);
        for (int t = 0; t < (nb == 4 ? 52 : runouts); t++) {
            u64 full = board, taken = board;
            if (nb == 4) { if (board & bit(t)) continue; full |= bit(t); }
            else for (int i = nb; i < 5; i++) full |= bit(pick(&r, &taken));
            int m = 0, count[52] = {0};
            for (int j = 0; j < 1326; j++) {
                e[j] = PAIR_M[j] & full ? 0 : ev(full | PAIR_M[j], 7);
                if (!e[j]) continue;
                vv[m] = v[j]; ee[m] = e[j]; m++;
                for (int q = 0; q < 2; q++) { int c = cards[j][q]; lv[c][count[c]] = v[j]; le[c][count[c]++] = e[j]; }
            }
            for (int j = 0; j < 1326; j++) if (e[j]) {
                u32 mv = v[j], me = e[j];
                int win = 0, same = 0, up = 0, down = 0;
                for (int q = 0; q < m; q++) {
                    win += me > ee[q]; same += me == ee[q];
                    up += (vv[q] > mv) & (me > ee[q]); down += (vv[q] < mv) & (me < ee[q]);
                }
                for (int side = 0; side < 2; side++) {
                    const u32 *av = lv[cards[j][side]], *ae = le[cards[j][side]];
                    for (int q = 0; q < count[cards[j][side]]; q++) {
                        win -= me > ae[q]; same -= me == ae[q];
                        up -= (av[q] > mv) & (me > ae[q]); down -= (av[q] < mv) & (me < ae[q]);
                    }
                }
                same++; /* the hand itself was taken out twice */
                sum[j][0] += win + .5 * same; sum[j][1] += up; sum[j][2] += down;
                used[j] += m - count[cards[j][0]] - count[cards[j][1]] + 1;
            }
        }
        for (int j = 0; j < 1326; j++) {
            uint16_t *to_ = out + ((row - from) * 1326 + j) * 5;
            memset(to_, 0, 5 * sizeof *to_);
            if (!v[j]) continue;
            int less = 0, same = 0, total = 0;
            for (int q = 0; q < 1326; q++) if (v[q] && !(PAIR_M[q] & PAIR_M[j])) { total++; same += v[q] == v[j]; less += v[q] < v[j]; }
            double s[5] = {(less + .5 * same) / total, (double)(total - less - same) / total, sum[j][0] / used[j], sum[j][1] / used[j], sum[j][2] / used[j]};
            for (int q = 0; q < 5; q++) to_[q] = (uint16_t)(s[q] * 65535 + .5);
        }
    }
}

API void api_use_strengths(int nb, const uint16_t *id, const uint8_t *turn, const uint16_t *data) {
    Table t = {id, turn, data};
    TABLE[nb - 2] = t;
}

/* The five numbers of two cards on a board from the tables. */
static inline void look_up(int street, long at, int c1, int c2, float *s) {
    const uint16_t *from = TABLE[street].data + ((long)TABLE[street].id[at] * 1326
        + TURNED[TABLE[street].turn[at]][PAIR_AT[c1][c2]]) * 5;
    for (int k = 0; k < 5; k++) s[k] = from[k] * (1.f / 65535);
}

/* The same from what `prepare_board` found. */
static void strength_on(const Board *t, int street, int c1, int c2, float *s) {
    u32 mine = t->value[PAIR_AT[c1][c2]];
    int less = 0, same = 0, total = 0;
    for (int k = 0; k < 1326; k++) {
        u32 v = t->value[k];
        total += v > 0; same += v == mine; less += v > 0 && v < mine;
    }
    for (int c = 0; c < 52; c++) {
        if (c != c1) { u32 v = t->value[PAIR_AT[c1][c]]; total -= v > 0; same -= v == mine; less -= v > 0 && v < mine; }
        if (c != c1 && c != c2) { u32 v = t->value[PAIR_AT[c2][c]]; total -= v > 0; same -= v == mine; less -= v > 0 && v < mine; }
    }
    s[0] = (float)((less + .5 * same) / total);
    s[1] = (float)(total - less - same) / total;
    s[2] = s[0]; s[3] = s[4] = 0;
    if (street < 3) {
        u64 hero = bit(c1) | bit(c2);
        int up = 0, down = 0, used = 0, win2 = 0;
        for (int j = 0; j < NSAMPLE; j++) {
            if ((t->end_board[j] | t->opp[j]) & hero) continue;
            u32 a = ev(t->end_board[j] | hero, 7), o = t->end[j];
            win2 += 2 * (a > o) + (a == o);
            up += t->now[j] > mine && a > o; down += t->now[j] < mine && a < o;
            used++;
        }
        s[2] = .5f * win2 / used; s[3] = (float)up / used; s[4] = (float)down / used;
    }
}

/* Hand strength against one random hand: percentile now, share that beats us,
 * equity at showdown, and the chances of overtaking and being overtaken. */
static const float *strength(Hand *h, int seat, int street) {
    float *s = h->hs[seat][street];
    if (s[0] >= 0) return s;
    int c1 = h->hole[seat][0], c2 = h->hole[seat][1];
    if (TABLE[street].data) look_up(street, board_index(h->board, NBOARD[street]), c1, c2, s);
    else {
        if (!h->table[street].ready) prepare_board(h, street);
        strength_on(&h->table[street], street, c1, c2, s);
    }
    return s;
}

/* ------------------------------------------------------------------ engine */
typedef struct { int8_t seat, street, kind, raises; int to_call; } Rec;
enum { FOLD, CHECK, CALL, RAISE, ALLIN };

typedef struct {
    int n, bb, street, over;     /* over: 0 playing, 1 everyone folded, 2 showdown */
    int stack[MAXP], bet[MAXP], start[MAXP];
    int maxbet, incr, ssum, scnt, live, qn;
    int8_t q[MAXP];
    uint8_t folded[MAXP], acted[MAXP];
    int nraise[4];
    int8_t pre_r[MAXP], pre_c[MAXP], post_r[MAXP], post_c[MAXP], sact[MAXP], chk[MAXP];
    int8_t raiser, last_aggr, cur_aggr, prev_aggr, callers, cr;
    float last_frac;
    uint8_t dc[MAXP];
    int tour;                    /* a tournament hand: prizes matter, not chips */
    double pay1, pay2;           /* prize shares of the two best places left */
    float st[MAXP][4];           /* the engine's looseness and aggression counts */
    int nrec;
    Rec rec[MAXREC];
} State;

static void begin_street(State *s);

static void end_betting(State *s) {
    s->qn = 0;
    if (s->live <= 1) { s->over = 1; return; }
    int chips = 0;
    for (int i = 0; i < s->n; i++) chips += !s->folded[i] && s->stack[i] > 0;
    if (chips <= 1 || s->street == 3) { s->over = 2; return; }
    s->street++;
    for (int i = 0; i < s->n; i++) { s->bet[i] = 0; s->sact[i] = 0; s->chk[i] = 0; }
    s->maxbet = 0;
    s->prev_aggr = s->cur_aggr;
    s->cur_aggr = -1; s->callers = 0; s->cr = 0; s->last_frac = 0;
    begin_street(s);
}

static void begin_street(State *s) {
    int n = s->n, open = 0;
    if (s->street == 0) {
        /* The largest blind acts last; ties go to the later seat. */
        int best = -1, at = 0;
        for (int i = 0; i < n; i++) {
            int key = i < 2 ? s->bet[i] : 0;
            if (key >= best) { best = key; at = i; }
        }
        open = (at + 1) % n;
    }
    int top = 0, second = 0;
    for (int i = 0; i < n; i++) if (!s->folded[i]) {
        int t = s->stack[i] + s->bet[i];
        if (t > top) { second = top; top = t; } else if (t > second) second = t;
    }
    s->qn = 0;
    for (int k = 0; k < n; k++) {
        int i = (open + k) % n;
        if (s->folded[i] || !s->stack[i] || second - s->bet[i] <= 0) continue;
        s->q[s->qn++] = (int8_t)i;
    }
    s->incr = 0; s->ssum = 0; s->scnt = 0;
    memset(s->acted, 0, sizeof s->acted);
    if (!s->qn || (s->qn == 1 && s->bet[s->q[0]] >= s->maxbet)) end_betting(s);
}

typedef struct { float v[4]; } Style;
static const Style FRESH = {{3, 10, 2, 8}};

static void start_state(State *s, int n, int bb, const int *stacks, const Style *styles) {
    memset(s, 0, offsetof(State, rec));
    s->n = n; s->bb = bb; s->live = n;
    s->raiser = s->last_aggr = s->cur_aggr = s->prev_aggr = -1;
    for (int i = 0; i < n; i++) {
        s->start[i] = s->stack[i] = stacks[i];
        memcpy(s->st[i], styles ? styles[i].v : FRESH.v, sizeof FRESH);
    }
    int small = n > 2 ? 0 : 1, big = 1 - small;
    int post[2][2] = {{small, bb / 2}, {big, bb}};
    for (int k = 0; k < 2; k++) {
        int i = post[k][0], x = post[k][1] < stacks[i] ? post[k][1] : stacks[i];
        s->bet[i] = x; s->stack[i] -= x;
        if (x > s->maxbet) s->maxbet = x;
    }
    begin_street(s);
}

static inline int actor(const State *s) { return s->q[0]; }
static inline int pot_of(const State *s) {
    int p = 0;
    for (int i = 0; i < s->n; i++) p += s->start[i] - s->stack[i];
    return p;
}

typedef struct {
    int seat, n, active, stack, bb, pot, to_call, bet, min_to, max_to; /* min_to < 0: no raise */
    int street, raises, preflop_raiser, checked;
    double position, looseness, aggression;
    int tournament, remaining;
} Obs;

static void observe(const State *s, Obs *o) {
    int i = actor(s), n = s->n;
    o->seat = i; o->n = n; o->active = s->live; o->stack = s->stack[i]; o->bb = s->bb;
    o->pot = pot_of(s); o->bet = s->bet[i];
    int gap = s->maxbet - s->bet[i];
    o->to_call = gap < s->stack[i] ? gap : s->stack[i];
    int ok = o->to_call >= s->incr && !(s->scnt && s->ssum < s->incr && s->acted[i]) && s->stack[i] > gap;
    if (ok) {
        ok = 0;
        for (int j = 0; j < n; j++) if (j != i && !s->folded[j] && s->stack[j] + s->bet[j] > s->maxbet) ok = 1;
    }
    o->min_to = o->max_to = -1;
    if (ok) {
        int m = (s->incr > s->bb ? s->incr : s->bb) + s->maxbet, all = s->stack[i] + s->bet[i];
        o->min_to = m < all ? m : all; o->max_to = all;
    }
    o->street = s->street; o->raises = s->nraise[s->street];
    o->preflop_raiser = s->raiser == i; o->checked = s->chk[i];
    o->position = n > 2 ? (double)i / (n - 1) : (double)(i == 1);
    double a = 0, b = 0;
    int others = 0;
    for (int j = 0; j < n; j++) if (j != i && !s->folded[j]) {
        a += s->st[j][0] / s->st[j][1]; b += s->st[j][2] / s->st[j][3]; others++;
    }
    o->looseness = a / (others ? others : 1); o->aggression = b / (others ? others : 1);
    o->tournament = s->tour; o->remaining = n;
}

/* act: 0 fold, 1 check or call, 2 raise to `amount` */
static void apply(State *s, int act, int amount) {
    int i = s->q[0], n = s->n;
    int gap = s->maxbet - s->bet[i], call = gap < s->stack[i] ? gap : s->stack[i];
    int pot = pot_of(s);
    for (int k = 1; k < s->qn; k++) s->q[k - 1] = s->q[k];
    s->qn--;
    s->acted[i] = 1; s->dc[i]++; s->st[i][3] += 1;
    int kind = act == 0 ? FOLD : act == 1 ? (call ? CALL : CHECK) : amount == s->stack[i] + s->bet[i] ? ALLIN : RAISE;
    if (s->nrec < MAXREC) {
        Rec *r = &s->rec[s->nrec++];
        r->seat = (int8_t)i; r->street = (int8_t)s->street; r->kind = (int8_t)kind;
        r->raises = (int8_t)s->nraise[s->street]; r->to_call = call;
    }
    if (act == 0) { s->folded[i] = 1; s->live--; }
    else if (act == 1) {
        s->bet[i] += call; s->stack[i] -= call;
        if (call) {
            if (s->street) s->post_c[i]++; else s->pre_c[i]++;
            s->callers++; s->sact[i] = 2;
        } else { s->sact[i] = 1; s->chk[i] = 1; }
    } else {
        int ra = amount - s->maxbet;
        s->last_frac = (float)((double)ra / (pot + call));
        s->stack[i] -= amount - s->bet[i]; s->bet[i] = amount; s->maxbet = amount;
        s->qn = 0;
        for (int k = 1; k < n; k++) {
            int j = (i + k) % n;
            if (!s->folded[j] && s->stack[j]) s->q[s->qn++] = (int8_t)j;
        }
        if (ra >= s->incr) { memset(s->acted, 0, sizeof s->acted); s->acted[i] = 1; }
        if (ra > s->incr) s->incr = ra;
        if (s->stack[i]) { s->ssum = 0; s->scnt = 0; } else { s->ssum += ra; s->scnt++; }
        if (s->ssum >= s->incr) { s->ssum = 0; s->scnt = 0; }
        s->nraise[s->street]++;
        if (s->street) s->post_r[i]++; else { s->pre_r[i]++; s->raiser = (int8_t)i; }
        s->cr = s->chk[i];
        s->sact[i] = 3; s->callers = 0;
        s->cur_aggr = s->last_aggr = (int8_t)i;
        s->st[i][2] += 1;
    }
    if (!s->qn || s->live <= 1) end_betting(s);
}

/* Final stacks for one complete board. Pots with the same players are merged
 * and odd chips go to the first winner, as PokerKit does. */
static void settle_board(const State *s, const Hand *h, u64 board, int *out) {
    int n = s->n, put[MAXP], top = 0, second = 0, at = 0;
    for (int i = 0; i < n; i++) {
        put[i] = s->start[i] - s->stack[i]; out[i] = s->stack[i];
        if (put[i] > top) { second = top; top = put[i]; at = i; } else if (put[i] > second) second = put[i];
    }
    if (top > second) { out[at] += top - second; put[at] = second; }
    u32 v[MAXP] = {0};
    if (s->live > 1) for (int i = 0; i < n; i++) if (!s->folded[i]) v[i] = ev(board | h->hm[i], 7);
    int prev = 0, amount = 0, set = 0;
    for (;;) {
        int level = 1 << 30;
        for (int i = 0; i < n; i++) if (put[i] > prev && put[i] < level) level = put[i];
        int next = 0, chips = 0;
        if (level < 1 << 30) for (int i = 0; i < n; i++) if (put[i] >= level) {
            chips += level - prev;
            if (!s->folded[i]) next |= 1 << i;
        }
        if (level == 1 << 30 || (next != set && amount)) {
            if (amount) {
                u32 best = 0;
                int winners = 0, first = -1;
                for (int i = 0; i < n; i++) if (set >> i & 1) {
                    if (s->live == 1) { best = 0; winners = 1; first = i; break; }
                    if (v[i] > best) { best = v[i]; winners = 1; first = i; } else if (v[i] == best) winners++;
                }
                if (first >= 0) {
                    int share = amount / winners;
                    for (int i = 0; i < n; i++) if ((set >> i & 1) && (s->live == 1 ? i == first : v[i] == best))
                        out[i] += share + (i == first ? amount - share * winners : 0);
                }
            }
            amount = 0;
        }
        if (level == 1 << 30) break;
        amount += chips; set = next; prev = level;
    }
}

/* Expected final stacks: all-in pots are averaged over sampled runouts. */
static void settle(const State *s, const Hand *h, double *out) {
    int fin[MAXP];
    if (s->over == 1 || s->street == 3) {
        settle_board(s, h, h->bm[3], fin);
        for (int i = 0; i < s->n; i++) out[i] = fin[i];
        return;
    }
    for (int i = 0; i < s->n; i++) out[i] = 0;
    int have = NBOARD[s->street], used = 0;
    u64 known = h->bm[s->street];
    if (s->street == 2) {
        for (int c = 0; c < 52; c++) if (!(bit(c) & (known | h->dealt))) {
            settle_board(s, h, known | bit(c), fin);
            for (int i = 0; i < s->n; i++) out[i] += fin[i];
            used++;
        }
    } else for (int k = 0; k < NRUN; k++) {
        u64 b = known;
        int got = have;
        for (int j = 0; j < 5 && got < 5; j++) {
            u64 m = bit(h->run_cards[k][j]);
            if (!(b & m)) { b |= m; got++; }
        }
        if (got < 5) continue;
        settle_board(s, h, b, fin);
        for (int i = 0; i < s->n; i++) out[i] += fin[i];
        used++;
    }
    for (int i = 0; i < s->n; i++) out[i] /= used;
}

/* --------------------------------------------------------------- heuristics */
typedef struct {
    double open_fraction, late_bonus, value_equity, call_margin, bet_pot, bluff, semi_bluff, cbet, trap,
        check_raise, protect, pot_control, polar, push_bb, realization, premium_only, adapt, risk;
} Params;

static double draw_quality(const uint8_t *hole, const uint8_t *board, int nb) {
    if (nb >= 5) return 0;
    int suits[4] = {0}, ranks = 0, mine = 0;
    for (int i = 0; i < 2; i++) { suits[hole[i] & 3]++; mine |= 1 << ((hole[i] >> 2) + 2); }
    ranks = mine;
    for (int i = 0; i < nb; i++) { suits[board[i] & 3]++; ranks |= 1 << ((board[i] >> 2) + 2); }
    int flush = suits[hole[0] & 3] == 4 || suits[hole[1] & 3] == 4, straight = 0;
    if (ranks >> 14 & 1) ranks |= 2;
    for (int lo = 1; lo <= 10; lo++) {
        int window = 31 << lo;
        if (__builtin_popcount(ranks & window) == 4 && (mine & window)) straight = 1;
    }
    double x = (flush ? .65 : 0.) + (straight ? .5 : 0.);
    return x > 1 ? 1 : x;
}

static double wetness(const uint8_t *board, int nb) {
    if (!nb) return 0;
    int suits[4] = {0}, ranks = 0, top = 0, close = 0;
    for (int i = 0; i < nb; i++) { suits[board[i] & 3]++; ranks |= 1 << (board[i] >> 2); }
    for (int i = 0; i < 4; i++) if (suits[i] > top) top = suits[i];
    close = (ranks & (ranks >> 1)) || (ranks & (ranks >> 2));
    double x = .35 * (top >= 2) + .35 * close + .3 * (top >= 3);
    return x > 1 ? 1 : x;
}

static int raise_to(const Obs *o, double x, int *amount) {
    if (o->min_to < 0) return 1;
    int a = (int)x;
    if (a < o->min_to) a = o->min_to;
    if (a > o->max_to) a = o->max_to;
    *amount = a;
    return 2;
}
#define PASSIVE(ok) return (o->to_call == 0 || (ok)) ? 1 : 0

/* Port of pokerlab.agent.Agent.decide for parameter-based strategies. */
static int decide_heuristic(const Params *s, const Obs *o, const uint8_t *hole, const uint8_t *board, double eq,
                            double draw, int *amount) {
    int can = o->min_to >= 0, cls = class_of(hole[0], hole[1]), nb = NBOARD[o->street];
    double top = TOP_FRACTION[cls], bb = o->bb;
    double pot = o->pot > o->bb ? o->pot : o->bb;
    double odds = o->to_call ? o->to_call / (pot + o->to_call) : 0;
    double pressure = .035 * o->raises + .06 * o->to_call / (pot > 1 ? pot : 1);
    if (pressure > .18) pressure = .18;
    double margin = s->call_margin + pressure, value = s->value_equity, bluff = s->bluff;
    if (s->adapt) {
        if (o->looseness > .42) { value -= .04; bluff *= .25; }
        if (o->aggression > .4) margin -= .055;
    }
    if (o->tournament && o->remaining <= 4) margin += s->risk;
    if (!nb) {
        double fraction = s->open_fraction + s->late_bonus * o->position;
        if (fraction > .9) fraction = .9;
        fraction *= pow(8. / o->n, .38);
        if (fraction > .95) fraction = .95;
        int playable = s->premium_only ? PREMIUM[cls] : top <= fraction;
        int premium = top < .035;
        double depth = (o->stack + o->bet) / bb;
        if (can && s->push_bb && depth <= s->push_bb)
            if (playable && (o->raises == 0 || premium || eq > odds + margin + .12)) return raise_to(o, o->max_to, amount);
        if (o->raises == 0) {
            if (playable) {
                if (premium && draw < s->trap) PASSIVE(1);
                return raise_to(o, bb * (2.2 + .4 * s->bet_pot), amount);
            }
            PASSIVE(0);
        }
        int reraising = premium || (top < fraction * .26 && eq > .58);
        if (reraising && can && o->raises < 3 && !(premium && draw < s->trap)) {
            double base = o->bet + o->to_call > o->bb ? o->bet + o->to_call : o->bb;
            return raise_to(o, base * (o->position > .5 ? 2.7 : 3.2), amount);
        }
        double threshold = fraction / (1 + .65 * o->raises);
        int ok = playable && (top < threshold || o->to_call <= o->bb);
        if (o->to_call > 4 * o->bb) ok = ok && eq * s->realization > odds + margin + .05;
        if (o->to_call > .35 * (o->stack + o->bet)) ok = ok && (premium || top < .075) && eq > odds + margin + .08;
        PASSIVE(ok);
    }
    double wet = wetness(board, nb), dq = draw_quality(hole, board, nb);
    double realized = eq * (nb == 5 ? 1. : s->realization) - pressure;
    double spr = o->stack / pot;
    double vt = value + .025 * (o->active > 2 ? o->active - 2 : 0) + .035 * o->raises;
    if (s->polar) vt += .03 * (nb < 5);
    int strong = eq > (vt < .95 ? vt : .95), nutty = eq > .89;
    int semibluff = dq > .4 && draw < s->semi_bluff && eq > .20;
    double chance = bluff / pow(o->active > 2 ? o->active - 1 : 1, 1.5) / (1 + o->raises * 3);
    if (s->polar && nb == 5) chance *= (hole[0] >> 2 == 12 || hole[1] >> 2 == 12) ? 1.4 : .5;
    int pure = eq < .35 && draw < chance;
    if (o->to_call == 0) {
        if (can && o->raises == 0) {
            if (nutty && wet < .5 && nb < 5 && draw < s->trap) PASSIVE(1);
            if (!o->preflop_raiser && o->position < .6 && draw < s->check_raise && (strong || dq > .4)) PASSIVE(1);
            int protection = s->protect > draw && .42 < eq && eq < .72 && wet > .3 && o->active <= 3;
            int cbet = o->preflop_raiser && nb == 3 && o->active <= 3 && draw < s->cbet && (eq > .3 || wet < .4);
            int control = s->pot_control > draw && .45 < eq && eq < .75 && !nutty;
            if ((strong && !control) || semibluff || pure || protection || cbet) {
                double size = pot * s->bet_pot;
                if (s->polar && nb == 5) size *= 1.25;
                if (spr < 1.4 && strong) size = o->stack;
                return raise_to(o, o->bet + (size > bb ? size : bb), amount);
            }
        }
        return 1;
    }
    if (can && o->raises < 3) {
        int checkraise = o->checked && draw < s->check_raise && (strong || semibluff);
        if (nutty || (strong && eq > .75 + pressure) || checkraise || (semibluff && o->raises < 1 && o->active <= 3)) {
            double t1 = o->bet + o->to_call + pot * s->bet_pot, t2 = (o->bet + o->to_call) * 2.6;
            double target = t1 > t2 ? t1 : t2;
            if (spr < 1.4 && strong) target = o->max_to;
            return raise_to(o, target, amount);
        }
    }
    PASSIVE(realized > odds + margin);
}

static double open_frequency(int seat, int n) {
    if (n == 2) return seat == 1 ? .80 : -1;
    if (seat == 0) return .40;
    if (seat == 1) return -1;
    static const double rfi[4] = {.433, .281, .229, .172};
    int off = n - 1 - seat;
    return rfi[off < 3 ? off : 3];
}

/* T02: opening by position. Returns -1 when the spot is out of scope. */
static int decide_positional(const Obs *o, int cls, int *amount) {
    if (o->street || o->raises || o->pot > o->bb + o->bb / 2 || !o->to_call || o->min_to < 0) return -1;
    double target = open_frequency(o->seat, o->n);
    if (target < 0) return -1;
    if (ORDERING[cls] <= target) return raise_to(o, (o->seat == 0 && o->n > 2 ? 3. : 2.5) * o->bb, amount);
    return 0;
}

/* T03: minimum defence frequency and geometric sizing. */
static int decide_mdf(const Obs *o, const uint8_t *hole, const uint8_t *board, double eq, double draw, int *amount) {
    int nb = NBOARD[o->street];
    if (!nb || o->active > 3) return -1;
    double width = nb == 3 ? .55 : nb == 4 ? .45 : .38;
    double q = (eq - (1 - width)) / width;
    q = q < 0 ? 0 : q > 1 ? 1 : q;
    int can = o->min_to >= 0, streets = 6 - nb;
    double pot = o->pot > o->bb ? o->pot : o->bb;
    double geo = (pow(1 + 2 * (o->stack / pot), 1. / streets) - 1) / 2;
#define BET(f) return raise_to(o, o->bet + o->to_call + (f) * (pot + o->to_call), amount)
    if (o->to_call == 0) {
        if (!can) return 1;
        double g = geo < .33 ? .33 : geo > 1.25 ? 1.25 : geo;
        double share = nb == 5 ? g / (1 + 2 * g) : g / (1 + 2 * g) * 1.5;
        if (nb != 5 && share > .5) share = .5;
        int draws = draw_quality(hole, board, nb) > .4;
        double band = (1 - .62) * share / (1 - share);
        if (q >= .62 || (draws && draw < .6) || (q <= band && o->active == 2)) BET(g);
        return 1;
    }
    double before = o->pot - o->to_call > 1 ? o->pot - o->to_call : 1;
    double mdf = pow(before / (before + o->to_call), 1. / (o->active > 2 ? o->active - 1 : 1));
    double odds = (double)o->to_call / (o->pot + o->to_call);
    if (can && q >= .9 && o->raises < 3) BET(geo < .5 ? .5 : geo > 1 ? 1 : geo);
    if (q >= 1 - mdf && eq > odds) return 1;
    if (draw_quality(hole, board, nb) > .4 && eq > odds) return 1;
    return 0;
}

/* ---------------------------------------------------------------- features */
typedef struct { int c[NCNT]; } Reads;
enum { R_HANDS, R_VPIP, R_PFR, R_THREE, R_THREE_OPP, R_CBET, R_CBET_OPP, R_FOLDB, R_FOLDB_OPP, R_AGGR, R_CALL, R_FOLD,
       R_SAW, R_WTSD };

static inline double shrink(double made, double chances, double mean, double strength) {
    return (made + mean * strength) / (chances + strength);
}

static void read_features(const Reads *r, float *x) {
    static const Reads none;
    const int *c = (r ? r : &none)->c;
    x[0] = (float)(c[R_HANDS] / (c[R_HANDS] + 25.));
    x[1] = (float)shrink(c[R_VPIP], c[R_HANDS], .30, 8);
    x[2] = (float)shrink(c[R_PFR], c[R_HANDS], .22, 8);
    x[3] = (float)shrink(c[R_AGGR], c[R_AGGR] + c[R_CALL], .45, 6);
    x[4] = (float)shrink(c[R_FOLD], c[R_FOLD] + c[R_CALL], .50, 6);
    x[5] = (float)shrink(c[R_WTSD], c[R_SAW], .35, 6);
    x[6] = (float)shrink(c[R_THREE], c[R_THREE_OPP], .10, 8);
    x[7] = (float)shrink(c[R_CBET], c[R_CBET_OPP], .45, 5);
}

static inline float lg(double x, double scale) { return (float)(log1p(x) / scale); }

/* Malmuth-Harville prize share of player i with two paid places. Players
 * without chips take the lowest places left and share what those pay. */
static double icm2(const double *c, int n, int i, double p1, double p2) {
    double total = 0, second = 0;
    int alive = 0;
    for (int j = 0; j < n; j++) { total += c[j]; alive += c[j] > 0; }
    if (c[i] <= 0) return alive == 1 ? p2 / (n - 1) : 0;
    if (alive == 1) return p1;
    for (int j = 0; j < n; j++) if (j != i && c[j] > 0) second += c[j] / total * c[i] / (total - c[j]);
    return p1 * c[i] / total + p2 * second;
}

/* Sixteen numbers about prizes: what folding, winning and losing the
 * effective stack against the main opponent would be worth under ICM. */
static void prize_features(const State *s, int i, int key, float *t) {
    int n = s->n, bigger = 0, pot = pot_of(s);
    double c[MAXP] = {0}, total = 0, least = 1e18, mine = s->stack[i] + s->bet[i];
    for (int j = 0; j < n; j++) { c[j] = s->stack[j] + (s->folded[j] ? 0 : s->bet[j]); total += s->start[j]; }
    if (key < 0) for (int j = 0; j < n; j++) if (j != i && !s->folded[j] && (key < 0 || c[j] > c[key])) key = j;
    for (int j = 0; j < n; j++) if (j != i) { bigger += c[j] > mine; if (c[j] < least) least = c[j]; }
    double eff = mine < c[key] ? mine : c[key], dead = pot;
    for (int j = 0; j < n; j++) if (!s->folded[j] && (j == i || j == key)) dead -= s->bet[j];
    double keep_i = c[i], keep_k = c[key], v[3];
    c[i] = s->stack[i]; c[key] = s->stack[key] + pot; v[0] = icm2(c, n, i, s->pay1, s->pay2);
    c[i] = keep_i + eff + dead; c[key] = keep_k - eff; v[1] = icm2(c, n, i, s->pay1, s->pay2);
    c[i] = keep_i - eff; c[key] = keep_k + eff + dead; v[2] = icm2(c, n, i, s->pay1, s->pay2);
    double spread = v[1] - v[2], need = spread > 1e-9 ? (v[0] - v[2]) / spread : 1;
    double chips = (s->stack[i] - (keep_i - eff)) / (2 * eff + dead);
    t[0] = 1; t[1] = (float)(mine / total); t[2] = bigger / 5.f;
    t[3] = (float)((least / mine > 3 ? 3 : least / mine) / 3);
    t[4] = (float)s->pay1; t[5] = (float)s->pay2; t[6] = (n > 2 ? n - 2 : 0) / 4.f;
    t[7] = (float)v[0]; t[8] = (float)v[1]; t[9] = (float)v[2];
    t[10] = (float)need; t[11] = (float)(need - chips);
    t[12] = lg(total / n / s->bb, 5.5);
}

/* The inputs that do not depend on the actor's cards. */
#define OWN 180              /* inputs from here to 223 do */
static void public_features(const State *s, const Reads *reads, float *x) {
    int i = actor(s), n = s->n, st = s->street;
    double bb = s->bb;
    memset(x, 0, DENSE * sizeof(float));
    int pot = pot_of(s), gap = s->maxbet - s->bet[i], call = gap < s->stack[i] ? gap : s->stack[i];
    int pend = 0, last = 1, best_opp = 0;
    uint8_t need[MAXP] = {0};
    for (int j = 0; j < n; j++) if (j != i && !s->folded[j]) {
        need[j] = s->stack[j] > 0 && (s->bet[j] < s->maxbet || s->sact[j] == 0);
        pend += need[j];
        if (j > i) last = 0;
        if (s->stack[j] + s->bet[j] > best_opp) best_opp = s->stack[j] + s->bet[j];
    }
    int mine = s->stack[i] + s->bet[i], eff = mine < best_opp ? mine : best_opp;
    /* Chips that nobody else can match are out of play, so the biggest stack counts only as much as the next one. */
    int first = 0, second = 0, in_play[MAXP];
    for (int j = 0; j < n; j++) if (!s->folded[j]) {
        int all = s->stack[j] + s->bet[j];
        if (all > first) { second = first; first = all; } else if (all > second) second = all;
    }
    for (int j = 0; j < n; j++) { int left = second - s->bet[j] > 0 ? second - s->bet[j] : 0; in_play[j] = s->stack[j] < left ? s->stack[j] : left; }
    int behind = eff - s->bet[i] - call;
    if (behind < 0) behind = 0;
    float *g = x;
    g[st] = 1; g[4 + n - 2] = 1; g[9 + s->live - 2] = 1;
    int pos = n == 2 ? (i == 1 ? 0 : 5) : i == 0 ? 4 : i == 1 ? 5 : n - 1 - i < 3 ? n - 1 - i : 3;
    g[14 + pos] = 1;
    g[20] = pend / 5.f; g[21] = (float)last;
    g[22] = lg(pot / bb, 5); g[23] = lg(call / bb, 5);
    g[24] = (float)call / (pot + call);
    g[25] = lg(in_play[i] / bb, 5.5); g[26] = lg(behind / bb, 5.5);
    g[27] = lg((double)behind / (pot + call), 3);
    g[28] = (float)call / (in_play[i] > 1 ? in_play[i] : 1);
    double inv = 10 * bb / (in_play[i] + s->bet[i]);
    g[29] = (float)(inv > 2 ? 2 : inv);
    g[30 + (s->nraise[st] > 3 ? 3 : s->nraise[st])] = 1;
    g[34 + (s->nraise[0] > 3 ? 3 : s->nraise[0])] = 1;
    g[38] = s->pre_r[i] / 2.f; g[39] = s->pre_c[i] / 2.f; g[40] = s->post_r[i] / 2.f; g[41] = s->post_c[i] / 2.f;
    g[42] = s->last_aggr == i; g[43] = s->chk[i];
    g[44] = st > 0 && s->prev_aggr == i; g[45] = st > 0 && s->nraise[st - 1] == 0;
    g[46] = (s->last_frac > 3 ? 3.f : s->last_frac) / 3.f;
    g[47] = s->callers / 3.f; g[48] = s->cr;
    g[49] = s->cur_aggr >= 0 && s->stack[s->cur_aggr] == 0;

    float *o = x + 50, total[4] = {0};
    int key = s->cur_aggr >= 0 && s->cur_aggr != i ? s->cur_aggr : s->last_aggr >= 0 ? s->last_aggr : -1;
    if (key == i || (key >= 0 && s->folded[key])) key = -1;
    int count = 0;
    for (int k = 1; k < n; k++) {
        int j = (i + k) % n;
        float *p = o + (k - 1) * OPP;
        if (s->folded[j]) continue;
        p[0] = 1; p[1] = s->stack[j] == 0; p[2] = need[j]; p[3] = j > i;
        p[4] = lg(in_play[j] / bb, 5.5); p[5] = (float)s->bet[j] / pot;
        p[6] = s->pre_r[j] / 2.f; p[7] = s->pre_c[j] / 2.f; p[8] = s->post_r[j] / 2.f; p[9] = s->post_c[j] / 2.f;
        p[10] = s->sact[j] == 3; p[11] = s->sact[j] == 2; p[12] = s->sact[j] == 1; p[13] = s->last_aggr == j;
        read_features(reads ? &reads[j] : 0, p + 14);
        total[0] += p[15]; total[1] += p[18]; total[2] += p[17]; total[3] += p[19];
        count++;
        if (j == key) {
            float *q = x + 160;
            q[0] = 1; q[1] = p[3]; q[2] = p[1]; q[3] = p[4]; q[4] = p[6]; q[5] = p[7]; q[6] = p[8]; q[7] = p[9];
            memcpy(q + 8, p + 14, 8 * sizeof(float));
        }
    }
    for (int k = 0; k < 4; k++) x[176 + k] = total[k] / (count ? count : 1);
    if (s->tour) prize_features(s, i, key, x + CASH);
}

/* What the board alone says: how many cards of each suit and rank, and the eight inputs that follow from it. */
typedef struct { int suits[4], count[13], ranks, top, big, nut; u32 value; float shared[8]; } View;

static void view_board(int st, const uint8_t *cards, u64 board, View *v) {
    int nb = NBOARD[st], pairs = 0, trips = 0, window = 0, suit = 0;
    memset(v, 0, sizeof *v);
    if (!st) return;
    for (int k = 0; k < nb; k++) {
        v->suits[cards[k] & 3]++; v->count[cards[k] >> 2]++;
        v->ranks |= 1 << (cards[k] >> 2);
        if (cards[k] >> 2 > v->top) v->top = cards[k] >> 2;
    }
    for (int k = 0; k < 4; k++) if (v->suits[k] > v->big) { v->big = v->suits[k]; suit = k; }
    v->nut = -1;                 /* the card that would make the best flush */
    for (int r = 12; r >= 0 && v->nut < 0; r--) if (!(board & bit(r * 4 + suit))) v->nut = r * 4 + suit;
    for (int r = 0; r < 13; r++) { pairs += v->count[r] == 2; trips += v->count[r] >= 3; }
    int low = v->ranks << 1 | (v->ranks >> 12 & 1);
    for (int k = 0; k < 10; k++) { int w = __builtin_popcount(low & (31 << k)); if (w > window) window = w; }
    v->value = st == 3 ? ev(board, 5) : 0;
    float shared[8] = {v->big >= 3, v->big >= 4, v->big == 2, pairs > 0 || trips > 0, trips > 0 || pairs > 1, v->top / 12.f, window / 5.f, NB[v->ranks] / 5.f};
    memcpy(v->shared, shared, sizeof shared);
}

/* The inputs that do: `own` holds 44 numbers about the cards c1 and c2 on the board of street `st`, whose
 * strength numbers are `hs`, with `live` players in the hand. */
static void own_features(const View *v, int c1, int c2, int st, int live, u64 board, const float *hs, float *own) {
    int r1 = c1 >> 2, r2 = c2 >> 2, hi = r1 > r2 ? r1 : r2, lo = r1 > r2 ? r2 : r1, cls = class_of(c1, c2), pair = r1 == r2;
    float *c = own, *p = own + 8, all = 1;
    c[0] = (float)PRE_EQ[cls][live - 2]; c[1] = (float)PRE_EQ[cls][0]; c[2] = (float)TOP_FRACTION[cls];
    c[3] = (c1 & 3) == (c2 & 3); c[4] = pair; c[5] = hi / 12.f; c[6] = lo / 12.f; c[7] = (hi - lo) / 12.f;
    if (!st) return;
    for (int k = 1; k < live; k++) all *= hs[2];
    p[0] = hs[0]; p[1] = hs[1]; p[2] = -log10f(hs[1] + .003f) / 2.53f;
    p[3] = hs[2]; p[4] = all; p[5] = hs[3]; p[6] = hs[4];
    u32 made = ev(board | bit(c1) | bit(c2), NBOARD[st] + 2);
    p[7 + (made >> 24)] = 1;
    const int *cnt = v->count, *suits = v->suits;
    p[16] = pair; p[17] = ((cnt[r1] > 0) + (cnt[r2] > 0 && !pair)) / 2.f;
    int pair_rank = pair ? r1 : cnt[hi] ? hi : cnt[lo] ? lo : -1;
    p[18] = pair_rank < 0 ? 1.f : __builtin_popcount(v->ranks >> (pair_rank + 1)) / 5.f;
    p[19] = pair && r1 > v->top;
    p[20] = ((r1 > v->top) + (r2 > v->top)) / 2.f;
    p[21] = (!cnt[hi] ? hi : !cnt[lo] ? lo : hi) / 12.f;
    int s1 = c1 & 3, s2 = c2 & 3, f1 = suits[s1] + 1 + (s1 == s2), f2 = suits[s2] + 1 + (s1 == s2);
    if (v->big >= 2) p[24] = c1 == v->nut || c2 == v->nut;
    if (st < 3) {
        p[22] = f1 == 4 || f2 == 4; p[23] = s1 == s2 && f1 == 4;
        p[25] = st == 1 && f1 != 4 && f2 != 4 && (f1 == 3 || f2 == 3);
        int ranks = v->ranks | 1 << r1 | 1 << r2, outs = 0;
        if (!ST[ranks]) for (int r = 0; r < 13; r++) outs += !(ranks >> r & 1) && ST[ranks | 1 << r] && !ST[v->ranks | 1 << r];
        p[26] = (outs > 2 ? 2 : outs) / 2.f;
    }
    memcpy(p + 27, v->shared, sizeof v->shared);
    p[35] = st == 3 && made == v->value;
}

/* DENSE numbers describing the actor's decision, all from public information
 * and the actor's own cards. pokerlab/valuenet/features.py is the Python twin. */
static void features(const State *s, Hand *h, const Reads *reads, float *x) {
    int i = actor(s), st = s->street;
    View v;
    public_features(s, reads, x);
    view_board(st, h->board, h->bm[st], &v);
    own_features(&v, h->hole[i][0], h->hole[i][1], st, s->live, h->bm[st], st ? strength(h, i, st) : 0, x + OWN);
}

/* ----------------------------------------------------------------- network */
typedef struct {
    int d, h1, h2, h3, fold, parts; /* inputs read, layer sizes, whether folding has a learned value, and how many
                                       networks lie in a row from this one on, see `part_of` */
    const float *w1, *wc, *b1, *w2, *b2, *w3, *b3, *w4, *b4; /* rows are inputs */
} Net;

static inline void axpy(float *restrict y, const float *restrict w, float a, int n) {
    for (int k = 0; k < n; k++) y[k] += a * w[k];
}

/* y += sum over positive (or nonzero) inputs of input * row, eight rows at a time. */
static void add_rows(float *restrict y, const float *w, const float *x, int rows, int n, int signedness) {
    int at[512], m = 0, i = 0;
    for (int k = 0; k < rows; k++) { at[m] = k; m += signedness ? x[k] != 0 : x[k] > 0; }
    for (; i + 8 <= m; i += 8) {
        const float *restrict r0 = w + at[i] * n, *restrict r1 = w + at[i + 1] * n, *restrict r2 = w + at[i + 2] * n,
                    *restrict r3 = w + at[i + 3] * n, *restrict r4 = w + at[i + 4] * n, *restrict r5 = w + at[i + 5] * n,
                    *restrict r6 = w + at[i + 6] * n, *restrict r7 = w + at[i + 7] * n;
        float a0 = x[at[i]], a1 = x[at[i + 1]], a2 = x[at[i + 2]], a3 = x[at[i + 3]], a4 = x[at[i + 4]],
              a5 = x[at[i + 5]], a6 = x[at[i + 6]], a7 = x[at[i + 7]];
        for (int k = 0; k < n; k++)
            y[k] += a0 * r0[k] + a1 * r1[k] + a2 * r2[k] + a3 * r3[k] + a4 * r4[k] + a5 * r5[k] + a6 * r6[k] + a7 * r7[k];
    }
    for (; i < m; i++) axpy(y, w + at[i] * n, x[at[i]], n);
}

/* Which of a player's networks is for this spot. With four there is one for every street, with eight the first four
 * are for tables of two players and the others for larger ones. */
static inline int part_of(const Net *net, const float *x) {
    int street = x[1] > 0 ? 1 : x[2] > 0 ? 2 : x[3] > 0 ? 3 : 0;
    return net->parts < 4 ? 0 : net->parts < 8 || x[4] > 0 ? street : 4 + street;
}

static void forward(const Net *net, const float *x, int cls, float *q) {
    float a[513], b[513], c[513];
    net += part_of(net, x);
    memcpy(a, net->b1, net->h1 * sizeof(float));
    add_rows(a, net->w1, x, net->d, net->h1, 1);
    axpy(a, net->wc + cls * net->h1, 1, net->h1);
    memcpy(b, net->b2, net->h2 * sizeof(float));
    add_rows(b, net->w2, a, net->h1, net->h2, 0);
    memcpy(c, net->b3, net->h3 * sizeof(float));
    add_rows(c, net->w3, b, net->h2, net->h3, 0);
    memcpy(q, net->b4, NACT * sizeof(float));
    add_rows(q, net->w4, c, net->h3, NACT, 0);
    if (!net->fold) q[0] = 0;
}

static const double SIZES[6] = {.33, .5, .75, 1., 1.5, 2.5};

/* The nine actions the network chooses between; returns a bit mask of legal ones.
 * 0 fold, 1 check or call, 2..7 raise by a share of the pot after calling, 8 all-in. */
static int menu(const Obs *o, int *amount) {
    int mask = 2 | (o->to_call > 0), last = -1;
    for (int k = 0; k < NACT; k++) amount[k] = 0;
    if (o->min_to < 0) return mask;
    double base = o->pot + o->to_call;
    for (int k = 0; k < 6; k++) {
        int a = o->bet + o->to_call + (int)(SIZES[k] * base);
        if (a < o->min_to) a = o->min_to;
        if (a >= o->max_to || a == last) continue;
        amount[2 + k] = last = a; mask |= 4 << k;
    }
    if (o->max_to - o->bet - o->to_call <= (o->street ? 6 : 16) * base) { amount[8] = o->max_to; mask |= 256; }
    return mask;
}

/* Chips that can still go in after calling, against the deepest opponent left. */
static int effective(const State *s, const Obs *o) {
    int best = 0;
    for (int j = 0; j < s->n; j++) if (j != o->seat && !s->folded[j] && s->stack[j] + s->bet[j] > best)
        best = s->stack[j] + s->bet[j];
    int mine = o->stack + o->bet, eff = (mine < best ? mine : best) - o->bet - o->to_call;
    return eff > 0 ? eff : 0;
}

/* Outputs are in units of this many chips, close to the spread of outcomes. */
static double unit(const State *s, const Obs *o) {
    double p = o->pot + o->to_call;
    return sqrt(p * (p + effective(s, o)));
}

/* ----------------------------------------------------------------- players */
enum { K_PARAM, K_POSITIONAL, K_MDF, K_COMBINED, K_NET };
typedef struct {
    int kind; Params p; const Net *net;
    int soft, mode;          /* soft: a value player is told that the field is bots, and one with advantages may
                              * take every action of the menu */
    double floor;            /* smallest share kept in an average player's mix */
    double strange, known;   /* how far below the best action the base's actions may be worth (`near_best`),
                              * at most and when the players have a long record */
    const Net *critic;
    const Net *base;         /* the average player whose mix a value player follows where values are close, and from
                              * whose mix the soft choice of a player with advantages starts */
    double heat;             /* how sharply a player with advantages prefers the better action, see `soft_mix` */
} Pol;
enum { VALUES, ADVANTAGES, AVERAGE };   /* what a network player's outputs mean */

static int best_action(const float *q, int mask) {
    int best = -1;
    for (int a = 0; a < NACT; a++) if (mask >> a & 1) if (best < 0 || q[a] > q[best]) best = a;
    return best;
}

/* Balanced players bet half the pot, the pot, two and a half times the pot or everything. Fewer sizes need
 * fewer hands to tell apart, but without a large one these players never learned what a large bet means.
 * When everybody before them has folded they raise or fold, except in the small blind. Pluribus tried calling
 * there too and dropped it by itself (Brown and Sandholm, Science 2019). Inputs 0, 30 and 47 say that this is
 * before the flop with no raise and no call so far, 4 that only two play, 18 and 19 that the player is a blind. */
#define MIXED (1 << 0 | 1 << 1 | 1 << 3 | 1 << 5 | 1 << 7 | 1 << 8)
static int without_limp(const float *x, int mask) {
    int first = x[0] > 0 && x[30] > 0 && !(x[47] > 0 || x[4] > 0 || x[18] > 0 || x[19] > 0);
    return first && mask >> 2 ? mask & ~2 : mask;
}

/* How often each action is played when `q` holds advantages rather than values: in proportion to
 * exp(advantage / (heat x pot after calling)). An action that is worse by `heat` pots is taken about a third
 * as often. Folding, calling and raising start on an equal footing and the raise sizes share theirs, so that
 * three raises that are as good as a call are not taken three times as often. With a `habit`, the logarithms of
 * the player's average mix so far, the choice starts from that mix and a little of everything. */
#define ANY .02
static void soft_mix(const float *q, const float *habit, const float *x, int mask, double heat, double *p) {
    /* The pot in the unit of the outputs. Input 27 holds log(1 + chips behind / pot) / 3. */
    double pot = exp(-1.5 * x[27]), top = q[best_action(q, mask)], total = 0, most = habit ? habit[best_action(habit, mask)] : 0, all = 0;
    int raises = __builtin_popcount(mask >> 2), groups = (mask & 1) + (mask >> 1 & 1) + (raises > 0);
    for (int a = 0; a < NACT; a++) if (habit && mask >> a & 1) all += exp(habit[a] - most);
    for (int a = 0; a < NACT; a++) {
        double even = 1. / (a < 2 ? 1 : raises), start = habit ? (1 - ANY) * exp(habit[a] - most) / all + ANY * even / groups : even;
        p[a] = mask >> a & 1 ? exp((q[a] - top) / (heat * pot)) * start : 0;
        total += p[a];
    }
    for (int a = 0; a < NACT; a++) p[a] /= total;
}

/* The average player's network gives the logarithms of its action frequencies. Folding, calling
 * and raising are dropped when their share is below `floor`, and so is a raise size with less than
 * that share of the raises. Those are leftovers of early rounds and fitting errors. */
static void average_mix(const float *q, int mask, double floor, double *p) {
    double top = -1e9, group[3] = {0}, left[3] = {0}, total = 0;
    for (int a = 0; a < NACT; a++) if (mask >> a & 1 && q[a] > top) top = q[a];
    for (int a = 0; a < NACT; a++) { p[a] = mask >> a & 1 ? exp(q[a] - top) : 0; group[a < 2 ? a : 2] += p[a]; }
    double all = group[0] + group[1] + group[2];
    for (int g = 0; g < 3; g++) if (group[g] >= floor * all) total += group[g]; else group[g] = 0;
    for (int a = 0; a < NACT; a++) {
        int g = a < 2 ? a : 2;
        if (p[a] < floor * group[g] || !group[g]) p[a] = 0;
        left[g] += p[a];
    }
    for (int a = 0; a < NACT; a++) if (p[a] > 0) p[a] *= group[a < 2 ? a : 2] / left[a < 2 ? a : 2] / total;
}

/* T10 and T12 go all-in for at most DEEP times the pot, `behind` being the chips that can still go in after
 * calling. Players in training may do it for more before the flop, and with good hands they did, because
 * opponents nearly always fold to it. T10's values for it would also come from bots that fold everything. */
#define DEEP 6
static int not_too_deep(int mask, double pot, double behind) { return behind <= DEEP * pot ? mask : mask & ~(1 << 8); }

/* The base's mix without the actions worth clearly less than the best one, or the best one alone when
 * hardly anything of the mix is left. Clearly is `margin` times the pot plus what the best action wins
 * compared with folding. */
static void near_best(const float *q, int mask, double margin, double pot, double *p) {
    int best = best_action(q, mask);
    double left = 0, gain = q[best] - (mask & 1 ? q[0] : 0), room = margin * (pot + (gain > 0 ? gain : 0));
    for (int a = 0; a < NACT; a++) { if (!(mask >> a & 1) || q[a] < q[best] - room) p[a] = 0; left += p[a]; }
    for (int a = 0; a < NACT; a++) p[a] = left > .05 ? p[a] / left : a == best;
}

/* How well the opponents still in the hand are known, from 0 for strangers towards 1. */
static double familiarity(const float *x) {
    double total = 0;
    int count = 0;
    for (int k = 0; k < MAXP - 1; k++) if (x[50 + k * OPP] > 0) { total += x[50 + k * OPP + 14]; count++; }
    return count ? total / count : 0;
}

static int mixed_action(const double *p, double u) {
    int at = 1;
    for (int a = 0; a < NACT; a++) if (p[a] > 0) { at = a; u -= p[a]; if (u < 0) break; }
    return at;
}

/* A player with advantages learns by how much each action beat its own mix, which goes to `often`. A critic
 * learns what a spot is worth to a player that mixes, from what the hand really brought in. That result is
 * stored where the smallest raise would be, which these players never make. */
#define VALUE 2
static void to_advantages(const Pol *me, const float *x, int cls, int mask, float *y, float *often) {
    float q[NACT], z[NACT];
    double p[NACT], mean = 0;
    forward(me->net, x, cls, q);
    if (me->base) forward(me->base, x, cls, z);
    soft_mix(q, me->base ? z : 0, x, mask, me->heat, p);
    for (int a = 0; a < NACT; a++) { mean += p[a] * y[a]; often[a] = (float)p[a]; }
    for (int a = 0; a < NACT; a++) if (mask >> a & 1) y[a] -= (float)mean;
}

/* Make the inputs those of a table of strangers. Players that learned by self-play never saw a record. */
static void forget(float *x) {
    float r[8];
    int any = 0;
    read_features(0, r);
    for (int k = 0; k < MAXP - 1; k++) if (x[50 + k * OPP] > 0) { memcpy(x + 50 + k * OPP + 14, r, sizeof r); any = 1; }
    if (x[160] > 0) memcpy(x + 168, r, sizeof r);
    if (any) { x[176] = r[1]; x[177] = r[4]; x[178] = r[3]; x[179] = r[5]; }
}

/* How often a network player takes each action. `pot` counts the call, `behind` is what can still go in after
 * it and `scale` is the unit of the values. */
static void net_mix(const Pol *pol, float *x, int cls, int mask, double pot, double behind, double scale, double *p) {
    float q[NACT], z[NACT];
    if (pol->mode != VALUES) forget(x);
    x[224] = (float)(pol->soft && pol->mode == VALUES);
    forward(pol->net, x, cls, q);
    if (pol->mode == ADVANTAGES) {
        if (pol->base) forward(pol->base, x, cls, z);
        soft_mix(q, pol->base ? z : 0, x, pol->soft ? mask : without_limp(x, mask) & MIXED, pol->heat, p);
        return;
    }
    if (!pol->soft) mask = not_too_deep(mask, pot, behind);
    if (pol->mode == AVERAGE) { average_mix(q, without_limp(x, mask) & MIXED, pol->floor, p); return; }
    if (pol->base && !pol->soft) {
        mask = without_limp(x, mask);
        double margin = fmin(pol->strange, pol->known / fmax(familiarity(x), 1e-12));
        forget(x);
        forward(pol->base, x, cls, z);
        average_mix(z, mask & MIXED, pol->floor, p);
        near_best(q, mask, margin, pot / scale, p);
    } else {
        int best = best_action(q, mask);
        for (int a = 0; a < NACT; a++) p[a] = a == best;
    }
}

static int random_action(int mask, double u) {
    /* Passive actions and middle sizes are tried more often than extremes. */
    static const double w[NACT] = {.6, 2., 1., 1., 1., 1., .7, .4, .35};
    double total = 0;
    for (int a = 0; a < NACT; a++) if (mask >> a & 1) total += w[a];
    u *= total;
    int at = 1;
    for (int a = 0; a < NACT; a++) if (mask >> a & 1) { at = a; u -= w[a]; if (u < 0) break; }
    return at;
}

static int decide(const Pol *pol, const State *s, Hand *h, const Reads *reads, int *amount) {
    Obs o;
    observe(s, &o);
    int i = o.seat;
    double draw = h->draw[i][s->dc[i] % 40];
    if (pol->kind == K_NET) {
        float x[DENSE];
        double p[NACT];
        int amounts[NACT], mask = menu(&o, amounts), a;
        features(s, h, reads, x);
        net_mix(pol, x, h->cls[i], mask, o.pot + o.to_call, effective(s, &o), unit(s, &o), p);
        a = mixed_action(p, draw);
        *amount = amounts[a];
        return a < 2 ? a : 2;
    }
    int act = -1;
    if (pol->kind == K_POSITIONAL || pol->kind == K_COMBINED) act = decide_positional(&o, h->cls[i], amount);
    if (act >= 0) return act;
    double eq = heuristic_equity(h, i, s->street, s->live - 1);
    if (pol->kind == K_MDF || pol->kind == K_COMBINED) act = decide_mdf(&o, h->hole[i], h->board, eq, draw, amount);
    if (act >= 0) return act;
    return decide_heuristic(&pol->p, &o, h->hole[i], h->board, eq, draw, amount);
}

static void play_out(State *s, Hand *h, const Pol *const *seats, const Reads *reads) {
    while (!s->over) {
        int amount = 0, act = decide(seats[actor(s)], s, h, reads, &amount);
        apply(s, act, amount);
    }
}

/* Counters the Agent Lab shows as VPIP/PFR and so on, from the public actions. */
static void count_reads(const State *s, Reads *reads) {
    int shown = s->live >= 2, flop = 0, aggr = -1;
    for (int k = 0; k < s->nrec; k++) {
        const Rec *r = &s->rec[k];
        if (r->street >= 1) flop = 1;
        if (r->street == 0 && r->kind >= RAISE) aggr = r->seat;
    }
    if (s->over == 2) flop = 1;
    for (int i = 0; i < s->n; i++) {
        int *c = reads[i].c, vpip = 0, pfr = 0, one = 0, folded = 0, first_flop = 0, faced = 0;
        c[R_HANDS]++;
        for (int k = 0; k < s->nrec; k++) {
            const Rec *r = &s->rec[k];
            if (r->seat != i) continue;
            if (r->street == 0) {
                if (r->kind >= CALL) vpip = 1;
                if (r->kind >= RAISE) pfr = 1;
                if (r->raises == 1 && !one) { one = 1; c[R_THREE_OPP]++; c[R_THREE] += r->kind >= RAISE; }
                if (r->kind == FOLD) folded = 1;
            } else {
                c[R_AGGR] += r->kind >= RAISE; c[R_CALL] += r->kind == CALL; c[R_FOLD] += r->kind == FOLD;
                if (r->street == 1) {
                    if (!first_flop) {
                        first_flop = 1;
                        if (i == aggr && r->to_call == 0) { c[R_CBET_OPP]++; c[R_CBET] += r->kind >= RAISE; }
                    }
                    if (r->to_call > 0 && !faced) { faced = 1; c[R_FOLDB_OPP]++; c[R_FOLDB] += r->kind == FOLD; }
                }
            }
        }
        c[R_VPIP] += vpip; c[R_PFR] += pfr;
        if (flop && !folded) { c[R_SAW]++; if (shown && !s->folded[i]) c[R_WTSD]++; }
    }
}

static uint16_t half(float f) {
    union { float f; u32 u; } v = {f};
    u32 sign = v.u >> 16 & 0x8000, m = v.u & 0x7FFFFF;
    int e = (int)(v.u >> 23 & 255) - 112;
    if (e >= 31) return (uint16_t)(sign | 0x7C00);
    if (e <= 0) {
        if (e < -10) return (uint16_t)sign;
        m |= 0x800000;
        u32 shift = (u32)(14 - e);
        return (uint16_t)(sign | ((m >> shift) + (m >> (shift - 1) & 1)));
    }
    return (uint16_t)(sign | (((u32)e << 10 | m >> 13) + (m >> 12 & 1)));
}

/* The engine's own per-player counts after a hand. */
static Style next_style(const State *s, int i, const Reads *before, const Reads *after) {
    Style out;
    memcpy(out.v, s->st[i], sizeof out);
    out.v[0] += (float)(after->c[R_VPIP] - before->c[R_VPIP]);
    out.v[1] += 1;
    return out;
}

/* ------------------------------------------------------- matches and samples */
/* Play `deals` hands from every seat against `opponents` with fresh reads, as
 * the library benchmark does. Writes the hero's result per hand in big blinds. */
API void api_match(const Pol *hero, const Pol *opponents, int n, int depth, int bb, long deals, u64 seed, float *out) {
    Hand h;
    State s;
    int stacks[MAXP];
    for (long d = 0; d < deals; d++) for (int seat = 0; seat < n; seat++) {
        Rng r;
        rseed(&r, seed + (u64)d);
        deal(&h, n, &r);
        const Pol *table[MAXP];
        for (int i = 0, k = 0; i < n; i++) { stacks[i] = depth * bb; table[i] = i == seat ? hero : &opponents[k++]; }
        start_state(&s, n, bb, stacks, 0);
        play_out(&s, &h, table, 0);
        double fin[MAXP];
        settle(&s, &h, fin);
        out[d * n + seat] = (float)((fin[seat] - stacks[seat]) / bb);
    }
}

/* Sessions with the same opponents: reads accumulate and the button moves.
 * With `use_reads` off the hero sees empty reads, everything else is equal. */
API void api_sessions(const Pol *hero, const Pol *opponents, int n, int depth, int bb, int sessions, int hands,
                      int use_reads, u64 seed, float *out) {
    Hand h;
    State s;
    int stacks[MAXP];
    for (int k = 0; k < sessions; k++) {
        Reads by_player[MAXP], by_seat[MAXP];
        Style sp[MAXP], ss[MAXP];
        memset(by_player, 0, sizeof by_player);
        for (int i = 0; i < n; i++) sp[i] = FRESH;
        for (int t = 0; t < hands; t++) {
            Rng r;
            rseed(&r, seed + (u64)k * 1000003ULL + (u64)t);
            deal(&h, n, &r);
            const Pol *table[MAXP];
            for (int i = 0; i < n; i++) {
                int player = (i + t) % n;
                stacks[i] = depth * bb;
                table[i] = player == 0 ? hero : &opponents[k * (n - 1) + player - 1];
                by_seat[i] = by_player[player]; ss[i] = sp[player];
            }
            start_state(&s, n, bb, stacks, ss);
            play_out(&s, &h, table, use_reads ? by_seat : 0);
            double fin[MAXP];
            settle(&s, &h, fin);
            count_reads(&s, by_seat);
            for (int i = 0; i < n; i++) {
                int player = (i + t) % n;
                sp[player] = next_style(&s, i, &by_player[player], &by_seat[i]);
                by_player[player] = by_seat[i];
                if (player == 0) out[(long)k * hands + t] = (float)((fin[i] - stacks[i]) / bb);
            }
        }
    }
}

typedef struct {
    int max_session, max_warm;   /* labelled hands per session, and hands played before them to collect reads */
    double explore;              /* random actions on the line that is followed */
    double hu_share, short_share, equal_share;
    double tough_share;          /* tables of league opponents only */
    double soft_share;           /* tables of mostly heuristics that the learner must recognise from reads */
                                 /* the rest are such tables with the learner told about them */
    double keep_preflop;         /* share of preflop decisions that are labelled */
    double anonymous;            /* share of the first and third kind played without any reads */
    double cut;                  /* chance at each later decision that the critic's value replaces the rest of the hand */
    double odd;                  /* share of the opponents' raises at tough tables that get a neighbouring size */
    int fixed_players, fixed_depth;
    double limps;                /* how often such an opponent just calls when everybody before has folded */
    double evenly;               /* share of the hands judged by ranges.c that are picked from all alike */
} Config;

/* Seat the opponents of one table and decide what the learner may know. */
static int seat_table(const Config *cfg, const Pol *pool, int npool, const Pol *league, int nleague, int n, Rng *r,
                      const Pol **players, int *anonymous) {
    double u = uni(r);
    int kind = u < cfg->tough_share ? 0 : u < cfg->tough_share + cfg->soft_share ? 1 : 2;
    double share = nleague ? (kind == 0 ? 1 : .1) : 0;
    for (int i = 1; i < n; i++)
        players[i] = uni(r) < share ? &league[below(r, (u32)nleague)] : &pool[below(r, (u32)npool)];
    *anonymous = kind != 1 && uni(r) < cfg->anonymous;
    return kind;
}

/* Who plays the learner's hand after a labelled action. It is the balanced player, so an action is
 * worth what it wins when the hand is played on soundly. Measured by the learner's own play it would be
 * worth too much: a learner that outplays its opponents later in the hand profits from limping with
 * anything. Only when it is told that the table is soft does the learner itself play on. */
static const Pol *continuation(const Pol *me, int kind, const Pol *league, int nleague) {
    return kind < 2 && nleague && me->mode == VALUES ? league : me;
}

/* What a spot is worth to whoever plays the learner's hand, compared with folding, in multiples of `scale`. */
static double spot_value(const Net *critic, const State *s, Hand *h, const Reads *reads, double *scale) {
    Obs o;
    float x[DENSE], q[NACT];
    observe(s, &o);
    *scale = unit(s, &o);
    features(s, h, reads, x);
    forward(critic, x, h->cls[o.seat], q);
    return q[VALUE];
}

/* Play on after one of the learner's actions. At each of its later decisions the critic's value of the
 * spot may stand in for the rest of the hand, which removes most of the luck of the cards to come.
 * `coins` decides, the same way for every action of one label. Returns 1 when it stopped at a spot. */
#define COINS 6
static int play_on(State *b, Hand *h, const Pol *const *table, const Reads *known, int seat, const double *coins,
                   double cut) {
    int k = 0;
    while (!b->over) {
        int amount = 0;
        if (cut > 0 && actor(b) == seat && k < COINS && coins[k++] < cut) return 1;
        int act = decide(table[actor(b)], b, h, known, &amount);
        apply(b, act, amount);
    }
    return 0;
}

/* The learner's labelled decisions of the current hand, whose results are not known yet. */
typedef struct {
    long first, valid;     /* decisions before `valid` may have been followed by a random action */
    double start[32], unit[32];
} Pending;

static void pend(Pending *p, long at, double start, double u) {
    if (at - p->first < 32) { p->start[at - p->first] = start; p->unit[at - p->first] = u; }
}

/* Note what the hand brought in from each of them on, for the critic. */
static void results(const Pending *p, long made, double end, float *labels, uint16_t *masks) {
    for (long k = p->valid; k < made && k - p->first < 32; k++) {
        labels[k * NACT + VALUE] = (float)((end - p->start[k - p->first]) / p->unit[k - p->first]);
        masks[k] |= 1 << VALUE;
    }
}

/* The critic knows what spots are worth to the balanced player, so it cannot stand in where a value learner
 * plays its own hands on. */
static int may_cut(const Pol *me, int kind) { return me->critic && (me->mode != VALUES || kind < 2); }

/* Now and then somebody does what the balanced player never does, so that the learner sees it too: a raise of
 * the next smaller or larger size, and a call when everybody before has folded. */
static int odd_play(const State *s, const Config *cfg, int act, int *amount, Rng *r) {
    int seat = actor(s), amounts[NACT], some[NACT], n = 0, first = s->street == 0 && s->n > 2 && seat > 1;
    for (int j = 2; j < s->n; j++) if (s->bet[j]) first = 0;
    if (first && uni(r) < cfg->limps) return 1;
    if (act != 2 || uni(r) >= cfg->odd) return act;
    Obs o;
    observe(s, &o);
    int mask = menu(&o, amounts), at = 2;
    while (at < NACT - 1 && !(mask >> at & 1 && amounts[at] == *amount)) at++;
    for (int a = at - 1; a > 1; a--) if (mask >> a & 1) { some[n++] = amounts[a]; break; }
    for (int a = at + 1; a < NACT - 1; a++) if (mask >> a & 1) { some[n++] = amounts[a]; break; }
    if (n) *amount = some[below(r, (u32)n)];
    return act;
}

/* Label states: at each decision of the learning seat, play every legal action
 * to the end of the hand with the same cards and the same random draws, the
 * learner following `hero` and the others their own policies. The label is the
 * learner's average gain in chips from that point, in `unit` chips. An average
 * player has nothing to learn, so for it only the results of its hands are
 * noted, which is what its critic needs. A row of `info` holds the unit, the
 * street and how often a player with advantages takes each action. */
#define INFO (2 + NACT)
API long api_generate(const Pol *hero, const Pol *pool, int npool, const Pol *league, int nleague, const Config *cfg,
                      u64 seed, long want, uint16_t *xs, uint8_t *classes, uint16_t *masks, float *labels, float *info) {
    Rng r;
    rseed(&r, seed);
    Hand h;
    State s, b;
    long made = 0;
    Pol me = *hero;
    while (made < want) {
        int n = cfg->fixed_players ? cfg->fixed_players : uni(&r) < cfg->hu_share ? 2 : uni(&r) < cfg->short_share ? 3 + (int)below(&r, 3) : 6;
        int bb = 20, anonymous;
        double base = cfg->fixed_depth ? cfg->fixed_depth : exp(log(7.) + uni(&r) * log(250. / 7.));
        if (!cfg->fixed_depth && uni(&r) < .3) base = 100;
        int equal = uni(&r) < cfg->equal_share;
        const Pol *players[MAXP];
        int kind = seat_table(cfg, pool, npool, league, nleague, n, &r, players, &anonymous);
        const Pol *after = continuation(&me, kind, league, nleague);
        double cut = may_cut(&me, kind) ? cfg->cut : 0;
        me.soft = kind == 2;
        players[0] = &me;
        int session = 1 + (int)below(&r, (u32)(anonymous ? 20 : cfg->max_session));
        int warm = anonymous || !cfg->max_warm ? 0 : (int)below(&r, (u32)cfg->max_warm);
        if (kind == 1 && warm < 15) warm = 15;
        Reads by_player[MAXP], by_seat[MAXP];
        Style sp[MAXP], ss[MAXP];
        memset(by_player, 0, sizeof by_player);
        for (int i = 0; i < n; i++) sp[i] = FRESH;
        for (int t = -warm; t < session && made < want; t++) {
            deal(&h, n, &r);
            const Pol *table[MAXP];
            int stacks[MAXP], hero_seat = 0, offset = (t + warm) % n;
            for (int i = 0; i < n; i++) {
                int player = (i + offset) % n;
                double d = equal ? base : base * (.4 + 1.2 * uni(&r));
                stacks[i] = (int)(d * bb);
                if (stacks[i] < 2 * bb) stacks[i] = 2 * bb;
                table[i] = players[player]; by_seat[i] = by_player[player]; ss[i] = sp[player];
                if (player == 0) hero_seat = i;
            }
            start_state(&s, n, bb, stacks, ss);
            const Reads *known = anonymous ? 0 : by_seat;
            Pending p = {made, made, {0}, {0}};
            /* The learner may act at random in his first few decisions of a hand, and a critic learns from those after
             * them. How many they are is drawn beforehand. Taking the hands that happen to go on without a random
             * action instead would favour those that end soon, and they end soon because the others fold. */
            int mine = 0, tries = 0;
            if (me.mode != VALUES) while (uni(&r) < .5) tries++;
            while (!s.over) {
                int i = actor(&s), amount = 0, act;
                if (i != hero_seat) {
                    act = decide(table[i], &s, &h, known, &amount);
                    if (kind == 0) act = odd_play(&s, cfg, act, &amount, &r);
                    apply(&s, act, amount);
                    continue;
                }
                Obs o;
                observe(&s, &o);
                int amounts[NACT], mask = menu(&o, amounts);
                int trying = me.mode == VALUES || mine++ < tries;
                if (t >= 0 && (me.mode != AVERAGE || !trying) && (s.street > 0 || uni(&r) < cfg->keep_preflop)) {
                    float x[DENSE], *y = labels + made * NACT;
                    double u = unit(&s, &o);
                    features(&s, &h, known, x);
                    x[224] = (float)me.soft;
                    int use = me.mode == ADVANTAGES ? without_limp(x, mask) & MIXED : me.mode == AVERAGE ? 0 : mask;
                    double coins[COINS];
                    for (int k = 0; k < COINS; k++) coins[k] = uni(&r);
                    table[i] = after;
                    for (int a = 0; a < NACT; a++) {
                        y[a] = 0;
                        if (!(use >> a & 1) || a == 0) continue;
                        double fin[MAXP], scale;
                        b = s;
                        apply(&b, a < 2 ? a : 2, amounts[a]);
                        if (play_on(&b, &h, table, known, i, coins, cut)) {
                            double value = spot_value(me.critic, &b, &h, known, &scale);
                            fin[i] = b.stack[i] + value * scale;
                        } else settle(&b, &h, fin);
                        y[a] = (float)((fin[i] - o.stack) / u);
                    }
                    float *about = info + made * INFO;
                    if (me.mode == ADVANTAGES) to_advantages(&me, x, h.cls[i], use, y, about + 2);
                    table[i] = &me;
                    uint16_t *row = xs + made * CASH;
                    for (int k = 0; k < CASH; k++) row[k] = half(x[k]);
                    classes[made] = h.cls[i]; masks[made] = (uint16_t)use;
                    about[0] = (float)(u / bb); about[1] = (float)s.street;
                    pend(&p, made, o.stack, u);
                    if (++made == want) return made;
                    if (trying) p.valid = made;
                }
                if (t >= 0 && trying && uni(&r) < cfg->explore) {
                    int a = random_action(mask, uni(&r));
                    if (a == 0) a = 1; /* exploring by folding would only end the line */
                    act = a < 2 ? a : 2; amount = amounts[a];
                    p.valid = made;
                } else act = decide(&me, &s, &h, known, &amount);
                apply(&s, act, amount);
            }
            if (me.mode != VALUES && p.valid < made) {
                double fin[MAXP];
                settle(&s, &h, fin);
                results(&p, made, fin[hero_seat], labels, masks);
            }
            count_reads(&s, by_seat);
            for (int i = 0; i < n; i++) {
                int player = (i + offset) % n;
                sp[player] = next_style(&s, i, &by_player[player], &by_seat[i]);
                by_player[player] = by_seat[i];
            }
        }
    }
    return made;
}

/* ------------------------------------------------------------- tournaments */
/* The structure of pokerlab.tournament: levels change by hands played. */
static const int LEVEL_BB[18] = {20, 30, 50, 100, 150, 200, 300, 400, 600, 800, 1200, 1600, 2000, 3000, 4000, 6000, 8000, 12000};
static const int SPEED_HANDS[3] = {12, 8, 5}, SPEED_START[3] = {1500, 1500, 500};

static int level_of(int hand, int speed) {
    int l = (hand - 1) / SPEED_HANDS[speed];
    return l < 17 ? l : 17;
}

/* A small network correcting ICM: value = ICM share + output. */
typedef struct { int h1, h2; const float *w1, *b1, *w2, *b2, *w3, *b3; } VNet;

/* Start-of-hand description for the player in seat `me`; stacks in seat order. */
static double table_features(const int *stacks, int n, int me, int hand, int speed, const double *pay, float *x) {
    memset(x, 0, VDENSE * sizeof(float));
    double c[MAXP], total = 0;
    for (int j = 0; j < n; j++) { c[j] = stacks[j]; total += c[j]; }
    int level = level_of(hand, speed), bb = LEVEL_BB[level], next = LEVEL_BB[level < 17 ? level + 1 : 17];
    double icm = icm2(c, n, me, pay[0], pay[1]);
    x[n - 2] = 1; x[5] = (float)icm; x[6] = (float)(c[me] / total);
    x[7] = lg(c[me] / bb, 5); x[8] = lg(total / n / bb, 5);
    x[9 + me] = 1;
    x[15] = level / 17.f;
    x[16] = (float)(SPEED_HANDS[speed] - (hand - 1) % SPEED_HANDS[speed]) / SPEED_HANDS[speed];
    x[17] = (float)next / bb - 1;
    int bigger = 0;
    double most = 0, least = 1e18;
    for (int k = 1; k < n; k++) {
        double y = c[(me + k) % n];
        x[17 + k] = (float)(y / total);
        x[22 + k] = lg(y / bb, 5);
        bigger += y > c[me];
        if (y > most) most = y;
        if (y < least) least = y;
    }
    x[28] = bigger / 5.f; x[29] = (float)(most / total); x[30] = lg(least / bb, 5);
    x[31] = (float)(bb / c[me] > .5 ? .5 : bb / c[me]);
    return icm;
}

static double table_value(const VNet *v, const int *stacks, int n, int me, int hand, int speed, const double *pay) {
    float x[VDENSE], a[128], b[128];
    double icm = table_features(stacks, n, me, hand, speed, pay, x);
    if (!v) return icm;
    memcpy(a, v->b1, v->h1 * sizeof(float));
    for (int i = 0; i < VDENSE; i++) if (x[i] != 0) axpy(a, v->w1 + i * v->h1, x[i], v->h1);
    memcpy(b, v->b2, v->h2 * sizeof(float));
    for (int i = 0; i < v->h1; i++) if (a[i] > 0) axpy(b, v->w2 + i * v->h2, a[i], v->h2);
    float out = v->b3[0];
    for (int i = 0; i < v->h2; i++) if (b[i] > 0) out += b[i] * v->w3[i];
    double y = icm + out;
    return y < 0 ? 0 : y > pay[0] ? pay[0] : y;
}

/* Prize share of seat `me` when a hand ends with the stacks `fin`. */
static double after_hand(const VNet *v, const State *s, const int *fin, int me, int hand, int speed, const double *pay) {
    int n = s->n, alive = 0;
    for (int j = 0; j < n; j++) alive += fin[j] > 0;
    if (fin[me] <= 0) {
        /* Busted together: the bigger starting stack finishes higher, equal ones share. */
        int above = 0, same = 0;
        for (int j = 0; j < n; j++) if (fin[j] <= 0) { above += s->start[j] > s->start[me]; same += s->start[j] == s->start[me]; }
        double sum = 0;
        for (int k = 0; k < same; k++) { int place = alive + above + k; sum += place < 2 ? pay[place] : 0; }
        return sum / same;
    }
    if (alive == 1) return pay[0];
    int next[MAXP], m = 0, at = 0;
    for (int j = 0; j < n; j++) if (fin[j] > 0) { if (j == me) at = m; next[m++] = fin[j]; }
    int turned[MAXP];
    for (int j = 0; j < m; j++) turned[j] = next[(j + 1) % m];
    return table_value(v, turned, m, (at + m - 1) % m, hand + 1, speed, pay);
}

static double settle_prize(const VNet *v, const State *s, const Hand *h, int me, int hand, int speed, const double *pay) {
    int fin[MAXP];
    if (s->over == 1 || s->street == 3) {
        settle_board(s, h, h->bm[3], fin);
        return after_hand(v, s, fin, me, hand, speed, pay);
    }
    double sum = 0;
    int have = NBOARD[s->street], used = 0;
    u64 known = h->bm[s->street];
    if (s->street == 2) {
        for (int c = 0; c < 52; c++) if (!(bit(c) & (known | h->dealt))) {
            settle_board(s, h, known | bit(c), fin);
            sum += after_hand(v, s, fin, me, hand, speed, pay); used++;
        }
    } else for (int k = 0; k < NRUN; k++) {
        u64 b = known;
        int got = have;
        for (int j = 0; j < 5 && got < 5; j++) { u64 m = bit(h->run_cards[k][j]); if (!(b & m)) { b |= m; got++; } }
        if (got < 5) continue;
        settle_board(s, h, b, fin);
        sum += after_hand(v, s, fin, me, hand, speed, pay); used++;
    }
    return sum / used;
}

typedef struct {
    int n, hand, speed, order[MAXP], stack[MAXP];
    Style style[MAXP];
    Reads reads[MAXP];
    const Pol *pol[MAXP];
    double share; int place;
} Sng;

static void sng_start(Sng *g, int n, int speed, Rng *r) {
    g->n = n; g->hand = 0; g->speed = speed; g->share = -1; g->place = 0;
    memset(g->reads, 0, sizeof g->reads);
    for (int i = 0; i < n; i++) { g->order[i] = i; g->stack[i] = SPEED_START[speed]; g->style[i] = FRESH; }
    for (int i = n - 1; i > 0; i--) { int j = (int)below(r, (u32)i + 1), t = g->order[i]; g->order[i] = g->order[j]; g->order[j] = t; }
}

/* Deal the next hand of a tournament. Returns the hero's seat. */
static int sng_deal(Sng *g, State *s, Hand *h, const Pol **table, Reads *reads, const double *pay, Rng *r) {
    int stacks[MAXP], hero = -1;
    Style styles[MAXP];
    g->hand++;
    deal(h, g->n, r);
    for (int i = 0; i < g->n; i++) {
        int p = g->order[i];
        stacks[i] = g->stack[p]; styles[i] = g->style[p]; reads[i] = g->reads[p]; table[i] = g->pol[p];
        if (p == 0) hero = i;
    }
    start_state(s, g->n, LEVEL_BB[level_of(g->hand, g->speed)], stacks, styles);
    s->tour = 1; s->pay1 = pay[0]; s->pay2 = pay[1];
    return hero;
}

/* Settle on the real board, remove busted players and move the button.
 * Returns 1 when the hero has busted or won. */
static int sng_finish(Sng *g, const State *s, const Hand *h, Reads *reads, int hero, const double *pay) {
    int fin[MAXP], n = g->n, alive = 0;
    settle_board(s, h, h->bm[3], fin);
    count_reads(s, reads);
    for (int i = 0; i < n; i++) alive += fin[i] > 0;
    if (fin[hero] <= 0 || alive == 1) {
        g->share = after_hand(0, s, fin, hero, g->hand, g->speed, pay);
        g->place = fin[hero] > 0 ? 1 : alive + 1;
        for (int j = 0; j < n; j++) if (fin[hero] <= 0 && fin[j] <= 0 && s->start[j] > s->start[hero]) g->place++;
        return 1;
    }
    int left[MAXP], m = 0;
    for (int i = 0; i < n; i++) {
        int p = g->order[i];
        g->stack[p] = fin[i];
        g->style[p] = next_style(s, i, &g->reads[p], &reads[i]);
        g->reads[p] = reads[i];
        if (fin[i] > 0) left[m++] = p;
    }
    for (int i = 0; i < m; i++) g->order[i] = left[(i + 1) % m];
    g->n = m;
    return 0;
}

/* Play whole tournaments. Opponents are `field` (in order) when `fixed`, else
 * drawn from it. Optionally records start-of-hand states with the final share. */
API long api_sng_play(const Pol *hero, const Pol *field, int nfield, int fixed, int players, int speed, int use_reads,
                      long count, u64 seed, const double *pay, float *shares, int *places, float *states, float *targets,
                      long room) {
    long rows = 0;
    for (long k = 0; k < count; k++) {
        Rng r;
        rseed(&r, seed + (u64)k);
        Sng g;
        Hand h;
        State s;
        sng_start(&g, players, speed, &r);
        g.pol[0] = hero;
        for (int i = 1; i < players; i++) g.pol[i] = fixed ? &field[i - 1] : &field[below(&r, (u32)nfield)];
        long first = rows;
        for (;;) {
            const Pol *table[MAXP];
            Reads reads[MAXP];
            int seat = sng_deal(&g, &s, &h, table, reads, pay, &r);
            if (rows < room) table_features(s.start, g.n, seat, g.hand, speed, pay, states + rows++ * VDENSE);
            play_out(&s, &h, table, use_reads ? reads : 0);
            if (sng_finish(&g, &s, &h, reads, seat, pay) || g.hand >= 400) break;
        }
        if (g.share < 0) {
            int stacks[MAXP], at = 0;
            for (int i = 0; i < g.n; i++) { stacks[i] = g.stack[g.order[i]]; if (g.order[i] == 0) at = i; }
            float x[VDENSE];
            g.share = table_features(stacks, g.n, at, g.hand, speed, pay, x);
        }
        for (long j = first; j < rows; j++) targets[j] = (float)g.share;
        if (shares) shares[k] = (float)g.share;
        if (places) places[k] = g.place;
    }
    return rows;
}

/* What the hero's stack is worth if they fold now and the main opponent, the
 * last player to raise or else the deepest one, takes the pot. */
static double fold_value(const VNet *v, const State *s, int me, int hand, int speed, const double *pay) {
    int fin[MAXP], key = s->last_aggr;
    if (key < 0 || key == me || s->folded[key]) {
        key = -1;
        for (int j = 0; j < s->n; j++) if (j != me && !s->folded[j])
            if (key < 0 || s->stack[j] + s->bet[j] > s->stack[key] + s->bet[key]) key = j;
    }
    for (int j = 0; j < s->n; j++) fin[j] = s->stack[j];
    fin[key] += pot_of(s);
    return after_hand(v, s, fin, me, hand, speed, pay);
}

/* Like api_generate, inside tournaments. Labels are prize shares relative to
 * `fold_value`, divided by unit chips / all chips, so that with prizes linear
 * in chips they would equal the cash labels. */
API long api_sng_generate(const Pol *hero, const Pol *pool, int npool, const Pol *league, int nleague,
                          const Config *cfg, const VNet *v, const double *pay, u64 seed, long want, uint16_t *xs,
                          uint8_t *classes, uint16_t *masks, float *labels, float *info) {
    Rng r;
    rseed(&r, seed);
    long made = 0;
    while (made < want) {
        Sng g;
        Hand h;
        State s, b;
        int players = uni(&r) < .75 ? 6 : 3 + (int)below(&r, 3), speed = uni(&r) < .6 ? 1 : uni(&r) < .5 ? 0 : 2;
        int anonymous;
        Pol me = *hero;
        sng_start(&g, players, speed, &r);
        int kind = seat_table(cfg, pool, npool, league, nleague, players, &r, g.pol, &anonymous);
        const Pol *after = continuation(&me, kind, league, nleague);
        double cut = may_cut(&me, kind) ? cfg->cut : 0;
        me.soft = kind == 2;
        g.pol[0] = &me;
        for (;;) {
            const Pol *table[MAXP];
            Reads reads[MAXP];
            int seat = sng_deal(&g, &s, &h, table, reads, pay, &r);
            const Reads *known = anonymous ? 0 : reads;
            double total = 0;
            for (int i = 0; i < g.n; i++) total += s.start[i];
            Pending p = {made, made, {0}, {0}};
            int mine = 0, tries = 0;  /* as in `api_generate` */
            if (me.mode != VALUES) while (uni(&r) < .5) tries++;
            while (!s.over) {
                int i = actor(&s), amount = 0, act;
                if (i != seat) {
                    act = decide(table[i], &s, &h, known, &amount);
                    if (kind == 0) act = odd_play(&s, cfg, act, &amount, &r);
                    apply(&s, act, amount);
                    continue;
                }
                Obs o;
                observe(&s, &o);
                int amounts[NACT], mask = menu(&o, amounts);
                int trying = me.mode == VALUES || mine++ < tries;
                if ((me.mode != AVERAGE || !trying) && (s.street > 0 || uni(&r) < cfg->keep_preflop)) {
                    float x[DENSE], *y = labels + made * NACT;
                    double u = unit(&s, &o) / total, before = fold_value(v, &s, i, g.hand, speed, pay);
                    features(&s, &h, known, x);
                    x[224] = (float)me.soft;
                    int use = me.mode == ADVANTAGES ? without_limp(x, mask) & MIXED : me.mode == AVERAGE ? 0 : mask;
                    double coins[COINS];
                    for (int k = 0; k < COINS; k++) coins[k] = uni(&r);
                    table[i] = after;
                    for (int a = 0; a < NACT; a++) {
                        y[a] = 0;
                        if (!(use >> a & 1)) continue;
                        double prize, scale;
                        b = s;
                        apply(&b, a < 2 ? a : 2, amounts[a]);
                        if (play_on(&b, &h, table, known, i, coins, cut)) {
                            double value = spot_value(me.critic, &b, &h, known, &scale);
                            prize = fold_value(v, &b, i, g.hand, speed, pay) + value * scale / total;
                        } else prize = settle_prize(v, &b, &h, i, g.hand, speed, pay);
                        y[a] = (float)((prize - before) / u);
                    }
                    float *about = info + made * INFO;
                    if (me.mode == ADVANTAGES) to_advantages(&me, x, h.cls[i], use, y, about + 2);
                    table[i] = &me;
                    uint16_t *row = xs + made * DENSE;
                    for (int k = 0; k < DENSE; k++) row[k] = half(x[k]);
                    classes[made] = h.cls[i]; masks[made] = (uint16_t)use;
                    about[0] = (float)u; about[1] = (float)s.street;
                    pend(&p, made, before, u);
                    if (++made == want) return made;
                    if (trying) p.valid = made;
                }
                if (trying && uni(&r) < cfg->explore) {
                    int a = random_action(mask, uni(&r));
                    if (a == 0) a = 1;
                    act = a < 2 ? a : 2; amount = amounts[a];
                    p.valid = made;
                } else act = decide(&me, &s, &h, known, &amount);
                apply(&s, act, amount);
            }
            if (me.mode != VALUES && p.valid < made)
                results(&p, made, settle_prize(v, &s, &h, seat, g.hand, speed, pay), labels, masks);
            if (sng_finish(&g, &s, &h, reads, seat, pay) || g.hand >= 300) break;
        }
    }
    return made;
}

/* ------------------------------------------------------------ checks only */
/* Replay given actions; per step write seat, to_call, pot, min_to, max_to, and
 * the final stacks. Returns the number of steps, or -1 if the hand did not end. */
API int api_replay(int n, int bb, const int *stacks, const uint8_t *holes, const uint8_t *board, const int *actions,
                   int count, int *steps, int *final) {
    Hand h;
    State s;
    h.n = n;
    rseed(&h.rng, 1);
    memcpy(h.hole, holes, (size_t)n * 2);
    memcpy(h.board, board, 5);
    finish_hand(&h);
    start_state(&s, n, bb, stacks, 0);
    int k = 0;
    while (!s.over && k < count) {
        Obs o;
        observe(&s, &o);
        int row[5] = {o.seat, o.to_call, o.pot, o.min_to, o.max_to};
        memcpy(steps + 5 * k, row, sizeof row);
        apply(&s, actions[2 * k], actions[2 * k + 1]);
        k++;
    }
    if (!s.over) return -1;
    settle_board(&s, &h, h.bm[3], final);
    return k;
}

/* Features before action number `count` of the same replay. */
API int api_features(int n, int bb, const int *stacks, const uint8_t *holes, const uint8_t *board, const int *actions,
                     int count, const int *reads, const double *pay, float *x, int *mask, int *amounts, double *scale) {
    Hand h;
    State s;
    h.n = n;
    rseed(&h.rng, 1);
    memcpy(h.hole, holes, (size_t)n * 2);
    memcpy(h.board, board, 5);
    finish_hand(&h);
    start_state(&s, n, bb, stacks, 0);
    if (pay[0] > 0) { s.tour = 1; s.pay1 = pay[0]; s.pay2 = pay[1]; }
    for (int k = 0; k < count && !s.over; k++) apply(&s, actions[2 * k], actions[2 * k + 1]);
    if (s.over) return -1;
    Obs o;
    observe(&s, &o);
    features(&s, &h, (const Reads *)reads, x);
    *mask = menu(&o, amounts);
    *scale = unit(&s, &o);
    return o.seat;
}

/* How often a network player takes each action in a spot. */
API void api_mix(const Pol *pol, float *x, int cls, int mask, double pot, double behind, double scale, double *p) {
    net_mix(pol, x, cls, mask, pot, behind, scale, p);
}

/* One heuristic decision with a given equity, to compare with the Python agent. */
API int api_decide(int kind, const Params *p, const Obs *o, const uint8_t *hole, const uint8_t *board, double eq,
                   double draw, int *amount) {
    int act = -1;
    if (kind == K_POSITIONAL || kind == K_COMBINED) act = decide_positional(o, class_of(hole[0], hole[1]), amount);
    if (act < 0 && (kind == K_MDF || kind == K_COMBINED)) act = decide_mdf(o, hole, board, eq, draw, amount);
    return act >= 0 ? act : decide_heuristic(p, o, hole, board, eq, draw, amount);
}

/* Prize value of a table before a hand, to compare with pokerlab.tournament.icm. */
API double api_table_value(const VNet *v, const int *stacks, int n, int me, int hand, int speed, const double *pay) {
    return table_value(v, stacks, n, me, hand, speed, pay);
}

API void api_forward(const Net *net, const float *x, int cls, float *q) { forward(net, x, cls, q); }

/* Average reads of a policy pool, used to set the shrinkage means. */
API void api_reads(const Pol *pool, int npool, int tables, int hands, u64 seed, int *out) {
    Rng r;
    rseed(&r, seed);
    Hand h;
    State s;
    memset(out, 0, NCNT * sizeof(int));
    for (int k = 0; k < tables; k++) {
        const Pol *table[MAXP];
        int stacks[MAXP];
        Reads reads[MAXP];
        memset(reads, 0, sizeof reads);
        for (int i = 0; i < 6; i++) { table[i] = &pool[below(&r, (u32)npool)]; stacks[i] = 2000; }
        for (int t = 0; t < hands; t++) {
            deal(&h, 6, &r);
            start_state(&s, 6, 20, stacks, 0);
            play_out(&s, &h, table, reads);
            count_reads(&s, reads);
        }
        for (int i = 0; i < 6; i++) for (int c = 0; c < NCNT; c++) out[c] += reads[i].c[c];
    }
}
