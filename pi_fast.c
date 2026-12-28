/*
 * pi_fast.c | Parallel Chudnovsky evaluation with exact weighted binary splitting
 *
 * macOS, native arm64 terminal with Xcode command line tools and Homebrew GMP
 *  brew install gmp
 *  clang -O3 -mcpu=native -std=c11 pi_fast.c -I"$(brew --prefix gmp)/include" -L"$(brew --prefix gmp)/lib" -lgmp -pthread -o pi_fast
 * Linux
 *   cc -O3 -march=native -std=c11 pi_fast.c -lgmp -pthread -o pi_fast
 *
 *   ./pi_fast                           18M places, nine fresh trials
 *   ./pi_fast --tune                    pilot selection then nine fresh trials
 *   ./pi_fast 18000000 9 9 pi.txt       places, workers, trials, optional new file
 *   PI_COMPACT=1 ./pi_fast 18000000 9 9
 *
 * The default splits the largest final products across up to nine workers.
 * Compact mode uses fewer simultaneous products, with wrapped arithmetic
 * where supported. Both paths compute all digits in every measured trial.
 * The pilot picks a fixed plan before collecting any of the nine results.
 * No factors, powers, or digits carry over between trials.
 *
 * compute_pi(places, workers, &stats) returns an owned NUL-terminated
 * string. Call free() after use. main() probes for optional GMP support
 * once before the first call. Direct use without a probe uses public GMP.
 *
 * Times a fresh calculation up to the completed decimal string. Output is
 * truncated. The optional disk file contains 3 followed by the fractional
 * digits, without a dot or newline. Startup, checksums and I/O are separate.
 * GMP 6.3.0 has optional private wrapped products. The executable probes them
 * and falls back to public GMP. Compile with -DPORTABLE to omit them entirely.
 *
 * Let F(i)=(6i)!/((3i)! i!^3), D=640320^3 and w(i)=13591409+545140134 i.
 * pi = 426880 sqrt(10005) / sum_i (-1)^i w(i) F(i) / D^i.
 * A node [a,b) represents W=sum (-1)^i w(i) (F(i)/G) D^(b-1-i),
 * where G is the gcd of the coefficients F(i) on this interval. For a
 * split at m, reduce G_right/G_left to v/u using F(m)/F(m-1) and the
 * two inner endpoint lists. Then W = u D^(b-m) W_left + v W_right.
 * F(0)=1 makes the root denominator D^(N-1) known in advance. We can
 * prepare the scale factor while the two subtrees are being evaluated.
 */
#ifdef __APPLE__
#define _DARWIN_C_SOURCE
#endif
#define _POSIX_C_SOURCE 200809L
#include <gmp.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
typedef unsigned long U;
_Static_assert(ULONG_MAX >= 18446744073709551615ULL, "64-bit long required");

#include <stdint.h>
#include <pthread.h>
#include <stdatomic.h>
#include <sched.h>
#include <unistd.h>
#include <inttypes.h>
#ifdef __APPLE__
#include <sys/types.h>
#include <sys/sysctl.h>
#endif
typedef struct {
    double series, cert, ascii, total;
} Stats;

static double now(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts)) {
        perror("clock");
        exit(1);
    }
    return ts.tv_sec + 1e-9 * ts.tv_nsec;
}

static U number(char *s, U max) {
    char *p;
    U x = strtoul(s, &p, 10);
    if (*p || !x || x > max) {
        fprintf(stderr, "Argument out of range\n");
        exit(1);
    }
    return x;
}

static U bits(mpz_srcptr x) { return mpz_sizeinbase(x, 2); }

static void spawn(pthread_t *t, void *(*fn)(void *), void *p) {
    if (pthread_create(t, NULL, fn, p))
        abort();
}

static void join(pthread_t t) {
    if (pthread_join(t, NULL))
        abort();
}

_Static_assert(GMP_NUMB_BITS == 64, "64-bit GMP limbs required");

static U prec(U d) { return (d * 33219281UL + 9999999UL) / 10000000UL + 96; }

static U prior(U k) { return (k + 13) / 2; }

#define LEAF 512UL

typedef struct {
    mpz_t pow[2];
    U l[2];
} Powers;

static U prepare(Powers *table, U d) {
    U depth = 0, lo = d, hi = d;
    while (hi > LEAF) {
        Powers *t = &table[depth++];
        t->l[0] = lo / 2;
        t->l[1] = hi / 2;
        lo /= 2;
        hi = (hi + 1) / 2;
    }
    for (U i = depth; i-- > 0;) {
        Powers *t = &table[i];
        mpz_inits(t->pow[0], t->pow[1], NULL);
        if (i + 1 == depth)
            mpz_ui_pow_ui(t->pow[0], 5, t->l[0]);
        else {
            Powers *p = &table[i + 1];
            mpz_mul(t->pow[0], p->pow[0], p->pow[0]);
            if (t->l[0] & 1)
                mpz_mul_ui(t->pow[0], t->pow[0], 5);
        }
        if (t->l[1] != t->l[0])
            mpz_mul_ui(t->pow[1], t->pow[0], 5);
    }
    return depth;
}

static void basecase(mpz_t x, U d, char *s) {
    U p = prec(d), n = (p + 63) / 64;
    mp_limb_t work[32] = {0};
    if (n > 32 || d > LEAF || bits(x) > p)
        abort();
    mpz_mul_2exp(x, x, 64 * n - p);
    size_t got;
    mpz_export(work, &got, -1, sizeof(mp_limb_t), 0, 0, x);
    mpz_clear(x);
    while (d) {
        U m = d < 18 ? d : 18, mul = 1000000000000000000UL;
        if (m < 18) {
            mul = 1;
            for (U i = 0; i < m; i++)
                mul *= 10;
        }
        U c = mpn_mul_1(work, work, n, mul);
        for (U i = m; i-- > 0;) {
            s[i] = '0' + c % 10;
            c /= 10;
        }
        s += m;
        d -= m;
    }
    // Leaf fractional interval width < 2^-68 for d_total <= 10^9.
    // Reject if within one 64-bit fractional ulp of overflow.
    if (work[n - 1] == ULONG_MAX) {
        fprintf(stderr, "Output too close to boundary.\n");
        exit(3);
    }
}

typedef struct {
    mpz_ptr x;
    U d, w;
    char *s;
    Powers *p;
} Radix;

// A weighted tree. Each block contains a sum and two lists representing
// factored left and right endpoint coefficients, all divided by the same GCD.
// Only the boundary lists actually needed by a parent are generated.
#include <stdint.h>
typedef uint32_t Prime;
typedef uint16_t Small;

typedef struct {
    Prime *v;
    size_t n;
} Factors;

typedef struct {
    Factors a, b;
    mpz_t t;
    // Keep short factor lists with the recursive frame.
    Prime first[24], last[24];
} Piece;

typedef struct {
    U a, b;
    mpz_t p, q;
} ExpPair;

typedef struct {
    Small *sieve;
    U n;
    ExpPair power[40];
    unsigned levels, deferred;
    U lanes;
    _Atomic(int) ready;
} Basis;

// Powers of the odd part of D are shared across all intervals of a level.
// Compute the smaller ones before starting the tree, the largest alongside it.
static void build_powers(Basis *b, U first, U past) {
    for (U i = past; i-- > first;) {
        ExpPair *e = &b->power[i];
        if (e->a <= 2)
            mpz_ui_pow_ui(e->p, 1001500750125UL, e->a);
        else {
            ExpPair *next = e + 1;
            mpz_mul(e->p, next->p, next->p);
            if (e->a % 2)
                mpz_mul_ui(e->p, e->p, 1001500750125UL);
        }
        if (e->a != e->b)
            mpz_mul_ui(e->q, e->p, 1001500750125UL);
    }
}

// Only odd factors up to 6(n-1) are needed. Their smallest divisors fit
// in 16 bits when composite. Primes are denoted by zero.
static void setup(Basis *b, U n, U w) {
    b->n = n;
    b->lanes = w;
    U bound = 6 * n;
    b->sieve = calloc(bound / 2 + 1, sizeof(Small));
    if (!b->sieve)
        abort();
    for (U i = 3; i * i <= bound; i += 2) {
        if (b->sieve[i / 2])
            continue;
        for (U k = i * i; k <= bound; k += 2 * i)
            if (!b->sieve[k / 2])
                b->sieve[k / 2] = (Small)i;
    }
    U lo = n, hi = n;
    b->levels = 0;
    while (hi > 1) {
        ExpPair *e = &b->power[b->levels++];
        lo /= 2;
        hi = (hi + 1) / 2;
        e->a = lo + (lo == 0);
        e->b = hi;
        mpz_inits(e->p, e->q, NULL);
    }
    b->deferred = (w >= 3 && n >= 32768) ? 4 : 0;
    atomic_init(&b->ready, b->deferred == 0);
    build_powers(b, b->deferred, b->levels);
}

static void destroy_basis(Basis *b) {
    for (U i = 0; i < b->levels; i++)
        mpz_clears(b->power[i].p, b->power[i].q, NULL);
    free(b->sieve);
}

static inline void insert(Prime *v, U *n, Prime p) {
    U i = (*n)++;
    while (i && v[i - 1] > p) {
        v[i] = v[i - 1];
        --i;
    }
    v[i] = p;
}

static inline void splitprime(const Small *s, Prime *v, U *n, Prime x) {
    while (x > 1) {
        Prime p = s[x >> 1];
        if (!p) {
            insert(v, n, x);
            return;
        }
        insert(v, n, p);
        x /= p;
    }
}

static void prod(mpz_ptr v, const U *p, size_t n) {
    if (n < 12) {
        mpz_set_ui(v, n ? p[0] : 1);
        for (size_t k = 1; k < n; k++)
            mpz_mul_ui(v, v, p[k]);
        return;
    }
    mpz_t r;
    mpz_init(r);
    prod(v, p, n / 2);
    prod(r, p + n / 2, n - n / 2);
    mpz_mul(v, v, r);
    mpz_clear(r);
}

static void striped(mpz_ptr out, mpz_srcptr a, mpz_srcptr b, U w);

// A root suffix can be negative. Factor and power multipliers are positive.
static void multiply_by(mpz_ptr x, mpz_srcptr b, U lanes) {
    if (lanes < 2) {
        mpz_mul(x, x, b);
        return;
    }
    int negative = mpz_sgn(x) < 0;
    if (negative)
        mpz_neg(x, x);
    striped(x, x, b, lanes);
    if (negative)
        mpz_neg(x, x);
}

static void use_factors(mpz_ptr t, Factors f, U lanes) {
    if (!f.n)
        return;
    U shifts = 0;
    while (shifts < f.n && f.v[shifts] == 2)
        shifts++;
    U inline_buf[64], *buf = (f.n <= 64 ? inline_buf : malloc(f.n * sizeof(U)));
    if (!buf)
        abort();
    size_t used = 0;
    U w = 1;
    for (size_t i = shifts; i < f.n; i++) {
        U temp;
        if (__builtin_mul_overflow(w, (U)f.v[i], &temp)) {
            buf[used++] = w;
            w = f.v[i];
        } else
            w = temp;
    }
    if (w != 1)
        buf[used++] = w;
    if (used < 4) {
        for (size_t i = 0; i < used; i++)
            mpz_mul_ui(t, t, buf[i]);
    } else {
        mpz_t a;
        mpz_init(a);
        prod(a, buf, used);
        multiply_by(t, a, lanes);
        mpz_clear(a);
    }
    if (shifts)
        mpz_mul_2exp(t, t, shifts);
    if (buf != inline_buf)
        free(buf);
}

static inline Prime *merge_sorted(Prime *dest, Factors a, Factors b) {
    Prime *start = dest;
    while (a.n && b.n) {
        if (*a.v <= *b.v) {
            *dest++ = *a.v++;
            a.n--;
        } else {
            *dest++ = *b.v++;
            b.n--;
        }
    }
    if (a.n)
        memcpy(dest, a.v, a.n * sizeof(Prime));
    if (b.n)
        memcpy(dest, b.v, b.n * sizeof(Prime));
    return start;
}

// Lists that live inside the temporary right child must move to the parent.
static inline Factors rebase(Factors x, Prime *old, Prime *dest) {
    if (x.v == old && old != dest) {
        memcpy(dest, old, x.n * sizeof(Prime));
        x.v = dest;
    }
    return x;
}

static inline Factors concatenate(Factors x, Factors y, Prime *old, Prime *dest) {
    if (!y.n)
        return rebase(x, old, dest);
    Prime *v = x.n + y.n <= 24 ? dest : malloc((x.n + y.n) * sizeof(Prime));
    if (!v)
        abort();
    if (v == x.v) {
        // Merge from high to low when the left endpoint stays in this frame.
        size_t i = x.n, j = y.n;
        while (j > 0) {
            if (i && v[i - 1] > y.v[j - 1]) {
                v[i + j - 1] = v[i - 1];
                i--;
            } else {
                v[i + j - 1] = y.v[j - 1];
                j--;
            }
        }
    } else {
        merge_sorted(v, x, y);
        if (x.v != old)
            free(x.v);
    }
    return (Factors){v, x.n + y.n};
}

// Multiply the existing sum by its edge weight. The left edge includes D^r.
typedef struct {
    mpz_ptr t;
    Factors f;
    mpz_srcptr pow;
    U shift, lanes;
} Label;

static void *apply_label(void *ptr) {
    Label *l = ptr;
    use_factors(l->t, l->f, l->lanes);
    if (l->pow) {
        multiply_by(l->t, l->pow, l->lanes);
        mpz_mul_2exp(l->t, l->t, l->shift);
    }
    return NULL;
}

static void wjoin(Piece *l, Piece *r, const Basis *z, U a, U m, U b, U depth, U workers) {
    Prime pp[128] = {2, 2, 2, 3}, qq[128], in[32];
    U pn = 4, qn = 0, n = 0;
    splitprime(z->sieve, pp, &pn, 6 * m - 5);
    splitprime(z->sieve, pp, &pn, 2 * m - 1);
    splitprime(z->sieve, pp, &pn, 6 * m - 1);
    U odd = m >> __builtin_ctzl(m);
    for (U j = 0; j < 3 * (U)__builtin_ctzl(m); j++)
        qq[qn++] = 2;
    splitprime(z->sieve, in, &n, odd);
    for (U j = 0; j < n; j++)
        for (int i = 0; i < 3; i++)
            qq[qn++] = in[j];
    size_t np = l->b.n + pn, nq = r->a.n + qn;
    Prime local[128], *buf = local;
    if (np + nq > 128) {
        buf = malloc((np + nq) * sizeof(Prime));
        if (!buf)
            abort();
    }
    Prime *v = merge_sorted(buf, l->b, (Factors){pp, pn});
    Prime *u = merge_sorted(buf + np, r->a, (Factors){qq, qn});
    if (r->a.v != r->first)
        free(r->a.v);
    if (l->b.v != l->last)
        free(l->b.v);
    size_t i = 0, j = 0, nv = 0, nu = 0;
    while (i < np && j < nq) {
        if (v[i] < u[j])
            v[nv++] = v[i++];
        else if (v[i] > u[j])
            u[nu++] = u[j++];
        else {
            i++;
            j++;
        }
    }
    while (i < np)
        v[nv++] = v[i++];
    while (j < nq)
        u[nu++] = u[j++];
    // The scale thread publishes the four largest levels after setup.
    if (depth < z->deferred)
        while (!atomic_load_explicit(&z->ready, memory_order_acquire))
            sched_yield();
    const ExpPair *ex = &z->power[depth];
    if ((b - m) != ex->a && (b - m) != ex->b)
        abort();
    Label left = {l->t,
                  {u, nu},
                  (b - m) == ex->a ? ex->p : ex->q,
                  18 * (b - m),
                  (depth == 1 && workers >= 3 && b - a > 150000) ? workers - 1 : 1};
    Label right = {r->t, {v, nv}, NULL, 0, 1};
    if (!depth && !workers && z->lanes >= 9 && b >= 200000)
        right.lanes = 4;
    if (!depth && !workers) {
        if (nu != 0 || a != 0 || b != z->n)
            abort();
        apply_label(&right);
        if (buf != local)
            free(buf);
        return;
    }
    int par = workers > 1 && b - a >= 4096;
    pthread_t th;
    if (par)
        spawn(&th, apply_label, &right);
    if (a)
        l->a = concatenate(l->a, left.f, l->first, l->first);
    l->b = b == z->n ? (Factors){0} : concatenate(r->b, right.f, r->last, l->last);
    apply_label(&left);
    if (par)
        join(th);
    else
        apply_label(&right);
    mpz_add(l->t, l->t, r->t);
    mpz_clear(r->t);
    if (buf != local)
        free(buf);
}

typedef struct {
    Piece *x;
    const Basis *z;
    U a, b, depth, w;
} Part;

static void *weighted(void *ptr) {
    Part c = *(Part *)ptr;
    Piece *x = c.x;
    if (c.b == c.a + 1) {
        x->a = x->b = (Factors){0};
        mpz_init_set_ui(x->t, 13591409 + 545140134 * c.a);
        if (c.a & 1)
            mpz_neg(x->t, x->t);
        return NULL;
    }
    U m = (c.a + c.b) / 2;
    Piece y;
    // Two leaves have no endpoint lists. For m < 2^21 we have u <= m^3 < 2^63,
    // v < 1728 m^3 < 2^74 and w(m) < 2^51. The second product fits in 128 bits.
    if (c.b - c.a == 2 && m < (1UL << 21)) {
        Prime top[64] = {2, 2, 2, 3}, bottom[64], temp[32];
        U nt = 4, nb = 0, ns = 0;
        splitprime(c.z->sieve, top, &nt, 6 * m - 5);
        splitprime(c.z->sieve, top, &nt, 2 * m - 1);
        splitprime(c.z->sieve, top, &nt, 6 * m - 1);
        U shift = __builtin_ctzl(m);
        for (U j = 0; j < 3 * shift; j++)
            bottom[nb++] = 2;
        splitprime(c.z->sieve, temp, &ns, m >> shift);
        for (U j = 0; j < ns; j++)
            for (int k = 0; k < 3; k++)
                bottom[nb++] = temp[j];
        U nt2 = 0, nb2 = 0, i = 0, j = 0, u = 1;
        __uint128_t v = 1;
        while (i < nt || j < nb) {
            if (j == nb || (i < nt && top[i] < bottom[j])) {
                v *= top[i];
                top[nt2++] = top[i++];
            } else if (i == nt || top[i] > bottom[j]) {
                u *= bottom[j];
                bottom[nb2++] = bottom[j++];
            } else {
                i++;
                j++;
            }
        }
        x->a = x->b = (Factors){0};
        if (c.a)
            x->a = concatenate(x->a, (Factors){bottom, nb2}, x->first, x->first);
        if (c.b != c.z->n)
            x->b = concatenate(x->b, (Factors){top, nt2}, x->last, x->last);
        U term = 13591409 + 545140134 * c.a;
        mpz_init2(x->t, 192);
        mpz_set_ui(x->t, term);
        mpz_mul_ui(x->t, x->t, u);
        mpz_mul_ui(x->t, x->t, 262537412640768000UL);
        __uint128_t rhs = v * (term + 545140134);
        mp_limb_t limbs[2] = {(mp_limb_t)rhs, (mp_limb_t)(rhs >> 64)};
        mpz_t next;
        mpz_roinit_n(next, limbs, 1 + (limbs[1] != 0));
        mpz_sub(x->t, x->t, next);
        if (c.a & 1)
            mpz_neg(x->t, x->t);
        return NULL;
    }
    int par = c.w > 1 && c.b - c.a >= 1024;
    Part l = {x, c.z, c.a, m, c.depth + 1, par ? (c.w + 1) / 2 : 1};
    Part r = {&y, c.z, m, c.b, c.depth + 1, par ? c.w / 2 : 1};
    pthread_t th;
    if (par)
        spawn(&th, weighted, &r);
    weighted(&l);
    if (par)
        join(th);
    else
        weighted(&r);
    wjoin(x, &y, c.z, c.a, m, c.b, c.depth, c.w);
    return NULL;
}

#if !defined(PORTABLE) && (defined(__GNUC__) || defined(__clang__))
#define WRAP
// Test the optional GMP 6.3.0 backend at startup. Resolve the private
// functions dynamically on macOS so missing exports cannot break linking.
#if defined(__APPLE__) || defined(LOOKUP_GMP)
#include <dlfcn.h>
typedef mp_size_t (*NextSize)(mp_size_t);
typedef void (*WrapProduct)(mp_ptr, mp_size_t, mp_srcptr, mp_size_t, mp_srcptr, mp_size_t, mp_ptr);
static NextSize wrap_size;
static WrapProduct wrap_product;
#else
extern __attribute__((weak)) mp_size_t __gmpn_mulmod_bnm1_next_size(mp_size_t);
extern __attribute__((weak)) void __gmpn_mulmod_bnm1(mp_ptr, mp_size_t, mp_srcptr, mp_size_t,
                                                     mp_srcptr, mp_size_t, mp_ptr);
#define wrap_size __gmpn_mulmod_bnm1_next_size
#define wrap_product __gmpn_mulmod_bnm1
#endif
#endif
static int use_wrapped_products;
// Set once per run before starting any workers. Compact mode uses the
// original finish and conversion strategy with the same new summation tree.
static int compact;

static U cycle(mpz_ptr r, mpz_srcptr a, mpz_srcptr b, U hint) {
#ifdef WRAP
    if (!use_wrapped_products || hint < 32000 || mpz_sgn(a) <= 0 || mpz_sgn(b) <= 0)
        return 0;
    if (mpz_size(a) < mpz_size(b)) {
        mpz_srcptr t = a;
        a = b;
        b = t;
    }
    U la = mpz_size(a), lb = mpz_size(b);
    U n = wrap_size((hint + 63) / 64);
    if (n > la + lb || n < la || n * 64 < hint)
        return 0;
    mp_ptr temp = malloc((2 * n + 32) * sizeof(mp_limb_t));
    if (!temp)
        abort();
    mp_ptr out = mpz_limbs_write(r, n);
    wrap_product(out, n, mpz_limbs_read(a), la, mpz_limbs_read(b), lb, temp);
    free(temp);
    U m = n;
    while (m && !out[m - 1])
        m--;
    mpz_limbs_finish(r, m);
    return n * 64;
#else
    (void)r;
    (void)a;
    (void)b;
    (void)hint;
    return 0;
#endif
}

// Exact a*2^k - b*c, caller guarantees the answer is in [0,2^(limit-1)).
static void diffproduct(mpz_ptr out, mpz_srcptr a, U k, mpz_srcptr b, mpz_srcptr c, U limit) {
    mpz_t t, r;
    mpz_inits(t, r, NULL);
    U h = cycle(t, b, c, limit);
    mpz_mul_2exp(r, a, k);
    if (h) {
        mpz_fdiv_q_2exp(out, r, h);
        mpz_fdiv_r_2exp(r, r, h);
        mpz_add(r, r, out);
        mpz_sub(out, r, t);
        if (mpz_sgn(out) < 0) {
            mpz_set_ui(r, 0);
            mpz_setbit(r, h);
            mpz_sub_ui(r, r, 1);
            mpz_add(out, out, r);
        } else if (bits(out) >= limit) {
            mpz_set_ui(r, 0);
            mpz_setbit(r, h);
            mpz_sub_ui(r, r, 1);
            mpz_sub(out, out, r);
        }
    } else {
        mpz_submul(r, b, c);
        mpz_swap(out, r);
    }
    if (mpz_sgn(out) < 0 || bits(out) >= limit)
        abort();
    mpz_clears(t, r, NULL);
}

// Exact bits [s,n) of x * 5^a. Cyclic wrap is allowed to affect only bits below s.
// If the wrapped low window doesn't certify this, redo the ordinary product.
static void window(mpz_ptr x, mpz_srcptr five, U n, U s) {
    mpz_t r;
    mpz_init(r);
    U h = s > 64 && bits(five) <= s + 1 ? cycle(r, x, five, n + 48) : 0;
    if (h && mpz_scan1(r, s - 40) < s)
        mpz_swap(x, r);
    else
        mpz_mul(x, x, five);
    mpz_fdiv_r_2exp(x, x, n);
    mpz_fdiv_q_2exp(x, x, s);
    mpz_clear(r);
}

static int probe_products(void) {
#ifdef WRAP
#if defined(__APPLE__) || defined(LOOKUP_GMP)
    wrap_size = (NextSize)dlsym(RTLD_DEFAULT, "__gmpn_mulmod_bnm1_next_size");
    wrap_product = (WrapProduct)dlsym(RTLD_DEFAULT, "__gmpn_mulmod_bnm1");
#endif
    if (!wrap_product || !wrap_size || strcmp(gmp_version, "6.3.0"))
        return 0;
    use_wrapped_products = 1;
    mpz_t a, b, c, d, x, e;
    mpz_inits(a, b, c, d, x, e, NULL);
    gmp_randstate_t g;
    gmp_randinit_default(g);
    U hits = 0;
    for (U i = 0; i < 16; i++) {
        U n = 32000 + (1UL << (i / 2 + 10)) + 123 * i;
        mpz_urandomb(a, g, n);
        mpz_urandomb(b, g, i % 2 ? n / 2 : n - 3);
        mpz_mul(c, a, b);
        U nb = cycle(d, a, b, n + 64);
        if (nb) {
            hits++;
            mpz_set_ui(x, 0);
            mpz_setbit(x, nb);
            mpz_sub_ui(x, x, 1);
            mpz_sub(d, d, c);
            mpz_mod(e, d, x);
            if (mpz_sgn(e)) {
                hits = 0;
                break;
            }
        }
    }
    mpz_clears(a, b, c, d, x, e, NULL);
    gmp_randclear(g);

    return hits >= 12;
#else
    return 0;
#endif
}

// Return a lower dyadic approximation to the reciprocal or 1/sqrt(10005).
// At k bits the errors are bounded by 6 and 2 ulps respectively.
static void refine(mpz_t x, mpz_srcptr den, U u, U target, int root, U seed) {
    U levels[64], n = 0;
    for (U k = target; k > (seed ? seed : 32);) {
        levels[n++] = k;
        k = prior(k);
        if (k < 32)
            k = 32;
    }
    mpz_t t, m;
    mpz_inits(t, m, NULL);
    U k = seed ? seed : 32;
    if (seed) {
        if (!n || prior(levels[n - 1]) != seed)
            abort();
    } else if (root)
        mpz_set_ui(x, 42938939UL);
    else {
        mpz_cdiv_q_2exp(t, den, u - 32);
        U a = mpz_get_ui(t), z = 1UL << 32;
        // Six refinements on a 32-bit grid. Products need up to 98 bits.
        for (int i = 0; i < 6; i++)
            z = (U)(((__uint128_t)z * (((__uint128_t)2 << 64) - (__uint128_t)a * z)) >> 64);
        mpz_set_ui(x, z);
    }
    while (n) {
        U next = levels[--n];
        if (root) {
            // X/2^k underestimates 1/sqrt(10005) by at most two ulps.
            // Hence 0 <= 2^(2k) - 10005 X^2 < 401 * 2^k.
            mpz_mul_ui(t, x, 10005);
            mpz_set_ui(m, 1);
            diffproduct(t, m, 2 * k, t, x, k + 11);
            mpz_mul(t, x, t);
            mpz_fdiv_q_2exp(t, t, 3 * k + 1 - next);
            mpz_mul_2exp(x, x, next - k);
            mpz_add(x, x, t);
        } else {
            if (u >= next)
                mpz_cdiv_q_2exp(t, den, u - next);
            else
                mpz_mul_2exp(t, den, next - u);
            mpz_set_ui(m, 1);
            diffproduct(t, m, k + next, t, x, next + 5);
            striped(t, x, t, seed ? 4 : 1);
            mpz_fdiv_q_2exp(t, t, 2 * k);
            mpz_mul_2exp(x, x, next - k);
            mpz_add(x, x, t);
        }
        k = next;
    }
    mpz_clears(t, m, NULL);
}

static void reciprocal(mpz_t x, mpz_srcptr den, U u, U target, int root) {
    refine(x, den, u, target, root, 0);
}

typedef struct {
    mpz_ptr x;
    mpz_srcptr y, z;
    U off;
} Slice;

static void *slice(void *arg) {
    Slice *j = arg;
    mpz_mul(j->x, j->y, j->z);
    return NULL;
}

// Multiply m by n limb blocks. A nonzero limit requests only the low bits
// through the limb containing limit-1. Only the caller applies the final mask.
static void cells(mpz_ptr out, mpz_srcptr a, mpz_srcptr b, U m, U n, U s, U q, U limit) {
    if (m > 5 || n > 3 || !m || !n || (m - 1) * s >= mpz_size(a) || (n - 1) * q >= mpz_size(b))
        abort();
    mpz_t u[5], v[3], t[9];
    Slice jobs[9];
    pthread_t threads[9];
    U size = 0;
    for (U i = 0; i < m; i++)
        mpz_roinit_n(u[i], mpz_limbs_read(a) + i * s, i == m - 1 ? mpz_size(a) - i * s : s);
    for (U i = 0; i < n; i++)
        mpz_roinit_n(v[i], mpz_limbs_read(b) + i * q, i == n - 1 ? mpz_size(b) - i * q : q);
    for (U i = 0; i < m; i++)
        for (U l = 0; l < n; l++) {
            if (limit && 64 * (i * s + l * q) >= limit)
                continue;
            if (size >= 9)
                abort();
            U k = size++;
            mpz_init(t[k]);
            jobs[k] = (Slice){t[k], u[i], v[l], 64 * (i * s + l * q)};
            if (k)
                spawn(&threads[k], slice, jobs + k);
        }
    slice(jobs);
    for (U k = 1; k < size; k++)
        join(threads[k]);
    // All read-only input views have expired. Accumulate at limb offsets
    // so each cell is read once without padding it by a long string of zeros.
    size_t len = limit ? (limit + 63) / 64 : mpz_size(a) + mpz_size(b);
    mp_ptr dst = mpz_limbs_write(out, len);
    memset(dst, 0, len * sizeof(*dst));
    for (U k = 0; k < size; k++) {
        size_t off = jobs[k].off / 64, count = mpz_size(t[k]);
        if (count > len - off) {
            if (!limit)
                abort();
            count = len - off;
        }
        if (count && mpn_add(dst + off, dst + off, len - off, mpz_limbs_read(t[k]), count) &&
            !limit)
            abort();
        mpz_clear(t[k]);
    }
    while (len && !dst[len - 1])
        len--;
    mpz_limbs_finish(out, len);
}

// Segmented product on a short critical path. Split both operands into
// a strip of cells and reduce each shifted result exactly.
static void striped(mpz_ptr out, mpz_srcptr a, mpz_srcptr b, U w) {
    if (w < 2 || bits(a) < 400000 || bits(b) < 400000) {
        mpz_mul(out, a, b);
        return;
    }
    if (bits(b) > bits(a)) {
        mpz_srcptr tmp = a;
        a = b;
        b = tmp;
    }
    U m = (bits(a) + bits(b) / 2) / bits(b);
    if (m < 2)
        m = 2;
    if (m > w)
        m = w;
    if (m > 4)
        m = 4;
    if (w == 3 && m == 2 && bits(a) > bits(b) * 5 / 4)
        m = 3;
    U n = (w >= m * 2 && bits(b) > 1200000) ? 2 : 1;
    if (!compact && w >= 8 && bits(b) >= 4000000) {
        if (bits(a) > bits(b) * 3 / 2) {
            m = 4;
            n = 2;
        } else if (w >= 9) {
            m = 3;
            n = 3;
        }
    }
    cells(out, a, b, m, n, (mpz_size(a) + m - 1) / m, (mpz_size(b) + n - 1) / n, 0);
}

// For the largest right decimal block, only low limbs survive the mask.
// Split x into up to five pieces and 5^a into two. The last diagonal
// begins beyond bit n and contributes zero modulo 2^n.
static void low_window(mpz_ptr x, mpz_srcptr five, U n, U shift) {
    U q = (mpz_size(five) + 1) / 2;
    U m = (mpz_size(x) + q - 1) / q;
    if (m > 5 || m < 2 || 5 * q * 64 < n) {
        window(x, five, n, shift);
        return;
    }
    cells(x, x, five, m, 2, q, q, n);
    mpz_fdiv_r_2exp(x, x, n);
    mpz_fdiv_q_2exp(x, x, shift);
}

// For the right child take the fractional part after multiplying by
// 10^a. The factor 2^a is just a shift. The upper bound on rounding
// uncertainty in child units is 2e+1 if the parent bound is e, starting
// at e=40. Each leaf rejects a possible carry across its output boundary.
static void *fast_convert(void *ptr) {
    Radix c = *(Radix *)ptr;
    U d = c.d, w = c.w;
    if (d <= LEAF) {
        basecase(c.x, d, c.s);
        return NULL;
    }
    U a = d / 2, b = d - a, p = prec(d), j = (a != c.p->l[0]);
    if (a != c.p->l[j])
        abort();
    mpz_t left;
    mpz_init(left);
    mpz_fdiv_q_2exp(left, c.x, p - prec(a));
    int par = w > 1 && d >= 16384;
    Radix l = {left, a, par ? w / 2 : 1, c.s, c.p + 1};
    Radix r = {c.x, b, par ? w - w / 2 : 1, c.s + a, c.p + 1};
    pthread_t th;
    int low = (!compact && w >= 9 && d >= 4000000);
    if (par && !low)
        spawn(&th, fast_convert, &l);
    mpz_fdiv_r_2exp(c.x, c.x, p - a);
    if (low) {
        low_window(c.x, c.p->pow[j], p - a, p - a - prec(b));
        spawn(&th, fast_convert, &l);
    } else
        window(c.x, c.p->pow[j], p - a, p - a - prec(b));
    if (!par)
        fast_convert(&l);
    fast_convert(&r);
    if (par)
        join(th);
    return NULL;
}

typedef struct {
    U n, h, d, depth, cut;
    mpz_t num, odd, root;
    Powers table[64];
    mpz_t guess, inv;
    Basis *basis;
} Job;

static void *prepare_scale(void *arg) {
    Job *j = arg;
    Basis *z = j->basis;
    if (z->deferred) {
        build_powers(z, 0, z->deferred);
        atomic_store_explicit(&z->ready, 1, memory_order_release);
    }
    j->depth = prepare(j->table, j->d);
    reciprocal(j->root, NULL, 0, j->h + 48, 1);
    // n is odd. The table already stores odd(D)^((n-1)/2).
    mpz_mul(j->odd, z->power[0].p, z->power[0].p);
    U twos = 18 * (j->n - 1);
    j->cut = bits(j->odd) + twos - j->h;
    if (j->cut > twos) {
        mpz_fdiv_q_2exp(j->odd, j->odd, j->cut - twos);
        twos = j->cut;
    }
    striped(j->num, j->odd, j->root, z->lanes >= 12 ? 4 : z->lanes >= 10 ? 2 : 1);
    mpz_mul_ui(j->num, j->num, 426880UL * 10005UL);
    mpz_fdiv_q_2exp(j->num, j->num, j->h + 48 - (twos - j->cut));
    mpz_clears(j->root, j->odd, NULL);
    return NULL;
}

static char *render(Job *j, mpz_t x, U w) {
    U d = j->d;
    char *s = malloc(d + 2);
    if (!s)
        abort();
    s[0] = '3';
    s[d + 1] = 0;
    Radix c = {x, d, w, s + 1, j->table};
    fast_convert(&c);
    for (U i = 0; i < j->depth; i++)
        mpz_clears(j->table[i].pow[0], j->table[i].pow[1], NULL);
    return s;
}

// Forecast the first Newton steps as soon as the first quarter is available.
// Dropping low bits from factors can change a prediction, but never the answer.
// The half-tree and the final denominator must both validate their prefixes.
typedef struct {
    mpz_t approx, inverse;
    const Basis *z;
    U k;
    pthread_t thread;
} Forecast;

static void top_bits(mpz_ptr out, mpz_srcptr x, U k) {
    U s = bits(x);
    mpz_fdiv_q_2exp(out, x, s > k ? s - k : 0);
}

static void *forecast(void *ptr) {
    Forecast *f = ptr;
    U k = f->k, guard = k + 80;
    const ExpPair *table = f->z->power;
    U m = f->z->n / 2;
    mpz_t a, b;
    mpz_inits(a, b, NULL);
    top_bits(a, table[0].q, guard);
    top_bits(b, (m - m / 2) == table[1].a ? table[1].p : table[1].q, guard);
    mpz_mul(a, a, b);
    top_bits(a, a, guard);
    mpz_mul(f->approx, f->approx, a);
    mpz_clears(a, b, NULL);
    mpz_cdiv_q_2exp(f->approx, f->approx, bits(f->approx) - k);
    if (bits(f->approx) == k)
        reciprocal(f->inverse, f->approx, k, k, 0);
    return NULL;
}

// The exact top left label is D^r. Compute its leading bits and start the
// reciprocal while the right subtree runs, then validate against the full sum.
typedef struct {
    mpz_ptr t;
    mpz_srcptr pow;
    U places, lanes;
    Job *j;
    Forecast *f;
} Lead;

static void *ahead(void *arg) {
    Lead *c = arg;
    striped(c->t, c->t, c->pow, c->lanes);
    U k = (c->j->h + 1) / 2 + 8;
    mpz_cdiv_q_2exp(c->j->guess, c->t, bits(c->t) - k);
    U seed = 0;
    if (c->f) {
        Forecast *f = c->f;
        join(f->thread);
        mpz_t check;
        mpz_init(check);
        mpz_cdiv_q_2exp(check, c->j->guess, k - f->k);
        if (bits(c->j->guess) == k && mpz_sgn(f->inverse) && mpz_cmp(check, f->approx) == 0) {
            seed = f->k;
            mpz_swap(c->j->inv, f->inverse);
        }
        mpz_clears(check, f->approx, f->inverse, NULL);
    }
    if (bits(c->j->guess) == k)
        refine(c->j->inv, c->j->guess, k, k, 0, seed);
    mpz_mul_2exp(c->t, c->t, c->places * 18);
    return NULL;
}

static void early_tree(Piece *p, Basis *z, U workers, Job *j) {
    U m = z->n / 2;
    Piece y;
    Part left = {p, z, 0, m, 1, (workers + 1) / 2}, right = {&y, z, m, z->n, 1, workers / 2};
    pthread_t th, seq;
    spawn(&th, weighted, &right);
    Forecast f;
    int predict = workers >= 8 && j->d >= 500000;
    if (predict) {
        Piece q;
        U a = m / 2;
        Part first = {p, z, 0, a, 2, (left.w + 1) / 2}, second = {&q, z, a, m, 2, left.w / 2};
        pthread_t side;
        spawn(&side, weighted, &second);
        weighted(&first);
        f.z = z;
        f.k = prior((j->h + 1) / 2 + 8);
        mpz_inits(f.approx, f.inverse, NULL);
        top_bits(f.approx, p->t, f.k + 80);
        spawn(&f.thread, forecast, &f);
        join(side);
        wjoin(p, &q, z, 0, a, m, 1, left.w - 1);
    } else
        weighted(&left);
    ExpPair *ep = z->power;
    Lead lead = {p->t,     z->n - m == ep->a ? ep->p : ep->q,
                 z->n - m, workers >= 8 && !predict ? 4 : workers >= 4 ? 2 : 1,
                 j,        predict ? &f : NULL};
    spawn(&seq, ahead, &lead);
    join(th);
    wjoin(p, &y, z, 0, m, z->n, 0, 0);
    join(seq);
    mpz_add(p->t, p->t, y.t);
    mpz_clear(y.t);
}

// Truncate T and Q together to retain h bits of Q. The series including
// the omitted terms lies between (t-1)/(q+1) and (t+2)/q. Form a lower
// approximation using the latter bound. The half-precision inverse handles
// the high half of the quotient, then one exact residual supplies the rest.
static void quotient(mpz_t x, mpz_t t, Job *j, U w) {
    U h = j->h;
    mpz_fdiv_q_2exp(t, t, j->cut);
    mpz_add_ui(t, t, 2);
    U k = (h + 1) / 2 + 8, u = bits(t);
    if (u < h + 18 || mpz_sgn(t) <= 0)
        abort();
    mpz_t inv, err;
    mpz_inits(inv, err, NULL);
    mpz_cdiv_q_2exp(err, t, u - k);
    // An early prefix is usable only if upward rounding the completed
    // denominator to k bits yields the very same input to Newton's method.
    if (mpz_sgn(j->inv) && !mpz_cmp(err, j->guess)) {
        mpz_swap(inv, j->inv);
    } else
        reciprocal(inv, t, u, k, 0);
    mpz_clears(j->inv, j->guess, NULL);
    mpz_fdiv_q_2exp(x, j->num, u - k);
    striped(x, x, inv, w);
    mpz_fdiv_q_2exp(x, x, k);
    if (!compact && w >= 8 && h >= 8000000) {
        mpz_t full;
        mpz_init(full);
        striped(full, t, x, w);
        mpz_mul_2exp(err, j->num, k);
        mpz_sub(err, err, full);
        mpz_clear(full);
        if (bits(err) >= u + 7)
            abort();
    } else
        diffproduct(err, j->num, k, t, x, u + 7);
    mpz_clear(t);
    mpz_clear(j->num);
    if (mpz_sgn(err) < 0)
        abort();
    mpz_fdiv_q_2exp(err, err, u + k - h);
    striped(err, err, inv, w);
    mpz_fdiv_q_2exp(err, err, k);
    mpz_mul_2exp(x, x, h - k);
    mpz_add(x, x, err);
    mpz_clears(inv, err, NULL);
    if (bits(x) != h + 2 || !mpz_tstbit(x, h))
        abort();
    mpz_fdiv_r_2exp(x, x, h);
}

// Each coefficient ratio after division by D is below 2^-47. Allow 96
// guard bits for the series in addition to the 96 reserved for conversion.
static char *compute_pi(U d, U w, Stats *st) {
    double start = now();
    Job j = {.n = 1 + (prec(d) + 96 + 46) / 47, .h = prec(d), .d = d};
    mpz_inits(j.odd, j.root, j.num, j.inv, j.guess, NULL);
    // One extra term when necessary makes the scale an exact square.
    j.n |= 1UL;
    Basis z;
    setup(&z, j.n, w);
    j.basis = &z;
    pthread_t th;
    if (w > 1)
        spawn(&th, prepare_scale, &j);
    Piece p;
    Part job = {&p, &z, 0, j.n, 0, w > 1 ? w - 1 : 1};
    // Keep the scale calculation concurrent with the series. With twelve
    // workers the last multiplication of the scale can use four workers.
    U scale_workers = w >= 12 ? 4 : w >= 10 ? 2 : 1;
    if (w >= 3)
        early_tree(&p, &z, w - scale_workers, &j);
    else
        weighted(&job);
    if (w > 1)
        join(th);
    else
        prepare_scale(&j);
    destroy_basis(&z);
    double splitend = now();
    mpz_t x;
    mpz_init(x);
    quotient(x, p.t, &j, w);
    double finishend = now();
    char *s = render(&j, x, w);
    double end = now();
    st->series = splitend - start;
    st->cert = finishend - splitend;
    st->ascii = end - finishend;
    st->total = end - start;
    return s;
}

static U default_workers(void) {
    long count_all = sysconf(_SC_NPROCESSORS_ONLN);
    // Allow one additional worker for the scale calculation on hybrid CPUs.
    // The OS schedules these threads without explicit affinity.
#ifdef __APPLE__
    int count = 0;
    size_t size = sizeof(count);
    if (sysctlbyname("hw.perflevel0.physicalcpu", &count, &size, NULL, 0) == 0 && count > 0)
        return count >= 32 ? 32 : (U)count + (count_all > count);
#endif

    return count_all <= 0 ? 1 : count_all > 9 ? 9 : (U)count_all;
}

static int compare_times(const void *x, const void *y) {
    double a = *(const double *)x, b = *(const double *)y;
    return (a > b) - (a < b);
}

// FNV-1a is a regression check over the leading 3 and every decimal place.
// At 1M and 18M the references were independently checked with Ramanujan's
// 1103 series. Other lengths use the first run for a consistency check.
static uint64_t checksum(const char *s, U len) {
    uint64_t v = UINT64_C(14695981039346656037);
    for (U i = 0; i < len; i++)
        v = (v ^ (unsigned char)s[i]) * UINT64_C(1099511628211);
    return v;
}

typedef struct {
    U workers;
    int compact;
    double seconds[3];
} Plan;

// Rotate test order. Pilot samples are never included in the reported median.
static U tune_18m(void) {
    long cpu = sysconf(_SC_NPROCESSORS_ONLN);
    U top = cpu < 1 ? default_workers() : cpu > 12 ? 12 : (U)cpu;
    U w = top > 9 ? 9 : top;
    Plan plans[] = {{w, 0, {0}}, {w, 1, {0}}, {top, 0, {0}}, {top, 1, {0}}};
    U count = w == top ? 2 : 4, best = 0;
    printf("Testing %lu plans at 18M places, three pilot runs each.\n", count);
    fflush(stdout);
    for (U r = 0; r < 3; r++) {
        for (U i = 0; i < count; i++) {
            Plan *p = &plans[(i + r) % count];
            compact = p->compact;
            Stats st;
            char *digits = compute_pi(18000000, p->workers, &st);
            if (checksum(digits, 18000001) != UINT64_C(0xc7aca0815a7dd402)) {
                fprintf(stderr, "Pilot failed the output check.\n");
                exit(2);
            }
            free(digits);
            p->seconds[r] = st.total;
            printf("pilot %lu   %2lu workers   %-7s   %.3f ms\n", r + 1, p->workers,
                   compact ? "compact" : "wide", 1000 * st.total);
            fflush(stdout);
        }
    }
    for (U i = 0; i < count; i++) {
        qsort(plans[i].seconds, 3, sizeof(double), compare_times);
        if (plans[i].seconds[1] < plans[best].seconds[1])
            best = i;
    }
    compact = plans[best].compact;
    printf("Selected plan. Re-run with PI_COMPACT=%d ./pi_fast 18000000 %lu 9\n", compact,
           plans[best].workers);
    return plans[best].workers;
}

int main(int argc, char **argv) {
    int tune = argc > 1 && !strcmp(argv[1], "--tune");
    if (argc > 5 || (tune && argc != 2) || (argc > 1 && !strcmp(argv[1], "--help"))) {
        puts("Usage: ./pi_fast [places [workers [trials [new-file]]]] or ./pi_fast --tune");
        return (argc > 5 || (tune && argc != 2));
    }
    U places = argc > 1 && !tune ? number(argv[1], 1000000000) : 18000000;
    U workers = argc > 2 ? number(argv[2], 32) : default_workers();
    U trials = argc > 3 ? number(argv[3], 101) : 9;
    U passes = 0;
    double samples[101];
    uint64_t expected = 0;

    use_wrapped_products = probe_products();
    const char *flag = getenv("PI_COMPACT");
    compact = flag && !strcmp(flag, "1");
    if (tune)
        workers = tune_18m();
#ifdef __APPLE__
    char chip[128] = {0};
    size_t bytes = sizeof(chip);
    if (!sysctlbyname("machdep.cpu.brand_string", chip, &bytes, NULL, 0))
        printf("%s | ", chip);
#endif
    printf("%lu decimal places | %lu workers | GMP %s | %s products\n", places, workers,
           gmp_version, use_wrapped_products ? "wrapped" : "standard");
    printf("%s finish. Times in milliseconds, including decimal conversion.\n",
           compact ? "Compact" : "Wide");
    puts("run   series+prep     finish    decimal       total    full-output FNV-1a");
    fflush(stdout);
    for (U trial = 0; trial < trials; trial++) {
        Stats st;
        char *s = compute_pi(places, workers, &st);
        uint64_t sum = checksum(s, places + 1);
        if (!trial)
            expected = places == 1000000    ? UINT64_C(0x6e3b88b8372318f8)
                       : places == 18000000 ? UINT64_C(0xc7aca0815a7dd402)
                                            : sum;
        if (sum != expected || strlen(s) != places + 1 || *s != '3') {
            fprintf(stderr, "Output check failed at trial %lu.\n", trial + 1);
            free(s);
            return 2;
        }
        samples[trial] = st.total;
        passes += st.total < 1.0;

        printf("%3lu    %9.3f  %9.3f  %9.3f  %10.3f    %016" PRIx64 "\n", trial + 1,
               1000 * st.series, 1000 * st.cert, 1000 * st.ascii, 1000 * st.total, sum);
        fflush(stdout);
        if (trial + 1 == trials) {
            printf("Last digits  %s\n", s + (places > 11 ? places - 11 : 0));
            if (argc == 5) {
                FILE *fp = fopen(argv[4], "wbx");
                if (!fp) {
                    perror(argv[4]);
                    free(s);
                    return 3;
                }
                size_t written = fwrite(s, 1, places + 1, fp);
                if (fclose(fp) != 0 || written != places + 1) {
                    fprintf(stderr, "Incomplete output file.\n");
                    free(s);
                    return 3;
                }
            }
        }
        free(s);
    }
    qsort(samples, trials, sizeof(double), compare_times);
    double median = (samples[(trials - 1) / 2] + samples[trials / 2]) / 2;
    if (places == 1000000 || places == 18000000)
        puts("Verified against the reference checksum for every trial.");
    printf("%lu decimal places | median %.3f ms | best %.3f ms | %lu fresh runs\n", places,
           1000 * median, 1000 * samples[0], trials);
    printf("Under one second: %lu/%lu trials. Median %s one second by %.3f ms.\n", passes, trials,
           median < 1.0 ? "below" : "at or above",
           1000 * (median < 1.0 ? 1.0 - median : median - 1.0));
    return 0;
}
