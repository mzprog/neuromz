/* test_long_gen.c — a long generation, timed, for decoder/long_generation (the CPU) and gpu/long_generation: the
 * decoder that generates, its options, and the timing of its steps. */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "test.h"

static const char long_text[] = "the cat sat on the mat. a bat ate a rat, and the dog ran far.\n";

nmz_net *test_long_decoder(void) {
    nmz_net *net = NULL;
    nmz_layer *a[2], *f[2];
    nmz_vocab *v = NULL;
    uint32_t *cp = NULL;
    size_t n = 0, bad = 0;
    int blk, i, j, ok;
    int64_t shape[1] = {NMZ_ANY_LENGTH};
    nmz_rng r;
    if (nmz_utf8_decode(long_text, sizeof long_text - 1, &cp, &n, &bad) != NMZ_OK) return NULL;
    ok = nmz_vocab_build(&v, cp, n) == NMZ_OK && nmz_net_create(&net, 1, shape, 41) == NMZ_OK;
    free(cp);
    ok = ok && nmz_net_add(net, nmz_layer_embedding(v->size, 192, NMZ_INIT_AUTO)) == NMZ_OK;
    for (blk = 0; ok && blk < 4; blk++) {
        a[0] = nmz_layer_rmsnorm(1e-5);
        a[1] = nmz_layer_rope_attention(6, 2, 32, 10000.0, 1024, 0);
        f[0] = nmz_layer_rmsnorm(1e-5);
        f[1] = nmz_layer_glu_ffn(512, 0);
        ok = nmz_net_add(net, nmz_layer_residual(2, a)) == NMZ_OK && nmz_net_add(net, nmz_layer_residual(2, f)) == NMZ_OK;
    }
    ok = ok && nmz_net_add(net, nmz_layer_rmsnorm(1e-5)) == NMZ_OK &&
         nmz_net_add(net, nmz_layer_tied_output_nobias(v->size)) == NMZ_OK &&
         nmz_net_add(net, nmz_layer_activation(NMZ_ACT_SOFTMAX, 0)) == NMZ_OK &&
         nmz_net_set_loss(net, NMZ_LOSS_CROSS_ENTROPY) == NMZ_OK && nmz_net_build(net) == NMZ_OK &&
         nmz_net_set_vocab(net, v) == NMZ_OK;
    nmz_vocab_free(v);
    if (!ok) {
        nmz_net_free(net);
        return NULL;
    }
    nmz_rng_seed(&r, 42, 0);
    for (i = 0; i < nmz_net_layer_count(net); i++) { /* every weight moved at random by up to ±0.3 */
        nmz_layer *l = nmz_net_layer(net, i);
        for (j = 0; j < nmz_layer_param_count(l); j++) {
            nmz_tensor *w = nmz_layer_param_value(l, j);
            int64_t e;
            for (e = 0; e < w->size; e++) w->data[e] += (float)(0.3 * (2.0 * nmz_rng_uniform(&r) - 1.0));
        }
    }
    return net;
}

nmz_gen_opts test_long_opts(int64_t length) {
    nmz_gen_opts g = nmz_gen_defaults();
    g.prime = "the cat ";
    g.length = length;
    g.top_k = 1;
    g.stop_at_end = 0;
    return g;
}

nmz_gen_opts test_prompt_opts(void) {
    nmz_gen_opts g = test_long_opts(TEST_PROMPT_GEN);
    char *p = malloc(TEST_PROMPT_LEN + 1);
    const size_t n = sizeof long_text - 1;
    int i;
    if (p) {
        for (i = 0; i < TEST_PROMPT_LEN; i++) p[i] = long_text[(size_t)i % n];
        p[TEST_PROMPT_LEN] = '\0';
    }
    g.prime = p;
    return g;
}

/* the time of each streamed token (a character of this vocabulary: one piece each) */
typedef struct tok_clock {
    double *t;
    int64_t n, cap;
} tok_clock;

static double now_s(void) {
    struct timespec ts;
    timespec_get(&ts, TIME_UTC);
    return (double)ts.tv_sec + ts.tv_nsec * 1e-9;
}

static int tick(void *user, const char *text, size_t n) {
    tok_clock *c = user;
    (void)text, (void)n;
    if (c->n < c->cap) c->t[c->n++] = now_s();
    return 0;
}

/* the shortest time of a token over tokens [from, from + n): what the code costs there, since whatever else the
 * machine does only adds time */
static double least_step(const tok_clock *c, int64_t from, int64_t n) {
    double least = HUGE_VAL;
    int64_t i;
    for (i = 0; i < n; i++) {
        const double d = c->t[from + i + 1] - c->t[from + i];
        if (d < least) least = d;
    }
    return least;
}

double test_long_timing(nmz_net *net, int64_t length, double limit, char **text, double *start, double *end,
                        int *runs) {
    nmz_gen_opts g = test_long_opts(length);
    tok_clock clk;
    double ratio = HUGE_VAL;
    int run;
    *text = NULL;
    *runs = 0;
    clk.t = malloc((size_t)length * sizeof *clk.t);
    CHECK(clk.t != NULL);
    if (!clk.t) return ratio;
    clk.cap = length;
    g.on_text = tick;
    g.user = &clk;
    for (run = 0; run < TEST_LONG_RUNS && ratio > limit; run++) {
        char *again = NULL;
        clk.n = 0;
        CHECK_OK(nmz_net_generate(net, &g, *text ? &again : text, NULL));
        CHECK_MSG(clk.n == length, "run %d: %" PRId64 " tokens streamed", run + 1, clk.n);
        if (again) CHECK_MSG(!strcmp(again, *text), "run %d: the text differs", run + 1);
        free(again);
        if (clk.n != length) break;
        { /* the start after the first token, which includes the prime */
            const double s = least_step(&clk, 1, TEST_LONG_WIN),
                         e = least_step(&clk, length - 1 - TEST_LONG_WIN, TEST_LONG_WIN);
            if (e / s < ratio) {
                *start = s;
                *end = e;
                ratio = e / s;
            }
        }
    }
    *runs = run;
    free(clk.t);
    return ratio;
}
