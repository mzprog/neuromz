/* test_next_units.c — round 6b: step-by-step generation's library part. nmz_net_next_units (the most likely next
 * units after a sequence of unit ids, as `generate TEXT --top N` and a server's models.predict with ids give them)
 * for character and BPE models, recurrent and Transformer, a sequence longer than the context and longer than a
 * feed block, the refusals; nmz_net_unit_bytes; nmz_net_end_unit. */
#include "internal.h"
#include "test.h"

#include <stdlib.h>
#include <string.h>

static void quiet(const char *line, void *user) { (void)line, (void)user; }

static nmz_net *model(int argc, char **argv) {
    nmz_model_env env;
    nmz_net *net = NULL;
    memset(&env, 0, sizeof env);
    env.print = quiet;
    if (nmz_model_new(argc, argv, &env, &net) != NMZ_OK) {
        fprintf(stderr, "  new: %s\n", nmz_last_error());
        return NULL;
    }
    return net;
}

/* the reference: one forward pass over ids[from..n) from a fresh state, the last position's probabilities (the
 * output itself when it is a distribution, else its softmax) into p[V] */
static int reference(nmz_net *net, const int *ids, int64_t from, int64_t n, double *p, int V) {
    nmz_tensor x = NMZ_TENSOR_EMPTY;
    const nmz_tensor *y;
    int64_t shape[2], k;
    double sum = 0, mx = -HUGE_VAL;
    int dist = 1, j;
    const float *row;
    shape[0] = 1;
    shape[1] = n - from;
    if (nmz_tensor_init(&x, 2, shape) != NMZ_OK) return 0;
    for (k = from; k < n; k++) x.data[k - from] = (float)ids[k];
    nmz_net_reset_state(net);
    if (nmz_net_forward(net, &x, &y) != NMZ_OK || y->shape[y->rank - 1] != V) {
        nmz_tensor_free(&x);
        return 0;
    }
    row = y->data + (size_t)(n - from - 1) * (size_t)V;
    for (j = 0; j < V; j++) {
        sum += row[j];
        dist &= row[j] >= 0.0f && row[j] <= 1.0f;
        if (row[j] > mx) mx = row[j];
    }
    dist &= fabs(sum - 1.0) < 1e-4;
    for (j = 0, sum = 0; j < V; j++) sum += p[j] = dist ? (double)row[j] : exp((double)row[j] - mx);
    for (j = 0; j < V; j++) p[j] /= sum;
    nmz_tensor_free(&x);
    nmz_net_reset_state(net);
    return 1;
}

/* next_units(ids) is the whole distribution of the reference, sorted (the likeliest first, ties the smaller id) */
static void same_as_reference(nmz_net *net, const int *ids, int64_t from, int64_t n, double tol, const char *what) {
    int V = nmz_net_unit_count(net), j, ok = 1, sorted = 1;
    double *p = malloc((size_t)V * sizeof *p), sum = 0, worst = 0;
    nmz_next_unit *u = NULL;
    int64_t m = 0, k;
    if (!p) return;
    CHECK_MSG(reference(net, ids, from, n, p, V), "%s: the reference pass", what);
    CHECK_OK(nmz_net_next_units(net, ids, n, V, &u, &m));
    CHECK_MSG(m == V, "%s: %" PRId64 " units of %d", what, m, V);
    for (k = 0; u && k < m; k++) {
        double e = fabs(u[k].p - p[u[k].id]);
        if (e > worst) worst = e;
        ok &= e <= tol;
        sum += u[k].p;
        if (k) sorted &= u[k - 1].p > u[k].p || (u[k - 1].p == u[k].p && u[k - 1].id < u[k].id);
    }
    CHECK_MSG(ok, "%s: a probability differs from one pass's by %g", what, worst);
    CHECK_MSG(sorted, "%s: not the likeliest first", what);
    CHECK_NEAR(sum, 1.0, 1e-9);
    for (j = 0; u && j < V; j++) { /* every id once */
        int seen = 0;
        for (k = 0; k < m; k++) seen += u[k].id == j;
        if (seen != 1) {
            CHECK_MSG(0, "%s: id %d appears %d times", what, j, seen);
            break;
        }
    }
    free(u);
    free(p);
}

static int *ids_of(nmz_net *net, const char *text, int64_t *n) {
    int *ids = NULL;
    if (nmz_net_encode(net, text, strlen(text), &ids, n, NULL) != NMZ_OK) return NULL;
    return ids;
}

static char *long_text(size_t len) {
    static const char *const words[] = {"the ", "cat ", "sat ", "on ", "a ", "mat. ", "dog ", "ran\n", "far ", "away "};
    char *t = malloc(len + 16);
    size_t at = 0;
    unsigned x = 7;
    if (!t) return NULL;
    while (at < len) {
        x = x * 1103515245u + 12345u;
        at += (size_t)snprintf(t + at, len + 16 - at, "%s", words[(x >> 16) % 10]);
    }
    t[len] = '\0';
    return t;
}

/* a character LSTM: the list is one pass's distribution; top, refusals, the state and trace put back */
static void test_char_lstm(void) {
    char *a[] = {"text", "16", "8:embed", "16:lstm", "96:out", "--vocab", "ascii", "--seed", "4"};
    nmz_net *net = model(9, a);
    nmz_next_unit *u = NULL;
    int64_t n = 0, m = 0;
    int *ids, bad[3];
    char *t, *g1 = NULL, *g2 = NULL;
    nmz_gen_opts o = nmz_gen_defaults();
    if (!net) return;
    ids = ids_of(net, "the cat sat", &n);
    CHECK(ids && n == 11);
    if (!ids) {
        nmz_net_free(net);
        return;
    }
    same_as_reference(net, ids, 0, n, 1e-5, "char lstm");
    /* top: the first N of the whole list; more than the vocabulary: all of it */
    CHECK_OK(nmz_net_next_units(net, ids, n, 5, &u, &m));
    CHECK(m == 5);
    {
        nmz_next_unit *all = NULL;
        int64_t ma = 0, k;
        CHECK_OK(nmz_net_next_units(net, ids, n, INT64_MAX, &all, &ma));
        CHECK(ma == nmz_net_unit_count(net));
        for (k = 0; all && u && k < 5; k++) CHECK(all[k].id == u[k].id && all[k].p == u[k].p);
        free(all);
    }
    free(u);
    u = NULL;
    /* the likeliest unit is what greedy generation writes first */
    o.prime = "the cat sat";
    o.length = 1;
    o.top_k = 1;
    CHECK_OK(nmz_net_next_units(net, ids, n, 1, &u, &m));
    CHECK_OK(nmz_net_generate(net, &o, &g1, NULL));
    if (u && g1) {
        char c[5] = {0};
        CHECK(nmz_net_unit_bytes(net, u[0].id, c, sizeof c) == strlen(g1) && !strcmp(c, g1));
    }
    free(u);
    u = NULL;
    /* refusals, in sentences */
    CHECK_STATUS(nmz_net_next_units(net, ids, 0, 5, &u, &m), NMZ_ERR_ARG);
    CHECK_MSG(strstr(nmz_last_error(), "empty") != NULL, "%s", nmz_last_error());
    CHECK(u == NULL && m == 0);
    CHECK_STATUS(nmz_net_next_units(net, ids, n, 0, &u, &m), NMZ_ERR_ARG);
    bad[0] = ids[0];
    bad[1] = nmz_net_unit_count(net);
    bad[2] = ids[1];
    CHECK_STATUS(nmz_net_next_units(net, bad, 3, 5, &u, &m), NMZ_ERR_ARG);
    CHECK_MSG(strstr(nmz_last_error(), "character 96 (at position 1) is not in the model's vocabulary") != NULL, "%s",
              nmz_last_error());
    bad[1] = -1;
    CHECK_STATUS(nmz_net_next_units(net, bad, 3, 5, &u, &m), NMZ_ERR_ARG);
    CHECK_STATUS(nmz_net_next_units(net, NULL, 3, 5, &u, &m), NMZ_ERR_ARG);
    CHECK_STATUS(nmz_net_next_units(net, ids, n, 5, NULL, &m), NMZ_ERR_ARG);
    /* the carry setting and the trace put back; generation afterwards as before */
    nmz_net_set_carry(net, 1);
    CHECK_OK(nmz_net_next_units(net, ids, n, 3, &u, &m));
    CHECK(net->carry == 1 && net->trace == NULL);
    nmz_net_set_carry(net, 0);
    free(u);
    CHECK_OK(nmz_net_generate(net, &o, &g2, NULL));
    CHECK(g1 && g2 && !strcmp(g1, g2));
    free(g1);
    free(g2);
    free(ids);
    /* a sequence longer than a feed block (512): the state runs through the blocks, as in one pass */
    t = long_text(1300);
    ids = t ? ids_of(net, t, &n) : NULL;
    CHECK(ids && n == 1300);
    if (ids) same_as_reference(net, ids, 0, n, 1e-4, "char lstm, 1300 characters");
    free(ids);
    free(t);
    nmz_net_free(net);
}

/* a character Transformer of context 8: a longer sequence is read as its last 8 ids, from position 0 */
static void test_char_transformer(void) {
    char *a[] = {"text", "8", "16:embed", "16:heads=2", "96:out", "--vocab", "ascii", "--seed", "5"};
    nmz_net *net = model(9, a);
    int64_t n = 0, m1 = 0, m2 = 0, k;
    int *ids;
    nmz_next_unit *u1 = NULL, *u2 = NULL;
    if (!net) return;
    CHECK(nmz_net_context_length(net) == 8);
    ids = ids_of(net, "the cat sat on the mat", &n);
    CHECK(ids && n == 22);
    if (ids) {
        same_as_reference(net, ids, 0, 5, 1e-5, "transformer, 5 of 8");
        same_as_reference(net, ids, 0, 8, 1e-5, "transformer, the whole window");
        same_as_reference(net, ids, n - 8, n, 1e-5, "transformer, past the window");
        CHECK_OK(nmz_net_next_units(net, ids, n, 10, &u1, &m1));
        CHECK_OK(nmz_net_next_units(net, ids + n - 8, 8, 10, &u2, &m2));
        CHECK(m1 == 10 && m2 == 10);
        for (k = 0; u1 && u2 && k < 10; k++) CHECK(u1[k].id == u2[k].id && u1[k].p == u2[k].p);
        free(u1);
        free(u2);
    }
    free(ids);
    nmz_net_free(net);
    { /* attn=full: its window in one pass (each position sees the others), as one forward gives it */
        char *f[] = {"text", "8", "16:embed", "16:attn=full", "96:out", "--vocab", "ascii", "--seed", "5"};
        net = model(9, f);
        if (net) {
            ids = ids_of(net, "the cat sat on", &n);
            if (ids) same_as_reference(net, ids, n - 8, n, 1e-5, "attn=full, past the window");
            free(ids);
            nmz_net_free(net);
        }
    }
}

/* a BPE Transformer: tokens, special tokens, bytes and labels; a long sequence past the context */
static void test_bpe(void) {
    char *t = long_text(60000), sz[] = "280";
    const char *path = test_path("next-units-corpus.txt");
    FILE *f = fopen(path, "wb");
    nmz_net *net = NULL;
    int64_t n = 0, m = 0;
    int *ids = NULL, the, eot;
    unsigned char b[64];
    char lbl[64];
    nmz_next_unit *u = NULL;
    if (f && t) fwrite(t, 1, strlen(t), f);
    if (f) fclose(f);
    {
        char *a[] = {"text", "16", "16:embed", "16:heads=2", "280:out", "--vocab", (char *)path, "--bpe", sz, "--seed", "3"};
        net = t ? model(11, a) : NULL;
    }
    remove(path);
    if (!net) {
        free(t);
        CHECK_MSG(0, "the BPE model: %s", nmz_last_error());
        return;
    }
    CHECK(nmz_net_unit_count(net) == 280);
    the = nmz_bpe_find(nmz_net_tokenizer(net), " the");
    eot = nmz_bpe_find(nmz_net_tokenizer(net), "<|endoftext|>");
    CHECK(the >= 0 && eot >= 0);
    CHECK(nmz_net_end_unit(net) == eot); /* where an empty text begins: the first special token */
    /* bytes: the token's own (a special token's text), sized with NULL; labels as tokenize shows them */
    CHECK(nmz_net_unit_bytes(net, the, NULL, 0) == 4);
    CHECK(nmz_net_unit_bytes(net, the, b, sizeof b) == 4 && !memcmp(b, " the", 4));
    CHECK(nmz_net_unit_bytes(net, the, b, 2) == 4 && !memcmp(b, " t", 2));
    CHECK(nmz_net_unit_bytes(net, eot, b, sizeof b) == 13 && !memcmp(b, "<|endoftext|>", 13));
    CHECK(nmz_net_unit_bytes(net, 280, b, sizeof b) == 0 && nmz_net_unit_bytes(net, -1, b, sizeof b) == 0);
    CHECK(!strcmp(nmz_net_unit_label(net, the, 0, lbl, sizeof lbl), "\xe2\x90\xa3the"));
    /* a token that is no whole character: its byte */
    CHECK(nmz_net_unit_bytes(net, 0xC3, b, sizeof b) == 1 && b[0] == 0xC3);
    CHECK(!strcmp(nmz_net_unit_label(net, 0xC3, 0, lbl, sizeof lbl), "\\xC3"));
    ids = ids_of(net, "the cat sat on the mat. the dog ran far away", &n);
    CHECK(ids && n > 2 && n <= 16);
    if (ids) {
        same_as_reference(net, ids, 0, n, 1e-5, "bpe");
        /* a special token and a lone byte are units like any other */
        ids[0] = eot;
        ids[1] = 0xC3;
        same_as_reference(net, ids, 0, n, 1e-5, "bpe, a special token and a byte");
        CHECK_STATUS(nmz_net_next_units(net, ids, n, 3, &u, &m), NMZ_OK);
        free(u);
        u = NULL;
        ids[1] = 280;
        CHECK_STATUS(nmz_net_next_units(net, ids, n, 3, &u, &m), NMZ_ERR_ARG);
        CHECK_MSG(strstr(nmz_last_error(), "token 280 (at position 1) is not in the model's tokenizer (ids 0 to 279)") != NULL,
                  "%s", nmz_last_error());
    }
    free(ids);
    ids = ids_of(net, t, &n); /* thousands of tokens: the last 16 */
    CHECK(ids && n > 600);
    if (ids) same_as_reference(net, ids, n - 16, n, 1e-5, "bpe, past the window");
    free(ids);
    free(t);
    nmz_net_free(net);
}

/* a character model's bytes; models that are not for this */
static void test_bytes_and_refusals(void) {
    char *a[] = {"text", "16", "8:embed", "16:gru", "96:out", "--vocab", "ascii"};
    char *d[] = {"4", "3:softmax", "--loss", "ce"};
    char *j[] = {"join(", "image", "1x4x4", "8:patch:k=2", "+", "text", "6", "8:embed", ")", "8:attn=prefix", "96:out"};
    nmz_net *net = model(7, a);
    unsigned char b[8];
    int one = 0;
    nmz_next_unit *u = NULL;
    int64_t m = 0;
    if (net) {
        int sp = nmz_vocab_index(nmz_net_vocab(net), ' '), nl = nmz_vocab_index(nmz_net_vocab(net), '\n');
        CHECK(nmz_net_unit_bytes(net, sp, b, sizeof b) == 1 && b[0] == ' ');
        CHECK(nmz_net_unit_bytes(net, nl, b, sizeof b) == 1 && b[0] == '\n');
        CHECK(nmz_net_unit_bytes(net, 96, b, sizeof b) == 0);
        CHECK(nmz_net_end_unit(net) == nl); /* a character model's line break */
        same_as_reference(net, &sp, 0, 1, 1e-5, "gru, one unit");
        nmz_net_free(net);
    }
    { /* a vocabulary of characters past ASCII: their UTF-8 */
        nmz_vocab *v = NULL;
        uint32_t cps[3] = {'a', 0xE9, 0x1F600};
        CHECK_OK(nmz_vocab_build(&v, cps, 3));
        net = NULL;
        if (v) {
            int64_t shape[1] = {NMZ_ANY_LENGTH};
            CHECK_OK(nmz_net_create(&net, 1, shape, 3));
            CHECK_OK(nmz_net_set_vocab(net, v));
            CHECK(nmz_net_unit_bytes(net, nmz_vocab_index(v, 0xE9), b, sizeof b) == 2 && !memcmp(b, "\xc3\xa9", 2));
            CHECK(nmz_net_unit_bytes(net, nmz_vocab_index(v, 0x1F600), b, sizeof b) == 4 &&
                  !memcmp(b, "\xf0\x9f\x98\x80", 4));
            nmz_net_add(net, nmz_layer_embedding(3, 4, NMZ_INIT_AUTO));
            nmz_net_add(net, nmz_layer_lstm(4, NMZ_INIT_AUTO, 1.0f));
            nmz_net_add_dense(net, 3, NMZ_ACT_SOFTMAX, NMZ_INIT_AUTO);
            nmz_net_set_loss(net, NMZ_LOSS_CROSS_ENTROPY);
            same_as_reference(net, &one, 0, 1, 1e-6, "a built net");
            CHECK(nmz_net_end_unit(net) == -1); /* no line break: no end of a text */
            nmz_net_free(net);
            nmz_vocab_free(v);
        }
    }
    net = model(4, d); /* not a text model */
    if (net) {
        CHECK_STATUS(nmz_net_next_units(net, &one, 1, 3, &u, &m), NMZ_ERR_STATE);
        CHECK(nmz_net_unit_bytes(net, 0, b, sizeof b) == 0);
        CHECK(nmz_net_end_unit(net) == -1);
        nmz_net_free(net);
    }
    net = model(11, j); /* text about an image */
    if (net) {
        CHECK_STATUS(nmz_net_next_units(net, &one, 1, 3, &u, &m), NMZ_ERR_STATE);
        CHECK_MSG(strstr(nmz_last_error(), "image") != NULL, "%s", nmz_last_error());
        nmz_net_free(net);
    }
    CHECK_STATUS(nmz_net_next_units(NULL, &one, 1, 3, &u, &m), NMZ_ERR_ARG);
    CHECK(nmz_net_unit_bytes(NULL, 0, b, sizeof b) == 0);
    CHECK(nmz_net_end_unit(NULL) == -1);
}


/* the last layer's bias of V values (the output's): unit `id` made all but certain (NULL: none such) */
static int favour(nmz_net *net, int id) {
    int V = nmz_net_unit_count(net), i, k;
    for (i = nmz_net_layer_count(net) - 1; i >= 0; i--) {
        nmz_layer *l = nmz_net_layer(net, i);
        for (k = 0; k < nmz_layer_param_count(l); k++) {
            nmz_tensor *b = nmz_layer_param_value(l, k);
            if (!strcmp(nmz_layer_param_name(l, k), "b") && b && (int64_t)b->size == V) {
                b->data[id] = 60.0f;
                return 1;
            }
        }
    }
    return 0;
}

/* (round 6b) a text holding a 0x00 byte: nmz_net_generate_n, _batch_n and a session's _n give its length in bytes
 * (strlen stops at the byte), for a byte-level BPE model (token 0 is the byte 0x00) and a vocabulary with U+0000 */
static void check_nul_texts(nmz_net *net, int nul, const char *what) {
    nmz_gen_opts o = nmz_gen_defaults();
    char *t = NULL, *ts[2] = {NULL, NULL};
    size_t nc = 0, nb = 0, ncs[2] = {0, 0}, nbs[2] = {0, 0};
    nmz_gen_session *ss = NULL;
    o.prime = "ab";
    o.length = 6;
    o.top_k = 1;
    CHECK_MSG(favour(net, nul), "%s: no output bias", what);
    CHECK_OK(nmz_net_generate_n(net, &o, &t, &nc, &nb));
    CHECK_MSG(t && nc == 6 && nb == 6 && strlen(t) == 0 && !memcmp(t, "\0\0\0\0\0\0", 7), "%s: %zu units, %zu bytes", what,
              nc, nb);
    free(t);
    t = NULL;
    CHECK_OK(nmz_net_generate(net, &o, &t, &nc)); /* the old call: the same text, its length not given */
    CHECK(t && nc == 6 && t[0] == '\0' && t[6] == '\0');
    free(t);
    t = NULL;
    CHECK_OK(nmz_net_generate_batch_n(net, &o, 2, ts, ncs, nbs));
    CHECK(ts[0] && ts[1] && nbs[0] == 6 && nbs[1] == 6 && ncs[0] == 6 && !memcmp(ts[1], "\0\0\0\0\0\0", 6));
    free(ts[0]);
    free(ts[1]);
    CHECK_OK(nmz_net_generate_batch_n(net, &o, 2, ts, NULL, NULL)); /* NULL lengths allowed */
    free(ts[0]);
    free(ts[1]);
    CHECK_OK(nmz_gen_session_new(net, &ss));
    if (ss) {
        CHECK_OK(nmz_gen_session_generate_n(ss, &o, &t, &nc, &nb));
        CHECK(t && nb == 6 && nc == 6 && !memcmp(t, "\0\0\0\0\0\0", 6));
        free(t);
        t = NULL;
        CHECK_STATUS(nmz_gen_session_generate_n(NULL, &o, &t, &nc, &nb), NMZ_ERR_ARG);
        CHECK(nb == 0);
        nmz_gen_session_free(ss);
    }
    CHECK_STATUS(nmz_net_generate_n(net, &o, NULL, &nc, &nb), NMZ_ERR_ARG);
    CHECK(nb == 0);
}

static void test_nul_bytes(void) {
    nmz_vocab *v = NULL;
    uint32_t cps[3] = {0, 'a', 'b'};
    char *t = long_text(20000), sz[] = "270";
    const char *path = test_path("next-units-nul.txt");
    FILE *f;
    nmz_net *net = NULL;
    CHECK_OK(nmz_vocab_build(&v, cps, 3));
    if (v) { /* a vocabulary holding U+0000 */
        int64_t shape[1] = {NMZ_ANY_LENGTH};
        CHECK_OK(nmz_net_create(&net, 1, shape, 3));
        CHECK_OK(nmz_net_set_vocab(net, v));
        nmz_net_add(net, nmz_layer_embedding(3, 4, NMZ_INIT_AUTO));
        nmz_net_add(net, nmz_layer_lstm(4, NMZ_INIT_AUTO, 1.0f));
        nmz_net_add_dense(net, 3, NMZ_ACT_SOFTMAX, NMZ_INIT_AUTO);
        nmz_net_set_loss(net, NMZ_LOSS_CROSS_ENTROPY);
        CHECK_OK(nmz_net_build(net));
        check_nul_texts(net, nmz_vocab_index(v, 0), "U+0000");
        nmz_net_free(net);
        nmz_vocab_free(v);
    }
    net = NULL;
    if (t && (f = fopen(path, "wb")) != NULL) {
        char *a[] = {"text", "16", "16:embed", "16:heads=2", "270:out", "--vocab", (char *)path, "--bpe", sz, "--seed", "3"};
        fwrite(t, 1, strlen(t), f);
        fclose(f);
        net = model(11, a);
        remove(path);
    }
    free(t);
    CHECK_MSG(net != NULL, "the BPE model: %s", nmz_last_error());
    if (net) {
        unsigned char b[4];
        CHECK(nmz_net_unit_bytes(net, 0, b, sizeof b) == 1 && b[0] == 0); /* token 0: the byte 0x00 */
        check_nul_texts(net, 0, "the byte 0x00");
        nmz_net_free(net);
    }
}

const test_case next_units_tests[] = {
    {"next_units/char_lstm", test_char_lstm},
    {"next_units/char_transformer", test_char_transformer},
    {"next_units/bpe", test_bpe},
    {"next_units/bytes_and_refusals", test_bytes_and_refusals},
    {"next_units/nul_bytes", test_nul_bytes},
    {NULL, NULL},
};
