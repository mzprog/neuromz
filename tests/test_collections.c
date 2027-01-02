/* test_collections.c — round 6d: embeddings (nmz_net_embed*), chunks (nmz_net_chunk_*) and collections (nmz_coll_*):
 * the embedding against the model's own hidden states (mean, last, windows, batches, a zero byte), the refusals, the
 * chunks' cuts, the collection file (items, removals, the tail after an interrupted write, compaction, the model
 * check), exact search against brute force, and the HNSW index (recall against exact, kept up to date, written,
 * caught up, rebuilt when damaged), readers on threads. */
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

static int *ids_of(nmz_net *net, const char *t, int64_t *n) {
    int *ids = NULL;
    if (nmz_net_encode(net, t, strlen(t), &ids, n, NULL) != NMZ_OK) return NULL;
    return ids;
}

/* the reference: the hidden states (the output layer's input) of one pass over ids[from..to) from a fresh state,
 * added into sum[D] (last: the last position's into last[D]) */
static int hidden_ref(nmz_net *net, const int *ids, int64_t from, int64_t to, double *sum, float *last) {
    nmz_tensor x = NMZ_TENSOR_EMPTY;
    const nmz_tensor *y, *h;
    int64_t shape[2], k, j, D = nmz_net_embed_dim(net);
    int oi = -1, i;
    for (i = nmz_net_layer_count(net) - 1; i >= 1 && oi < 0; i--)
        if (!strcmp(nmz_layer_type(nmz_net_layer(net, i)), "dense") || !strcmp(nmz_layer_type(nmz_net_layer(net, i)), "tied_output"))
            oi = i;
    shape[0] = 1;
    shape[1] = to - from;
    if (oi < 0 || nmz_tensor_init(&x, 2, shape) != NMZ_OK) return 0;
    for (k = from; k < to; k++) x.data[k - from] = (float)ids[k];
    nmz_net_reset_state(net);
    if (nmz_net_forward(net, &x, &y) != NMZ_OK || !(h = nmz_net_activation(net, oi - 1)) || h->shape[2] != D) {
        nmz_tensor_free(&x);
        return 0;
    }
    for (k = 0; k < to - from; k++)
        for (j = 0; j < D; j++) sum[j] += h->data[k * D + j];
    if (last)
        for (j = 0; j < D; j++) last[j] = h->data[(to - from - 1) * D + j];
    nmz_tensor_free(&x);
    nmz_net_reset_state(net);
    return 1;
}

static double norm_of(const float *v, int64_t D) {
    double s = 0;
    int64_t j;
    for (j = 0; j < D; j++) s += (double)v[j] * v[j];
    return sqrt(s);
}

static double max_diff_unit(const double *ref, const float *v, int64_t D) {
    double s = 0, w = 0;
    int64_t j;
    for (j = 0; j < D; j++) s += ref[j] * ref[j];
    s = sqrt(s);
    for (j = 0; j < D; j++) {
        const double e = fabs(ref[j] / s - v[j]);
        if (e > w) w = e;
    }
    return w;
}

/* a character LSTM and a Transformer: mean and last against the hidden states, length 1, windows, batches */
static void test_embed_models(void) {
    char *lstm[] = {"text", "16", "8:embed", "12:lstm", "96:out", "--vocab", "ascii", "--seed", "4"};
    char *tr[] = {"text", "8", "16:embed", "16:heads=2", "96:out", "--vocab", "ascii", "--seed", "5"};
    int m;
    for (m = 0; m < 2; m++) {
        nmz_net *net = m == 0 ? model(9, lstm) : model(9, tr);
        const char *txt = "the cat sat on the mat. a dog ran.";
        int64_t n = 0, D, j, tok = 0;
        int *ids;
        float *v, *w, *last, *bat;
        double *sum;
        if (!net) continue;
        D = nmz_net_embed_dim(net);
        CHECK(D == (m == 0 ? 12 : 16));
        ids = ids_of(net, txt, &n);
        v = calloc((size_t)D, sizeof *v);
        w = calloc((size_t)D, sizeof *w);
        last = calloc((size_t)D, sizeof *last);
        bat = calloc((size_t)D * 3, sizeof *bat);
        sum = calloc((size_t)D, sizeof *sum);
        if (!ids || !v || !w || !last || !bat || !sum) goto next;
        CHECK_OK(nmz_net_embed(net, ids, n, NMZ_EMBED_MEAN, v));
        CHECK_NEAR(norm_of(v, D), 1.0, 1e-5);
        if (m == 0) { /* no window: one pass with the state carried */
            CHECK(hidden_ref(net, ids, 0, n, sum, last));
        } else { /* windows of 8, side by side */
            int64_t at;
            for (at = 0; at < n; at += 8) CHECK(hidden_ref(net, ids, at, at + 8 < n ? at + 8 : n, sum, last));
        }
        CHECK_MSG(max_diff_unit(sum, v, D) < 1e-4, "model %d: mean differs by %g", m, max_diff_unit(sum, v, D));
        CHECK_OK(nmz_net_embed(net, ids, n, NMZ_EMBED_LAST, w));
        for (j = 0; j < D; j++) sum[j] = last[j];
        CHECK_MSG(max_diff_unit(sum, w, D) < 1e-4, "model %d: last differs by %g", m, max_diff_unit(sum, w, D));
        /* text bytes, the same */
        CHECK_OK(nmz_net_embed_text(net, txt, strlen(txt), NMZ_EMBED_MEAN, w, &tok));
        CHECK(tok == n);
        for (j = 0; j < D; j++) CHECK_NEAR(w[j], v[j], 1e-6);
        { /* a batch: texts of several lengths (one longer than a window) give what each gives alone */
            const int *bi[3];
            int64_t bn[3], k;
            bi[0] = ids;
            bn[0] = n;
            bi[1] = ids + 4;
            bn[1] = 5;
            bi[2] = ids + 2;
            bn[2] = 3;
            CHECK_OK(nmz_net_embed_batch(net, bi, bn, 3, NMZ_EMBED_MEAN, bat));
            for (k = 0; k < 3; k++) {
                CHECK_OK(nmz_net_embed(net, bi[k], bn[k], NMZ_EMBED_MEAN, w));
                for (j = 0; j < D; j++) CHECK_NEAR(bat[k * D + j], w[j], 1e-5);
            }
        }
        { /* texts at once: each what nmz_net_embed_text gives alone; one with no unit known, and an empty one, zeros */
            static const char *const tx[5] = {"the cat sat on the mat. a dog ran.", "\x01\x02", "a dog", "", "on the mat"};
            size_t ln[5];
            int64_t tk[5], k, t1 = 0;
            float *all = calloc((size_t)D * 5, sizeof *all);
            for (k = 0; k < 5; k++) ln[k] = strlen(tx[k]);
            CHECK(all != NULL);
            if (all) {
                CHECK_OK(nmz_net_embed_texts(net, tx, ln, 5, NMZ_EMBED_MEAN, all, tk));
                for (k = 0; k < 5; k++) {
                    if (k == 1 || k == 3) {
                        CHECK(tk[k] == 0);
                        for (j = 0; j < D; j++) CHECK(all[k * D + j] == 0.0f);
                        continue;
                    }
                    CHECK_OK(nmz_net_embed_text(net, tx[k], ln[k], NMZ_EMBED_MEAN, w, &t1));
                    CHECK(tk[k] == t1);
                    for (j = 0; j < D; j++) CHECK_NEAR(all[k * D + j], w[j], 1e-5);
                }
                CHECK_OK(nmz_net_embed_texts(net, tx, ln, 0, NMZ_EMBED_MEAN, all, NULL));
                free(all);
            }
        }
        CHECK_STATUS(nmz_net_embed(net, ids, 0, NMZ_EMBED_MEAN, v), NMZ_ERR_ARG);
        CHECK_STATUS(nmz_net_embed_text(net, "", 0, NMZ_EMBED_MEAN, v, NULL), NMZ_ERR_ARG);
        {
            int bad = 100000;
            CHECK_STATUS(nmz_net_embed(net, &bad, 1, NMZ_EMBED_MEAN, v), NMZ_ERR_ARG);
        }
        { /* the fingerprint: the same net, the same; 16 hex digits */
            char f1[17], f2[17];
            CHECK_OK(nmz_net_embed_fingerprint(net, f1, sizeof f1));
            CHECK_OK(nmz_net_embed_fingerprint(net, f2, sizeof f2));
            CHECK(strlen(f1) == 16 && !strcmp(f1, f2));
        }
    next:
        free(ids);
        free(v);
        free(w);
        free(last);
        free(bat);
        free(sum);
        nmz_net_free(net);
    }
}

/* refusals, pooling names, a BPE model reading a zero byte */
static void test_embed_refusals(void) {
    char *d[] = {"4", "3:softmax", "--loss", "ce"};
    char *lstm[] = {"text", "16", "8:embed", "12:lstm", "96:out", "--vocab", "ascii", "--seed", "4"};
    nmz_net *net = model(4, d), *a = model(9, lstm);
    nmz_embed_pool p;
    float v[16];
    int one = 0;
    char f1[17], f2[17];
    if (net) {
        CHECK(nmz_net_embed_dim(net) == -1);
        CHECK_STATUS(nmz_net_embed(net, &one, 1, NMZ_EMBED_MEAN, v), NMZ_ERR_STATE);
        CHECK(strstr(nmz_last_error(), "text model") != NULL);
        nmz_net_free(net);
    }
    CHECK_OK(nmz_embed_pool_parse("last", &p));
    CHECK(p == NMZ_EMBED_LAST);
    CHECK_STATUS(nmz_embed_pool_parse("max", &p), NMZ_ERR_ARG);
    CHECK(!strcmp(nmz_embed_pool_name(NMZ_EMBED_MEAN), "mean"));
    { /* another structure: another fingerprint */
        char *g[] = {"text", "16", "8:embed", "12:gru", "96:out", "--vocab", "ascii", "--seed", "4"};
        nmz_net *b = model(9, g);
        if (a && b) {
            CHECK_OK(nmz_net_embed_fingerprint(a, f1, sizeof f1));
            CHECK_OK(nmz_net_embed_fingerprint(b, f2, sizeof f2));
            CHECK(strcmp(f1, f2) != 0);
            CHECK_STATUS(nmz_net_embed_fingerprint(a, f1, 8), NMZ_ERR_ARG);
        }
        nmz_net_free(b);
    }
    nmz_net_free(a);
    { /* a byte-level BPE model: a text with a zero byte is its bytes */
        const char *path = test_path("coll_bpe.txt");
        FILE *f = fopen(path, "wb");
        const char *t = "the cat sat on the mat and the dog sat on the log\n";
        nmz_net *b = NULL;
        int k;
        for (k = 0; f && k < 20; k++) fputs(t, f);
        if (f) fclose(f);
        {
            char outs[16] = "280:out";
            char *ba[] = {"text", "16", "16:embed", "16:heads=2", outs, "--vocab", (char *)path, "--bpe", "280", "--seed", "3"};
            nmz_model_env env;
            memset(&env, 0, sizeof env);
            env.print = quiet;
            if (nmz_model_new(11, ba, &env, &b) != NMZ_OK && strstr(nmz_last_error(), "write ")) {
                /* the corpus makes fewer tokens: the size it says */
                snprintf(outs, sizeof outs, "%d:out", atoi(strstr(nmz_last_error(), "write ") + 6));
                b = model(11, ba);
            }
        }
        remove(path);
        if (b) {
            const char z[] = "a\0b cat";
            float w1[16], w2[16];
            int64_t tok = 0;
            CHECK_OK(nmz_net_embed_text(b, z, sizeof z - 1, NMZ_EMBED_MEAN, w1, &tok));
            CHECK(tok >= 4);
            CHECK_OK(nmz_net_embed_text(b, "ab cat", 6, NMZ_EMBED_MEAN, w2, NULL));
            CHECK(memcmp(w1, w2, sizeof w1) != 0); /* the zero byte is read */
            nmz_net_free(b);
        }
    }
}

/* chunks: sizes, cuts at sentence ends, overlap, UTF-8, a text read in pieces */
typedef struct chunks {
    size_t start[256], end[256];
    int64_t line[256];
    int n;
} chunks;

static int take_chunk(void *user, size_t start, size_t end, int64_t line) {
    chunks *c = user;
    if (c->n >= 256) return 1;
    c->start[c->n] = start;
    c->end[c->n] = end;
    c->line[c->n] = line;
    c->n++;
    return 0;
}

static void test_chunks(void) {
    char *a[] = {"text", "64", "8:embed", "12:lstm", "96:out", "--vocab", "ascii", "--seed", "4"};
    nmz_net *net = model(9, a);
    chunks c;
    const char *t = "One sentence here. Another one follows it. A third sentence is longer than the others!\n"
                    "Line two starts. Then more words come after it, many of them, until the end.\n\n"
                    "Über größere Wörter: ça va. 日本語の文。次の文。";
    size_t len = strlen(t), p;
    int i;
    nmz_chunk ck;
    if (!net) return;
    memset(&c, 0, sizeof c);
    CHECK_OK(nmz_net_chunk_text(net, t, len, 45, 8, take_chunk, &c));
    CHECK(c.n >= 4);
    for (i = 0; i < c.n; i++) {
        int64_t units = 0, k;
        nmz_unit_span *sp = NULL;
        CHECK(c.end[i] > c.start[i] && c.end[i] <= len);
        CHECK(t[c.start[i]] != ' ' && t[c.start[i]] != '\n');
        CHECK(((unsigned char)t[c.start[i]] & 0xC0) != 0x80); /* never inside a character */
        CHECK(c.end[i] == len || ((unsigned char)t[c.end[i]] & 0xC0) != 0x80);
        CHECK_OK(nmz_net_tokenize(net, t + c.start[i], c.end[i] - c.start[i], NMZ_TOKENIZE_UNKNOWN, &sp, &units));
        free(sp);
        CHECK_MSG(units <= 45, "chunk %d has %" PRId64 " units", i, units);
        if (i > 0) CHECK(c.start[i] < c.end[i - 1] && c.start[i] > c.start[i - 1]); /* overlap, moving on */
        if (i + 1 < c.n) { /* a sentence or line end, or a word boundary */
            const char e = t[c.end[i] - 1];
            CHECK_MSG(e == ' ' || e == '\n' || ((unsigned char)e & 0xC0) == 0x80, "chunk %d ends with '%c'", i, e);
        }
        for (k = 0, p = 0; p < c.start[i]; p++) k += t[p] == '\n';
        CHECK(c.line[i] == k + 1);
    }
    CHECK(c.end[c.n - 1] == len);
    CHECK(t[c.end[0] - 2] == '.' || t[c.end[0] - 2] == '!' || t[c.end[0] - 1] == '\n'); /* the first cut: a sentence end */
    /* no overlap: side by side */
    memset(&c, 0, sizeof c);
    CHECK_OK(nmz_net_chunk_text(net, t, len, 30, 0, take_chunk, &c));
    for (i = 1; i < c.n; i++) {
        for (p = c.end[i - 1]; p < c.start[i]; p++) CHECK(t[p] == ' ' || t[p] == '\n');
    }
    /* in pieces: more asked while the chunk runs past the buffer */
    CHECK_OK(nmz_net_chunk_next(net, t, 20, 0, 40, 8, 0, &ck));
    CHECK(ck.more == 1);
    CHECK_OK(nmz_net_chunk_next(net, t, len, 0, 40, 8, 0, &ck));
    CHECK(ck.more == 0 && ck.start == 0 && ck.end > 0 && ck.next < ck.end);
    CHECK_OK(nmz_net_chunk_next(net, "   \n ", 5, 0, 40, 8, 1, &ck));
    CHECK(ck.start == 5 && ck.end == 5 && ck.next == 5);
    CHECK_STATUS(nmz_net_chunk_next(net, t, len, 0, 10, 10, 1, &ck), NMZ_ERR_ARG);
    CHECK_STATUS(nmz_net_chunk_next(net, t, len, 0, 0, 0, 1, &ck), NMZ_ERR_ARG);
    { /* a word longer than a chunk: cut where its units end */
        char big[300];
        memset(big, 'x', sizeof big - 1);
        big[sizeof big - 1] = '\0';
        memset(&c, 0, sizeof c);
        CHECK_OK(nmz_net_chunk_text(net, big, strlen(big), 50, 5, take_chunk, &c));
        CHECK(c.n >= 6 && c.end[0] == 50 && c.start[1] == 45);
    }
    { /* a zero byte in a text (a byte-level reading: unknown to a character vocabulary, still a unit) */
        const char z[] = "abc def\0ghi jkl. mno pqr";
        memset(&c, 0, sizeof c);
        CHECK_OK(nmz_net_chunk_text(net, z, sizeof z - 1, 10, 2, take_chunk, &c));
        CHECK(c.n >= 2 && c.end[c.n - 1] == sizeof z - 1);
    }
    nmz_net_free(net);
}

/* ------------------------------------------------------------------------------------------------ collections */

static uint64_t rs = 88172645463325252ULL;
static double urand(void) {
    rs ^= rs << 13;
    rs ^= rs >> 7;
    rs ^= rs << 17;
    return (double)(rs >> 11) / 9007199254740992.0;
}

static void rand_unit(float *v, int64_t D) {
    int64_t j;
    double s = 0;
    for (j = 0; j < D; j++) {
        v[j] = (float)(urand() * 2 - 1);
        s += (double)v[j] * v[j];
    }
    s = sqrt(s);
    for (j = 0; j < D; j++) v[j] = (float)(v[j] / s);
}

static void rm_files(const char *path) {
    char b[600];
    remove(path);
    snprintf(b, sizeof b, "%s.hnsw", path);
    remove(b);
    snprintf(b, sizeof b, "%s.hnsw.tmp", path);
    remove(b);
    snprintf(b, sizeof b, "%s.compact", path);
    remove(b);
}

/* brute force over the vectors kept by the test (live 0: removed): the k best ids, best first, ties the smaller id */
static void brute(const float *all, const unsigned char *live, int64_t n, int64_t D, const float *q, int64_t k, int64_t *out) {
    int64_t i, j, m = 0;
    float *best = malloc((size_t)k * sizeof *best);
    if (!best) return;
    for (i = 0; i < n; i++) {
        float d = 0, s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0, s6 = 0, s7 = 0;
        const float *v = all + i * D;
        if (!live[i]) continue;
        for (j = 0; j + 8 <= D; j += 8) { /* (summed as the library sums: the same float) */
            s0 += q[j] * v[j], s1 += q[j + 1] * v[j + 1], s2 += q[j + 2] * v[j + 2], s3 += q[j + 3] * v[j + 3];
            s4 += q[j + 4] * v[j + 4], s5 += q[j + 5] * v[j + 5], s6 += q[j + 6] * v[j + 6], s7 += q[j + 7] * v[j + 7];
        }
        for (; j < D; j++) s0 += q[j] * v[j];
        d = ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));
        if (m == k && !(d > best[k - 1])) continue;
        j = m < k ? m++ : k - 1;
        while (j > 0 && best[j - 1] < d) {
            best[j] = best[j - 1];
            out[j] = out[j - 1];
            j--;
        }
        best[j] = d;
        out[j] = i;
    }
    free(best);
}

static void test_coll_basics(void) {
    const char *path = test_path("coll_basic.nmzc");
    nmz_coll_model m = {"tiny", 3, "00112233aabbccdd", 8};
    nmz_coll_params p = nmz_coll_params_defaults();
    nmz_coll *c = NULL;
    nmz_coll_new it[5];
    float vec[5][8];
    const char *texts[5] = {"alpha", "beta\0gamma", "delta", "epsilon", "zeta"};
    size_t lens[5] = {5, 10, 5, 7, 4};
    int64_t first = -1, k, removed = 0, id;
    nmz_coll_info info;
    nmz_coll_item item;
    nmz_coll_hit hits[8];
    int64_t nh = 0;
    const char *method = NULL;
    rm_files(path);
    CHECK_OK(nmz_coll_create(path, &m, &p, &c));
    if (!c) return;
    {
        nmz_coll *c2 = NULL;
        CHECK_STATUS(nmz_coll_create(path, &m, &p, &c2), NMZ_ERR_STATE); /* there already */
    }
    for (k = 0; k < 5; k++) {
        rand_unit(vec[k], 8);
        it[k].text = texts[k];
        it[k].len = lens[k];
        it[k].source = k < 3 ? "a.txt" : k == 3 ? "b.txt" : "";
        it[k].start = k * 10;
        it[k].end = k * 10 + 9;
        it[k].line = k + 1;
        it[k].vec = vec[k];
    }
    CHECK_OK(nmz_coll_add(c, &m, it, 3, &first));
    CHECK(first == 0);
    CHECK_OK(nmz_coll_add(c, &m, it + 3, 2, &first));
    CHECK(first == 3);
    { /* another model, another D: refused, saying which */
        nmz_coll_model o = m, d = m;
        o.name = "other";
        d.dim = 9;
        CHECK_STATUS(nmz_coll_add(c, &o, it, 1, &first), NMZ_ERR_STATE);
        CHECK(strstr(nmz_last_error(), "tiny") && strstr(nmz_last_error(), "other"));
        CHECK_STATUS(nmz_coll_check_model(c, &d), NMZ_ERR_STATE);
        CHECK(strstr(nmz_last_error(), "8 values"));
        o = m;
        o.fingerprint = "ffffffffffffffff";
        CHECK_STATUS(nmz_coll_check_model(c, &o), NMZ_ERR_STATE);
        o.fingerprint = NULL;
        o.version = 7; /* another version, the same D: fine */
        CHECK_OK(nmz_coll_check_model(c, &o));
    }
    CHECK_OK(nmz_coll_get(c, 1, &item, NULL));
    CHECK(item.len == 10 && !memcmp(item.text, "beta\0gamma", 10) && !strcmp(item.source, "a.txt") && item.line == 2 &&
          item.start == 10 && item.end == 19 && item.version == 3);
    free(item.text);
    CHECK_OK(nmz_coll_search(c, vec[3], 2, 1, hits, &nh, &method));
    CHECK(nh == 2 && hits[0].id == 3 && fabs(hits[0].score - 1.0) < 1e-5 && !strcmp(method, "exact"));
    CHECK(hits[0].line == 4 && hits[0].start == 30);
    CHECK_OK(nmz_coll_remove(c, (int64_t[]){1, 1, 99}, 3, &removed));
    CHECK(removed == 1);
    CHECK_STATUS(nmz_coll_get(c, 1, &item, NULL), NMZ_ERR_NOT_FOUND);
    CHECK_OK(nmz_coll_next(c, 0, &id));
    CHECK(id == 2);
    nmz_coll_close(c);
    c = NULL;
    /* read again: the same */
    CHECK_OK(nmz_coll_open(path, &p, 0, &c));
    if (!c) return;
    CHECK_OK(nmz_coll_info_get(c, &info));
    CHECK(info.items == 4 && info.removed == 1 && info.next_id == 5 && info.dim == 8 && info.sources == 2 && !info.repaired);
    CHECK(info.version_oldest == 3 && info.version_newest == 3);
    CHECK_STATUS(nmz_coll_get(c, 1, &item, NULL), NMZ_ERR_NOT_FOUND);
    CHECK_OK(nmz_coll_get(c, 4, &item, NULL));
    CHECK(item.len == 4 && !strcmp(item.text, "zeta") && !strcmp(item.source, ""));
    free(item.text);
    CHECK_STATUS(nmz_coll_remove(c, &id, 1, &removed), NMZ_ERR_STATE); /* opened to be read */
    CHECK_OK(nmz_coll_verify(c));
    nmz_coll_close(c);
    c = NULL;
    /* the same model at a newer version adds; remove a source; a compaction keeps the ids */
    CHECK_OK(nmz_coll_open(path, &p, 1, &c));
    if (!c) return;
    m.version = 4;
    CHECK_OK(nmz_coll_add(c, &m, it, 1, &first));
    CHECK(first == 5); /* never an id again */
    CHECK_OK(nmz_coll_info_get(c, &info));
    CHECK(info.version_oldest == 3 && info.version_newest == 4);
    CHECK_OK(nmz_coll_remove_source(c, "a.txt", &removed));
    CHECK(removed == 3); /* 0, 2 and 5 (1 is gone already) */
    CHECK_OK(nmz_coll_info_get(c, &info)); /* 4 of 6 removed: compacted */
    CHECK_MSG(info.items == 2 && info.removed == 0 && info.next_id == 6, "%" PRId64 " %" PRId64 " %" PRId64, info.items, info.removed, info.next_id);
    CHECK_OK(nmz_coll_get(c, 3, &item, NULL));
    CHECK(!strcmp(item.text, "epsilon") && !strcmp(item.source, "b.txt"));
    free(item.text);
    CHECK_OK(nmz_coll_add(c, &m, it + 2, 1, &first));
    CHECK(first == 6);
    nmz_coll_close(c);
    c = NULL;
    CHECK_OK(nmz_coll_open(path, &p, 0, &c));
    if (c) {
        CHECK_OK(nmz_coll_info_get(c, &info));
        CHECK(info.items == 3 && info.next_id == 7);
        CHECK_OK(nmz_coll_search(c, vec[4], 1, 0, hits, &nh, &method));
        CHECK(nh == 1 && hits[0].id == 4);
        nmz_coll_close(c);
    }
    rm_files(path);
}

/* an interrupted write: the last record cut (or garbage after the last), dropped; damage in the middle refused */
static void test_coll_tail(void) {
    const char *path = test_path("coll_tail.nmzc");
    nmz_coll_model m = {"tiny", 1, "", 4};
    nmz_coll *c = NULL;
    nmz_coll_new it;
    float v[4] = {1, 0, 0, 0};
    nmz_coll_info info;
    int64_t id, size1, size2;
    FILE *f;
    rm_files(path);
    CHECK_OK(nmz_coll_create(path, &m, NULL, &c));
    if (!c) return;
    memset(&it, 0, sizeof it);
    it.text = "one";
    it.len = 3;
    it.vec = v;
    CHECK_OK(nmz_coll_add(c, &m, &it, 1, &id));
    CHECK_OK(nmz_coll_info_get(c, &info));
    size1 = info.bytes;
    it.text = "two";
    CHECK_OK(nmz_coll_add(c, &m, &it, 1, &id));
    CHECK_OK(nmz_coll_info_get(c, &info));
    size2 = info.bytes;
    nmz_coll_close(c);
    c = NULL;
    { /* cut in the middle of the second record */
        char *buf = malloc((size_t)size2);
        f = fopen(path, "rb");
        if (buf && f && fread(buf, 1, (size_t)size2, f) == (size_t)size2) {
            fclose(f);
            f = fopen(path, "wb");
            if (f) fwrite(buf, 1, (size_t)(size1 + (size2 - size1) / 2), f);
        }
        if (f) fclose(f);
        free(buf);
    }
    CHECK_OK(nmz_coll_open(path, NULL, 0, &c)); /* read: the tail passed over, the file left */
    if (c) {
        CHECK_OK(nmz_coll_info_get(c, &info));
        CHECK(info.items == 1 && info.repaired == (size2 - size1) / 2 && info.bytes == size1);
        nmz_coll_close(c);
        c = NULL;
    }
    CHECK_OK(nmz_coll_open(path, NULL, 1, &c)); /* written: cut back, then appended */
    if (c) {
        it.text = "three";
        it.len = 5;
        CHECK_OK(nmz_coll_add(c, &m, &it, 1, &id));
        CHECK(id == 1);
        nmz_coll_close(c);
        c = NULL;
    }
    CHECK_OK(nmz_coll_open(path, NULL, 0, &c));
    if (c) {
        nmz_coll_item item;
        CHECK_OK(nmz_coll_info_get(c, &info));
        CHECK(info.items == 2 && info.repaired == 0);
        CHECK_OK(nmz_coll_get(c, 1, &item, NULL));
        CHECK(item.len == 5 && !memcmp(item.text, "three", 5));
        free(item.text);
        CHECK_OK(nmz_coll_verify(c));
        nmz_coll_close(c);
        c = NULL;
    }
    /* damage inside the first record (records follow): refused, nothing cut */
    f = fopen(path, "r+b");
    if (f) {
        fseek(f, size1 - 30, SEEK_SET);
        fputc('X', f);
        fclose(f);
    }
    {
        nmz_status s = nmz_coll_open(path, NULL, 1, &c);
        if (s == NMZ_OK) { /* the first record's bytes changed: only verify sees it */
            CHECK_STATUS(nmz_coll_verify(c), NMZ_ERR_FORMAT);
            nmz_coll_close(c);
            c = NULL;
        }
    }
    f = fopen(path, "r+b"); /* the first record's head broken (the header is 80 bytes), a record after it */
    if (f) {
        nmz_coll *c2 = NULL;
        fseek(f, 80, SEEK_SET);
        fputc('Q', f);
        fclose(f);
        CHECK_STATUS(nmz_coll_open(path, NULL, 1, &c2), NMZ_ERR_FORMAT);
        CHECK(strstr(nmz_last_error(), "damaged") != NULL);
        nmz_coll_close(c2);
    }
    f = fopen(path, "wb");
    if (f) {
        fputs("not a collection at all, just text", f);
        fclose(f);
        CHECK_STATUS(nmz_coll_open(path, NULL, 0, &c), NMZ_ERR_FORMAT);
    }
    rm_files(path);
}

/* exact search against brute force; HNSW against exact (recall), kept up to date, written, caught up, rebuilt */
static void test_coll_search(void) {
    const char *path = test_path("coll_search.nmzc");
    const int64_t D = 24, N = TEST_SANITIZED ? 1500 : 4000, Q = 40, K = 10;
    nmz_coll_model m = {"vecs", 1, "", 24};
    nmz_coll_params p = nmz_coll_params_defaults();
    nmz_coll *c = NULL;
    float *all = malloc((size_t)N * (size_t)D * sizeof *all), *q = malloc((size_t)Q * (size_t)D * sizeof *q);
    unsigned char *live = malloc((size_t)N);
    nmz_coll_new *it = calloc((size_t)N, sizeof *it);
    nmz_coll_hit hits[10], hx[10];
    int64_t i, j, n = 0, nx = 0, first, want[10], hit1 = 0, hit10 = 0, removed;
    const char *method;
    nmz_coll_info info;
    char ipath[580], text[32];
    if (!all || !q || !live || !it) goto out;
    rm_files(path);
    snprintf(ipath, sizeof ipath, "%s.hnsw", path);
    p.hnsw_min_items = 1000;
    for (i = 0; i < N; i++) {
        rand_unit(all + i * D, D);
        live[i] = 1;
        it[i].text = "x";
        it[i].len = 1;
        it[i].vec = all + i * D;
    }
    for (i = 0; i < Q; i++) rand_unit(q + i * D, D);
    CHECK_OK(nmz_coll_create(path, &m, &p, &c));
    if (!c) goto out;
    /* a block of 600, then 1 at a time past the threshold (built), then the rest in blocks */
    CHECK_OK(nmz_coll_add(c, &m, it, 600, &first));
    CHECK_OK(nmz_coll_info_get(c, &info));
    CHECK(!info.indexed && info.index_nodes == 0);
    for (i = 600; i < 1100; i++) CHECK_OK(nmz_coll_add(c, &m, it + i, 1, &first));
    CHECK_OK(nmz_coll_info_get(c, &info));
    CHECK(info.indexed && info.index_nodes == 1100);
    for (i = 1100; i < N; i += 500) CHECK_OK(nmz_coll_add(c, &m, it + i, N - i < 500 ? N - i : 500, &first));
    for (i = 0; i < Q; i++) {
        brute(all, live, N, D, q + i * D, K, want);
        CHECK_OK(nmz_coll_search(c, q + i * D, K, 1, hx, &nx, &method));
        CHECK(nx == K && !strcmp(method, "exact"));
        for (j = 0; j < K && j < nx; j++) CHECK_MSG(hx[j].id == want[j], "query %" PRId64 ": exact %" PRId64 " is %" PRId64 ", brute force %" PRId64, i, j, hx[j].id, want[j]);
        CHECK_OK(nmz_coll_search(c, q + i * D, K, 0, hits, &n, &method));
        CHECK(n == K && !strcmp(method, "hnsw"));
        for (j = 1; j < n; j++) CHECK(hits[j - 1].score >= hits[j].score);
        hit1 += n > 0 && hits[0].id == hx[0].id;
        for (j = 0; j < n; j++) {
            int64_t r;
            for (r = 0; r < nx; r++) hit10 += hits[j].id == hx[r].id;
        }
    }
    CHECK_MSG(hit1 >= Q * 9 / 10, "recall@1 %" PRId64 "/%" PRId64, hit1, Q);
    CHECK_MSG(hit10 >= Q * K * 9 / 10, "recall@10 %" PRId64 "/%" PRId64, hit10, Q * K);
    test_note("HNSW of %" PRId64 " vectors of %" PRId64 ": recall@1 %.3f, recall@10 %.3f", N, D, (double)hit1 / Q,
              (double)hit10 / (Q * K));
    /* removals: never returned */
    {
        int64_t rm[200];
        for (i = 0; i < 200; i++) {
            rm[i] = i * 7;
            live[i * 7] = 0;
        }
        CHECK_OK(nmz_coll_remove(c, rm, 200, &removed));
        CHECK(removed == 200);
        for (i = 0; i < Q; i++) {
            CHECK_OK(nmz_coll_search(c, q + i * D, K, 0, hits, &n, &method));
            for (j = 0; j < n; j++) CHECK(live[hits[j].id]);
            brute(all, live, N, D, q + i * D, K, want);
            CHECK_OK(nmz_coll_search(c, q + i * D, K, 1, hx, &nx, &method));
            CHECK(hx[0].id == want[0]);
        }
    }
    nmz_coll_close(c); /* the index written */
    c = NULL;
    {
        FILE *f = fopen(ipath, "rb");
        CHECK(f != NULL);
        if (f) fclose(f);
    }
    /* read again: the index file loaded, the same answers */
    CHECK_OK(nmz_coll_open(path, &p, 0, &c));
    if (c) {
        CHECK_OK(nmz_coll_search(c, q, K, 0, hits, &n, &method));
        CHECK(!strcmp(method, "hnsw") && n == K);
        CHECK_OK(nmz_coll_info_get(c, &info));
        CHECK(info.index_nodes == N && info.index_removed == 200 && info.index_bytes > 0);
        nmz_coll_close(c);
        c = NULL;
    }
    /* the index file kept aside, items added, the old file put back: caught up at the next load */
    {
        char keep[700];
        snprintf(keep, sizeof keep, "%s.keep", ipath);
        remove(keep);
        CHECK(rename(ipath, keep) == 0);
        CHECK_OK(nmz_coll_open(path, &p, 1, &c));
        if (c) {
            float extra[24];
            nmz_coll_new e;
            memcpy(extra, q + 5 * D, sizeof extra);
            memset(&e, 0, sizeof e);
            snprintf(text, sizeof text, "the query itself");
            e.text = text;
            e.len = strlen(text);
            e.vec = extra;
            CHECK_OK(nmz_coll_add(c, &m, &e, 1, &first)); /* (builds an index of its own: not kept) */
            CHECK(first == N);
            nmz_coll_close(c);
            c = NULL;
        }
        remove(ipath);
        CHECK(rename(keep, ipath) == 0);
        CHECK_OK(nmz_coll_open(path, &p, 0, &c));
        if (c) {
            CHECK_OK(nmz_coll_search(c, q + 5 * D, 1, 0, hits, &n, &method));
            CHECK(n == 1 && hits[0].id == N && !strcmp(method, "hnsw"));
            nmz_coll_close(c);
            c = NULL;
        }
    }
    /* a damaged index file: built again */
    {
        FILE *f = fopen(ipath, "r+b");
        if (f) {
            fseek(f, 200, SEEK_SET);
            fputc(0x55, f);
            fputc(0xAA, f);
            fclose(f);
        }
        CHECK_OK(nmz_coll_open(path, &p, 0, &c));
        if (c) {
            CHECK_OK(nmz_coll_search(c, q + 5 * D, 1, 0, hits, &n, &method));
            CHECK(n == 1 && hits[0].id == N);
            nmz_coll_close(c);
            c = NULL;
        }
    }
    /* the memory check: an index that does not fit is refused in a sentence; exact still works */
    CHECK_OK(nmz_coll_open(path, &p, 0, &c));
    nmz_memory_limit(nmz_memory_used() + 4096);
    if (c) {
        CHECK_STATUS(nmz_coll_search(c, q, K, 0, hits, &n, &method), NMZ_ERR_NOMEM);
        CHECK(strstr(nmz_last_error(), "index") != NULL);
        nmz_memory_limit(0);
        CHECK_OK(nmz_coll_search(c, q, K, 1, hits, &n, &method));
        nmz_coll_close(c);
        c = NULL;
    }
    nmz_memory_limit(0);
out:
    rm_files(path);
    free(all);
    free(q);
    free(live);
    free(it);
}

/* readers on threads share one collection */
typedef struct reader {
    nmz_coll *c;
    const float *q;
    int exact, ok;
} reader;

static void read_fn(void *arg) {
    reader *r = arg;
    nmz_coll_hit h[5];
    int64_t n = 0, k;
    const char *m;
    r->ok = 1;
    for (k = 0; k < 30; k++) {
        nmz_coll_item it;
        if (nmz_coll_search(r->c, r->q, 5, r->exact, h, &n, &m) != NMZ_OK || n != 5) r->ok = 0;
        if (n > 0 && nmz_coll_get(r->c, h[0].id, &it, NULL) == NMZ_OK) free(it.text);
        else r->ok = 0;
    }
}

static void test_coll_threads(void) {
    const char *path = test_path("coll_threads.nmzc");
    nmz_coll_model m = {"vecs", 1, "", 16};
    nmz_coll_params p = nmz_coll_params_defaults();
    nmz_coll *c = NULL;
    float *all = malloc(3000 * 16 * sizeof *all);
    nmz_coll_new *it = calloc(3000, sizeof *it);
    reader r[4];
    void *args[4];
    int64_t i, first;
    if (!all || !it) goto out;
    rm_files(path);
    p.hnsw_min_items = 2000;
    for (i = 0; i < 3000; i++) {
        rand_unit(all + i * 16, 16);
        it[i].text = "item";
        it[i].len = 4;
        it[i].vec = all + i * 16;
    }
    CHECK_OK(nmz_coll_create(path, &m, &p, &c));
    if (!c) goto out;
    CHECK_OK(nmz_coll_add(c, &m, it, 3000, &first));
    nmz_coll_close(c);
    c = NULL;
    CHECK_OK(nmz_coll_open(path, &p, 0, &c)); /* the index loaded by the first reader that needs it */
    for (i = 0; c && i < 4; i++) {
        r[i].c = c;
        r[i].q = all + i * 16;
        r[i].exact = (int)(i & 1);
        args[i] = &r[i];
    }
    if (c) {
        CHECK(test_run_threads(4, read_fn, args));
        for (i = 0; i < 4; i++) CHECK(r[i].ok);
        nmz_coll_close(c);
    }
out:
    rm_files(path);
    free(all);
    free(it);
}

/* the same bytes in two files: 1 */
static int same_bytes(const char *a, const char *b) {
    FILE *f = fopen(a, "rb"), *g = fopen(b, "rb");
    int same = f && g, x, y;
    while (same) {
        x = fgetc(f);
        y = fgetc(g);
        if (x != y) same = 0;
        if (x == EOF) break;
    }
    if (f) fclose(f);
    if (g) fclose(g);
    return same;
}

/* the index built by the caller beside searches and adds (hnsw_background): exact until it is there, the items added
 * and removed during the build in it, a compaction refused then and run after it; a reader's build saved */
static void test_coll_background(void) {
    const char *path = test_path("coll_bg.nmzc");
    const int64_t D = 16, N = TEST_SANITIZED ? 1200 : 3000;
    nmz_coll_model m = {"vecs", 1, "", 16};
    nmz_coll_params p = nmz_coll_params_defaults();
    nmz_coll *c = NULL;
    nmz_coll_build *b = NULL;
    float *all = malloc((size_t)(N + 200) * (size_t)D * sizeof *all);
    nmz_coll_new *it = calloc((size_t)(N + 200), sizeof *it);
    nmz_coll_hit h[5];
    nmz_coll_info info;
    int64_t i, n = 0, first, pending = -1, removed;
    const char *method;
    char ipath[600];
    if (!all || !it) goto out;
    rm_files(path);
    snprintf(ipath, sizeof ipath, "%s.hnsw", path);
    p.hnsw_min_items = 1000;
    p.hnsw_background = 1;
    p.compact_removed = 5;
    for (i = 0; i < N + 200; i++) {
        rand_unit(all + i * D, D);
        it[i].text = "v";
        it[i].len = 1;
        it[i].vec = all + i * D;
    }
    CHECK_OK(nmz_coll_create(path, &m, &p, &c));
    if (!c) goto out;
    CHECK_OK(nmz_coll_add(c, &m, it, N, &first));
    CHECK_OK(nmz_coll_info_get(c, &info));
    CHECK(info.indexed && info.index_nodes == 0 && !info.index_building); /* (no call built it) */
    CHECK_OK(nmz_coll_search(c, all, 5, 0, h, &n, &method));
    CHECK(n == 5 && h[0].id == 0 && !strcmp(method, "exact"));
    CHECK(nmz_coll_index_wanted(c) == 1);
    CHECK_OK(nmz_coll_index_begin(c, &b));
    CHECK(nmz_coll_index_wanted(c) == 0);
    {
        nmz_coll_build *b2 = NULL;
        CHECK_STATUS(nmz_coll_index_begin(c, &b2), NMZ_ERR_STATE); /* one at a time */
        CHECK(b2 == NULL);
    }
    CHECK_OK(nmz_coll_info_get(c, &info));
    CHECK(info.index_building);
    if (b) CHECK_OK(nmz_coll_index_run(b));
    /* meanwhile: searches exact, 100 added, 200 removed (a compaction due: it waits) */
    CHECK_OK(nmz_coll_search(c, all + 7 * D, 5, 0, h, &n, &method));
    CHECK(n == 5 && h[0].id == 7 && !strcmp(method, "exact"));
    CHECK_OK(nmz_coll_add(c, &m, it + N, 100, &first));
    CHECK(first == N);
    {
        int64_t rm[200];
        for (i = 0; i < 200; i++) rm[i] = i * 3 + 1;
        CHECK_OK(nmz_coll_remove(c, rm, 200, &removed));
        CHECK(removed == 200);
        CHECK_OK(nmz_coll_info_get(c, &info));
        CHECK(info.removed == 200); /* (not compacted yet) */
    }
    CHECK_STATUS(nmz_coll_compact(c), NMZ_ERR_STATE);
    if (b) {
        CHECK_OK(nmz_coll_index_refresh(c, b, &pending));
        CHECK(pending == 100);
        CHECK_OK(nmz_coll_index_run(b));
    }
    CHECK_OK(nmz_coll_add(c, &m, it + N + 100, 100, &first)); /* after the refresh: put in by finish */
    if (b) CHECK_OK(nmz_coll_index_finish(c, b));
    b = NULL;
    CHECK_OK(nmz_coll_info_get(c, &info));
    CHECK_MSG(info.index_nodes == N + 200 && info.index_removed == 200 && info.removed == 0 && !info.index_building,
              "after the build: %" PRId64 " nodes, %" PRId64 " removed, %" PRId64 " removed in the file (compacted)",
              info.index_nodes, info.index_removed, info.removed);
    for (i = 0; i < 200; i += 37) { /* added during the build: found through the index */
        CHECK_OK(nmz_coll_search(c, all + (N + i) * D, 1, 0, h, &n, &method));
        CHECK(n == 1 && h[0].id == N + i && !strcmp(method, "hnsw"));
    }
    CHECK_OK(nmz_coll_search(c, all + 4 * D, 3, 0, h, &n, &method)); /* 4 was removed */
    for (i = 0; i < n; i++) CHECK(h[i].id != 4);
    CHECK(nmz_coll_index_wanted(c) == 0);
    /* cancelled, abandoned: nothing changes */
    CHECK_OK(nmz_coll_index_begin(c, &b));
    if (b) {
        nmz_coll_index_cancel(b);
        CHECK_STATUS(nmz_coll_index_run(b), NMZ_ERR_STATE);
        nmz_coll_index_abandon(c, b);
        b = NULL;
    }
    CHECK_OK(nmz_coll_info_get(c, &info));
    CHECK(!info.index_building && info.index_nodes == N + 200);
    nmz_coll_close(c); /* (its index written for the compacted file: the removed nodes' vectors in it) */
    c = NULL;
    CHECK_OK(nmz_coll_open(path, &p, 0, &c)); /* loaded (the removed nodes' vectors from the index file) */
    if (c) {
        p.hnsw_background = 0;
        CHECK_OK(nmz_coll_set_params(c, &p));
        CHECK_OK(nmz_coll_search(c, all + (N + 150) * D, 1, 0, h, &n, &method));
        CHECK(n == 1 && h[0].id == N + 150 && !strcmp(method, "hnsw"));
        CHECK_OK(nmz_coll_info_get(c, &info));
        CHECK_MSG(info.index_nodes == N + 200 && info.index_removed == 200, "loaded after the compaction: %" PRId64 " nodes, %" PRId64 " removed",
                  info.index_nodes, info.index_removed);
        nmz_coll_close(c);
        c = NULL;
    }
    /* a reader with no index file: builds it (this call, hnsw_background 0) and saves it for the next */
    remove(ipath);
    p.hnsw_background = 0;
    CHECK_OK(nmz_coll_open(path, &p, 0, &c));
    if (c) {
        CHECK_OK(nmz_coll_search(c, all + 9 * D, 1, 0, h, &n, &method));
        CHECK(n == 1 && h[0].id == 9 && !strcmp(method, "hnsw"));
        nmz_coll_close(c);
        c = NULL;
    }
    {
        FILE *f = fopen(ipath, "rb");
        CHECK_MSG(f != NULL, "a reader's index saved as %s", ipath);
        if (f) fclose(f);
    }
out:
    nmz_coll_index_abandon(c, b);
    nmz_coll_close(c);
    rm_files(path);
    free(all);
    free(it);
}

/* building with threads: the recall of one thread's graph; one thread twice: the same index file */
static void test_coll_build_threads(void) {
    const char *path = test_path("coll_bt.nmzc");
    const int64_t D = 24, N = TEST_SANITIZED ? 1500 : 5000, Q = 40, K = 10;
    nmz_coll_model m = {"vecs", 1, "", 24};
    nmz_coll_params p = nmz_coll_params_defaults();
    nmz_coll *c = NULL;
    float *all = malloc((size_t)N * (size_t)D * sizeof *all), *q = malloc((size_t)Q * (size_t)D * sizeof *q);
    unsigned char *live = malloc((size_t)N);
    nmz_coll_new *it = calloc((size_t)N, sizeof *it);
    nmz_coll_hit hits[10];
    int64_t i, j, n, first, want[10], hit10;
    const char *method;
    char ipath[600], one[700];
    int t;
    if (!all || !q || !live || !it) goto out;
    rm_files(path);
    snprintf(ipath, sizeof ipath, "%s.hnsw", path);
    snprintf(one, sizeof one, "%s.one", ipath);
    p.hnsw_min_items = 100;
    p.hnsw_background = 1;
    for (i = 0; i < N; i++) {
        rand_unit(all + i * D, D);
        live[i] = 1;
        it[i].text = "v";
        it[i].len = 1;
        it[i].vec = all + i * D;
    }
    for (i = 0; i < Q; i++) rand_unit(q + i * D, D);
    CHECK_OK(nmz_coll_create(path, &m, &p, &c));
    if (!c) goto out;
    CHECK_OK(nmz_coll_add(c, &m, it, N, &first));
    for (t = 0; t < 3; t++) { /* 1 thread, 1 thread again, 4 threads */
        nmz_coll_build *b = NULL;
        CHECK_OK(nmz_threads_set(t < 2 ? 1 : 4));
        remove(ipath);
        CHECK_OK(nmz_coll_index_begin(c, &b));
        if (!b) continue;
        CHECK_OK(nmz_coll_index_run(b)); /* (writes the index file) */
        CHECK_OK(nmz_coll_index_finish(c, b));
        if (t == 0) {
            remove(one);
            CHECK(rename(ipath, one) == 0);
        } else if (t == 1) {
            CHECK_MSG(same_bytes(ipath, one), "one thread twice: the same index file");
        }
        hit10 = 0;
        for (i = 0; i < Q; i++) {
            brute(all, live, N, D, q + i * D, K, want);
            CHECK_OK(nmz_coll_search(c, q + i * D, K, 0, hits, &n, &method));
            CHECK(n == K && !strcmp(method, "hnsw"));
            for (j = 0; j < n; j++) {
                int64_t r;
                for (r = 0; r < K; r++) hit10 += hits[j].id == want[r];
            }
        }
        CHECK_MSG(hit10 >= Q * K * 9 / 10, "%d thread(s): recall@10 %" PRId64 "/%" PRId64, t < 2 ? 1 : 4, hit10, Q * K);
        if (t != 1) test_note("HNSW of %" PRId64 " vectors of %" PRId64 " built by %d thread(s): recall@10 %.3f", N, D, t < 2 ? 1 : 4,
                              (double)hit10 / (Q * K));
    }
    remove(one);
out:
    nmz_threads_set(0);
    nmz_coll_close(c);
    rm_files(path);
    free(all);
    free(q);
    free(live);
    free(it);
}

/* a model's vectors in a collection, searched with a text's: the nearest of a text is itself */
static void test_coll_model(void) {
    char *a[] = {"text", "32", "16:embed", "16:heads=2", "96:out", "--vocab", "ascii", "--seed", "9"};
    nmz_net *net = model(9, a);
    const char *path = test_path("coll_model.nmzc");
    const char *texts[] = {"the cat sat on the mat", "a dog barks at night", "rain falls in spring",
                           "the stock market fell", "ships sail the sea"};
    nmz_coll *c = NULL;
    nmz_coll_model m;
    char fp[17];
    float v[5][16];
    nmz_coll_new it[5];
    int64_t k, first, n = 0;
    nmz_coll_hit h[5];
    const char *method;
    if (!net) return;
    rm_files(path);
    CHECK_OK(nmz_net_embed_fingerprint(net, fp, sizeof fp));
    m.name = "tiny.nmz";
    m.version = 0;
    m.fingerprint = fp;
    m.dim = nmz_net_embed_dim(net);
    CHECK_OK(nmz_coll_create(path, &m, NULL, &c));
    memset(it, 0, sizeof it);
    for (k = 0; k < 5; k++) {
        CHECK_OK(nmz_net_embed_text(net, texts[k], strlen(texts[k]), NMZ_EMBED_MEAN, v[k], NULL));
        it[k].text = texts[k];
        it[k].len = strlen(texts[k]);
        it[k].vec = v[k];
    }
    if (c) {
        CHECK_OK(nmz_coll_add(c, &m, it, 5, &first));
        for (k = 0; k < 5; k++) {
            CHECK_OK(nmz_coll_search(c, v[k], 1, 0, h, &n, &method));
            CHECK(n == 1 && h[0].id == k && h[0].score > 0.999f);
        }
        nmz_coll_close(c);
    }
    rm_files(path);
    nmz_net_free(net);
}

/* the context layout settings: kept with the model, saved and read back */
static void test_context_settings(void) {
    char *a[] = {"text", "16", "8:embed", "12:lstm", "96:out", "--vocab", "ascii", "--seed", "4"};
    nmz_net *net = model(9, a), *back = NULL;
    const char *path = test_path("coll_ctx.nmz");
    if (!net) return;
    CHECK(nmz_net_context_layout(net) == NULL && nmz_net_context_k(net) == 0);
    CHECK_OK(nmz_net_set_context_layout(net, "Context:\n{context}Q: {question}\nA:"));
    CHECK_OK(nmz_net_set_context_item(net, "[{n}] {text}\n"));
    CHECK_OK(nmz_net_set_context_k(net, 6));
    CHECK_STATUS(nmz_net_set_context_k(net, -1), NMZ_ERR_ARG);
    CHECK_OK(nmz_net_save(net, path));
    CHECK_OK(nmz_net_load(&back, path));
    if (back) {
        CHECK(nmz_net_context_layout(back) && !strcmp(nmz_net_context_layout(back), "Context:\n{context}Q: {question}\nA:"));
        CHECK(nmz_net_context_item(back) && !strcmp(nmz_net_context_item(back), "[{n}] {text}\n"));
        CHECK(nmz_net_context_k(back) == 6);
        CHECK_OK(nmz_net_set_context_layout(back, ""));
        CHECK(nmz_net_context_layout(back) == NULL);
        nmz_net_free(back);
    }
    remove(path);
    nmz_net_free(net);
}

/* the explorer's resolved position (round 6c's fix): pos -1 gives the last, and says which */
static void test_stage_at(void) {
    char *d[] = {"4", "5:relu", "3:softmax", "--loss", "ce"};
    char *a[] = {"text", "16", "8:embed", "12:lstm", "96:out", "--vocab", "ascii", "--seed", "4"};
    nmz_net *net = model(5, d), *t = model(9, a);
    if (net) {
        nmz_tensor x = NMZ_TENSOR_EMPTY;
        int64_t shape[2] = {1, 4};
        float z[2], av[2], in[2];
        nmz_stage_ask ask;
        memset(&ask, 0, sizeof ask);
        ask.stage = 0;
        ask.count = 2;
        ask.input = in;
        ask.z = z;
        ask.a = av;
        if (nmz_tensor_init(&x, 2, shape) == NMZ_OK) {
            x.data[0] = 1, x.data[1] = 2, x.data[2] = 3, x.data[3] = 4;
            int64_t at = -5;
            CHECK_OK(nmz_net_stage_values_at(net, NULL, 0, &x, -1, &ask, 1, &at));
            CHECK(at == 0); /* a vector's one position */
        }
        nmz_tensor_free(&x);
        nmz_net_free(net);
    }
    if (t) {
        int64_t n = 0;
        int *ids = ids_of(t, "hello there", &n);
        float z[2], av[2], in[2];
        nmz_stage_ask ask;
        memset(&ask, 0, sizeof ask);
        ask.stage = 1;
        ask.count = 2;
        ask.input = in;
        ask.z = z;
        ask.a = av;
        if (ids) {
            int64_t at = -5;
            CHECK_OK(nmz_net_stage_values_at(t, ids, n, NULL, -1, &ask, 1, &at));
            CHECK(at == n - 1);
            CHECK_OK(nmz_net_stage_values_at(t, ids, n, NULL, 3, &ask, 1, &at));
            CHECK(at == 3);
        }
        free(ids);
        nmz_net_free(t);
    }
}

const test_case collection_tests[] = {
    {"embed_models", test_embed_models},
    {"embed_refusals", test_embed_refusals},
    {"chunks", test_chunks},
    {"coll_basics", test_coll_basics},
    {"coll_tail", test_coll_tail},
    {"coll_search", test_coll_search},
    {"coll_threads", test_coll_threads},
    {"coll_background", test_coll_background},
    {"coll_build_threads", test_coll_build_threads},
    {"coll_model", test_coll_model},
    {"context_settings", test_context_settings},
    {"stage_at", test_stage_at},
    {NULL, NULL},
};
