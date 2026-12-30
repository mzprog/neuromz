/* test_limits_text.c — 2.3.0: no fixed limits in the texts, the tokenizers, generation and the explain views (see
 * test_limits.c) */
#include "test.h"
#include "internal.h"
#include "explain/explain.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ------------------------------------------------------------ helpers */

/* a character model of text's characters (embedding, RNN, softmax) */
static nmz_net *char_model(const char *text, nmz_vocab **vout) {
    uint32_t *cp = NULL;
    size_t n = 0, bad = 0;
    nmz_vocab *v = NULL;
    nmz_net *net = NULL;
    int64_t in = NMZ_ANY_LENGTH;
    *vout = NULL;
    if (nmz_utf8_decode(text, strlen(text), &cp, &n, &bad) != NMZ_OK) return NULL;
    nmz_vocab_build(&v, cp, n);
    free(cp);
    if (!v) return NULL;
    if (nmz_net_create(&net, 1, &in, 5) != NMZ_OK) {
        nmz_vocab_free(v);
        return NULL;
    }
    nmz_net_add(net, nmz_layer_embedding(v->size, 4, NMZ_INIT_AUTO));
    nmz_net_add(net, nmz_layer_rnn(6, NMZ_INIT_XAVIER));
    nmz_net_add_dense(net, v->size, NMZ_ACT_SOFTMAX, NMZ_INIT_AUTO);
    nmz_net_set_loss(net, NMZ_LOSS_CROSS_ENTROPY);
    if (nmz_net_build(net) != NMZ_OK || nmz_net_set_vocab(net, v) != NMZ_OK) {
        nmz_net_free(net);
        nmz_vocab_free(v);
        return NULL;
    }
    *vout = v;
    return net;
}

static int write_file(const char *path, const char *text) {
    FILE *f = fopen(path, "wb");
    if (!f) return 0;
    fputs(text, f);
    return fclose(f) == 0;
}

/* GPT-2's bytes_to_unicode, as bpe.c's byte_map: byte b as UTF-8 text */
static void gpt2_byte(int b, char out[5]) {
    static int map[256], made = 0;
    if (!made) {
        int i, n = 0;
        for (i = 0; i < 256; i++) {
            int keep = (i >= '!' && i <= '~') || (i >= 0xA1 && i <= 0xAC) || (i >= 0xAE && i <= 0xFF);
            map[i] = keep ? i : 256 + n++;
        }
        made = 1;
    }
    out[nmz_utf8_encode((uint32_t)map[b], out)] = '\0';
}

/* ------------------------------------------------------------ generation */

/* 17 stop texts (2.2 refused more than 16): the 17th ends the output where it first appears */
static void test_gen_17_stops(void) {
    nmz_vocab *v = NULL;
    nmz_net *net = char_model("the cat sat on the mat. a bat ate a rat.\n", &v);
    nmz_gen_opts g = nmz_gen_defaults();
    char *full = NULL, *cut = NULL, never[16][16], last[4] = "";
    const char *stops[17];
    int k;
    CHECK(net != NULL);
    if (!net) return;
    g.prime = "the ";
    g.length = 40;
    g.seed = 3;
    CHECK_OK(nmz_net_generate(net, &g, &full, NULL));
    for (k = 0; k < 16; k++) { /* texts the model cannot write (not its characters) */
        snprintf(never[k], sizeof never[k], "#%02d", k);
        stops[k] = never[k];
    }
    if (full && strlen(full) > 20) {
        const char *at;
        memcpy(last, full + 15, 3);
        stops[16] = last;
        g.stops = stops;
        g.n_stops = 17;
        CHECK_OK(nmz_net_generate(net, &g, &cut, NULL));
        at = strstr(full, last);
        CHECK(at && cut && strlen(cut) == (size_t)(at - full) && !strncmp(cut, full, strlen(cut)));
    }
    free(full);
    free(cut);
    nmz_net_free(net);
    nmz_vocab_free(v);
}

static int stop_after(void *user) { return ++*(int *)user > 5; }

/* a batch of 100,001 texts (2.2: at most 100,000), and a length past 2.2's 10,000,000 (stopped early) */
static void test_gen_count_length(void) {
    nmz_vocab *v = NULL;
    nmz_net *net = char_model("abcab\n", &v);
    nmz_gen_opts g = nmz_gen_defaults();
    const int count = 100001;
    char **outs = calloc((size_t)count, sizeof *outs), *one = NULL;
    size_t *nc = calloc((size_t)count, sizeof *nc), n1 = 0;
    int r, ok = 1, steps = 0;
    CHECK(net && outs && nc);
    if (net && outs && nc) {
        g.prime = "a";
        g.length = 1;
        CHECK_OK(nmz_net_generate_batch(net, &g, count, outs, nc));
        for (r = 0; r < count; r++) ok &= outs[r] != NULL && nc[r] == 1;
        CHECK(ok);
        g.length = 10000001;
        g.on_step = stop_after;
        g.user = &steps;
        CHECK_OK(nmz_net_generate(net, &g, &one, &n1));
        CHECK(one && n1 == 5);
    }
    for (r = 0; outs && r < count; r++) free(outs[r]);
    free(outs);
    free(nc);
    free(one);
    nmz_net_free(net);
    nmz_vocab_free(v);
}

/* ------------------------------------------------------------ texts */

/* 70,000 distinct characters (2.2: at most 65,536): one vocabulary */
static void test_char_vocab_70000(void) {
    const size_t n = 70000;
    uint32_t *cp = malloc(n * sizeof *cp);
    nmz_vocab *v = NULL, *c = NULL;
    size_t i;
    if (!cp) return;
    for (i = 0; i < n; i++) cp[i] = 0x20000u + (uint32_t)i;
    CHECK_OK(nmz_vocab_build(&v, cp, n));
    CHECK(v && v->size == 70000 && nmz_vocab_index(v, 0x20000u + 69999u) == 69999);
    CHECK_OK(nmz_vocab_create(&c, (int)n, cp, NULL, 0));
    CHECK(c && c->size == 70000);
    nmz_vocab_free(v);
    nmz_vocab_free(c);
    free(cp);
}

/* sequences of 200,000 positions (2.2: at most 100,000) */
static void test_text_seq_len(void) {
    nmz_text_opts o = nmz_text_defaults();
    nmz_dataset *ds = NULL;
    const char *path = test_path("limits_text_seq.txt");
    CHECK(write_file(path, "a short text, one window of it.\n"));
    o.seq_len = 200000;
    CHECK_OK(nmz_dataset_load_text(&ds, path, &o));
    CHECK(ds && ds->n_samples == 1 && ds->n_inputs == 200000);
    nmz_dataset_free(ds);
}

/* an image,text CSV whose image value is longer than 2.2's 1024 bytes: read whole; a CSV missing a column lists its
 * every column whole (2.2: about 320 bytes of them) */
static void test_csv_long_values(void) {
    char dir[2048], *rel, *csv_text, *e;
    const char *base = test_path("limits_text_img"), *csv = test_path("limits_text_img/rows.csv");
    float px[4] = {0.0f, 1.0f, 0.5f, 0.25f};
    nmz_text_opts o = nmz_text_defaults();
    nmz_dataset *ds = NULL;
    size_t at = 0;
    int d, k;
    rel = calloc(1400, 1);
    csv_text = calloc(4096, 1);
    if (!rel || !csv_text) {
        free(rel);
        free(csv_text);
        return;
    }
    CHECK(test_mkdir(base));
    snprintf(dir, sizeof dir, "%s", base);
    for (d = 0; d < 5; d++) { /* five folders of 240 characters: more than 1,200 bytes of relative path */
        char part[241];
        memset(part, 'a' + d, 240);
        part[240] = '\0';
        snprintf(dir + strlen(dir), sizeof dir - strlen(dir), "/%s", part);
        CHECK(test_mkdir(dir));
        at += (size_t)snprintf(rel + at, 1400 - at, "%s/", part);
    }
    snprintf(rel + at, 1400 - at, "x.png");
    snprintf(dir + strlen(dir), sizeof dir - strlen(dir), "/x.png");
    CHECK_OK(nmz_image_save(dir, px, 1, 2, 2));
    CHECK(strlen(rel) > 1024);
    snprintf(csv_text, 4096, "image,text\n%s,hello\n", rel);
    CHECK(write_file(csv, csv_text));
    o.image[0] = 1;
    o.image[1] = 2;
    o.image[2] = 2;
    CHECK_OK(nmz_dataset_load_images(&ds, csv, &o));
    CHECK(ds && ds->n_samples == 1 && ds->x && ds->x[1] == 1.0f);
    nmz_dataset_free(ds);
    ds = NULL;
    /* 30 columns of 70 characters, none named "output": the message names the last one whole */
    at = 0;
    for (k = 0; k < 30; k++) at += (size_t)snprintf(csv_text + at, 4096 - at, "%s%070d", k ? "," : "", k);
    snprintf(csv_text + at, 4096 - at, "\n1,2\n");
    CHECK(write_file(csv, csv_text));
    CHECK_STATUS(nmz_dataset_load_text_csv(&ds, csv, NULL), NMZ_ERR_FORMAT);
    e = strstr(nmz_last_error(), "its columns: ");
    snprintf(dir, sizeof dir, ", %070d)", 29); /* the last column, whole, then the list's end */
    CHECK(e && strstr(e, dir));
    free(rel);
    free(csv_text);
}

/* an image_file callback whose reason fills the buffer it was given: asked again, the reason comes back whole */
static int long_reason(const char *value, char *path, size_t n, char *err, size_t errn, void *user) {
    size_t i, want = 9000;
    (void)value, (void)path, (void)n, (void)user;
    for (i = 0; i + 1 < errn && i < want; i++) err[i] = (char)('a' + i % 26);
    err[i] = '\0';
    return 1;
}

static void test_image_file_reason(void) {
    const char *csv = test_path("limits_text_reason.csv");
    nmz_text_opts o = nmz_text_defaults();
    nmz_dataset *ds = NULL;
    const char *e;
    CHECK(write_file(csv, "image,text\nsomething,hello\n"));
    o.image[0] = 1;
    o.image[1] = 2;
    o.image[2] = 2;
    o.image_file = long_reason;
    CHECK_STATUS(nmz_dataset_load_text_csv(&ds, csv, &o), NMZ_ERR_FORMAT);
    e = strstr(nmz_last_error(), "): ");
    CHECK(e && strlen(e + 3) == 9000);
}

/* ------------------------------------------------------------ tokenizers */

static const char k_text[] = "the cat sat on the mat. the bat ate the rat. that is that.\n";

/* 17 special tokens (2.2: GPT-2 files and lists kept the first 16), 70 in training and in a model file (2.2: at
 * most 64) */
static void test_bpe_specials(void) {
    char names[70][20];
    const char *sp[70];
    nmz_bpe *b = NULL, *back = NULL, *lists = NULL;
    const char *vj = test_path("limits_text_vocab.json"), *mt = test_path("limits_text_merges.txt");
    int k;
    for (k = 0; k < 70; k++) {
        snprintf(names[k], sizeof names[k], "<|s%02d|>", k);
        sp[k] = names[k];
    }
    /* GPT-2's files: 17 specials found again */
    CHECK_OK(nmz_bpe_train(&b, k_text, sizeof k_text - 1, 256 + 17 + 10, sp, 17));
    CHECK(b && nmz_bpe_special_count(b) == 17);
    if (b) {
        CHECK_OK(nmz_bpe_save_gpt2(b, vj, mt));
        CHECK_OK(nmz_bpe_load_gpt2(&back, vj, mt));
        CHECK(back && nmz_bpe_special_count(back) == 17);
    }
    nmz_bpe_free(b);
    nmz_bpe_free(back);
    b = back = NULL;
    /* from lists (a GGUF file's): the 256 bytes and 17 special tokens */
    {
        char *tok[256 + 17], bytes[256][5];
        for (k = 0; k < 256; k++) {
            gpt2_byte(k, bytes[k]);
            tok[k] = bytes[k];
        }
        for (k = 0; k < 17; k++) tok[256 + k] = names[k];
        CHECK_OK(nmz__bpe_from_lists(&lists, tok, 256 + 17, NULL, 0, "lists"));
        CHECK(lists && nmz_bpe_special_count(lists) == 17);
        nmz_bpe_free(lists);
    }
    /* 70 in training, and through a model file */
    CHECK_OK(nmz_bpe_train(&b, k_text, sizeof k_text - 1, 256 + 70 + 10, sp, 70));
    CHECK(b && nmz_bpe_special_count(b) == 70);
    if (b) {
        nmz_net *net = NULL, *loaded = NULL;
        int64_t in = NMZ_ANY_LENGTH;
        const char *path = test_path("limits_text_bpe.nmz");
        CHECK_OK(nmz_net_create(&net, 1, &in, 2));
        if (net) {
            nmz_net_add(net, nmz_layer_embedding(nmz_bpe_size(b), 2, NMZ_INIT_AUTO));
            nmz_net_add(net, nmz_layer_rnn(2, NMZ_INIT_AUTO));
            nmz_net_add_dense(net, nmz_bpe_size(b), NMZ_ACT_SOFTMAX, NMZ_INIT_AUTO);
            nmz_net_set_loss(net, NMZ_LOSS_CROSS_ENTROPY);
            CHECK_OK(nmz_net_build(net));
            CHECK_OK(nmz_net_set_tokenizer(net, b));
            CHECK_OK(nmz_net_save(net, path));
            CHECK_OK(nmz_net_load(&loaded, path));
            CHECK(loaded && nmz_net_tokenizer(loaded) && nmz_bpe_special_count(nmz_net_tokenizer(loaded)) == 70);
        }
        nmz_net_free(net);
        nmz_net_free(loaded);
    }
    nmz_bpe_free(b);
}

/* a token far longer than 2.2's 1024 bytes (a JSON token), 512 (half of a merge) and 4096 (a model file's) */
static void test_bpe_long_token(void) {
    char *big = malloc(6001);
    const char *sp[1];
    nmz_bpe *b = NULL, *back = NULL;
    const char *vj = test_path("limits_text_long_vocab.json"), *mt = test_path("limits_text_long_merges.txt");
    size_t len = 0;
    if (!big) return;
    memset(big, 'q', 6000);
    big[0] = '<';
    big[5999] = '>';
    big[6000] = '\0';
    sp[0] = big;
    CHECK_OK(nmz_bpe_train(&b, k_text, sizeof k_text - 1, 300, sp, 1));
    if (b) {
        CHECK_OK(nmz_bpe_save_gpt2(b, vj, mt));
        CHECK_OK(nmz_bpe_load_gpt2(&back, vj, mt));
        CHECK(back && nmz_bpe_special_count(back) == 1 &&
              nmz_bpe_token(back, nmz_bpe_special_id(back, 0), &len) && len == 6000);
        nmz_bpe_free(back);
        back = NULL;
        { /* a model file holds it whole */
            nmz_net *net = NULL, *loaded = NULL;
            int64_t in = NMZ_ANY_LENGTH;
            const char *path = test_path("limits_text_long.nmz");
            CHECK_OK(nmz_net_create(&net, 1, &in, 2));
            if (net) {
                nmz_net_add(net, nmz_layer_embedding(nmz_bpe_size(b), 2, NMZ_INIT_AUTO));
                nmz_net_add(net, nmz_layer_rnn(2, NMZ_INIT_AUTO));
                nmz_net_add_dense(net, nmz_bpe_size(b), NMZ_ACT_SOFTMAX, NMZ_INIT_AUTO);
                nmz_net_set_loss(net, NMZ_LOSS_CROSS_ENTROPY);
                CHECK_OK(nmz_net_build(net));
                CHECK_OK(nmz_net_set_tokenizer(net, b));
                CHECK_OK(nmz_net_save(net, path));
                CHECK_OK(nmz_net_load(&loaded, path));
                len = 0;
                CHECK(loaded && nmz_bpe_token(nmz_net_tokenizer(loaded), nmz_bpe_special_id(b, 0), &len) && len == 6000);
            }
            nmz_net_free(net);
            nmz_net_free(loaded);
        }
    }
    nmz_bpe_free(b);
    free(big);
}

/* a vocabulary past 2.2's 1,000,000 (training) and 10,000,000 (files) is refused only past 2^24, the float-exact
 * ids */
static void test_bpe_vocab_bound(void) {
    nmz_bpe *b = NULL;
    CHECK_STATUS(nmz_bpe_train(&b, k_text, sizeof k_text - 1, NMZ_MAX_VOCAB + 1, NULL, 0), NMZ_ERR_ARG);
    CHECK(b == NULL);
    /* 1,000,001 asked: trained (the text gives only a few merges) */
    CHECK_OK(nmz_bpe_train(&b, k_text, sizeof k_text - 1, 1000001, NULL, 0));
    CHECK(b && nmz_bpe_size(b) > 256 && nmz_bpe_size(b) < 1000);
    nmz_bpe_free(b);
}

/* ------------------------------------------------------------ the views */

typedef struct lines {
    size_t longest;
    int n;
} lines;

static void on_line(const char *line, void *user) {
    lines *l = user;
    size_t n = strlen(line);
    if (n > l->longest) l->longest = n;
    l->n++;
}

/* a token's label in a view is whole, however long (2.2: 64 or 160 bytes); a line past 1024 bytes is whole */
static void test_view_long_label(void) {
    char *big = malloc(3001);
    const char *sp[1];
    nmz_bpe *b = NULL;
    nmz__units u;
    nmz__ex_view v;
    lines got = {0, 0};
    if (!big) return;
    memset(big, 'z', 3000);
    big[0] = '<';
    big[2999] = '>';
    big[3000] = '\0';
    sp[0] = big;
    CHECK_OK(nmz_bpe_train(&b, k_text, sizeof k_text - 1, 300, sp, 1));
    if (b) {
        const char *a, *c;
        u.v = NULL;
        u.bpe = b;
        nmz__ex_begin(&v, NULL, on_line, &got);
        a = nmz__ex_label(&u, nmz_bpe_special_id(b, 0));
        c = nmz__ex_label(&u, 'a');
        CHECK(strlen(a) == 3000 && !strcmp(a, big) && !strcmp(c, "a"));
        nmz__ex_printf("%s|%s\n", a, a);
        CHECK_OK(nmz__ex_end(&v));
        CHECK(got.n == 1 && got.longest == 6001);
    }
    nmz_bpe_free(b);
    free(big);
}

/* a token's label in nmz_net_unit_label is whole in a buffer of nmz_net_unit_label_size bytes, however long (2.2 and
 * the server cut it at 63 bytes); a smaller buffer cuts it at a whole piece */
static void test_unit_label_whole(void) {
    char *big = malloc(3001), *want = malloc(9001), *buf;
    const char *sp[1];
    nmz_bpe *b = NULL;
    nmz_net *net = NULL;
    int64_t in = NMZ_ANY_LENGTH;
    size_t i, w = 0, need;
    if (!big || !want) {
        free(big);
        free(want);
        return;
    }
    for (i = 0; i < 3000; i++) big[i] = i % 3 == 0 ? ' ' : i % 3 == 1 ? 'q' : '\n'; /* a space, a letter, a line end */
    big[3000] = '\0';
    for (i = 0; i < 3000; i++) w += (size_t)sprintf(want + w, "%s", i % 3 == 0 ? "\xe2\x90\xa3" : i % 3 == 1 ? "q" : "\xe2\x8f\x8e");
    sp[0] = big;
    CHECK_OK(nmz_bpe_train(&b, k_text, sizeof k_text - 1, 300, sp, 1));
    if (b && nmz_net_create(&net, 1, &in, 2) == NMZ_OK) {
        int id = nmz_bpe_special_id(b, 0);
        nmz_net_add(net, nmz_layer_embedding(nmz_bpe_size(b), 2, NMZ_INIT_AUTO));
        nmz_net_add(net, nmz_layer_rnn(2, NMZ_INIT_AUTO));
        nmz_net_add_dense(net, nmz_bpe_size(b), NMZ_ACT_SOFTMAX, NMZ_INIT_AUTO);
        nmz_net_set_loss(net, NMZ_LOSS_CROSS_ENTROPY);
        CHECK_OK(nmz_net_build(net));
        CHECK_OK(nmz_net_set_tokenizer(net, b));
        need = nmz_net_unit_label_size(net, id, 0);
        CHECK_MSG(need == w + 1, "%zu bytes, %zu wanted", need, w + 1);
        if ((buf = malloc(need)) != NULL) {
            CHECK(!strcmp(nmz_net_unit_label(net, id, 0, buf, need), want));
            nmz_net_unit_label(net, id, 0, buf, need - 1); /* one byte short: cut before the last piece */
            CHECK(strlen(buf) == w - 3 && !strncmp(buf, want, w - 3));
            free(buf);
        }
        need = nmz_net_unit_label_size(net, id, 1); /* ASCII: '_', a letter, "\n" */
        CHECK(need == 1000 * 4 + 1);
        CHECK(nmz_net_unit_label_size(net, 'a', 0) == 2 && nmz_net_unit_label_size(net, 999999, 0) == 8); /* "#999999" */
    }
    nmz_net_free(net);
    nmz_bpe_free(b);
    free(big);
    free(want);
}

/* the test for quotes reads a field's own bytes, all of them and no more (2.3 before: strcspn, which reads on past
 * the field to the next comma or NUL; the document's text ends in a NUL, so nothing showed here, but the scan was
 * not the field's): a NUL and then a comma inside a field is still quoted when a column is replaced */
static void test_csv_field_nul(void) {
    static const char in[] = "text,image\n\"a\0,b\",one.png\n";
    static const char want[] = "text,image\n\"a\0,b\",x\n";
    const char *repl[1] = {"x"}, *csv = test_path("limits_text_nul.csv");
    char *out = NULL;
    size_t len = 0;
    FILE *f = fopen(csv, "wb");
    if (!f) return;
    fwrite(in, 1, sizeof in - 1, f);
    fclose(f);
    CHECK_OK(nmz_csv_replace_column(csv, "image", repl, &out, &len));
    CHECK_MSG(out && len == sizeof want - 1 && !memcmp(out, want, len), "%zu bytes", len);
    free(out);
    remove(csv);
}

/* top-k sampling without the memory for it fails with a message: before, it sampled from every token instead */
typedef struct topk_case {
    const float *z;
    double *probs;
    int V;
} topk_case;

static int topk_refused(void *arg) {
    const topk_case *t = arg;
    nmz_rng r;
    int k;
    nmz_rng_seed(&r, 3, 0);
    k = nmz__sample_next(t->z, t->V, 1.0, 2, &r, t->probs);
    return k == -1 && strstr(nmz_last_error(), "out of memory for top-k sampling") != NULL;
}

static void test_topk_no_memory(void) {
    topk_case t;
    float *z;
    int k, r;
    t.V = 1 << 23; /* the selection's copy: 64 MiB, more than the child's room (and past glibc's largest mmap
                    * threshold, so it is never taken from memory the heap already holds) */
    z = malloc((size_t)t.V * sizeof *z);
    t.probs = malloc((size_t)t.V * sizeof *t.probs);
    if (!z || !t.probs) {
        free(z);
        free(t.probs);
        return;
    }
    for (k = 0; k < t.V; k++) z[k] = (float)(k % 7);
    t.z = z;
    memset(t.probs, 0, (size_t)t.V * sizeof *t.probs); /* (its pages made, before the limit) */
    r = test_limited((size_t)4 << 20, topk_refused, &t);
    if (r >= 0) CHECK_MSG(r == 1, "top-k sampled without its memory, or failed without saying why");
    else test_note("skipped: no address-space limit here (a sanitizer build, or not Linux)");
    free(z);
    free(t.probs);
}

const test_case limits_text_tests[] = {
    {"limits_text/gen_17_stops", test_gen_17_stops},
    {"limits_text/gen_count_length", test_gen_count_length},
    {"limits_text/char_vocab_70000", test_char_vocab_70000},
    {"limits_text/text_seq_len", test_text_seq_len},
    {"limits_text/csv_long_values", test_csv_long_values},
    {"limits_text/image_file_reason", test_image_file_reason},
    {"limits_text/bpe_specials", test_bpe_specials},
    {"limits_text/bpe_long_token", test_bpe_long_token},
    {"limits_text/bpe_vocab_bound", test_bpe_vocab_bound},
    {"limits_text/view_long_label", test_view_long_label},
    {"limits_text/unit_label_whole", test_unit_label_whole},
    {"limits_text/csv_field_nul", test_csv_field_nul},
    {"limits_text/topk_no_memory", test_topk_no_memory},
    {NULL, NULL}};
