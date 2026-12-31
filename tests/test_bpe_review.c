/* test_bpe_review.c — round 6a: the rules a tokenizer `new --bpe` learns under (digits, runs of one symbol,
 * symbols apart from letters), required tokens, the recipe kept in the model file, removing tokens and refilling
 * their places, the refusal on a trained model, tokenize, a unit found from its label, a model's kind, and the
 * validation loss of each part of a joined validation set. */
#include "internal.h"
#include "test.h"

#include <stdlib.h>
#include <string.h>

/* a text with words that repeat, contractions, runs of one symbol, numbers */
static char *corpus(size_t *n) {
    static const char *const words[] = {"the", "cat", "sat", "on", "mat", "dog", "ran", "far", "away", "home",
                                        "it's", "don't", "we'll", "they're", "....", "------", "!!!!!", "2026",
                                        "31415", "a", "little", "girl", "named", "lily", "loved", "to", "play"};
    size_t cap = 400000, at = 0;
    char *t = malloc(cap);
    unsigned x = 12345;
    int i;
    if (!t) return NULL;
    static const char *const syl[] = {"ka", "lo", "mi", "ne", "su", "ta", "ri", "po", "ve", "do", "gu", "zi",
                                      "fa", "he", "jo", "bu", "qe", "wy", "xo", "ce", "an", "el", "or", "ust"};
    for (i = 0; i < 9000 && at + 64 < cap; i++) {
        x = x * 1103515245u + 12345u;
        if ((x >> 16) % 3) { /* a word made of syllables */
            int k, ns = 1 + (int)((x >> 4) % 3);
            unsigned y = x;
            for (k = 0; k < ns; k++) {
                y = y * 1103515245u + 12345u;
                at += (size_t)snprintf(t + at, cap - at, "%s", syl[(y >> 10) % (sizeof syl / sizeof syl[0])]);
            }
            at += (size_t)snprintf(t + at, cap - at, "%s", i % 13 == 12 ? ".\n" : " ");
        } else {
            at += (size_t)snprintf(t + at, cap - at, "%s%s", words[(x >> 8) % (sizeof words / sizeof words[0])],
                                   i % 13 == 12 ? ".\n" : " ");
        }
    }
    *n = at;
    return t;
}

static const char *write_corpus(const char *name) {
    static char path[1024];
    size_t n = 0;
    char *t = corpus(&n);
    FILE *f;
    snprintf(path, sizeof path, "%s", test_path(name));
    if (!t || !(f = fopen(path, "wb"))) {
        free(t);
        return NULL;
    }
    fwrite(t, 1, n, f);
    fclose(f);
    free(t);
    return path;
}

/* the longest run of one byte c in any token */
static size_t longest_run(const nmz_bpe *b, unsigned char c) {
    size_t best = 0;
    int i;
    for (i = 0; i < nmz_bpe_size(b); i++) {
        size_t len = 0, k, run = 0;
        const unsigned char *t = nmz_bpe_token(b, i, &len);
        if (nmz_bpe_is_special(b, i)) continue;
        for (k = 0; k < len; k++) {
            run = t[k] == c ? run + 1 : 0;
            if (run > best) best = run;
        }
    }
    return best;
}

/* a token that joins an apostrophe with a letter */
static int has_quote_letter(const nmz_bpe *b) {
    int i;
    for (i = 0; i < nmz_bpe_size(b); i++) {
        size_t len = 0, k;
        const unsigned char *t = nmz_bpe_token(b, i, &len);
        int q = 0, l = 0;
        if (nmz_bpe_is_special(b, i)) continue;
        for (k = 0; k < len; k++) {
            q |= t[k] == '\'';
            l |= (t[k] | 32) >= 'a' && (t[k] | 32) <= 'z';
        }
        if (q && l) return 1;
    }
    return 0;
}

static int has_digit_pair(const nmz_bpe *b) {
    int i;
    for (i = 0; i < nmz_bpe_size(b); i++) {
        size_t len = 0, k, d = 0;
        const unsigned char *t = nmz_bpe_token(b, i, &len);
        for (k = 0; k < len; k++) d += t[k] >= '0' && t[k] <= '9';
        if (d >= 2) return 1;
    }
    return 0;
}

static void test_rules(void) {
    static const char *const sp[1] = {"<|endoftext|>"};
    size_t n = 0;
    char *t = corpus(&n);
    nmz_bpe *g = NULL, *r = NULL, *z = NULL;
    nmz_bpe_build_opts o = nmz_bpe_build_defaults();
    int *a = NULL, *c = NULL;
    size_t na = 0, nc = 0;
    if (!t) return;
    /* GPT-2's way (nmz_bpe_train): long runs, "'s", numbers in groups */
    CHECK_OK(nmz_bpe_train(&g, t, n, 600, sp, 1));
    /* the defaults: runs of at most 4, symbols apart */
    o.vocab_size = 600;
    o.specials = sp;
    o.n_specials = 1;
    CHECK_OK(nmz_bpe_build(&r, t, n, &o));
    if (g && r) {
        CHECK(longest_run(g, '-') == 6 && longest_run(g, '!') == 5);
        CHECK(longest_run(r, '-') <= 4 && longest_run(r, '!') <= 4 && longest_run(r, '.') <= 4);
        CHECK(has_quote_letter(g) && !has_quote_letter(r));
        CHECK(has_digit_pair(g) && has_digit_pair(r)); /* grouped digits by default */
        CHECK(nmz_bpe_size(r) == 600 && nmz_bpe_digits(r) == NMZ_BPE_DIGITS_GROUPED);
        CHECK(nmz_bpe_special_id(r, 0) == nmz_bpe_find(r, "<|endoftext|>"));
    }
    /* the rules off: GPT-2's way exactly (the same merges as nmz_bpe_train) */
    o.rules.max_repeat = 0;
    o.rules.symbols_apart = 0;
    CHECK_OK(nmz_bpe_build(&z, t, n, &o));
    if (g && z) {
        CHECK(nmz_bpe_size(z) == nmz_bpe_size(g) && nmz_bpe_merge_count(z) == nmz_bpe_merge_count(g));
        CHECK_OK(nmz_bpe_encode(g, t, n, 1, &a, &na));
        CHECK_OK(nmz_bpe_encode(z, t, n, 1, &c, &nc));
        CHECK(na == nc && a && c && !memcmp(a, c, na * sizeof *a));
        free(a);
        free(c);
    }
    nmz_bpe_free(z);
    z = NULL;
    /* digits one by one, and in groups of 2 */
    o.rules = nmz_bpe_rules_defaults();
    o.rules.digits = 1;
    CHECK_OK(nmz_bpe_build(&z, t, n, &o));
    if (z) {
        CHECK(!has_digit_pair(z) && nmz_bpe_digits(z) == 1);
        CHECK_OK(nmz_bpe_encode(z, " 2026", 5, 1, &a, &na));
        CHECK(na == 5); /* the space, then each digit */
        free(a);
    }
    nmz_bpe_free(z);
    z = NULL;
    o.rules.digits = 2;
    CHECK_OK(nmz_bpe_build(&z, t, n, &o));
    if (z) {
        CHECK_OK(nmz_bpe_encode(z, "31415", 5, 1, &a, &na));
        CHECK(na == 3); /* 31 41 5 */
        free(a);
    }
    nmz_bpe_free(z);
    z = NULL;
    o.rules.max_repeat = -1;
    CHECK_STATUS(nmz_bpe_build(&z, t, n, &o), NMZ_ERR_ARG);
    nmz_bpe_free(g);
    nmz_bpe_free(r);
    free(t);
}

static int encodes_whole(const nmz_bpe *b, const char *s) {
    int *ids = NULL, ok;
    size_t m = 0, len = 0;
    const unsigned char *t;
    if (nmz_bpe_encode(b, s, strlen(s), 1, &ids, &m) != NMZ_OK) return 0;
    t = m == 1 ? nmz_bpe_token(b, ids[0], &len) : NULL;
    ok = t && len == strlen(s) && !memcmp(t, s, len);
    free(ids);
    return ok;
}

static void test_required(void) {
    static const char *const sp[1] = {"<|endoftext|>"};
    static const char *const req[] = {"zyxwvut", "<|user|>", "e.g.", "catdog", "x"};
    size_t n = 0;
    char *t = corpus(&n);
    nmz_bpe *b = NULL;
    nmz_bpe_build_opts o = nmz_bpe_build_defaults();
    int *ids = NULL, i, special_user;
    size_t m = 0;
    char **tok = NULL;
    int nt = 0;
    if (!t) return;
    o.vocab_size = 500;
    o.specials = sp;
    o.n_specials = 1;
    o.required = req;
    o.n_required = 5;
    CHECK_OK(nmz_bpe_build(&b, t, n, &o));
    if (b) {
        CHECK(nmz_bpe_size(b) == 500);
        CHECK(encodes_whole(b, "zyxwvut") && encodes_whole(b, " zyxwvut") && encodes_whole(b, "catdog") &&
              encodes_whole(b, " catdog"));
        CHECK(nmz_bpe_is_required(b, nmz_bpe_find(b, " zyxwvut")) && !nmz_bpe_is_required(b, nmz_bpe_find(b, " the")));
        /* the ones the pre-tokenizer cuts: special tokens, the end of a text still the first */
        special_user = nmz_bpe_find(b, "<|user|>");
        CHECK(nmz_bpe_is_special(b, special_user) && nmz_bpe_is_special(b, nmz_bpe_find(b, "e.g.")));
        CHECK(nmz_bpe_special_id(b, 0) == nmz_bpe_find(b, "<|endoftext|>") && nmz_bpe_special_count(b) == 4);
        CHECK(nmz_bpe_is_special(b, nmz_bpe_find(b, " e.g."))); /* (starts with a letter: with a space too) */
        CHECK(nmz_bpe_find(b, " <|user|>") < 0); /* (starts with a symbol: no form with a space) */
        CHECK_OK(nmz_bpe_encode(b, "hi <|user|> zyxwvut", 19, 1, &ids, &m));
        CHECK(m >= 3 && ids[m - 1] == nmz_bpe_find(b, " zyxwvut"));
        for (i = 0; i < (int)m; i++)
            if (ids[i] == special_user) break;
        CHECK(i < (int)m);
        free(ids);
        {
            int l = -1, r = -1;
            CHECK(nmz_bpe_token_parts(b, nmz_bpe_find(b, " zyxwvut"), &l, &r) && l >= 0 && r >= 0);
            CHECK(!nmz_bpe_token_parts(b, 'a', &l, &r) && !nmz_bpe_token_parts(b, special_user, NULL, NULL));
        }
    }
    nmz_bpe_free(b);
    b = NULL;
    /* too few places for them */
    o.vocab_size = 258;
    CHECK_STATUS(nmz_bpe_build(&b, t, n, &o), NMZ_ERR_ARG);
    nmz_bpe_free(b);
    /* the file format */
    {
        static const char f[] = "\xEF\xBB\xBF  hello  \r\n\n\\sthe\n# x\ta\\\\b\\q\\t\\n\n   \n";
        CHECK_OK(nmz_bpe_required_parse(f, sizeof f - 1, &tok, &nt));
        CHECK(nt == 3);
        if (nt == 3) CHECK(!strcmp(tok[0], "hello") && !strcmp(tok[1], " the") && !strcmp(tok[2], "# x\ta\\b\\q\t\n"));
        nmz_bpe_required_free(tok, nt);
    }
    free(t);
}

static void test_sha256(void) {
    char h[65];
    nmz__sha256_hex("abc", 3, h);
    CHECK(!strcmp(h, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"));
    nmz__sha256_hex("", 0, h);
    CHECK(!strcmp(h, "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"));
    nmz__sha256_hex("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq", 56, h);
    CHECK(!strcmp(h, "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"));
}

static void quiet(const char *line, void *user) { (void)line, (void)user; }

/* `new text ... --bpe N --vocab FILE` with the given extra options */
static nmz_net *new_bpe_out(const char *path, int size, int out_size, char **extra, int n_extra) {
    char sz[16], *a[24];
    int n = 0, i;
    nmz_net *net = NULL;
    nmz_model_env env;
    memset(&env, 0, sizeof env);
    env.print = quiet;
    snprintf(sz, sizeof sz, "%d", size);
    a[n++] = "text";
    a[n++] = "16";
    a[n++] = "16:embed";
    a[n++] = "16:heads=2";
    a[n++] = sz;
    a[n - 1] = NULL; /* (the out layer below) */
    {
        static char out[24];
        snprintf(out, sizeof out, "%d:out", out_size);
        a[n - 1] = out;
    }
    a[n++] = "--vocab";
    a[n++] = (char *)path;
    a[n++] = "--bpe";
    a[n++] = sz;
    a[n++] = "--seed";
    a[n++] = "3";
    for (i = 0; i < n_extra; i++) a[n++] = extra[i];
    if (nmz_model_new(n, a, &env, &net) != NMZ_OK) {
        fprintf(stderr, "  new: %s\n", nmz_last_error());
        return NULL;
    }
    return net;
}

static nmz_net *new_bpe(const char *path, int size, char **extra, int n_extra) {
    return new_bpe_out(path, size, size, extra, n_extra);
}

static int has_bytes(const nmz_bpe *b, const unsigned char *p, size_t n) {
    int i;
    for (i = 0; i < nmz_bpe_size(b); i++) {
        size_t len = 0;
        const unsigned char *t = nmz_bpe_token(b, i, &len);
        if (len == n && !memcmp(t, p, n)) return 1;
    }
    return 0;
}

static void test_recipe_and_remove(void) {
    const char *path = write_corpus("review-corpus.txt");
    char *extra[] = {"--require", "zyxwvut", "--max-repeat", "3"};
    char mp[1024];
    nmz_net *net, *back = NULL;
    const nmz_bpe *b;
    nmz_bpe_recipe rc;
    int id, *going = NULL, n_going = 0, *added = NULL, n_added = 0, i, size, long_id = -1, n_gone = 0;
    unsigned char *gone[64];
    size_t gone_len[64];
    if (!path) return;
    net = new_bpe(path, 420, extra, 4);
    CHECK(net != NULL);
    if (!net) return;
    b = nmz_net_tokenizer(net);
    size = nmz_bpe_size(b);
    CHECK(size == 420);
    CHECK(nmz_bpe_get_recipe(b, &rc) && !strcmp(rc.data, path) && rc.size == 420 && rc.rules.max_repeat == 3 &&
          rc.rules.symbols_apart == 1 && rc.n_required == 1 && rc.n_removed == 0 && strlen(rc.sha256) == 64);
    CHECK(!nmz_net_trained(net));
    CHECK(!strcmp(nmz_net_kind_name(net), "text"));
    /* saved and read back: the recipe too */
    snprintf(mp, sizeof mp, "%s", test_path("review-model.nmz"));
    CHECK_OK(nmz_net_save(net, mp));
    CHECK_OK(nmz_net_load(&back, mp));
    if (back) {
        nmz_bpe_recipe r2;
        CHECK(nmz_bpe_get_recipe(nmz_net_tokenizer(back), &r2) && !strcmp(r2.sha256, rc.sha256) && r2.size == 420 &&
              r2.rules.max_repeat == 3 && r2.n_required == 1);
        nmz_net_free(back);
        back = NULL;
    }
    /* what cannot go */
    id = 'a';
    CHECK_STATUS(nmz_net_vocab_remove_check(net, &id, 1, NULL, &going, &n_going), NMZ_ERR_ARG);
    CHECK(strstr(nmz_last_error(), "256 byte tokens") != NULL);
    id = nmz_bpe_find(b, "<|endoftext|>");
    CHECK_STATUS(nmz_net_vocab_remove_check(net, &id, 1, NULL, &going, &n_going), NMZ_ERR_ARG);
    id = nmz_bpe_find(b, " zyxwvut");
    CHECK_STATUS(nmz_net_vocab_remove_check(net, &id, 1, NULL, &going, &n_going), NMZ_ERR_ARG);
    CHECK(strstr(nmz_last_error(), "required") != NULL);
    id = 99999;
    CHECK_STATUS(nmz_net_vocab_remove_check(net, &id, 1, NULL, &going, &n_going), NMZ_ERR_ARG);
    /* a token goes with the tokens built on it: the first part of the longest learned token, all the way down */
    {
        int best = -1, l = -1, r = -1, k;
        size_t bl = 0;
        for (k = 256; k < nmz_bpe_size(b); k++) {
            size_t len = 0;
            nmz_bpe_token(b, k, &len);
            if (!nmz_bpe_is_special(b, k) && !nmz_bpe_is_required(b, k) && len > bl) {
                bl = len;
                best = k;
            }
        }
        long_id = best;
        id = best;
        while (id >= 256 && nmz_bpe_token_parts(b, id, &l, &r) && l >= 256) id = l;
        CHECK(id >= 256 && id != best);
    }
    CHECK_OK(nmz_net_vocab_remove_check(net, &id, 1, NULL, &going, &n_going));
    CHECK(n_going > 1 && n_going <= 64);
    if (n_going > 64) n_going = 64;
    n_gone = n_going;
    for (i = 0; i < n_going; i++) {
        size_t len = 0;
        const unsigned char *t = nmz_bpe_token(b, going[i], &len);
        gone[i] = malloc(len + 1);
        if (gone[i]) memcpy(gone[i], t, len);
        gone_len[i] = len;
    }
    {
        int saw_long = 0;
        for (i = 0; i < n_going; i++) saw_long |= going[i] == long_id;
        CHECK(saw_long);
    }
    free(going);
    going = NULL;
    CHECK_OK(nmz_net_vocab_remove(net, &id, 1, NULL, &added, &n_added));
    b = nmz_net_tokenizer(net);
    CHECK(nmz_bpe_size(b) == size && n_added == n_going);
    for (i = 0; i < n_going; i++) CHECK(gone[i] && !has_bytes(b, gone[i], gone_len[i]));
    CHECK(encodes_whole(b, " zyxwvut")); /* still there */
    CHECK(nmz_bpe_get_recipe(b, &rc) && rc.n_removed == n_going && rc.size == 420);
    free(added);
    added = NULL;
    /* again: the removed ones stay removed */
    id = nmz_bpe_find(b, " ka");
    CHECK(id >= 256);
    if (id >= 256) {
        CHECK_OK(nmz_net_vocab_remove(net, &id, 1, NULL, &added, &n_added));
        b = nmz_net_tokenizer(net);
        CHECK(nmz_bpe_size(b) == size && n_added > 0 && nmz_bpe_find(b, " ka") < 0);
        for (i = 0; i < n_going; i++) CHECK(gone[i] && !has_bytes(b, gone[i], gone_len[i]));
        free(added);
        added = NULL;
    }
    /* saved and read back after a removal: the same tokens, the same encoding */
    CHECK_OK(nmz_net_save(net, mp));
    CHECK_OK(nmz_net_load(&back, mp));
    if (back) {
        const nmz_bpe *c = nmz_net_tokenizer(back);
        int *x = NULL, *y = NULL;
        size_t nx = 0, ny = 0;
        static const char s[] = "the cat sat on the mat. it's 2026!!!!! ------ zyxwvut";
        CHECK(nmz_bpe_size(c) == size);
        CHECK_OK(nmz_bpe_encode(b, s, sizeof s - 1, 1, &x, &nx));
        CHECK_OK(nmz_bpe_encode(c, s, sizeof s - 1, 1, &y, &ny));
        CHECK(nx == ny && x && y && !memcmp(x, y, nx * sizeof *x));
        free(x);
        free(y);
        nmz_net_free(back);
        back = NULL;
    }
    /* the text changed: refused, nothing changed */
    {
        FILE *f = fopen(path, "ab");
        if (f) {
            fputs("more text", f);
            fclose(f);
        }
        id = nmz_bpe_find(b, " lo");
        CHECK_STATUS(nmz_net_vocab_remove_check(net, &id, 1, NULL, &going, &n_going), NMZ_ERR_STATE);
        CHECK(strstr(nmz_last_error(), "has changed") != NULL);
        remove(path);
        CHECK_STATUS(nmz_net_vocab_remove(net, &id, 1, NULL, &added, &n_added), NMZ_ERR_IO);
        CHECK(strstr(nmz_last_error(), "not available") != NULL && nmz_bpe_size(nmz_net_tokenizer(net)) == size);
    }
    /* trained: refused, saying why */
    path = write_corpus("review-corpus.txt");
    net->step = 1;
    CHECK(nmz_net_trained(net));
    CHECK_STATUS(nmz_net_vocab_remove_check(net, &id, 1, NULL, &going, &n_going), NMZ_ERR_STATE);
    CHECK(strstr(nmz_last_error(), "has been trained (1 step)") != NULL);
    for (i = 0; i < n_gone; i++) free(gone[i]);
    nmz_net_free(net);
    /* a tokenizer without a recipe (nmz_bpe_train): refused */
    {
        nmz_net *m = new_bpe(path, 300, NULL, 0);
        nmz_bpe *plain = NULL;
        size_t n = 0;
        char *t = corpus(&n);
        static const char *const sp[1] = {"<|endoftext|>"};
        if (m && t && nmz_bpe_train(&plain, t, n, 300, sp, 1) == NMZ_OK) {
            CHECK_OK(nmz_net_set_tokenizer(m, plain));
            id = 300 - 2;
            CHECK_STATUS(nmz_net_vocab_remove_check(m, &id, 1, NULL, &going, &n_going), NMZ_ERR_STATE);
            CHECK(strstr(nmz_last_error(), "keeps no record") != NULL);
        }
        nmz_bpe_free(plain);
        free(t);
        nmz_net_free(m);
    }
    remove(path);
    remove(mp);
}

/* a removal takes only what the check lists: every other token keeps its id and bytes; as many come as went, in
 * their ids; twice over; and a token a required one is built on is refused before anything is asked */
typedef struct snap {
    unsigned char **t;
    size_t *n;
    int size;
} snap;

static int snap_take(snap *s, const nmz_bpe *b) {
    int i;
    s->size = nmz_bpe_size(b);
    s->t = calloc((size_t)s->size, sizeof *s->t);
    s->n = calloc((size_t)s->size, sizeof *s->n);
    if (!s->t || !s->n) return 0;
    for (i = 0; i < s->size; i++) {
        const unsigned char *p = nmz_bpe_token(b, i, &s->n[i]);
        if (!(s->t[i] = malloc(s->n[i] + 1))) return 0;
        memcpy(s->t[i], p, s->n[i]);
    }
    return 1;
}

static void snap_free(snap *s) {
    int i;
    for (i = 0; s->t && i < s->size; i++) free(s->t[i]);
    free(s->t);
    free(s->n);
    memset(s, 0, sizeof *s);
}

static int in_list(const int *v, int n, int x) {
    int i;
    for (i = 0; i < n; i++)
        if (v[i] == x) return 1;
    return 0;
}

/* one removal of `id` checked against the tokenizer before it: 1 when every rule held */
static int remove_one(nmz_net *net, int id, const char *round) {
    const nmz_bpe *b = nmz_net_tokenizer(net);
    snap before;
    int *going = NULL, n_going = 0, *added = NULL, n_added = 0, i, ok = 1, kept = 1, fresh = 1;
    memset(&before, 0, sizeof before);
    if (!snap_take(&before, b)) return 0;
    CHECK_OK(nmz_net_vocab_remove_check(net, &id, 1, NULL, &going, &n_going));
    CHECK_MSG(n_going >= 2, "%s: the token and one built on it (%d)", round, n_going);
    CHECK_OK(nmz_net_vocab_remove(net, &id, 1, NULL, &added, &n_added));
    b = nmz_net_tokenizer(net);
    CHECK_MSG(n_added == n_going, "%s: %d added, %d went", round, n_added, n_going);
    if (n_added != n_going || !added || !going) ok = 0;
    for (i = 0; ok && i < n_added; i++) ok = in_list(going, n_going, added[i]);
    CHECK_MSG(ok, "%s: the new tokens are in the places that went", round);
    CHECK(nmz_bpe_size(b) == before.size);
    for (i = 0; i < before.size && i < nmz_bpe_size(b); i++) {
        size_t n = 0;
        const unsigned char *t = nmz_bpe_token(b, i, &n);
        if (in_list(going, n_going, i)) {
            int k;
            /* a new token: not the one that went, nor any other's bytes */
            if (n == before.n[i] && !memcmp(t, before.t[i], n)) fresh = 0;
            for (k = 0; k < before.size; k++)
                if (!in_list(going, n_going, k) && before.n[k] == n && !memcmp(before.t[k], t, n)) fresh = 0;
        } else if (n != before.n[i] || memcmp(t, before.t[i], n)) {
            kept = 0;
        }
    }
    CHECK_MSG(kept, "%s: every other token keeps its id and bytes", round);
    CHECK_MSG(fresh, "%s: the places hold new tokens", round);
    {
        static const char s[] = "the cat sat on the mat. it's 2026!!!!! ------ kalomi zyxwvut <|endoftext|>x";
        int *ids = NULL;
        size_t m = 0, dl = 0;
        char *d = NULL;
        CHECK_OK(nmz_bpe_encode(b, s, sizeof s - 1, 1, &ids, &m));
        CHECK_OK(nmz_bpe_decode(b, ids, m, &d, &dl));
        CHECK(d && dl == sizeof s - 1 && !memcmp(d, s, dl));
        free(ids);
        free(d);
    }
    free(going);
    free(added);
    snap_free(&before);
    return kept && fresh && n_added == n_going;
}

static int with_dependents(const nmz_bpe *b, nmz_net *net) {
    int k;
    for (k = 256; k < nmz_bpe_size(b); k++) {
        int *g = NULL, ng = 0;
        if (nmz_bpe_is_special(b, k) || nmz_bpe_is_required(b, k)) continue;
        if (nmz_net_vocab_remove_check(net, &k, 1, NULL, &g, &ng) == NMZ_OK && ng >= 2 && ng <= 8) {
            free(g);
            return k;
        }
        free(g);
    }
    return -1;
}

static void test_remove_keeps_others(void) {
    const char *path = write_corpus("review-keep.txt");
    char *extra[] = {"--require", "zyxwvut"};
    nmz_net *net = path ? new_bpe(path, 450, extra, 2) : NULL;
    int id, round, l = -1, r = -1;
    if (!net) {
        CHECK(net != NULL);
        if (path) remove(path);
        return;
    }
    for (round = 0; round < 3; round++) {
        char name[32];
        snprintf(name, sizeof name, "round %d", round + 1);
        id = with_dependents(nmz_net_tokenizer(net), net);
        CHECK_MSG(id >= 256, "%s: a token with tokens built on it", name);
        if (id < 256) break;
        CHECK(remove_one(net, id, name));
    }
    /* what a required token is built on: refused by the check, before anything is asked */
    {
        const nmz_bpe *b = nmz_net_tokenizer(net);
        int *g = NULL, ng = 0;
        id = nmz_bpe_find(b, " zyxwvut");
        CHECK(id >= 0 && nmz_bpe_token_parts(b, id, &l, &r));
        while (l >= 256 && nmz_bpe_is_required(b, l)) nmz_bpe_token_parts(b, l, &l, &r);
        if (l >= 256 && !nmz_bpe_is_required(b, l)) {
            CHECK_STATUS(nmz_net_vocab_remove_check(net, &l, 1, NULL, &g, &ng), NMZ_ERR_ARG);
            CHECK(strstr(nmz_last_error(), "The required token") != NULL && g == NULL);
        }
    }
    nmz_net_free(net);
    remove(path);
}

/* a text whose every pair is learned: no place left to fill */
static void test_refill_short(void) {
    char path[1024];
    nmz_net *net;
    FILE *f;
    int id;
    snprintf(path, sizeof path, "%s", test_path("review-small.txt"));
    if (!(f = fopen(path, "wb"))) return;
    fputs("ab ab", f);
    fclose(f);
    {
        static const char *const sp1[1] = {"<|endoftext|>"};
        nmz_bpe *t = NULL;
        nmz_bpe_build_opts o = nmz_bpe_build_defaults();
        o.vocab_size = 300;
        o.specials = sp1;
        o.n_specials = 1;
        CHECK_OK(nmz_bpe_build(&t, "ab ab", 5, &o));
        id = t ? nmz_bpe_size(t) : 300;
        CHECK(id < 300);
        nmz_bpe_free(t);
    }
    net = new_bpe_out(path, 300, id, NULL, 0); /* fewer: the text has few pairs */
    if (net) {
        const nmz_bpe *b = nmz_net_tokenizer(net);
        int *added = NULL, n_added = 0;
        id = nmz_bpe_find(b, "ab");
        CHECK(id >= 256);
        CHECK_STATUS(nmz_net_vocab_remove(net, &id, 1, NULL, &added, &n_added), NMZ_ERR_STATE);
        CHECK(strstr(nmz_last_error(), "could be filled: the text has no more pairs") != NULL);
        CHECK(nmz_net_tokenizer(net) == b);
        nmz_net_free(net);
    }
    remove(path);
}

static void test_tokenize(void) {
    const char *path = write_corpus("review-tok.txt");
    nmz_net *net = path ? new_bpe(path, 400, NULL, 0) : NULL;
    nmz_unit_span *sp = NULL;
    int64_t n = 0, k, pos = 0;
    static const char s[] = "the cat<|endoftext|> sat";
    if (net) {
        CHECK_OK(nmz_net_tokenize(net, s, sizeof s - 1, NMZ_TOKENIZE_SPECIAL, &sp, &n));
        for (k = 0; k < n; k++) {
            CHECK(sp[k].at == pos);
            pos += sp[k].len;
        }
        CHECK(pos == (int64_t)(sizeof s - 1));
        for (k = 0; k < n && sp[k].id != nmz_bpe_find(nmz_net_tokenizer(net), "<|endoftext|>"); k++) {
        }
        CHECK(k < n);
        free(sp);
        CHECK_OK(nmz_net_tokenize(net, s, sizeof s - 1, 0, &sp, &n)); /* the special token's text as text */
        for (k = 0; k < n; k++) CHECK(sp[k].id != nmz_bpe_find(nmz_net_tokenizer(net), "<|endoftext|>"));
        free(sp);
        /* a unit from its label */
        CHECK(nmz_net_unit_find(net, "\xe2\x90\xa3the") == nmz_bpe_find(nmz_net_tokenizer(net), " the"));
        CHECK(nmz_net_unit_find(net, " the") == nmz_bpe_find(nmz_net_tokenizer(net), " the"));
        CHECK(nmz_net_unit_find(net, "_the") == nmz_bpe_find(nmz_net_tokenizer(net), " the"));
        CHECK(nmz_net_unit_find(net, "no such token") == -1);
        nmz_net_free(net);
    }
    if (path) remove(path);
    /* a character model: CR LF one unit, a character it lacks an error or -1 */
    {
        char *a[] = {"text", "16", "8:embed", "16:lstm", "96:out", "--vocab", "ascii"};
        nmz_model_env env;
        nmz_net *c = NULL;
        static const char t[] = "ab\r\ncd\xc3\xa9";
        memset(&env, 0, sizeof env);
        env.print = quiet;
        CHECK_OK(nmz_model_new(7, a, &env, &c));
        if (c) {
            CHECK_STATUS(nmz_net_tokenize(c, t, sizeof t - 1, 0, &sp, &n), NMZ_ERR_ARG);
            CHECK_OK(nmz_net_tokenize(c, t, sizeof t - 1, NMZ_TOKENIZE_UNKNOWN, &sp, &n));
            CHECK(n == 6);
            if (n == 6) {
                CHECK(sp[2].at == 2 && sp[2].len == 2 && sp[2].id == nmz_vocab_index(nmz_net_vocab(c), '\n'));
                CHECK(sp[5].id == -1 && sp[5].at == 6 && sp[5].len == 2);
            }
            free(sp);
            CHECK(nmz_net_unit_find(c, "\xe2\x8f\x8e") == nmz_vocab_index(nmz_net_vocab(c), '\n'));
            CHECK(!strcmp(nmz_net_kind_name(c), "text"));
            nmz_net_free(c);
        }
    }
}

/* the validation loss of each part of a joined validation set, from the one pass */
typedef struct parts_seen {
    int calls, n;
    double loss[2], acc[2], whole;
} parts_seen;

static int on_epoch(const nmz_epoch_info *info, void *user) {
    parts_seen *p = user;
    p->calls++;
    p->n = info->n_val_parts;
    if (info->n_val_parts == 2) {
        p->loss[0] = info->val_part_loss[0];
        p->loss[1] = info->val_part_loss[1];
        p->acc[0] = info->val_part_accuracy[0];
        p->acc[1] = info->val_part_accuracy[1];
    }
    p->whole = info->val_loss;
    return 0;
}

static void test_val_parts(void) {
    float x[40 * 2], y[40 * 2];
    nmz_dataset *tr = NULL, *v1 = NULL, *v2 = NULL, *v = NULL;
    nmz_net *net = NULL;
    nmz_train_opts o = nmz_train_defaults();
    parts_seen ps;
    int64_t rows[2] = {10, 30};
    double l1 = NAN, l2 = NAN, a1 = NAN, a2 = NAN;
    int i;
    char *a[] = {"2", "8", "2:softmax"};
    nmz_model_env env;
    memset(&env, 0, sizeof env);
    memset(&ps, 0, sizeof ps);
    for (i = 0; i < 40; i++) {
        x[2 * i] = (float)(i % 7) / 7.0f;
        x[2 * i + 1] = (float)(i % 5) / 5.0f;
        y[2 * i] = x[2 * i] > x[2 * i + 1] ? 1.0f : 0.0f;
        y[2 * i + 1] = 1.0f - y[2 * i];
    }
    CHECK_OK(nmz_dataset_create(&tr, 40, 2, 2, x, y));
    CHECK_OK(nmz_dataset_create(&v1, 10, 2, 2, x, y));
    CHECK_OK(nmz_dataset_create(&v2, 30, 2, 2, x + 20, y + 20));
    env.print = quiet;
    CHECK_OK(nmz_model_new(3, a, &env, &net));
    if (!tr || !v1 || !v2 || !net) goto out;
    {
        const nmz_dataset *vs[2] = {v1, v2};
        CHECK_OK(nmz_dataset_concat(&v, vs, 2));
    }
    CHECK(!strcmp(nmz_net_kind_name(net), "classifier"));
    o.max_epochs = 1; /* (one epoch: its weights are the ones the run ends with) */
    o.batch_size = 8;
    o.on_epoch = on_epoch;
    o.user = &ps;
    o.val_part_rows = rows;
    o.n_val_parts = 2;
    CHECK_OK(nmz_net_train_val(net, tr, v, &o, NULL));
    CHECK(ps.calls == 1 && ps.n == 2);
    CHECK_OK(nmz_net_evaluate(net, v1, &l1, &a1)); /* the parts alone give the same */
    CHECK_OK(nmz_net_evaluate(net, v2, &l2, &a2));
    if (ps.n == 2) {
        CHECK_NEAR(ps.loss[0], l1, 1e-5);
        CHECK_NEAR(ps.loss[1], l2, 1e-5);
        CHECK_NEAR(ps.acc[0], a1, 1e-9);
        CHECK_NEAR(ps.acc[1], a2, 1e-9);
        CHECK_NEAR(ps.whole, (ps.loss[0] * 10 + ps.loss[1] * 30) / 40, 1e-6);
    }
    CHECK(nmz_net_train_config(net)->val_part_rows == NULL); /* never kept */
    rows[1] = 29;
    CHECK_STATUS(nmz_net_train_val(net, tr, v, &o, NULL), NMZ_ERR_ARG);
    CHECK(strstr(nmz_last_error(), "39 rows together") != NULL);
out:
    nmz_net_free(net);
    nmz_dataset_free(tr);
    nmz_dataset_free(v1);
    nmz_dataset_free(v2);
    nmz_dataset_free(v);
}

/* a "bpe_recipe" section of a later version is passed over; a corrupt one refused */
static nmz_status get_raw(nmz_reader *r, void *p, size_t n) {
    return fread(p, 1, n, r->f) == n ? NMZ_OK : (r->err = nmz__fail(NMZ_ERR_FORMAT, "end of file"));
}

static nmz_status read_recipe_bytes(nmz_bpe *b, const unsigned char *bytes, size_t n) {
    /* (nmz_read_u32 counts the bytes it reads in the file reader's own fields after nmz_reader: room for them) */
    union {
        nmz_reader r;
        unsigned char room[4096];
    } u;
    FILE *f = fopen(test_path("review-sec.bin"), "w+b");
    nmz_status s;
    if (!f) return NMZ_ERR_IO;
    fwrite(bytes, 1, n, f);
    rewind(f);
    memset(&u, 0, sizeof u);
    u.r.f = f;
    s = nmz__bpe_recipe_read(b, &u.r, get_raw, n);
    fclose(f);
    remove(test_path("review-sec.bin"));
    return s;
}

static void test_recipe_versions(void) {
    static const char *const sp[1] = {"<|endoftext|>"};
    static const unsigned char later[12] = {2, 0, 0, 0, 9, 9, 9, 9, 9, 9, 9, 9};
    static const unsigned char cut[8] = {1, 0, 0, 0, 200, 0, 0, 0}; /* a name longer than the section */
    nmz_bpe *b = NULL;
    size_t n = 0;
    char *t = corpus(&n);
    if (t && nmz_bpe_train(&b, t, n, 300, sp, 1) == NMZ_OK) {
        CHECK_OK(read_recipe_bytes(b, later, sizeof later));
        CHECK(!nmz_bpe_get_recipe(b, NULL));
        CHECK_STATUS(read_recipe_bytes(b, cut, sizeof cut), NMZ_ERR_FORMAT);
        CHECK(!nmz_bpe_get_recipe(b, NULL));
    }
    nmz_bpe_free(b);
    free(t);
}

/* new's options: --digits, --max-repeat, --no-symbols-apart, --required FILE; refused without --bpe */
static int saw_rules;
static void see_rules(const char *line, void *user) {
    (void)user;
    if (strstr(line, "tokenizer rules") && strstr(line, "digits 1")) saw_rules |= 1;
    if (strstr(line, "required tokens") && strstr(line, "3 tokens")) saw_rules |= 2;
}

static void test_new_options(void) {
    const char *path = write_corpus("review-new.txt");
    char rq[1024], *extra[] = {"--digits", "1", "--max-repeat", "0", "--no-symbols-apart", "--required", rq};
    char *bad[] = {"text", "16", "8:embed", "16:lstm", "96:out", "--vocab", "ascii", "--digits", "1"};
    char *bad2[] = {"text", "16", "8:embed", "16:lstm", "300:out", "--vocab", "x", "--bpe", "300", "--digits", "seven"};
    nmz_net *net = NULL;
    nmz_model_env env;
    FILE *f;
    if (!path) return;
    snprintf(rq, sizeof rq, "%s", test_path("review-required.txt"));
    if (!(f = fopen(rq, "wb"))) return;
    fputs("qwertz\n<|tool|>\n", f);
    fclose(f);
    memset(&env, 0, sizeof env);
    env.print = quiet;
    net = new_bpe(path, 500, extra, 7);
    CHECK(net != NULL);
    if (net) {
        nmz_bpe_recipe rc;
        const nmz_bpe *b = nmz_net_tokenizer(net);
        CHECK(nmz_bpe_get_recipe(b, &rc) && rc.rules.digits == 1 && rc.rules.max_repeat == 0 && !rc.rules.symbols_apart &&
              rc.n_required == 2);
        CHECK(encodes_whole(b, " qwertz") && nmz_bpe_is_special(b, nmz_bpe_find(b, "<|tool|>")));
        CHECK(nmz_bpe_digits(b) == 1 && !has_digit_pair(b));
        nmz_net_free(net);
        net = NULL;
    }
    /* the explanation names them (new_bpe's printer is quiet: once more with one that looks) */
    {
        char sz[] = "500", out[] = "500:out", *a[] = {"text", "16", "16:embed", "16:heads=2", out, "--vocab", (char *)path,
                                                      "--bpe", sz, "--digits", "1", "--required", rq};
        saw_rules = 0;
        env.print = see_rules;
        CHECK_OK(nmz_model_new(13, a, &env, &net));
        CHECK(saw_rules == 3);
        nmz_net_free(net);
        net = NULL;
        env.print = quiet;
    }
    CHECK_STATUS(nmz_model_new(9, bad, &env, &net), NMZ_ERR_ARG);
    CHECK(strstr(nmz_last_error(), "give --bpe N") != NULL);
    CHECK_STATUS(nmz_model_new(11, bad2, &env, &net), NMZ_ERR_ARG);
    CHECK(strstr(nmz_last_error(), "--digits takes") != NULL);
    remove(rq);
    remove(path);
}

const test_case bpe_review_tests[] = {
    {"bpe_review/rules", test_rules},
    {"bpe_review/required", test_required},
    {"bpe_review/sha256", test_sha256},
    {"bpe_review/recipe_and_remove", test_recipe_and_remove},
    {"bpe_review/remove_keeps_others", test_remove_keeps_others},
    {"bpe_review/refill_short", test_refill_short},
    {"bpe_review/tokenize", test_tokenize},
    {"bpe_review/val_parts", test_val_parts},
    {"bpe_review/recipe_versions", test_recipe_versions},
    {"bpe_review/new_options", test_new_options},
    {NULL, NULL},
};
