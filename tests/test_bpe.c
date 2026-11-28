/* test_bpe.c — the byte-level BPE tokenizer (bpe.c, decision 174): GPT-2's
 * pre-token pieces, training, encode/decode round trips (English, Arabic,
 * invalid UTF-8), special tokens, GPT-2's file format both ways, the model
 * file section, text datasets and generation with a tokenizer. */
#include "test.h"

#include <stdlib.h>
#include <string.h>

static const char k_corpus[] =
    "Once upon a time, there was a little girl named Lily. She loved to play outside in the park.\n"
    "One day, she saw a big red ball. \"Can I play with it?\" she asked. Her mom said, \"Yes, you can!\"\n"
    "<|endoftext|>The cat's toy wasn't there; they'll look for it. We've 123 apples and 4567 pears!!\n"
    "<|endoftext|>كان يا ما كان، في قديم الزمان، ولد صغير يحب القراءة. قرأ الولد كتابا جميلا.\n"
    "   indented   text\twith\ttabs and  double  spaces.\n\n\nNew paragraph.";

static nmz_bpe *trained(int size) {
    static const char *const sp[1] = {"<|endoftext|>"};
    nmz_bpe *b = NULL;
    CHECK_OK(nmz_bpe_train(&b, k_corpus, sizeof k_corpus - 1, size, sp, 1));
    return b;
}

static void round_trip(const nmz_bpe *b, const char *text, size_t n, int allow_special) {
    int *ids = NULL;
    size_t m = 0, len = 0;
    char *back = NULL;
    CHECK_OK(nmz_bpe_encode(b, text, n, allow_special, &ids, &m));
    CHECK_OK(nmz_bpe_decode(b, ids, m, &back, &len));
    CHECK(back && len == n && !memcmp(back, text, n));
    free(ids);
    free(back);
}

/* the pieces GPT-2's pattern cuts (as token boundaries of a tokenizer with no merges) */
static void test_pretokenizer(void) {
    nmz_bpe *b = NULL;
    int *ids = NULL;
    size_t m = 0, i;
    char *back = NULL;
    /* with merges for every adjacent pair inside a piece, a piece becomes one
     * token; boundaries are therefore visible: train on the text itself */
    static const char t[] = "Hello world's  big\n\nday 2024!? it'll  x\tend";
    static const char *const sp[1] = {"<|endoftext|>"};
    char three[3 * sizeof t + 64];
    /* three copies (pairs that occur once are never merged), kept apart */
    snprintf(three, sizeof three, "%s<|endoftext|>%s<|endoftext|>%s", t, t, t);
    CHECK_OK(nmz_bpe_train(&b, three, strlen(three), 2000, sp, 1));
    if (!b) return;
    CHECK_OK(nmz_bpe_encode(b, t, sizeof t - 1, 1, &ids, &m));
    /* as GPT-2's tokenizer cuts it (checked with Hugging Face's): "Hello" " world" "'s" " " " big" "\n" "\n"
     * "day" " 2024" "!?" " it" "'ll" " " " x" "\t" "end" — "\n\n" before a word is two pieces: \s+(?!\S) leaves
     * the last white space, and a newline is not the optional space of " ?\p{L}+" */
    {
        static const char *const want[] = {"Hello", " world", "'s", " ", " big", "\n", "\n", "day", " 2024", "!?", " it",
                                           "'ll",   " ",      " x", "\t", "end"};
        size_t nw = sizeof want / sizeof want[0];
        CHECK(m == nw);
        for (i = 0; i < m && i < nw; i++) {
            size_t tl = 0;
            const unsigned char *tb = nmz_bpe_token(b, ids[i], &tl);
            CHECK(tb && tl == strlen(want[i]) && !memcmp(tb, want[i], tl));
        }
    }
    free(ids);
    CHECK_OK(nmz_bpe_decode(b, NULL, 0, &back, &m));
    CHECK(back && back[0] == '\0');
    free(back);
    nmz_bpe_free(b);
}

static void test_train_and_round_trips(void) {
    nmz_bpe *b = trained(400), *c = NULL;
    int *ids = NULL, *ids2 = NULL;
    size_t m = 0, m2 = 0, i;
    static const char bad[] = "ok \xff\xfe broken \xe2\x82 cut \xc3\xa9t\xc3\xa9";
    if (!b) return;
    CHECK(nmz_bpe_size(b) == 400 || nmz_bpe_size(b) < 400); /* fewer when no pair is left twice */
    CHECK(nmz_bpe_special_count(b) == 1 && nmz_bpe_special_id(b, 0) == nmz_bpe_size(b) - 1);
    CHECK(nmz_bpe_find(b, "<|endoftext|>") == nmz_bpe_size(b) - 1);
    round_trip(b, k_corpus, sizeof k_corpus - 1, 1);
    round_trip(b, k_corpus, sizeof k_corpus - 1, 0);
    round_trip(b, "مرحبا بالعالم! Hello, world.", strlen("مرحبا بالعالم! Hello, world."), 1);
    round_trip(b, bad, sizeof bad - 1, 1); /* invalid UTF-8 survives byte for byte */
    round_trip(b, "", 0, 1);
    /* fewer tokens than bytes on text like the corpus */
    CHECK_OK(nmz_bpe_encode(b, k_corpus, sizeof k_corpus - 1, 1, &ids, &m));
    CHECK(m > 0 && m < (sizeof k_corpus - 1) * 3 / 4);
    /* a special token is one id only when allowed */
    free(ids);
    CHECK_OK(nmz_bpe_encode(b, "a<|endoftext|>b", 15, 1, &ids, &m));
    CHECK(m == 3 && ids[1] == nmz_bpe_size(b) - 1);
    free(ids);
    CHECK_OK(nmz_bpe_encode(b, "a<|endoftext|>b", 15, 0, &ids, &m));
    CHECK(m > 3);
    for (i = 0; i < m; i++) CHECK(ids[i] != nmz_bpe_size(b) - 1);
    free(ids);
    /* deterministic: the same corpus gives the same merges */
    c = trained(400);
    CHECK(c && nmz_bpe_size(c) == nmz_bpe_size(b) && nmz_bpe_merge_count(c) == nmz_bpe_merge_count(b));
    if (c) {
        CHECK_OK(nmz_bpe_encode(b, k_corpus, sizeof k_corpus - 1, 1, &ids, &m));
        CHECK_OK(nmz_bpe_encode(c, k_corpus, sizeof k_corpus - 1, 1, &ids2, &m2));
        CHECK(m == m2 && !memcmp(ids, ids2, m * sizeof *ids));
        free(ids);
        free(ids2);
        nmz_bpe_free(c);
    }
    /* a copy encodes the same */
    CHECK_OK(nmz_bpe_copy(&c, b));
    if (c) round_trip(c, k_corpus, sizeof k_corpus - 1, 1);
    nmz_bpe_free(c);
    CHECK_STATUS(nmz_bpe_train(&c, "abc", 3, 100, NULL, 0), NMZ_ERR_ARG); /* below 256 */
    nmz_bpe_free(b);
}

/* GPT-2's vocab.json + merges.txt: written, read back, the same encoding */
static void test_gpt2_files(void) {
    nmz_bpe *b = trained(380), *c = NULL;
    const char *vj = test_path("bpe-vocab.json");
    char vjb[1024], mtb[1024];
    int *a = NULL, *d = NULL;
    size_t na = 0, nd = 0;
    if (!b) return;
    snprintf(vjb, sizeof vjb, "%s", vj);
    snprintf(mtb, sizeof mtb, "%s", test_path("bpe-merges.txt"));
    CHECK_OK(nmz_bpe_save_gpt2(b, vjb, mtb));
    CHECK_OK(nmz_bpe_load_gpt2(&c, vjb, mtb));
    if (c) {
        CHECK(nmz_bpe_size(c) == nmz_bpe_size(b) && nmz_bpe_merge_count(c) == nmz_bpe_merge_count(b));
        CHECK(nmz_bpe_special_count(c) == 1 && nmz_bpe_special_id(c, 0) == nmz_bpe_size(b) - 1);
        CHECK_OK(nmz_bpe_encode(b, k_corpus, sizeof k_corpus - 1, 1, &a, &na));
        CHECK_OK(nmz_bpe_encode(c, k_corpus, sizeof k_corpus - 1, 1, &d, &nd));
        CHECK(na == nd && a && d && !memcmp(a, d, na * sizeof *a));
        free(a);
        free(d);
    }
    nmz_bpe_free(c);
    c = NULL;
    CHECK_STATUS(nmz_bpe_load_gpt2(&c, test_path("nope.json"), mtb), NMZ_ERR_IO);
    remove(vjb);
    remove(mtb);
    nmz_bpe_free(b);
}

/* a text model with a tokenizer: dataset, training, the model file, generation */
static void test_bpe_model(void) {
    nmz_bpe *b = trained(330);
    const char *tp = test_path("bpe-corpus.txt");
    char path[1024], mp[1024];
    nmz_text_opts to = nmz_text_defaults();
    nmz_dataset *ds = NULL;
    nmz_net *net = NULL, *back = NULL;
    nmz_train_opts o = nmz_train_defaults();
    nmz_gen_opts g = nmz_gen_defaults();
    char *out = NULL, *out2 = NULL;
    size_t nt = 0;
    int in_shape[1] = {NMZ_ANY_LENGTH};
    FILE *f;
    if (!b) return;
    snprintf(path, sizeof path, "%s", tp);
    snprintf(mp, sizeof mp, "%s", test_path("bpe-model.nmz"));
    if (!(f = fopen(path, "wb"))) return;
    fwrite(k_corpus, 1, sizeof k_corpus - 1, f);
    fclose(f);
    to.bpe = b;
    to.seq_len = 8;
    CHECK_OK(nmz_dataset_load_text(&ds, path, &to));
    if (!ds) return;
    CHECK(ds->vocab == NULL && ds->n_outputs == nmz_bpe_size(b) && ds->time_steps == 8 && ds->n_samples > 3);
    CHECK_OK(nmz_net_create(&net, 1, in_shape, 7));
    nmz_net_add(net, nmz_layer_embedding(nmz_bpe_size(b), 16, NMZ_INIT_AUTO));
    nmz_net_add(net, nmz_layer_posenc(NMZ_POS_LEARNED, 16));
    nmz_net_add(net, nmz_layer_block(2, 0, 0, NMZ_ACT_GELU, 0.0f));
    nmz_net_add(net, nmz_layer_layernorm());
    nmz_net_add(net, nmz_layer_tied_output(nmz_bpe_size(b)));
    nmz_net_add(net, nmz_layer_activation(NMZ_ACT_SOFTMAX, 0));
    nmz_net_set_loss(net, NMZ_LOSS_CROSS_ENTROPY);
    CHECK_OK(nmz_net_set_tokenizer(net, b));
    CHECK(nmz_net_tokenizer(net) != NULL && nmz_net_vocab(net) == NULL);
    o.max_epochs = 3;
    o.batch_size = 4;
    o.optimizer = NMZ_OPT_ADAM;
    o.learning_rate = 0.01f;
    o.seq_len = 8;
    o.target_loss = 0;
    CHECK_OK(nmz_net_train(net, ds, &o, NULL));
    g.length = 12;
    g.seed = 3;
    g.prime = "Once upon";
    CHECK_OK(nmz_net_generate(net, &g, &out, &nt));
    CHECK(out != NULL && nt == 12);
    CHECK_OK(nmz_net_save(net, mp));
    CHECK_OK(nmz_net_load(&back, mp));
    if (back) {
        CHECK(nmz_net_tokenizer(back) && nmz_bpe_size(nmz_net_tokenizer(back)) == nmz_bpe_size(b));
        CHECK_OK(nmz_net_generate(back, &g, &out2, NULL)); /* the same text from the loaded model */
        CHECK(out && out2 && !strcmp(out, out2));
        free(out2);
        out2 = NULL;
        g.stop = " "; /* a stop text ends the output before it */
        CHECK_OK(nmz_net_generate(back, &g, &out2, NULL));
        CHECK(out2 && !strchr(out2, ' '));
        nmz_net_free(back);
    }
    free(out);
    free(out2);
    nmz_net_free(net);
    nmz_dataset_free(ds);
    nmz_bpe_free(b);
    remove(path);
    remove(mp);
}

const test_case bpe_tests[] = {
    {"bpe/pretokenizer", test_pretokenizer},
    {"bpe/train_round_trips", test_train_and_round_trips},
    {"bpe/gpt2_files", test_gpt2_files},
    {"bpe/model", test_bpe_model},
    {NULL, NULL},
};
