/* golden_models.c — models and tables built and saved the same way by the library at f562ff6 (before every size
 * became 64-bit: the program that wrote tests/data/pre5b) and by test_formats64.c, which compares the files this
 * library writes with those, byte for byte. Written against the API both libraries share (numbers, not arrays of
 * dimensions), so the one file builds with either. */
#include "golden_models.h"
#include "internal.h" /* (nmz__bpe_drop_recipe) */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void quiet(const char *text, void *user) {
    (void)text;
    (void)user;
}

/* the args (split at spaces) through nmz_model_new */
static nmz_net *model(const char *args) {
    char buf[800], *argv[64], *p;
    int argc = 0;
    nmz_model_env env;
    nmz_net *net = NULL;
    snprintf(buf, sizeof buf, "%s", args);
    for (p = strtok(buf, " "); p && argc < 64; p = strtok(NULL, " ")) argv[argc++] = p;
    memset(&env, 0, sizeof env);
    env.print = quiet;
    if (nmz_model_new(argc, argv, &env, &net) != NMZ_OK) {
        fprintf(stderr, "golden: %s: %s\n", args, nmz_last_error());
        return NULL;
    }
    return net;
}

/* n rows of ni inputs in [-1, 1) and no targets: kind 0 regression of the inputs (their sums), 1 one-hot classes
 * (the largest input of the first no), 2 the heads' targets (two numbers, two 0/1) */
static nmz_dataset *data(int n, int ni, int no, int kind, unsigned seed) {
    nmz_dataset *d = NULL;
    float *x = malloc((size_t)n * (size_t)ni * sizeof *x), *y = calloc((size_t)n * (size_t)no, sizeof *y);
    nmz_rng r;
    int i, k;
    if (!x || !y) {
        free(x);
        free(y);
        return NULL;
    }
    nmz_rng_seed(&r, seed, 7);
    for (i = 0; i < n; i++) {
        float *xi = x + (size_t)i * (size_t)ni, *yi = y + (size_t)i * (size_t)no;
        for (k = 0; k < ni; k++) xi[k] = (float)nmz_rng_uniform(&r) * 2.0f - 1.0f;
        if (kind == 1) {
            int best = 0;
            for (k = 1; k < no && k < ni; k++)
                if (xi[k] > xi[best]) best = k;
            yi[best] = 1.0f;
        } else if (kind == 2) {
            yi[0] = xi[0] + xi[1];
            yi[1] = xi[2] - xi[3];
            yi[2] = xi[0] > 0.0f ? 1.0f : 0.0f;
            yi[3] = xi[3] > xi[2] ? 1.0f : 0.0f;
        } else {
            for (k = 0; k < no; k++) yi[k] = xi[k % ni] * 0.5f + xi[(k + 1) % ni] * 0.25f;
        }
    }
    if (nmz_dataset_create(&d, n, ni, no, x, y) != NMZ_OK) d = NULL;
    free(x);
    free(y);
    return d;
}

static int train(nmz_net *net, const nmz_dataset *ds) {
    nmz_train_result res;
    if (!ds) return -1;
    if (nmz_net_train(net, ds, NULL, &res) != NMZ_OK) {
        fprintf(stderr, "golden: training: %s\n", nmz_last_error());
        return -1;
    }
    return 0;
}

/* a text model's data: the first rows of the names, in the model's units */
static nmz_dataset *names(nmz_net *net, int rows) {
    nmz_text_opts t = nmz_text_defaults();
    nmz_dataset *ds = NULL;
    t.vocab = nmz_net_vocab(net);
    t.bpe = nmz_net_tokenizer(net);
    t.seq_len = nmz_net_train_config(net)->seq_len;
    t.items = 1;
    t.max_len = nmz_net_context_length(net);
    if (nmz_dataset_load_text(&ds, "examples/names_en.txt", &t) != NMZ_OK) {
        fprintf(stderr, "golden: names: %s\n", nmz_last_error());
        return NULL;
    }
    if (nmz_dataset_truncate(ds, rows) != NMZ_OK) {
        nmz_dataset_free(ds);
        return NULL;
    }
    return ds;
}

typedef struct ckpt {
    nmz_net *net;
    const char *path;
    int taken;
} ckpt;

static int ask_checkpoint(const nmz_batch_info *bi, void *user) {
    ckpt *c = user;
    if (bi->epoch == 1 && bi->batch == 3) nmz_train_checkpoint_request(c->net);
    return 0;
}

static int take_checkpoint(const nmz_checkpoint_info *info, nmz_net *net, void *user) {
    ckpt *c = user;
    (void)info;
    c->taken++;
    if (nmz_net_save(net, c->path) != NMZ_OK) fprintf(stderr, "golden: checkpoint: %s\n", nmz_last_error());
    return 1; /* stop the run there */
}

static const char *const k_items[] = {"alpha", "beta", "gamma"};
static const char *const k_classes[] = {"left", "middle", "right"};

/* each model, built, trained a little and saved into dir under its names (NULL: every one) */
static const char *const k_models[] = {"mlp_heads", "cnn_sgd", "adamw_feature", "char_lstm", "bpe_block",
                                       "diffusion", "checkpoint", "series"};

int golden_model_count(void) { return (int)(sizeof k_models / sizeof k_models[0]); }
const char *golden_model_name(int i) { return i >= 0 && i < golden_model_count() ? k_models[i] : NULL; }

static nmz_status save_as(nmz_net *net, const char *dir, const char *name, const char *suffix, unsigned flags,
                          char *list, size_t ln) {
    char path[1024];
    nmz_status s;
    snprintf(path, sizeof path, "%s/%s%s.nmz", dir, name, suffix);
    s = nmz_net_save_ex(net, path, flags);
    if (s != NMZ_OK) fprintf(stderr, "golden: save %s: %s\n", path, nmz_last_error());
    else if (list) {
        size_t n = strlen(list);
        snprintf(list + n, ln - n, "%s%s.nmz\n", name, suffix);
    }
    return s;
}

/* the net's steps from a text: parsed into a copy of its configuration, stored as the net's own (2.3.0), freed */
static nmz_status set_steps(nmz_net *net, const char *steps) {
    nmz_train_opts t = *nmz_net_train_config(net);
    nmz_status s = nmz_lr_steps_parse(steps, &t);
    if (s == NMZ_OK) s = nmz_net_set_train_config(net, &t);
    nmz_train_opts_free(&t);
    return s;
}

nmz_status golden_model_write(int i, const char *dir, char *list, size_t ln) {
    nmz_net *net = NULL;
    nmz_dataset *ds = NULL;
    nmz_status s = NMZ_ERR_STATE;
    const char *name = golden_model_name(i);
    char path[1024];
    if (!name) return NMZ_ERR_ARG;
    switch (i) {
    case 0: /* Adam's moments, a fitted z-score, loss heads: full, without the optimizer, the structure */
        net = model("4 16:relu 4 --loss mse:0,huber:1:delta=2,bce:2-3:w=0.5 --normalize zscore --optimizer adam "
                    "--lr 0.01 --batch 8 --epochs 2 --seed 3");
        if (!net || train(net, ds = data(64, 4, 4, 2, 21)) != 0) break;
        if ((s = save_as(net, dir, name, "", 0, list, ln)) != NMZ_OK) break;
        if ((s = save_as(net, dir, name, ".noopt", NMZ_SAVE_NO_OPTIMIZER, list, ln)) != NMZ_OK) break;
        s = save_as(net, dir, name, ".structure", NMZ_SAVE_STRUCTURE, list, ln);
        break;
    case 1: /* conv, pool, batchnorm's statistics, SGD's velocity, learning-rate steps, class names */
        net = model("1x6x6 4:conv:k=3:relu 4:pool:k=2 4:bn 3:softmax --optimizer sgd --momentum 0.9 "
                    "--batch 8 --epochs 2 --seed 4");
        if (!net || set_steps(net, "0.05x1,0.01") != NMZ_OK ||
            nmz_net_set_class_names(net, 3, k_classes) != NMZ_OK || train(net, ds = data(32, 36, 3, 1, 22)) != 0)
            break;
        if ((s = save_as(net, dir, name, "", 0, list, ln)) != NMZ_OK) break;
        s = save_as(net, dir, name, ".structure", NMZ_SAVE_STRUCTURE, list, ln);
        break;
    case 2: /* AdamW with decay and warm-up, a min-max per input value, a Gaussian output, the data's source, the
             * program's text */
        net = model("8 12:tanh 2 --loss gauss --normalize minmax --optimizer adamw --weight-decay 0.01 --warmup 3 "
                    "--batch 8 --epochs 2 --seed 5");
        if (!net || nmz_net_set_normalization_groups(net, NMZ_NORM_GROUPS_FEATURE) != NMZ_OK ||
            nmz_net_set_data_source(net, "golden.csv", k_items, 3) != NMZ_OK ||
            nmz_net_set_app_data(net, "{\"job\":7}") != NMZ_OK || train(net, ds = data(40, 8, 1, 0, 23)) != 0)
            break;
        s = save_as(net, dir, name, "", 0, list, ln);
        break;
    case 3: /* a character vocabulary with its normalisation, generation settings, an LSTM */
        net = model("text 16 8:embed 16:lstm 53:out --vocab examples/names_en.txt --items --strip-diacritics "
                    "--length 20 --temperature 0.8 --end . --optimizer adam --batch 4 --epochs 1 --seed 6");
        if (!net || train(net, ds = names(net, 16)) != 0) break;
        if ((s = save_as(net, dir, name, "", 0, list, ln)) != NMZ_OK) break;
        s = save_as(net, dir, name, ".structure", NMZ_SAVE_STRUCTURE, list, ln);
        break;
    case 4: /* a byte-level BPE tokenizer, a Transformer block, the chat format */
        /* (GPT-2's way, as pre5b learned it: no rules; and no recipe, the "bpe_recipe" section of round 6a) */
        net = model("text 16 16:embed 16:heads=2 300:out --vocab examples/names_en.txt --bpe 300 --max-repeat 0 "
                    "--no-symbols-apart --chat-user U: --chat-agent A: --optimizer adamw --batch 4 --epochs 1 --seed 7");
        if (net) nmz__bpe_drop_recipe((nmz_bpe *)nmz_net_tokenizer(net));
        if (!net || train(net, ds = names(net, 12)) != 0) break;
        s = save_as(net, dir, name, "", 0, list, ln);
        break;
    case 5: /* join, patches, unpatch, the diffusion settings (untrained) */
        net = model("join( text 12 8:embed + image 1x4x4 8:patch:k=2 ) 8:attn=full 1:unpatch:k=2 1:out --diffusion "
                    "--vocab examples/names_en.txt --seed 1");
        if (!net) break;
        s = save_as(net, dir, name, "", 0, list, ln);
        break;
    case 6: { /* a checkpoint inside an epoch: the "resume" section */
        nmz_train_opts o;
        ckpt c;
        net = model("4 32:relu 32:dropout:rate=0.25 3:softmax --optimizer adam --lr 0.02 --batch 8 --epochs 2 --seed 11");
        if (!net || !(ds = data(48, 4, 3, 1, 24))) break;
        snprintf(path, sizeof path, "%s/%s.nmz", dir, name);
        c.net = net;
        c.path = path;
        c.taken = 0;
        o = *nmz_net_train_config(net);
        o.on_batch = ask_checkpoint;
        o.on_checkpoint = take_checkpoint;
        o.user = &c;
        {
            nmz_train_result res;
            s = nmz_net_train(net, ds, &o, &res);
        }
        if (s == NMZ_OK && c.taken != 1) s = NMZ_ERR_STATE;
        if (s == NMZ_OK && list) {
            size_t n = strlen(list);
            snprintf(list + n, ln - n, "%s.nmz\n", name);
        }
        break;
    }
    case 7: /* a time series: projection, a block, an LSTM, the mean, a residual head */
        net = model("8x3 8:proj 8:heads=2 8:lstm 8:mean res( 8:relu 8 ) 1 --seed 8");
        if (!net) break;
        s = save_as(net, dir, name, "", 0, list, ln);
        break;
    }
    nmz_dataset_free(ds);
    nmz_net_free(net);
    return s;
}

/* .nmzd: version 1 from numbers, a CSV's labels, version 2 (float64 columns), the cache's undecided first row */
static const char *const k_tables[] = {"numbers", "labels", "f64", "undecided"};

int golden_table_count(void) { return (int)(sizeof k_tables / sizeof k_tables[0]); }
const char *golden_table_name(int i) { return i >= 0 && i < golden_table_count() ? k_tables[i] : NULL; }

static const char k_csv_labels[] = "a,b,kind\n1,2,cat\n3,4.5,dog\n-1,0.25,cat\n7,8,bird\n";
static const char k_csv_f64[] = "price,volume,side\n2650.123,10,buy\n2650.125,12.5,sell\n2649.987,3,buy\n";
static const char k_csv_undecided[] = "x,y,z\n1,2,a\n3,,b\n5,6,a\n";

static nmz_status table_from_csv(const char *dir, const char *name, const char *text, nmz_table **out) {
    char path[1024];
    FILE *f;
    snprintf(path, sizeof path, "%s/%s.csv.tmp", dir, name);
    f = fopen(path, "wb");
    if (!f) return NMZ_ERR_IO;
    fputs(text, f);
    fclose(f);
    {
        nmz_status s = nmz_table_load(out, path, NULL);
        remove(path);
        return s;
    }
}

nmz_status golden_table_write(int i, const char *dir, char *list, size_t ln) {
    nmz_table *t = NULL;
    nmz_status s = NMZ_ERR_ARG;
    const char *name = golden_table_name(i);
    char path[1024];
    if (!name) return NMZ_ERR_ARG;
    snprintf(path, sizeof path, "%s/%s.nmzd", dir, name);
    switch (i) {
    case 0: {
        float v[15];
        const char *const cols[] = {"x0", "x1", "y"};
        int k;
        for (k = 0; k < 15; k++) v[k] = (float)k * 0.5f - 3.0f;
        if ((s = nmz_table_create(&t, 5, 3, v, cols)) == NMZ_OK) s = nmz_table_save_nmzd(t, 1, path);
        break;
    }
    case 1:
        if ((s = table_from_csv(dir, name, k_csv_labels, &t)) == NMZ_OK) s = nmz_table_save_nmzd(t, -1, path);
        break;
    case 2:
        if ((s = table_from_csv(dir, name, k_csv_f64, &t)) == NMZ_OK) s = nmz_table_save_nmzd_f64(t, -1, "auto", path);
        break;
    case 3:
        if ((s = table_from_csv(dir, name, k_csv_undecided, &t)) == NMZ_OK) s = nmz_table_save_nmzd(t, -2, path);
        break;
    }
    if (s != NMZ_OK) fprintf(stderr, "golden: table %s: %s\n", name, nmz_last_error());
    else if (list) {
        size_t n = strlen(list);
        snprintf(list + n, ln - n, "%s.nmzd\n", name);
    }
    nmz_table_free(t);
    return s;
}
