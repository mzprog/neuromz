/* test_model.c — models described in words (nmz_model_new):
 * presets and layer specs build the expected nets, every choice is
 * explained, errors are messages (never output), and the training-option
 * parser and description. The program's own test compares its `new`
 * output with what it printed before the move, byte for byte. */
#include "internal.h"
#include "test.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct lines {
    int n;
    char last[1024];
    int saw_seed, saw_created, saw_extra, saw_chat;
} lines;

static void collect(const char *line, void *user) {
    lines *l = (lines *)user;
    if (strstr(line, "chat user") && strstr(line, "User said:\\n")) l->saw_chat = 1;
    l->n++;
    snprintf(l->last, sizeof l->last, "%s", line);
    if (strstr(line, "  seed ")) l->saw_seed = 1;
    if (strstr(line, "Created a network with")) l->saw_created = 1;
}

static void extra(void *user) { ((lines *)user)->saw_extra = 1; }

static nmz_status build(int argc, char **argv, lines *l, nmz_net **net) {
    nmz_model_env env;
    memset(&env, 0, sizeof env);
    memset(l, 0, sizeof *l);
    env.print = collect;
    env.user = l;
    env.after_settings = extra;
    return nmz_model_new(argc, argv, &env, net);
}

static void test_presets_and_specs(void) {
    char *xor_args[] = {"2", "4", "1"};
    char *cnn[] = {"1x28x28", "8:conv:k=3:relu", "8:pool:k=2", "16:conv:k=3:relu", "16:pool:k=2", "64:relu", "10:softmax", "--lr", "0.002"};
    char *text[] = {"text", "16", "8:embed", "16:lstm", "53:out", "--vocab", "examples/names_en.txt"};
    lines l;
    nmz_net *net = NULL;
    CHECK_OK(build(3, xor_args, &l, &net));
    CHECK(net && nmz_net_param_count(net) == 17);
    CHECK(l.saw_seed && l.saw_created && l.saw_extra && l.n > 8);
    nmz_net_free(net);
    net = NULL;
    CHECK_OK(build(9, cnn, &l, &net));
    CHECK(net && nmz_net_param_count(net) == 52138); /* padded: 28 -> 14 -> 7, 16x7x7 into 64:relu */
    CHECK(net && fabs(nmz_net_train_config(net)->learning_rate - 0.002f) < 1e-9);
    nmz_net_free(net);
    net = NULL;
    CHECK_OK(build(7, text, &l, &net));
    CHECK(net && nmz_net_vocab(net) && nmz_net_is_sequence(net) && nmz_net_vocab(net)->size == 53);
    nmz_net_free(net);
    { /* a text model with a byte-level BPE tokenizer learned from --vocab FILE: the output's
       * number is the tokenizer's size (300: 256 bytes, 43 merges of these names, <|endoftext|>) */
        char *bp[11] = {"text", "32", "16:embed", "16:heads=2", "300:out", "--vocab",
                        "examples/names_en.txt", "--bpe", "300", "--seed", "4"};
        CHECK_OK(build(11, bp, &l, &net));
        CHECK(net && nmz_net_tokenizer(net) && !nmz_net_vocab(net) && nmz_bpe_size(nmz_net_tokenizer(net)) == 300 &&
              nmz_net_output_size(net) == 300);
        nmz_net_free(net);
        net = NULL;
        bp[4] = "53:out";
        bp[7] = "--items";
        bp[8] = "--seed";
        bp[9] = "4";
        CHECK_OK(build(10, bp, &l, &net)); /* without --bpe: characters, as before */
        CHECK(net && nmz_net_vocab(net) && !nmz_net_tokenizer(net) && nmz_net_vocab(net)->items);
        nmz_net_free(net);
        net = NULL;
    }
    { /* the mnist-cnn layers on CIFAR-10's 3x32x32 */
        char *c1[7] = {"3x32x32", "8:conv:k=3:pad=0:relu", "8:pool:k=2", "16:conv:k=3:pad=0:relu", "16:pool:k=2", "64:relu",
                       "10:softmax"};
        CHECK_OK(build(7, c1, &l, &net));
        CHECK(net && nmz_net_param_count(net) == 38970 && nmz_net_input_size(net) == 3072);
        nmz_net_free(net);
        net = NULL;
    }
}

static void test_errors_are_messages(void) {
    char *bad1[] = {"2", "x", "1"};
    char *bad2[] = {"--preset", "nope"};
    char *bad3[] = {"text", "lstm:4", "vocab", "--data", "x.txt"};
    lines l;
    nmz_net *net = NULL;
    CHECK_STATUS(build(3, bad1, &l, &net), NMZ_ERR_ARG);
    CHECK(net == NULL && strstr(nmz_last_error(), "'x' is not a layer") != NULL);
    CHECK_STATUS(build(2, bad2, &l, &net), NMZ_ERR_ARG);
    CHECK(strstr(nmz_last_error(), "unknown option '--preset'") != NULL && l.n == 0); /* presets are the program's */
    CHECK(build(5, bad3, &l, &net) != NMZ_OK && strstr(nmz_last_error(), "older way of writing layers") != NULL &&
          strstr(nmz_last_error(), "new text 64 4:lstm SIZE:out") != NULL &&
          strstr(nmz_last_error(), "see `help new text`") != NULL); /* the type's page */
    {
        char *bad5[] = {"2", "dense:4", "1"};
        CHECK(build(3, bad5, &l, &net) != NMZ_OK && strstr(nmz_last_error(), "older way of writing layers") != NULL &&
              strstr(nmz_last_error(), "see `help new numbers`") != NULL);
    }
    {
        char *bad4[] = {"text", "8", "4:embed", "4:rnn", "96:out", "--data", "x.txt"};
        CHECK(build(7, bad4, &l, &net) != NMZ_OK && strstr(nmz_last_error(), "--data is not needed") != NULL);
    }
    CHECK(net == NULL);
}

static int no_data(const char *name, char *path, size_t n, char *err, size_t errn, void *user) {
    (void)path;
    (void)n;
    (void)user;
    snprintf(err, errn, "no data set named '%s' on this server", name);
    return 1;
}

static void test_data_path_callback(void) {
    char *text[] = {"text", "16", "16:embed", "64:lstm", "53:out", "--vocab", "names-en"};
    nmz_model_env env;
    nmz_net *net = NULL;
    memset(&env, 0, sizeof env);
    env.data_path = no_data;
    CHECK(nmz_model_new(7, text, &env, &net) != NMZ_OK);
    CHECK(strstr(nmz_last_error(), "no data set named 'names-en'") != NULL);
}

static void test_train_options(void) {
    char *args[] = {"--lr", "0.05", "--optimizer", "adamw", "--epochs", "7", "--no-shuffle", "--frob", "--batch", "zero"};
    nmz_train_opts o = nmz_train_defaults();
    unsigned mask = 0;
    int i = 0;
    char line[600];
    CHECK(nmz_train_option(10, args, &i, &o, &mask) == 1 && i == 1);
    i = 2;
    CHECK(nmz_train_option(10, args, &i, &o, &mask) == 1);
    i = 4;
    CHECK(nmz_train_option(10, args, &i, &o, &mask) == 1);
    i = 6;
    CHECK(nmz_train_option(10, args, &i, &o, &mask) == 1);
    i = 7;
    CHECK(nmz_train_option(10, args, &i, &o, &mask) == 0);
    i = 8;
    CHECK(nmz_train_option(10, args, &i, &o, &mask) == -1);
    CHECK(strstr(nmz_last_error(), "--batch needs a positive integer, got 'zero'") != NULL);
    CHECK(o.optimizer == NMZ_OPT_ADAMW && o.max_epochs == 7 && !o.shuffle && fabs(o.learning_rate - 0.05f) < 1e-9);
    CHECK(mask == (NMZ_SET_LR | NMZ_SET_OPTIMIZER | NMZ_SET_EPOCHS | NMZ_SET_SHUFFLE));
    nmz_train_describe(&o, line, sizeof line);
    CHECK(strncmp(line, "adamw lr 0.05", 13) == 0 && strstr(line, "max epochs 7") && strstr(line, "shuffle off"));
}

/* --vocab with a CSV of input,output rows takes the vocabulary of its fields; it is known by its
 * name (.csv) or by its header (a server keeps a dataset as NAME.data) */
static void test_csv_rows_vocab(void) {
    const char *names[2];
    int k;
    names[0] = test_path("t_vocab_rows.csv");
    names[1] = test_path("t_vocab_rows.data");
    for (k = 0; k < 2; k++) {
        char *args[7];
        lines l;
        nmz_net *net = NULL;
        FILE *f = fopen(names[k], "wb");
        if (!f) {
            CHECK(f != NULL);
            return;
        }
        fputs("topic,input,output\n1,ab,\"cd\"\n2,ba,\"dc\"\n", f);
        fclose(f);
        args[0] = "text";
        args[1] = "8";
        args[2] = "4:embed";
        args[3] = "4:rnn";
        args[4] = "4:out";
        args[5] = "--vocab";
        args[6] = (char *)names[k];
        CHECK_OK(build(7, args, &l, &net));
        if (net) {
            const nmz_vocab *v = nmz_net_vocab(net);
            CHECK_MSG(v && v->size == 4 && nmz_vocab_index(v, ',') < 0 && !v->items, "%s: %d characters", names[k],
                      v ? v->size : -1); /* a b c d: no commas, quotes or header */
        }
        nmz_net_free(net);
    }
}

/* --vocab ascii, a fixed vocabulary of printable ASCII and newline (the default of `new text`) */
static void test_vocab_ascii(void) {
    char *args[] = {"text", "8", "4:embed", "4:rnn", "96:out", "--vocab", "ascii"};
    char *bad[] = {"text", "8", "4:embed", "4:rnn", "96:out", "--vocab", "latin1"};
    lines l;
    nmz_net *net = NULL;
    CHECK_OK(build(7, args, &l, &net));
    if (net) {
        const nmz_vocab *v = nmz_net_vocab(net);
        CHECK(v && v->size == 96 && nmz_vocab_index(v, '\n') == 0 && nmz_vocab_index(v, ' ') == 1 &&
              nmz_vocab_index(v, '~') == 95 && nmz_vocab_index(v, 0xE9) < 0 && !v->items);
        nmz_net_free(net);
        net = NULL;
    }
    CHECK(build(7, bad, &l, &net) != NMZ_OK && strstr(nmz_last_error(), "latin1"));
}

/* new text LEN D:embed LAYER... V:out, the one line, and what is refused (with the new spelling) */
static void test_text_syntax(void) {
    char *ex[] = {"text", "320", "64:embed", "64", "64", "96:out", "--seed", "1"};
    lines l;
    nmz_net *net = NULL;
    char line[256];
    CHECK_OK(build(8, ex, &l, &net));
    CHECK(net && nmz_net_param_count(net) == 126816 && nmz_net_context_length(net) == 320 &&
          nmz_net_train_config(net)->seq_len == 320 && nmz_net_vocab(net) && nmz_net_vocab(net)->size == 96);
    CHECK(net && nmz_net_text_line(net, line, sizeof line) > 0 &&
          !strcmp(line, "text 320 -> embed 64 -> block 64 -> block 64 -> out 96"));
    CHECK(net && !strcmp(nmz_layer_type(nmz_net_layer(net, nmz_net_layer_count(net) - 2)), "tied_output"));
    if (net) { /* a Transformer's schedule follows each run: a tenth of its rate, 5% of its updates (the absolute
                  values for a reader before 2.1.0) */
        const nmz_train_opts *o = nmz_net_train_config(net);
        CHECK(o->schedule == NMZ_SCHED_WARMUP_COSINE && o->min_lr_fraction == 0.1f && o->warmup_fraction == 0.05f);
        CHECK_NEAR(o->min_lr, 0.0001, 1e-9);
        CHECK_MSG(o->warmup_steps > 0, "warm-up %" PRId64, o->warmup_steps);
    }
    nmz_net_free(net);
    net = NULL;
    { /* recurrent: no positions, the length is the training sequence, an output of its own at another width */
        char *r[] = {"text", "64", "32:embed", "128:lstm", "128:dropout:rate=0.1", "96:out", "--seed", "1"};
        CHECK_OK(build(8, r, &l, &net));
        CHECK(net && nmz_net_context_length(net) == 0 && nmz_net_train_config(net)->seq_len == 64);
        CHECK(net && nmz_net_text_line(net, line, sizeof line) > 0 && !strcmp(line, "text 64 -> embed 32 -> lstm 128 -> out 96"));
        CHECK(net && nmz_net_train_config(net)->optimizer == NMZ_OPT_ADAM); /* not a Transformer's AdamW */
        nmz_net_free(net);
        net = NULL;
    }
    { /* heads, ff, pos=sin, untied */
        char *h[] = {"text", "16", "8:embed:pos=sin", "8:heads=2:ff=16", "96:out:untied", "--seed", "1"};
        CHECK_OK(build(7, h, &l, &net));
        CHECK(net && !strcmp(nmz_layer_type(nmz_net_layer(net, nmz_net_layer_count(net) - 2)), "dense"));
        nmz_net_free(net);
        net = NULL;
    }
    { /* refusals, each saying what to write */
        static const struct {
            int n;
            const char *args[8];
            const char *msg;
        } bad[] = {
            {4, {"text", "320", "64", "96:out"}, "a text model needs D:embed after its length, D the model's width, e.g. new text 320 64:embed 64"},
            {4, {"text", "64:embed", "64", "96:out"}, "needs its maximum text length first"},
            {5, {"text", "320", "64:embed", "32", "96:out"}, "32 (a Transformer block): the layer keeps the width it receives, 64 (from 64:embed); write 64"},
            {5, {"text", "320", "64:embed", "64", "90:out"}, "90:out: the vocabulary has 96 characters"},
            {4, {"text", "320", "64:embed", "64"}, "ends with its output layer"},
            {5, {"text", "320", "64:embed", "96:out", "64"}, "after the output"},
            {6, {"text", "320", "64:embed", "64:lstm", "32:dropout:rate=0.1", "96:out"}, "32:dropout: the layer keeps the width it receives, 64 (from 64:lstm)"},
            {5, {"text", "320", "64:embed", "8:conv:k=3", "96:out"}, "'8:conv:k=3' is not a layer of a text model"},
            {5, {"text", "320", "embed:64", "64", "96:out"}, "new text 320 64:embed 64 96:out\n"},
            {5, {"text", "320", "embed:64", "block:heads=4", "96:out"}, "new text 320 64:embed 64:heads=4 96:out\n"},
            {5, {"text", "320", "64:embed", "lstm:64", "96:out"}, "new text 320 64:embed 64:lstm 96:out\n"},
            {6, {"text", "320", "64:embed", "64", "ln", "vocab:tied"}, "new text 320 64:embed 64 SIZE:out\n"},
            {6, {"text", "embed:64", "pos:learned:1024", "block:heads=4", "ln", "vocab:tied"},
             "this is an older way of writing layers; every layer is now NUMBER:type:option=value:\n"
             "       new text 1024 64:embed 64:heads=4 SIZE:out\n"},
            {6, {"text", "embed:32", "lstm:64", "dropout:0.2", "gru:48", "vocab"},
             "new text 64 32:embed 64:lstm 64:dropout:rate=0.2 48:gru SIZE:out\n"},
            {5, {"text", "64", "32:embed:pos=sin", "64:lstm", "96:out"}, "positions are for Transformer blocks"},
            {5, {"text", "64", "64:embed", "64:heads=3", "96:out"}, "do not split the width 64"},
            {5, {"text", "64", "64:embed", "64:frob", "96:out"}, "not an option of a Transformer block"},
            {5, {"2", "4", "1", "--length", "5"}, "generation settings"},
        };
        size_t k;
        for (k = 0; k < sizeof bad / sizeof bad[0]; k++) {
            nmz_status st = build(bad[k].n, (char **)bad[k].args, &l, &net);
            CHECK_MSG(st != NMZ_OK && strstr(nmz_last_error(), bad[k].msg) != NULL, "%s -> %s", bad[k].args[2] ? bad[k].args[2] : "",
                      nmz_last_error());
            nmz_net_free(net);
            net = NULL;
        }
    }
}

/* without --seed a new text model has new weights each time; with it, the same */
static void test_text_seed(void) {
    char *a[] = {"text", "8", "4:embed", "4", "96:out", "--seed", "7"};
    lines l;
    nmz_net *n1 = NULL, *n2 = NULL, *n3 = NULL;
    CHECK_OK(build(5, a, &l, &n1));
    CHECK_OK(build(5, a, &l, &n2));
    CHECK_OK(build(7, a, &l, &n3));
    if (n1 && n2 && n3) {
        const nmz_tensor *e1 = nmz_layer_param_value(nmz_net_layer(n1, 0), 0), *e2 = nmz_layer_param_value(nmz_net_layer(n2, 0), 0);
        CHECK(memcmp(e1->data, e2->data, e1->size * sizeof(float)) != 0);
        nmz_net_free(n2);
        n2 = NULL;
        CHECK_OK(build(7, a, &l, &n2));
        if (n2) {
            const nmz_tensor *e3 = nmz_layer_param_value(nmz_net_layer(n3, 0), 0);
            e2 = nmz_layer_param_value(nmz_net_layer(n2, 0), 0);
            CHECK(memcmp(e3->data, e2->data, e3->size * sizeof(float)) == 0);
        }
    }
    nmz_net_free(n1);
    nmz_net_free(n2);
    nmz_net_free(n3);
}

/* length, temperature and end stored with the model, saved and loaded; none -> 0, 0.7, NULL */
static void test_gen_settings(void) {
    char *a[] = {"text", "8", "4:embed", "4", "96:out", "--seed", "1", "--length", "120", "--temperature", "0.5", "--end",
                 "_agent_done_"};
    const char *path = test_path("t_gen_settings.nmz");
    lines l;
    nmz_net *net = NULL, *back = NULL;
    nmz_gen_opts g;
    CHECK_OK(build(7, a, &l, &net));
    g = nmz_net_gen_opts(net);
    CHECK(g.length == 0 && fabs(g.temperature - 0.7f) < 1e-7 && g.stop == NULL && nmz_net_gen_end(net) == NULL);
    nmz_net_free(net);
    net = NULL;
    CHECK_OK(build(13, a, &l, &net));
    CHECK(net && nmz_net_gen_length(net) == 120 && fabs(nmz_net_gen_temperature(net) - 0.5f) < 1e-7 &&
          !strcmp(nmz_net_gen_end(net), "_agent_done_"));
    CHECK_OK(nmz_net_save(net, path));
    CHECK_OK(nmz_net_load(&back, path));
    if (back) {
        g = nmz_net_gen_opts(back);
        CHECK(g.length == 120 && fabs(g.temperature - 0.5f) < 1e-7 && g.stop && !strcmp(g.stop, "_agent_done_"));
        CHECK_OK(nmz_net_set_gen_end(back, ""));
        CHECK_OK(nmz_net_set_gen_length(back, 0));
        CHECK_OK(nmz_net_set_gen_temperature(back, 0));
        CHECK(nmz_net_gen_end(back) == NULL);
        CHECK_STATUS(nmz_net_set_gen_length(back, -1), NMZ_ERR_ARG);
        CHECK_STATUS(nmz_net_set_gen_temperature(back, -1), NMZ_ERR_ARG);
    }
    nmz_net_free(back);
    nmz_net_free(net);
    remove(path);
}

/* chat's turn format: --chat-user/--chat-agent at new, saved in its own section, removed with "" */
static void test_chat_format(void) {
    char *a[] = {"text", "8", "4:embed", "4", "96:out", "--seed", "1", "--chat-user", "User said:\n", "--chat-agent",
                 "Agent said:\n"};
    char *num[] = {"2", "4", "1", "--chat-user", "U:"};
    const char *path = test_path("t_chat_format.nmz");
    lines l;
    nmz_net *net = NULL, *back = NULL;
    CHECK_OK(build(7, a, &l, &net)); /* none set */
    CHECK(net && nmz_net_chat_user(net) == NULL && nmz_net_chat_agent(net) == NULL);
    nmz_net_free(net);
    net = NULL;
    CHECK_OK(build(11, a, &l, &net));
    CHECK(net && !strcmp(nmz_net_chat_user(net), "User said:\n") && !strcmp(nmz_net_chat_agent(net), "Agent said:\n"));
    CHECK(l.saw_chat); /* explained on one line, the newline as \\n */
    CHECK_OK(nmz_net_save(net, path));
    CHECK_OK(nmz_net_load(&back, path));
    if (back) {
        CHECK(!strcmp(nmz_net_chat_user(back), "User said:\n") && !strcmp(nmz_net_chat_agent(back), "Agent said:\n"));
        CHECK(nmz_net_gen_length(back) == 0); /* no generate section needed */
        CHECK_OK(nmz_net_set_chat_user(back, ""));
        CHECK_OK(nmz_net_set_chat_agent(back, NULL));
        CHECK(nmz_net_chat_user(back) == NULL && nmz_net_chat_agent(back) == NULL);
    }
    nmz_net_free(back);
    nmz_net_free(net);
    net = NULL;
    CHECK(build(5, num, &l, &net) != NMZ_OK && strstr(nmz_last_error(), "--chat-user"));
    nmz_net_free(net);
    remove(path);
}

/* the training settings by name: read as `show` lists them, changed as `set` changes them, all or nothing */
static void test_train_settings(void) {
    char *a[] = {"2", "4:tanh", "1:sigmoid", "--optimizer", "adam", "--lr", "0.01", "--seed", "1"};
    lines l;
    nmz_net *net = NULL;
    char v[256];
    int i, mains = 0;
    nmz_train_opts before;
    CHECK_OK(build(9, a, &l, &net));
    if (!net) return;
    CHECK(nmz_train_setting_count() == 24 && nmz_train_setting_index("lr") == 1 && nmz_train_setting_index("x") < 0);
    for (i = 0; i < nmz_train_setting_count(); i++) mains += nmz_train_setting_main(i);
    CHECK(mains == 6 && !nmz_train_setting_name(-1) && !nmz_train_setting_name(24));
    CHECK_OK(nmz_net_train_setting(net, nmz_train_setting_index("optimizer"), v, sizeof v));
    CHECK(!strcmp(v, "adam"));
    CHECK_OK(nmz_net_train_setting(net, nmz_train_setting_index("lr"), v, sizeof v));
    CHECK(!strcmp(v, "0.01"));
    CHECK_OK(nmz_net_train_setting(net, nmz_train_setting_index("loss"), v, sizeof v));
    CHECK(!strcmp(v, "mse"));
    CHECK_OK(nmz_net_train_setting(net, nmz_train_setting_index("shuffle"), v, sizeof v));
    CHECK(!strcmp(v, "on"));
    CHECK_OK(nmz_net_train_setting(net, nmz_train_setting_index("lr-steps"), v, sizeof v));
    CHECK(!strcmp(v, "none"));
    /* changed by name, each value written back as it was given */
    CHECK_OK(nmz_net_set_train_setting(net, "lr", "0.005"));
    CHECK_OK(nmz_net_set_train_setting(net, "batch", "16"));
    CHECK_OK(nmz_net_set_train_setting(net, "schedule", "cosine"));
    CHECK_OK(nmz_net_set_train_setting(net, "shuffle", "off"));
    CHECK_OK(nmz_net_set_train_setting(net, "loss", "huber"));
    CHECK_OK(nmz_net_set_train_setting(net, "lr-steps", "0.01x2,0.001"));
    CHECK(nmz_net_train_config(net)->n_lr_steps == 2 && nmz_net_train_config(net)->schedule == NMZ_SCHED_STEPS);
    CHECK(nmz_net_train_config(net)->batch_size == 16 && !nmz_net_train_config(net)->shuffle &&
          nmz_net_loss_kind(net) == NMZ_LOSS_HUBER);
    CHECK_OK(nmz_net_train_setting(net, nmz_train_setting_index("lr-steps"), v, sizeof v));
    CHECK(!strcmp(v, "0.01x2,0.001"));
    /* refusals: named, and nothing changed */
    before = *nmz_net_train_config(net);
    CHECK(nmz_net_set_train_setting(net, "lr", "-1") == NMZ_ERR_ARG && strstr(nmz_last_error(), "lr needs a positive"));
    CHECK(nmz_net_set_train_setting(net, "shuffle", "maybe") == NMZ_ERR_ARG && strstr(nmz_last_error(), "on or off"));
    CHECK(nmz_net_set_train_setting(net, "speed", "1") == NMZ_ERR_ARG &&
          strstr(nmz_last_error(), "'speed' is not a training setting (they are: optimizer lr schedule"));
    CHECK(nmz_net_set_train_setting(net, "loss", "bce") != NMZ_OK && /* bce after the sigmoid output */
          strstr(nmz_last_error(), "sigmoid"));
    CHECK(nmz_net_loss_kind(net) == NMZ_LOSS_HUBER); /* the loss as it was */
    CHECK(!memcmp(&before, nmz_net_train_config(net), sizeof before));
    nmz_net_free(net);
}


/* what a character model does over a text: the ids, the gates, the attention heads */
static void test_inspect(void) {
    char *rnn[] = {"text", "16", "8:embed", "12:lstm", "10:gru", "53:out", "--vocab", "examples/names_en.txt", "--seed", "3"};
    char *gpt[] = {"text", "32", "16:embed", "16:heads=2", "53:out", "--vocab", "examples/names_en.txt", "--seed", "4"};
    const char *text = "\xEF\xBB\xBF" "Emma\r\nOlivia\rAva\nSophia\nIsabella\nMia\n";
    lines l;
    nmz_net *net = NULL;
    int *ids = NULL, *again = NULL, i, k;
    int64_t n = 0, m = 0;
    uint32_t bad = 0;
    nmz_gate_stats gs;
    nmz_attn_stats as;
    CHECK_OK(build(10, rnn, &l, &net));
    if (!net) return;
    /* the BOM goes, CRLF and CR are LF: the same ids as the text written with LF */
    CHECK_OK(nmz_vocab_encode(nmz_net_vocab(net), text, strlen(text), &ids, &n, &bad));
    CHECK_OK(nmz_vocab_encode(nmz_net_vocab(net), "Emma\nOlivia\nAva\nSophia\nIsabella\nMia\n", 36, &again, &m, NULL));
    CHECK(n == 36 && m == n && ids && again && !memcmp(ids, again, (size_t)n * sizeof *ids));
    free(again);
    CHECK(nmz_vocab_encode(nmz_net_vocab(net), "Emma~", 5, &again, &m, &bad) == NMZ_ERR_ARG && bad == '~' && !again &&
          strstr(nmz_last_error(), "'~' (U+007E) is not in the model's vocabulary"));
    CHECK_OK(nmz_net_gate_stats(net, ids, n, &gs));
    CHECK(gs.n == 2 && gs.layers[0].layer == 1 && gs.layers[0].lstm && gs.layers[0].units == 12 &&
          gs.layers[1].layer == 2 && !gs.layers[1].lstm && gs.layers[1].units == 10);
    for (i = 0; i < gs.n; i++) {
        const nmz_gate_layer *a = &gs.layers[i];
        CHECK(a->steps == n);
        for (k = 0; k < 4; k++) { /* every value of a gate in one bin; the candidate block none */
            int64_t total = a->hist[k][0] + a->hist[k][1] + a->hist[k][2] + a->hist[k][3];
            int gate = k != 2 && (a->lstm || k < 3);
            CHECK(total == (gate ? n * a->units : 0));
        }
    }
    { /* the same numbers twice: the state starts afresh */
        nmz_gate_stats g2;
        CHECK_OK(nmz_net_gate_stats(net, ids, n, &g2));
        CHECK(g2.n == gs.n && !memcmp(g2.layers[0].unit_sum, gs.layers[0].unit_sum, 4 * 12 * sizeof(double)));
        nmz_gate_stats_free(&g2);
    }
    nmz_gate_stats_free(&gs);
    CHECK(nmz_net_attention_stats(net, ids, n, 1, 0, &as) == NMZ_ERR_ARG); /* no attention layer */
    nmz_net_free(net);
    net = NULL;
    CHECK_OK(build(9, gpt, &l, &net));
    if (!net) {
        free(ids);
        return;
    }
    CHECK(nmz_net_gate_stats(net, ids, n, &gs) == NMZ_ERR_ARG && strstr(nmz_last_error(), "no gated layer"));
    for (i = 0; i < nmz_net_layer_count(net) && !nmz_layer_has_attention(nmz_net_layer(net, i)); i++) {
    }
    CHECK_OK(nmz_net_attention_stats(net, ids, n, i, 1, &as));
    { /* windows of the context length (32): 32 positions, then 4; queries from position 2 of each */
        int64_t W = nmz_net_context_length(net) > 0 ? nmz_net_context_length(net) : 256, s0, q = 0;
        for (s0 = 0; s0 < n; s0 += W) q += n - s0 < W ? (n - s0 >= 3 ? n - s0 - 2 : 0) : W - 2;
        CHECK(W == 32 && as.window == W && as.T == W && as.n == 1 && as.layers[0].layer == i && as.heads == 2 &&
              as.layers[0].heads == 2 && as.layers[0].queries == q && q == 32 && as.weights);
    }
    if (as.weights) { /* each query's weights: a distribution over itself and the positions before it */
        int64_t t, j;
        for (t = 0; t < as.T; t++) {
            double sum = 0;
            for (j = 0; j < as.T; j++) {
                if (j > t) CHECK(as.weights[t * as.T + j] == 0.0f);
                sum += as.weights[t * as.T + j];
            }
            CHECK(fabs(sum - 1.0) < 1e-4);
        }
    }
    nmz_attn_stats_free(&as);
    CHECK_OK(nmz_net_attention_stats(net, ids, n, i, 2, &as)); /* a head the layer lacks: the numbers, no heatmap */
    CHECK(as.heads == 2 && !as.weights && as.n == 1);
    nmz_attn_stats_free(&as);
    { /* a recorded trace's events give the same numbers (one window: 20 positions) */
        nmz_trace_recorder *rec = NULL;
        nmz_tensor x = NMZ_TENSOR_EMPTY;
        nmz_attn_stats ts;
        int q;
        int64_t shape[2] = {1, 20};
        size_t e;
        memset(&ts, 0, sizeof ts);
        CHECK_OK(nmz_net_attention_stats(net, ids, 20, i, 0, &as));
        CHECK_OK(nmz_trace_recorder_create(&rec));
        CHECK_OK(nmz_tensor_init(&x, 2, shape));
        for (q = 0; q < 20; q++) x.data[q] = (float)ids[q];
        nmz_net_set_trace(net, nmz_trace_recorder_fn, rec);
        CHECK_OK(nmz_net_forward(net, &x, NULL));
        nmz_net_set_trace(net, NULL, NULL);
        for (e = 0; e < nmz_trace_recorder_count(rec); e++)
            CHECK_OK(nmz_attn_stats_add(&ts, nmz_trace_recorder_get(rec, e), ids, nmz_net_vocab(net)));
        CHECK(ts.n == 1 && as.n == 1 && ts.layers[0].queries == as.layers[0].queries &&
              !memcmp(ts.layers[0].mass, as.layers[0].mass, 2 * NMZ_ATTN_PATTERNS * sizeof(double)) &&
              !memcmp(ts.layers[0].top, as.layers[0].top, 2 * sizeof(double)));
        nmz_attn_stats_free(&ts);
        nmz_attn_stats_free(&as);
        nmz_tensor_free(&x);
        nmz_trace_recorder_free(rec);
    }
    free(ids);
    nmz_net_free(net);
}


/* memory: a model is measured before anything is allocated, a file before it is read, training before its
 * first step; each refused with what it needs and what is available. Absurd sizes are refused, not wrapped. */
static void test_memory_checks(void) {
    char *big[] = {"2", "600", "600", "1", "--seed", "1"}; /* 363 k weights: 1.4 MiB (training's state comes later) */
    char *absurd[] = {"2", "100000000", "100000000", "1"};
    float x[8] = {0, 0, 0, 1, 1, 0, 1, 1}, y[4] = {0, 1, 1, 0};
    lines l;
    nmz_net *net = NULL;
    nmz_dataset *ds = NULL;
    char path[512];
    snprintf(path, sizeof path, "%s", test_path("t_memory.nmz"));
    CHECK(nmz_memory_available() > 0); /* MemAvailable, not MemFree */
    nmz_memory_limit((size_t)1 << 20);
    CHECK(build(6, big, &l, &net) == NMZ_ERR_NOMEM && !net &&
          strstr(nmz_last_error(), "the model (its weights) needs 1.4 MiB of memory; 1.0 MiB is available"));
    nmz_memory_limit(0);
    CHECK(build(4, absurd, &l, &net) == NMZ_ERR_NOMEM && !net && /* 10^16 weights: measured, refused unallocated */
          strstr(nmz_last_error(), "of memory"));
    CHECK_OK(build(6, big, &l, &net));
    if (!net) return;
    CHECK_OK(nmz_net_save(net, path));
    nmz_net_free(net);
    net = NULL;
    nmz_memory_limit((size_t)1 << 20);
    CHECK(nmz_net_load(&net, path) == NMZ_ERR_NOMEM && !net && strstr(nmz_last_error(), "1.0 MiB is available"));
    nmz_memory_limit(0);
    CHECK_OK(nmz_net_load(&net, path));
    CHECK_OK(nmz_dataset_create(&ds, 4, 2, 1, x, y));
    if (net && ds) {
        nmz_train_opts o = *nmz_net_train_config(net);
        o.max_epochs = 1;
        o.val_fraction = 0;
        nmz_memory_limit(nmz_memory_used() + 1024); /* the net fits, a pass's activations do not */
        CHECK(nmz_net_train(net, ds, &o, NULL) == NMZ_ERR_NOMEM && strstr(nmz_last_error(), "training (") &&
              nmz_net_step(net) == 0); /* refused before anything changed */
        nmz_memory_limit(0);
        CHECK_OK(nmz_net_train(net, ds, &o, NULL));
        CHECK(nmz_net_train_memory(net, 4, 0) < nmz_net_train_memory(net, 400, 0));
    }
    nmz_dataset_free(ds);
    nmz_net_free(net);
    remove(path);
}


/* the memory available, not the free memory: the checks count MemAvailable (Linux), so with a large page cache a
 * need past MemFree and within MemAvailable passes. Decided by the check alone, with nothing allocated, so the
 * test does not depend on how much memory the machine has free. */
static void test_memory_available(void) {
#if defined(__linux__)
    unsigned long long free_kb = 0, avail_kb = 0;
    char line[160];
    FILE *f = fopen("/proc/meminfo", "r");
    size_t got = nmz_memory_available();
    if (!f) return;
    while (fgets(line, sizeof line, f)) {
        sscanf(line, "MemFree: %llu kB", &free_kb);
        sscanf(line, "MemAvailable: %llu kB", &avail_kb);
    }
    fclose(f);
    /* within 10% of MemAvailable as read here (it changes between the two reads) */
    CHECK(got > 0 && (double)got > 0.9 * (double)avail_kb * 1024 && (double)got < 1.1 * (double)avail_kb * 1024);
    CHECK_OK(nmz__memory_check(got / 2, "half the memory available"));
    CHECK_STATUS(nmz__memory_check(got * 2, "twice the memory available"), NMZ_ERR_NOMEM);
    CHECK(strstr(nmz_last_error(), "twice the memory available needs") && strstr(nmz_last_error(), "is available"));
    if (avail_kb > free_kb + 1024 * 1024) /* more than 1 GiB of cache the kernel gives back */
        CHECK_OK(nmz__memory_check((size_t)free_kb * 1024 + ((size_t)256 << 20), "past the free memory"));
#endif
}


/* the views in words: a pass and its trace view (the lines through the caller's function), ASCII when asked; a
 * text model's survival */
typedef struct view_lines {
    int n, forward, wide;
} view_lines;

static void count_line(const char *line, void *user) {
    view_lines *v = user;
    const unsigned char *p;
    v->n++;
    v->forward |= strstr(line, "FORWARD PASS") != NULL;
    for (p = (const unsigned char *)line; *p; p++) v->wide |= *p >= 0x80;
}

static void test_explain(void) {
    char *xor_args[] = {"2", "4", "1", "--seed", "1"};
    char *rnn[] = {"text", "16", "8:embed", "12:lstm", "53:out", "--vocab", "examples/names_en.txt", "--seed", "3"};
    lines l;
    nmz_net *net = NULL;
    nmz_tensor x = NMZ_TENSOR_EMPTY, t = NMZ_TENSOR_EMPTY;
    int64_t xs[2] = {1, 2}, ts[2] = {1, 1};
    nmz_trace_pass p;
    nmz_explain_opts o = nmz_explain_defaults();
    view_lines v;
    CHECK_OK(build(5, xor_args, &l, &net));
    if (!net) return;
    CHECK_OK(nmz_tensor_init(&x, 2, xs));
    CHECK_OK(nmz_tensor_init(&t, 2, ts));
    x.data[0] = 1;
    t.data[0] = 1;
    CHECK_OK(nmz_net_trace_pass(net, &x, &t, nmz_net_train_config(net), 0, NMZ_PASS_RECORD, -1, &p));
    CHECK(p.rec && nmz_trace_recorder_count(p.rec) > 0);
    CHECK(p.loss > 0);
    CHECK(!p.sv.T); /* a model of one sample: no survival */
    memset(&v, 0, sizeof v);
    CHECK_OK(nmz_explain_trace(p.rec, net, &o, 0, NULL, count_line, &v));
    CHECK(v.n > 20 && v.forward && v.wide); /* Unicode symbols by default */
    memset(&v, 0, sizeof v);
    o.ascii = 1;
    CHECK_OK(nmz_explain_trace(p.rec, net, &o, 0, NULL, count_line, &v));
    CHECK(v.n > 20 && v.forward && !v.wide);
    nmz_trace_pass_free(&p);
    nmz_tensor_free(&x);
    nmz_tensor_free(&t);
    nmz_net_free(net);
    net = NULL;
    CHECK_OK(build(9, rnn, &l, &net));
    if (net) {
        int ids[6] = {0}, k;
        nmz_survival sv;
        double loss = 0;
        for (k = 0; k < 6; k++) ids[k] = 10 + k;
        CHECK_OK(nmz_net_survival(net, ids, 5, 1, &sv, &loss));
        CHECK(sv.T == 5 && !strcmp(sv.kind, "lstm") && sv.h && sv.c && sv.gate_prod && loss > 0);
        nmz_survival_free(&sv);
        CHECK(nmz_net_survival(net, ids, 5, 2, &sv, &loss) == NMZ_ERR_ARG); /* one recurrent layer */
        nmz_net_free(net);
    }
}


/* a file's bytes into a buffer (malloc'd; NULL when unreadable) */
static unsigned char *file_bytes(const char *path, long *n) {
    FILE *f = fopen(path, "rb");
    unsigned char *b = NULL;
    *n = -1;
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) == 0 && (*n = ftell(f)) >= 0 && fseek(f, 0, SEEK_SET) == 0 &&
        (b = malloc((size_t)*n + 1)) != NULL && fread(b, 1, (size_t)*n, f) != (size_t)*n) {
        free(b);
        b = NULL;
    }
    fclose(f);
    return b;
}

static int same_file(const char *a, const char *b) {
    long na, nb;
    unsigned char *x = file_bytes(a, &na), *y = file_bytes(b, &nb);
    int same = x && y && na == nb && !memcmp(x, y, (size_t)na);
    free(x);
    free(y);
    return same;
}

/* a model file copied piece by piece without its optimizer state or its values: the file nmz_net_save_ex writes
 * of the loaded model; read as a structure with nothing allocated; a damaged file refused */
static void test_file_copy(void) {
    char *dense[] = {"2", "8:relu", "8:bn", "1", "--seed", "1", "--optimizer", "adam"};
    char *rnn[] = {"text", "16", "8:embed", "12:lstm", "53:out", "--vocab", "examples/names_en.txt", "--seed", "3"};
    char **models[2] = {dense, rnn};
    int counts[2] = {8, 9}, m;
    float x[8] = {0, 0, 0, 1, 1, 0, 1, 1}, y[4] = {0, 1, 1, 0};
    char full[512], saved[512], copied[512], bad[512], out[512];
    snprintf(full, sizeof full, "%s", test_path("t_copy.nmz"));
    snprintf(saved, sizeof saved, "%s", test_path("t_copy_saved.nmz"));
    snprintf(copied, sizeof copied, "%s", test_path("t_copy_copied.nmz"));
    snprintf(bad, sizeof bad, "%s", test_path("t_copy_bad.nmz"));
    snprintf(out, sizeof out, "%s", test_path("t_copy_out.nmz"));
    for (m = 0; m < 2; m++) {
        lines l;
        nmz_net *net = NULL, *back = NULL, *st = NULL;
        unsigned flags[2] = {NMZ_SAVE_NO_OPTIMIZER, NMZ_SAVE_STRUCTURE};
        int k;
        CHECK_OK(build(counts[m], models[m], &l, &net));
        if (!net) continue;
        if (m == 0) { /* trained a little: its Adam state and running statistics in the file */
            nmz_dataset *ds = NULL;
            nmz_train_opts o = *nmz_net_train_config(net);
            o.max_epochs = 3;
            o.batch_size = 2;
            o.val_fraction = 0;
            CHECK_OK(nmz_dataset_create(&ds, 4, 2, 1, x, y));
            CHECK_OK(nmz_net_train(net, ds, &o, NULL));
            nmz_dataset_free(ds);
        }
        CHECK_OK(nmz_net_save(net, full));
        CHECK_OK(nmz_net_load(&back, full));
        for (k = 0; k < 2 && back; k++) {
            CHECK_OK(nmz_net_save_ex(back, saved, flags[k]));
            CHECK_OK(nmz_file_copy(full, copied, flags[k]));
            CHECK(same_file(saved, copied));
        }
        /* the structure of the full file: shaped, nothing allocated, and described as the model */
        CHECK_OK(nmz_net_load_structure(&st, full));
        CHECK(st && nmz_net_is_structure_only(st) && nmz_net_param_count(st) == nmz_net_param_count(net) &&
              nmz_layer_param_value(nmz_net_layer(st, 0), 0)->data == NULL &&
              nmz_net_layer_count(st) == nmz_net_layer_count(net));
        if (m == 1) CHECK(st && nmz_net_vocab(st) && nmz_net_vocab(st)->size == 53);
        nmz_net_free(st);
        nmz_net_free(back);
        nmz_net_free(net);
    }
    { /* a damaged file: refused by the copy and the structure read, as by a load */
        long n;
        unsigned char *b = file_bytes(full, &n);
        nmz_net *st = NULL;
        FILE *f;
        if (b && n > 100) {
            b[n / 2] ^= 0x40;
            f = fopen(bad, "wb");
            if (f) {
                fwrite(b, 1, (size_t)n, f);
                fclose(f);
            }
            CHECK(nmz_file_copy(bad, out, NMZ_SAVE_STRUCTURE) == NMZ_ERR_FORMAT);
            CHECK(nmz_net_load_structure(&st, bad) != NMZ_OK && !st);
            f = fopen(bad, "wb"); /* cut short */
            if (f) {
                fwrite(b, 1, (size_t)n - 9, f);
                fclose(f);
            }
            CHECK(nmz_file_copy(bad, out, 0) == NMZ_ERR_FORMAT &&
                  strstr(nmz_last_error(), "end of file"));
        }
        free(b);
    }
    remove(full);
    remove(saved);
    remove(copied);
    remove(bad);
    remove(out);
}

/* training's state on demand: a model holds its weights alone until it trains; the gradients come with its first
 * backward pass and the optimizer's state with its first step, each checked first. A file's optimizer state stays in
 * the file until training resumes with that optimizer (then it is read back: training goes on as it would have in
 * memory), a save copies it from there byte for byte, and a file changed in the meantime is refused. */
static void test_training_state(void) {
    char *dense[] = {"2", "64:relu", "64:relu", "1", "--seed", "1", "--optimizer", "adam"};
    float x[8] = {0, 0, 0, 1, 1, 0, 1, 1}, y[4] = {0, 1, 1, 0};
    int64_t xs[2] = {4, 2}, ts[2] = {4, 1};
    char path[512], again[512], mem[512], file[512];
    lines l;
    nmz_net *net = NULL, *back = NULL, *other = NULL;
    nmz_dataset *ds = NULL;
    nmz_tensor xt = NMZ_TENSOR_EMPTY, tt = NMZ_TENSOR_EMPTY;
    nmz_gradcheck_result g;
    nmz_train_opts o;
    size_t weights;
    snprintf(path, sizeof path, "%s", test_path("t_state.nmz"));
    snprintf(again, sizeof again, "%s", test_path("t_state_again.nmz"));
    snprintf(mem, sizeof mem, "%s", test_path("t_state_mem.nmz"));
    snprintf(file, sizeof file, "%s", test_path("t_state_file.nmz"));
    CHECK_OK(build(8, dense, &l, &net));
    CHECK_OK(nmz_dataset_create(&ds, 4, 2, 1, x, y));
    CHECK_OK(nmz_tensor_init(&xt, 2, xs));
    CHECK_OK(nmz_tensor_init(&tt, 2, ts));
    if (!net || !ds || !xt.data || !tt.data) goto out;
    memcpy(xt.data, x, sizeof x);
    memcpy(tt.data, y, sizeof y);
    weights = nmz_net_param_count(net) * sizeof(float);
    CHECK_MSG(nmz_net_host_bytes(net) == weights && !nmz_layer_param_grad(nmz_net_layer(net, 0), 0),
              "built: %zu bytes for %zu of weights, and no gradients", nmz_net_host_bytes(net), weights);
    o = *nmz_net_train_config(net);
    o.max_epochs = 2;
    o.batch_size = 2;
    o.val_fraction = 0;
    CHECK_OK(nmz_net_train(net, ds, &o, NULL));
    CHECK_MSG(nmz_net_host_bytes(net) >= 4 * weights && nmz_layer_param_grad(nmz_net_layer(net, 0), 0),
              "trained: %zu bytes (the weights, their gradients, Adam's two moments: %zu)", nmz_net_host_bytes(net),
              4 * weights);
    CHECK_OK(nmz_net_save(net, path));
    /* read: the weights alone; saved again, the state copied from the file */
    CHECK_OK(nmz_net_load(&back, path));
    if (!back) goto out;
    CHECK_MSG(nmz_net_host_bytes(back) == weights && !nmz_layer_param_grad(nmz_net_layer(back, 0), 0),
              "read: %zu bytes for %zu of weights", nmz_net_host_bytes(back), weights);
    CHECK_OK(nmz_net_save(back, again));
    CHECK(same_file(path, again));
    CHECK_OK(nmz_net_save(back, path)); /* over the file it is in: copied before the file is replaced */
    CHECK(same_file(path, again) && nmz_net_host_bytes(back) == weights);
    /* training resumes as it goes on in memory, bit for bit */
    CHECK_OK(nmz_net_train(net, ds, &o, NULL));
    CHECK_OK(nmz_net_train(back, ds, &o, NULL));
    CHECK_OK(nmz_net_save(net, mem));
    CHECK_OK(nmz_net_save(back, file));
    CHECK(same_file(mem, file));
    nmz_net_free(back);
    back = NULL;
    /* the file changed before training needed its state, or is gone: refused, nothing trained */
    CHECK_OK(nmz_net_load(&back, again));
    CHECK_OK(nmz_net_save(net, again));
    CHECK(back && nmz_net_train(back, ds, &o, NULL) == NMZ_ERR_STATE &&
          strstr(nmz_last_error(), "has changed since the model was read") && nmz_net_step(back) == 4);
    nmz_net_free(back);
    back = NULL;
    CHECK_OK(nmz_net_load(&back, again));
    remove(again);
    CHECK(back && nmz_net_save(back, file) == NMZ_ERR_STATE && strstr(nmz_last_error(), "cannot be opened any more"));
    /* another optimizer starts afresh: the file's state is not needed */
    o.optimizer = NMZ_OPT_SGD;
    CHECK(back && nmz_net_train(back, ds, &o, NULL) == NMZ_OK);
    CHECK(back && nmz_net_save(back, file) == NMZ_OK);
    /* a backward pass, a step and a gradient check, each checked before it allocates */
    CHECK_OK(nmz_net_load(&other, path));
    if (!other) goto out;
    CHECK_OK(nmz_net_forward_mode(other, &xt, 0, NULL)); /* (its activations made) */
    nmz_memory_limit(nmz_memory_used() + 1024);
    CHECK(nmz_net_forward_mode(other, &xt, 1, NULL) == NMZ_ERR_NOMEM && strstr(nmz_last_error(), "a training step (") &&
          strstr(nmz_last_error(), "is available"));
    CHECK(nmz_net_gradcheck(other, &xt, &tt, 0, 0, 0, &g) == NMZ_ERR_NOMEM &&
          strstr(nmz_last_error(), "a gradient check ("));
    CHECK(nmz_net_backward(other, &tt, NULL) == NMZ_ERR_NOMEM && strstr(nmz_last_error(), "a backward pass ("));
    nmz_memory_limit(nmz_memory_used() + 2 * weights + 16384); /* the gradients and SGD's velocity fit, Adam's not */
    CHECK(nmz_net_backward(other, &tt, NULL) == NMZ_OK);
    CHECK(nmz_net_optimizer_step(other, &o, 0.1f) == NMZ_OK);
    o.optimizer = NMZ_OPT_ADAM;
    CHECK(nmz_net_optimizer_step(other, &o, 0.1f) == NMZ_ERR_NOMEM &&
          strstr(nmz_last_error(), "an optimizer step (the gradients and Adam's two moments"));
    nmz_memory_limit(0);
    CHECK_OK(nmz_net_drop_training_state(other));
    CHECK_MSG(nmz_net_host_bytes(other) < 2 * weights, "%zu bytes after the drop", nmz_net_host_bytes(other));
out:
    nmz_memory_limit(0);
    nmz_tensor_free(&xt);
    nmz_tensor_free(&tt);
    nmz_dataset_free(ds);
    nmz_net_free(other);
    nmz_net_free(back);
    nmz_net_free(net);
    remove(path);
    remove(again);
    remove(mem);
    remove(file);
}

typedef struct find_text {
    const char *want;
    int found;
} find_text;

static void find_line(const char *line, void *user) {
    find_text *f = user;
    f->found |= strstr(line, f->want) != NULL;
}

/* a text model's units: a BPE model's tokens, a character model's characters; encoded, labelled and named alike;
 * the attention statistics and the trace view over tokens */
static void test_units(void) {
    char *bp[11] = {"text", "32", "16:embed", "16:heads=2", "300:out", "--vocab", "examples/names_en.txt", "--bpe", "300",
                    "--seed", "4"};
    char *chars[] = {"text", "32", "16:embed", "16:heads=2", "53:out", "--vocab", "examples/names_en.txt", "--seed", "4"};
    char *xor_args[] = {"2", "4", "1", "--seed", "1"};
    const char *text = "Emma Olivia\nAva <|endoftext|> Mia Sophia Isabella";
    lines l;
    nmz_net *net = NULL;
    int *ids = NULL, *b = NULL, k, *u = NULL;
    int64_t n = 0, nu = 0, e;
    size_t m = 0;
    uint32_t bad = 0;
    char buf[64];
    nmz_attn_stats as;
    CHECK_OK(build(11, bp, &l, &net));
    if (!net) return;
    CHECK(nmz_net_unit_count(net) == 300 && !strcmp(nmz_net_unit_name(net, 0), "token") &&
          !strcmp(nmz_net_unit_name(net, 1), "tokens"));
    /* the tokenizer's ids, a special token's text read as plain text */
    CHECK_OK(nmz_net_encode(net, text, strlen(text), &ids, &n, &bad));
    CHECK_OK(nmz_bpe_encode(nmz_net_tokenizer(net), text, strlen(text), 0, &b, &m));
    CHECK(ids && b && (size_t)n == m && !memcmp(ids, b, m * sizeof *b) && bad == 0);
    for (e = 0; e < n; e++) CHECK(ids[e] != nmz_bpe_find(nmz_net_tokenizer(net), "<|endoftext|>"));
    free(b);
    /* labels: a leading space as ␣ (ASCII: _), a byte that is no whole character as \xNN, an id out of range */
    CHECK_OK(nmz_net_encode(net, " Ava", 4, &u, &nu, NULL));
    CHECK(nu >= 1 && !strncmp(nmz_net_unit_label(net, u[0], 0, buf, sizeof buf), "\xE2\x90\xA3", 3));
    CHECK(nu >= 1 && nmz_net_unit_label(net, u[0], 1, buf, sizeof buf)[0] == '_');
    free(u);
    k = nmz_bpe_find(nmz_net_tokenizer(net), "\xC3");
    CHECK(k >= 0 && !strcmp(nmz_net_unit_label(net, k, 0, buf, sizeof buf), "\\xC3"));
    CHECK(!strcmp(nmz_net_unit_label(net, 300, 0, buf, sizeof buf), "#300"));
    /* attention over tokens: the statistics, and the first window's weights a distribution per query */
    for (k = 0; k < nmz_net_layer_count(net) && !nmz_layer_has_attention(nmz_net_layer(net, k)); k++) {
    }
    CHECK_OK(nmz_net_attention_stats(net, ids, n, k, 0, &as));
    CHECK(as.n == 1 && as.heads == 2 && as.T == (n < 32 ? n : 32) && as.weights && as.layers[0].queries > 0);
    nmz_attn_stats_free(&as);
    CHECK_OK(nmz_net_encode(net, "Emma Ava Mia", 12, &u, &nu, NULL));
    if (u && nu >= 3 && nu <= 32) { /* the trace view of a pass over tokens names them */
        nmz_tensor x = NMZ_TENSOR_EMPTY, t = NMZ_TENSOR_EMPTY;
        int64_t xs[2] = {1, 0}, ts[3] = {1, 0, 300};
        nmz_trace_pass p;
        nmz_explain_opts o = nmz_explain_defaults();
        find_text f = {"the next token", 0};
        xs[1] = ts[1] = nu - 1;
        CHECK_OK(nmz_tensor_init(&x, 2, xs));
        CHECK_OK(nmz_tensor_init(&t, 3, ts));
        for (e = 0; e + 1 < nu; e++) {
            x.data[e] = (float)u[e];
            t.data[(size_t)e * 300 + u[e + 1]] = 1.0f;
        }
        CHECK_OK(nmz_net_trace_pass(net, &x, &t, nmz_net_train_config(net), 0, NMZ_PASS_RECORD, -1, &p));
        CHECK_OK(nmz_explain_trace(p.rec, net, &o, 0, NULL, find_line, &f));
        CHECK(f.found);
        f.want = nmz_net_unit_label(net, u[1], 0, buf, sizeof buf); /* a token's text, as the view shows it */
        f.found = 0;
        CHECK_OK(nmz_explain_trace(p.rec, net, &o, 0, NULL, find_line, &f));
        CHECK(f.found);
        nmz_trace_pass_free(&p);
        nmz_tensor_free(&x);
        nmz_tensor_free(&t);
    } else {
        CHECK(!"\"Emma Ava Mia\": 3 to 32 tokens");
    }
    free(u);
    u = NULL;
    free(ids);
    ids = NULL;
    nmz_net_free(net);
    net = NULL;
    /* a character model: its vocabulary's ids and characters */
    CHECK_OK(build(9, chars, &l, &net));
    if (net) {
        int *v = NULL, nl = nmz_vocab_index(nmz_net_vocab(net), '\n');
        int64_t nv = 0;
        CHECK(nmz_net_unit_count(net) == 53 && !strcmp(nmz_net_unit_name(net, 1), "characters"));
        CHECK_OK(nmz_net_encode(net, "Emma\nAva\n", 9, &ids, &n, NULL));
        CHECK_OK(nmz_vocab_encode(nmz_net_vocab(net), "Emma\nAva\n", 9, &v, &nv, NULL));
        CHECK(n == 9 && nv == 9 && !memcmp(ids, v, 9 * sizeof *v));
        CHECK(nmz_net_encode(net, "Emma~", 5, &u, &nu, &bad) == NMZ_ERR_ARG && bad == '~');
        CHECK(nl >= 0 && !strcmp(nmz_net_unit_label(net, nl, 0, buf, sizeof buf), "\xE2\x8F\x8E") &&
              !strcmp(nmz_net_unit_label(net, nl, 1, buf, sizeof buf), "\\n"));
        free(v);
        free(ids);
        nmz_net_free(net);
        net = NULL;
    }
    /* not a text model: no units */
    CHECK_OK(build(5, xor_args, &l, &net));
    if (net) {
        CHECK(nmz_net_unit_count(net) == 0 && !strcmp(nmz_net_unit_name(net, 0), ""));
        CHECK(nmz_net_encode(net, "a", 1, &u, &nu, NULL) == NMZ_ERR_ARG);
        nmz_net_free(net);
    }
}

/* ------------------------------------------------- a pass recorded for its view */

typedef struct view_text {
    char *p;
    size_t n, cap;
    int oom;
} view_text;

static void add_line(const char *line, void *user) {
    view_text *v = user;
    size_t k = strlen(line);
    if (v->oom) return;
    if (v->n + k + 2 > v->cap) {
        size_t cap = (v->n + k + 2) * 2;
        char *p = realloc(v->p, cap);
        if (!p) {
            v->oom = 1;
            return;
        }
        v->p = p;
        v->cap = cap;
    }
    memcpy(v->p + v->n, line, k);
    v->n += k;
    v->p[v->n++] = '\n';
    v->p[v->n] = '\0';
}

/* the values a recorder holds */
static size_t rec_values(const nmz_trace_recorder *rec) {
    size_t i, s = 0;
    int k;
    for (i = 0; i < nmz_trace_recorder_count(rec); i++) {
        const nmz_trace_event *ev = nmz_trace_recorder_get(rec, i);
        for (k = 0; k < ev->n_items; k++)
            if (ev->items[k].t) s += ev->items[k].t->size;
    }
    return s;
}

/* the first line where two views differ */
static void first_difference(const view_text *a, const view_text *b, char *out, size_t n) {
    size_t i = 0, start = 0;
    while (i < a->n && i < b->n && a->p[i] == b->p[i]) {
        if (a->p[i] == '\n') start = i + 1;
        i++;
    }
    snprintf(out, n, "whole: \"%.100s\" / for the view: \"%.100s\"", a->p ? a->p + start : "",
             b->p ? b->p + start : "");
}

typedef nmz_net *(*make_fn)(void);

/* one model and one view's choices: what nmz_explain_trace prints of the whole pass and of the pass recorded for that
 * view (each on a net made alike: a step changes its net) is the same, the latter holds fewer values (or as many, for
 * a model whose view prints every value), and another view of it is refused */
static void same_view(make_fn make, const nmz_tensor *x, const nmz_tensor *t, int apply, const nmz_explain_opts *o,
                      const nmz_explain_seq *choice, int fewer, const char *what) {
    nmz_net *a = make(), *b = make();
    nmz_trace_pass pw, pv;
    nmz_explain_seq sw, sv;
    view_text tw, tv;
    char diff[300];
    memset(&pw, 0, sizeof pw);
    memset(&pv, 0, sizeof pv);
    memset(&tw, 0, sizeof tw);
    memset(&tv, 0, sizeof tv);
    memset(&sw, 0, sizeof sw);
    sw.unit = sw.layer = sw.pos = sw.head = -1;
    sw.attn_n = 1;
    if (choice) sw = *choice;
    sv = sw;
    CHECK_MSG(a && b, "%s: the model", what);
    if (!a || !b) goto out;
    CHECK_OK(
        nmz_net_trace_pass(a, x, t, nmz_net_train_config(a), apply, NMZ_PASS_RECORD | NMZ_PASS_VIEWS, sw.layer, &pw));
    CHECK_OK(nmz_net_trace_view(b, x, t, nmz_net_train_config(b), apply, o, choice, &pv));
    if (!pw.rec || !pv.rec) goto out;
    CHECK_MSG(pw.loss == pv.loss && pw.sv.T == pv.sv.T && !pw.grad_e == !pv.grad_e, "%s: the same pass", what);
    sw.sv = pw.sv.T ? &pw.sv : NULL;
    sw.grad_e = pw.grad_e;
    sv.sv = pv.sv.T ? &pv.sv : NULL;
    sv.grad_e = pv.grad_e;
    CHECK_OK(nmz_explain_trace(pw.rec, a, o, apply, choice ? &sw : NULL, add_line, &tw));
    CHECK_OK(nmz_explain_trace(pv.rec, b, o, apply, choice ? &sv : NULL, add_line, &tv));
    first_difference(&tw, &tv, diff, sizeof diff);
    CHECK_MSG(!tw.oom && !tv.oom && tw.n > 200 && tw.n == tv.n && !memcmp(tw.p, tv.p, tw.n), "%s: %s", what, diff);
    CHECK_MSG(fewer ? rec_values(pv.rec) < rec_values(pw.rec) : rec_values(pv.rec) <= rec_values(pw.rec),
              "%s: %zu values for the view, %zu whole", what, rec_values(pv.rec), rec_values(pw.rec));
    { /* the view with other choices: refused, not printed from what was left out */
        nmz_explain_opts other = *o;
        other.full = !o->full;
        CHECK_STATUS(nmz_explain_trace(pv.rec, b, &other, apply, choice ? &sv : NULL, add_line, &tv), NMZ_ERR_ARG);
    }
out:
    free(tw.p);
    free(tv.p);
    nmz_trace_pass_free(&pw);
    nmz_trace_pass_free(&pv);
    nmz_net_free(a);
    nmz_net_free(b);
}

static nmz_net *made(int argc, char **argv) {
    lines l;
    nmz_net *net = NULL;
    return build(argc, argv, &l, &net) == NMZ_OK ? net : NULL;
}

static nmz_net *make_mlp(void) {
    char *a[] = {"2", "12", "3", "--seed", "1", "--optimizer", "sgd", "--momentum", "0.9"};
    return made(9, a);
}

static nmz_net *make_cnn(void) {
    char *a[] = {"1x8x8", "4:conv:k=3:relu", "4:pool:k=2", "10:softmax", "--seed", "2", "--optimizer", "adam",
                 "--normalize", "none"};
    return made(10, a);
}

static nmz_net *make_lstm(void) {
    char *a[] = {"text", "16", "8:embed", "12:lstm", "10:lstm", "53:out", "--vocab", "examples/names_en.txt",
                 "--seed", "3"};
    return made(10, a);
}

static nmz_net *make_gru(void) {
    char *a[] = {"text", "16", "8:embed", "12:gru", "53:out", "--vocab", "examples/names_en.txt", "--seed", "3"};
    return made(9, a);
}

static nmz_net *make_rnn(void) {
    char *a[] = {"text",   "16", "8:embed", "12:rnn", "53:out", "--vocab", "examples/names_en.txt", "--seed", "3",
                 "--optimizer", "sgd"};
    return made(11, a);
}

static nmz_net *make_gpt(void) {
    char *a[] = {"text", "32", "16:embed", "16:heads=2", "16:heads=2", "53:out", "--vocab", "examples/names_en.txt",
                 "--seed", "4"};
    return made(10, a);
}

static nmz_net *make_bpe(void) {
    char *a[] = {"text", "32", "16:embed", "16:heads=2", "300:out", "--vocab", "examples/names_en.txt", "--bpe", "300",
                 "--seed", "4"};
    return made(11, a);
}

/* a decoder of SmolLM's layers (rotary attention, 4 heads sharing 2 key/value heads; a GLU feed-forward; RMS norms; the
 * output tied to the embedding) over the characters of make_gpt's vocabulary */
static nmz_net *make_rope(void) {
    nmz_net *chars = make_gpt(), *net = NULL;
    nmz_layer *a[2], *f[2];
    int ok;
    int64_t shape[1] = {NMZ_ANY_LENGTH};
    if (!chars) return NULL;
    ok = nmz_net_create(&net, 1, shape, 5) == NMZ_OK;
    if (ok) {
        a[0] = nmz_layer_rmsnorm(1e-5);
        a[1] = nmz_layer_rope_attention(4, 2, 4, 10000.0, 64, 0);
        f[0] = nmz_layer_rmsnorm(1e-5);
        f[1] = nmz_layer_glu_ffn(24, 0);
        ok = nmz_net_add(net, nmz_layer_embedding(53, 16, NMZ_INIT_AUTO)) == NMZ_OK &&
             nmz_net_add(net, nmz_layer_residual(2, a)) == NMZ_OK &&
             nmz_net_add(net, nmz_layer_residual(2, f)) == NMZ_OK &&
             nmz_net_add(net, nmz_layer_rmsnorm(1e-5)) == NMZ_OK &&
             nmz_net_add(net, nmz_layer_tied_output_nobias(53)) == NMZ_OK &&
             nmz_net_add(net, nmz_layer_activation(NMZ_ACT_SOFTMAX, 0)) == NMZ_OK &&
             nmz_net_set_loss(net, NMZ_LOSS_CROSS_ENTROPY) == NMZ_OK && nmz_net_build(net) == NMZ_OK &&
             nmz_net_set_vocab(net, nmz_net_vocab(chars)) == NMZ_OK;
    }
    nmz_net_free(chars);
    if (!ok) {
        nmz_net_free(net);
        return NULL;
    }
    return net;
}

/* a text's ids as a sample: x the units, t the next one of each (one-hot over V) */
static void text_sample(make_fn make, const char *text, nmz_tensor *x, nmz_tensor *t) {
    nmz_net *net = make();
    int *ids = NULL;
    int64_t k;
    int64_t n = 0, xs[2] = {1, 0}, ts[3] = {1, 0, 0};
    CHECK(net != NULL);
    if (!net) return;
    CHECK_OK(nmz_net_encode(net, text, strlen(text), &ids, &n, NULL));
    if (ids && n >= 3) {
        xs[1] = ts[1] = n - 1;
        ts[2] = nmz_net_output_size(net);
        CHECK_OK(nmz_tensor_init(x, 2, xs));
        CHECK_OK(nmz_tensor_init(t, 3, ts));
        for (k = 0; k + 1 < n && x->data && t->data; k++) {
            x->data[k] = (float)ids[k];
            t->data[(size_t)k * ts[2] + ids[k + 1]] = 1.0f;
        }
    }
    free(ids);
    nmz_net_free(net);
}

/* a trace or a step printed records what its view shows (nmz_net_trace_view): for every kind of model and view, and
 * the choices each takes, the same lines as the whole pass gives */
static void test_trace_view(void) {
    nmz_explain_opts o = nmz_explain_defaults(), full = nmz_explain_defaults(), ascii = nmz_explain_defaults(),
                     at = nmz_explain_defaults();
    nmz_explain_seq c;
    nmz_tensor x = NMZ_TENSOR_EMPTY, t = NMZ_TENSOR_EMPTY;
    int k, apply;
    int64_t xs[2] = {1, 2}, ts[2] = {1, 3}, is[4] = {1, 1, 8, 8}, cs[2] = {1, 10};
    full.full = 1;
    ascii.ascii = ascii.legend = 1;
    at.at_set = 1;
    at.at_c = 1;
    at.at_y = 2;
    at.at_x = 3;
    /* models of samples: every event printed, of each weight's update its 8 largest changes (all with --full) */
    CHECK_OK(nmz_tensor_init(&x, 2, xs));
    CHECK_OK(nmz_tensor_init(&t, 2, ts));
    x.data[0] = 1;
    x.data[1] = -0.5f;
    t.data[2] = 1;
    for (apply = 0; apply <= 1; apply++) {
        same_view(make_mlp, &x, &t, apply, &o, NULL, 1, "MLP, SGD");
        same_view(make_mlp, &x, &t, apply, &full, NULL, 0, "MLP, SGD, --full");
    }
    nmz_tensor_free(&x);
    nmz_tensor_free(&t);
    CHECK_OK(nmz_tensor_init(&x, 4, is));
    CHECK_OK(nmz_tensor_init(&t, 2, cs));
    for (k = 0; k < 64; k++) x.data[k] = (float)((k * 37) % 11) / 10.0f;
    t.data[4] = 1;
    same_view(make_cnn, &x, &t, 0, &o, NULL, 1, "CNN, Adam");
    same_view(make_cnn, &x, &t, 1, &at, NULL, 1, "CNN, Adam, a position followed");
    same_view(make_cnn, &x, &t, 0, &full, NULL, 0, "CNN, Adam, --full");
    nmz_tensor_free(&x);
    nmz_tensor_free(&t);
    /* recurrent text models: the layer followed, its unit */
    text_sample(make_lstm, "Emma\nAva\nMia\n", &x, &t);
    memset(&c, 0, sizeof c);
    c.unit = c.layer = c.pos = c.head = -1;
    c.attn_n = 1;
    for (apply = 0; apply <= 1; apply++) {
        same_view(make_lstm, &x, &t, apply, &o, NULL, 1, "LSTM");
        same_view(make_lstm, &x, &t, apply, &o, &c, 1, "LSTM, the view's choices");
    }
    c.layer = 2; /* the second LSTM */
    c.unit = 3;
    same_view(make_lstm, &x, &t, 0, &o, &c, 1, "LSTM, the second layer, unit 4");
    same_view(make_lstm, &x, &t, 0, &full, &c, 1, "LSTM, the second layer, --full");
    same_view(make_gru, &x, &t, 0, &ascii, NULL, 1, "GRU, ASCII");
    same_view(make_rnn, &x, &t, 1, &o, NULL, 1, "RNN, SGD");
    nmz_tensor_free(&x);
    nmz_tensor_free(&t);
    /* Transformers: the attention layer, the position and the head followed */
    text_sample(make_gpt, "Emma\nAva\nMia\nSophia\n", &x, &t);
    c.unit = c.layer = c.pos = c.head = -1;
    for (apply = 0; apply <= 1; apply++) same_view(make_gpt, &x, &t, apply, &o, NULL, 1, "Transformer");
    c.attn_n = 2;
    c.pos = 5;
    c.head = 1;
    same_view(make_gpt, &x, &t, 0, &o, &c, 1, "Transformer, the second attention layer, position 6, head 2");
    same_view(make_gpt, &x, &t, 0, &full, &c, 1, "Transformer, the second attention layer, --full");
    c.attn_n = 3;
    same_view(make_gpt, &x, &t, 0, &o, &c, 1, "Transformer, an attention layer it does not have");
    nmz_tensor_free(&x);
    nmz_tensor_free(&t);
    text_sample(make_bpe, "Emma Ava Mia Sophia Isabella", &x, &t);
    same_view(make_bpe, &x, &t, 0, &o, NULL, 1, "BPE Transformer");
    same_view(make_bpe, &x, &t, 1, &ascii, NULL, 1, "BPE Transformer, ASCII, a step");
    nmz_tensor_free(&x);
    nmz_tensor_free(&t);
    text_sample(make_rope, "Emma\nAva\nMia\n", &x, &t);
    same_view(make_rope, &x, &t, 0, &o, NULL, 1, "rotary attention, GLU, RMS norms");
    same_view(make_rope, &x, &t, 1, &full, NULL, 1, "rotary attention, GLU, RMS norms, --full, a step");
    nmz_tensor_free(&x);
    nmz_tensor_free(&t);
}

const test_case model_tests[] = {{"model/units", test_units},
                                 {"model/trace_view", test_trace_view},
                                 {"model/training_state", test_training_state},
                                 {"model/file_copy", test_file_copy},
                                 {"model/explain", test_explain},
                                 {"model/memory_available", test_memory_available},
                                 {"model/memory_checks", test_memory_checks},
                                 {"model/inspect", test_inspect},
                                 {"model/text_syntax", test_text_syntax},
                                 {"model/train_settings", test_train_settings},
                                 {"model/text_seed", test_text_seed},
                                 {"model/gen_settings", test_gen_settings},
                                 {"model/chat_format", test_chat_format},
{"model/presets_and_specs", test_presets_and_specs},
                                 {"model/errors_are_messages", test_errors_are_messages},
                                 {"model/data_path_callback", test_data_path_callback},
                                 {"model/train_options", test_train_options},
                                 {"model/csv_rows_vocabulary", test_csv_rows_vocab},
                                 {"model/vocab_ascii", test_vocab_ascii},
                                 {NULL, NULL}};
