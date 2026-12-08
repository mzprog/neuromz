/* test_model.c — models described in words (nmz_model_new):
 * presets and layer specs build the expected nets, every choice is
 * explained, errors are messages (never output), and the training-option
 * parser and description. The program's own test compares its `new`
 * output with what it printed before the move, byte for byte. */
#include "test.h"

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
    CHECK(net && nmz_net_param_count(net) == 27562);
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
        char *c1[7] = {"3x32x32", "8:conv:k=3:relu", "8:pool:k=2", "16:conv:k=3:relu", "16:pool:k=2", "64:relu", "10:softmax"};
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
          strstr(nmz_last_error(), "new text 64 4:lstm SIZE:out") != NULL);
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
    CHECK(build(5, num, &l, &net) != NMZ_OK && strstr(nmz_last_error(), "--chat-user"));
    nmz_net_free(back);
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

const test_case model_tests[] = {{"model/text_syntax", test_text_syntax},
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
