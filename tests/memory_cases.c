/* memory_cases.c — see memory_cases.h. */
#include "memory_cases.h"

#include "internal.h"
#include "neuromz_layer.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct spec {
    const char *label;
    int batch;
    const char *argv[12]; /* a model spec (nmz_model_new), or NULL: a Llama-family decoder of width `llama` */
    int llama;
} spec;

static const spec k_cases[] = {
    {"dense small", 32, {"64", "128:relu", "10:softmax"}, 0},
    {"dense large", 64, {"784", "1024:relu", "1024:relu", "10:softmax"}, 0},
    {"conv small", 32, {"1x28x28", "8:conv:k=3:relu", "8:pool:k=2", "16:conv:k=3:relu", "16:pool:k=2", "64:relu", "10:softmax"}, 0},
    {"conv large", 32, {"3x32x32", "64:conv:k=3:pad=same:relu", "64:pool:k=2", "128:conv:k=3:pad=same:relu", "128:pool:k=2", "256:relu", "10:softmax"}, 0},
    {"lstm small", 32, {"text", "32", "16:embed", "32:lstm", "53:out"}, 0},
    {"lstm large", 32, {"text", "64", "64:embed", "256:lstm", "256:lstm", "53:out"}, 0},
    {"gru small", 32, {"text", "32", "16:embed", "32:gru", "53:out"}, 0},
    {"gru large", 32, {"text", "64", "64:embed", "256:gru", "256:gru", "53:out"}, 0},
    {"attention small", 16, {"text", "32", "32:embed", "32:heads=2", "53:out"}, 0},
    {"attention large", 16, {"text", "128", "128:embed", "128:heads=4", "128:heads=4", "128:heads=4", "53:out"}, 0},
    {"llama small", 16, {NULL}, 16},
    {"llama large", 16, {NULL}, 128},
    {"series small", 32, {"12x3", "32:lstm", "32:last", "1"}, 0},
    {"series large", 32, {"48x8", "128:lstm", "128:lstm", "128:last", "4"}, 0},
};

int mem_case_count(void) { return (int)(sizeof k_cases / sizeof k_cases[0]); }

static void quiet(const char *line, void *user) {
    (void)line;
    (void)user;
}

/* embedding, then per block res(rmsnorm, rope_attention), res(rmsnorm, glu_ffn); rmsnorm, the tied output */
static nmz_status llama(int V, int D, int T, nmz_net **out) {
    const int blocks = D >= 64 ? 2 : 1, heads = D >= 64 ? 8 : 4, kv = heads / 2, ffn = D * 8 / 3;
    int shape[1] = {NMZ_ANY_LENGTH}, b;
    nmz_net *net = NULL;
    nmz_status s = nmz_net_create(&net, 1, shape, 7);
    if (s == NMZ_OK) s = nmz_net_add(net, nmz_layer_embedding(V, D, NMZ_INIT_AUTO));
    for (b = 0; b < blocks && s == NMZ_OK; b++) {
        nmz_layer *a[2], *f[2];
        a[0] = nmz_layer_rmsnorm(1e-5);
        a[1] = nmz_layer_rope_attention(heads, kv, D / heads, 10000.0, T, 0);
        f[0] = nmz_layer_rmsnorm(1e-5);
        f[1] = nmz_layer_glu_ffn(ffn, 0);
        if ((s = nmz_net_add(net, nmz_layer_residual(2, a))) == NMZ_OK) s = nmz_net_add(net, nmz_layer_residual(2, f));
    }
    if (s == NMZ_OK) s = nmz_net_add(net, nmz_layer_rmsnorm(1e-5));
    if (s == NMZ_OK) s = nmz_net_add(net, nmz_layer_tied_output_nobias(V));
    if (s == NMZ_OK) s = nmz_net_add(net, nmz_layer_activation(NMZ_ACT_SOFTMAX, 0));
    if (s == NMZ_OK) s = nmz_net_set_loss(net, NMZ_LOSS_CROSS_ENTROPY);
    if (s == NMZ_OK) s = nmz_net_build(net);
    if (s != NMZ_OK) {
        nmz_net_free(net);
        return s;
    }
    *out = net;
    return NMZ_OK;
}

int mem_case_make(int i, mem_case *c) {
    const spec *k = &k_cases[i];
    int argc = 0, T = k->llama ? 32 : 0;
    char *argv[16];
    memset(c, 0, sizeof *c);
    snprintf(c->label, sizeof c->label, "%s", k->label);
    if (k->llama) { /* the text first: its vocabulary sizes the decoder */
        nmz_text_opts t = nmz_text_defaults();
        t.seq_len = T;
        if (nmz_dataset_load_text(&c->ds, "examples/names_en.txt", &t) != NMZ_OK ||
            llama(c->ds->vocab ? c->ds->n_outputs : 0, k->llama, T, &c->net) != NMZ_OK ||
            nmz_net_set_vocab(c->net, c->ds->vocab) != NMZ_OK)
            return -1;
        c->o = *nmz_net_train_config(c->net);
        c->o.seq_len = T;
    } else {
        nmz_model_env env;
        memset(&env, 0, sizeof env);
        env.print = quiet;
        while (argc < 12 && k->argv[argc]) {
            argv[argc] = (char *)k->argv[argc];
            argc++;
        }
        if (!strcmp(argv[0], "text")) argv[argc++] = "--vocab", argv[argc++] = "examples/names_en.txt";
        argv[argc++] = "--seed";
        argv[argc++] = "1";
        if (nmz_model_new(argc, argv, &env, &c->net) != NMZ_OK) return -1;
        c->o = *nmz_net_train_config(c->net);
        if (nmz_net_vocab(c->net)) {
            nmz_text_opts t = nmz_text_defaults();
            t.vocab = nmz_net_vocab(c->net);
            t.seq_len = c->o.seq_len;
            if (nmz_dataset_load_text(&c->ds, "examples/names_en.txt", &t) != NMZ_OK) return -1;
        } else {
            const int n = 2 * k->batch, nin = nmz_net_input_size(c->net), nout = nmz_net_output_size(c->net);
            float *x = malloc(sizeof(float) * (size_t)n * nin), *y = calloc((size_t)n * nout, sizeof(float));
            int j;
            if (!x || !y) {
                free(x);
                free(y);
                return -1;
            }
            for (j = 0; j < n * nin; j++) x[j] = (float)((j * 7919) % 100) / 100.0f;
            for (j = 0; j < n; j++) y[(size_t)j * nout + j % nout] = 1.0f;
            j = nmz_dataset_create(&c->ds, n, nin, nout, x, y) != NMZ_OK;
            free(x);
            free(y);
            if (j) return -1;
        }
    }
    if (c->ds->n_samples > 2 * k->batch) nmz_dataset_truncate(c->ds, 2 * k->batch); /* two batches */
    c->o.max_epochs = 1;
    c->o.batch_size = k->batch;
    c->o.val_fraction = 0;
    c->o.patience = 0;
    return 0;
}

void mem_case_free(mem_case *c) {
    nmz_dataset_free(c->ds);
    nmz_net_free(c->net);
    memset(c, 0, sizeof *c);
}

size_t mem_case_data(const mem_case *c) { /* as train.c's resident_load copies it */
    const nmz_dataset *d = c->ds;
    size_t yw = d->y_index ? (size_t)(d->time_steps > 0 ? d->time_steps : 1) : (size_t)d->n_outputs;
    return (size_t)d->n_samples * ((size_t)d->n_inputs + yw + 1) * sizeof(float);
}

static size_t device_now(size_t *workspaces) {
    nmz_device_info d;
    memset(&d, 0, sizeof d);
    nmz_backend_info(&d);
    *workspaces = d.mem_thread_states;
    return nmz_backend_thread_used();
}

nmz_status mem_case_train(mem_case *c, int device, size_t *est, size_t *real) {
    size_t before, ws0 = 0, ws1 = 0;
    nmz_status s;
    nmz__fast_pool_release(); /* the run's work space from nothing, as the estimate counts it */
    *est = nmz__train_need(c->net, &c->o, c->ds, c->ds->n_samples, 0, device); /* as the run checks it */
    if (device) {
        before = device_now(&ws0);
        nmz_backend_thread_peak_reset();
    } else {
        before = nmz_memory_used();
        nmz_memory_peak_reset();
    }
    s = nmz_net_train(c->net, c->ds, &c->o, NULL);
    if (device) {
        device_now(&ws1);
        *real = nmz_backend_thread_peak() - before + (ws1 > ws0 ? ws1 - ws0 : 0);
    } else {
        *real = nmz_memory_peak() - before;
    }
    return s;
}
