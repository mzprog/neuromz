/* memory_cases.c — see memory_cases.h. */
#include "memory_cases.h"

#include "internal.h"
#include "test.h"
#include "neuromz_layer.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct spec {
    const char *label;
    int batch;
    const char *argv[12]; /* a model spec (nmz_model_new), or NULL: a Llama-family decoder of width `llama` */
    int llama;
    int large; /* left out under the sanitizers (TEST_SANITIZED) */
} spec;

static const spec k_cases[] = {
    {"dense small", 32, {"64", "128:relu", "10:softmax"}, 0, 0},
    {"dense large", 64, {"784", "1024:relu", "1024:relu", "10:softmax"}, 0, 1},
    {"conv small", 32, {"1x28x28", "8:conv:k=3:relu", "8:pool:k=2", "16:conv:k=3:relu", "16:pool:k=2", "64:relu", "10:softmax"}, 0, 0},
    {"conv large", 32, {"3x32x32", "64:conv:k=3:pad=same:relu", "64:pool:k=2", "128:conv:k=3:pad=same:relu", "128:pool:k=2", "256:relu", "10:softmax"}, 0, 1},
    {"lstm small", 32, {"text", "32", "16:embed", "32:lstm", "53:out"}, 0, 0},
    {"lstm large", 32, {"text", "64", "64:embed", "256:lstm", "256:lstm", "53:out"}, 0, 1},
    {"gru small", 32, {"text", "32", "16:embed", "32:gru", "53:out"}, 0, 0},
    {"gru large", 32, {"text", "64", "64:embed", "256:gru", "256:gru", "53:out"}, 0, 1},
    {"attention small", 16, {"text", "32", "32:embed", "32:heads=2", "53:out"}, 0, 0},
    {"attention large", 16, {"text", "128", "128:embed", "128:heads=4", "128:heads=4", "128:heads=4", "53:out"}, 0, 1},
    {"llama small", 16, {NULL}, 16, 0},
    {"llama large", 16, {NULL}, 128, 1},
    {"series small", 32, {"12x3", "32:lstm", "32:last", "1"}, 0, 0},
    {"series large", 32, {"48x8", "128:lstm", "128:lstm", "128:last", "4"}, 0, 1},
};

/* the i-th case a build runs: every one, or the small ones under the sanitizers (NULL past the last) */
static const spec *case_at(int i) {
    int j;
    for (j = 0; j < (int)(sizeof k_cases / sizeof k_cases[0]); j++)
        if ((!TEST_SANITIZED || !k_cases[j].large) && i-- == 0) return &k_cases[j];
    return NULL;
}

int mem_case_count(void) {
    int n = 0;
    while (case_at(n)) n++;
    return n;
}

/* a pass's steps: a sequence's fixed length, else the training's (32 when it has none); 1 without steps */
static int64_t case_steps(const nmz_net *net, int64_t seq_len) {
    if (!nmz_net_is_sequence(net)) return 1;
    if (net->in_shape[0] != NMZ_ANY_LENGTH) return net->in_shape[0];
    return seq_len > 0 ? seq_len : 32;
}

static void quiet(const char *line, void *user) {
    (void)line;
    (void)user;
}

/* embedding, then per block res(rmsnorm, rope_attention), res(rmsnorm, glu_ffn); rmsnorm, the tied output */
static nmz_status llama(int64_t V, int64_t D, int64_t T, nmz_net **out) {
    const int blocks = D >= 64 ? 2 : 1, heads = D >= 64 ? 8 : 4, kv = heads / 2;
    const int64_t ffn = D * 8 / 3;
    int b;
    int64_t shape[1] = {NMZ_ANY_LENGTH};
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
    const spec *k = case_at(i);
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
            const int64_t n = 2 * k->batch, nin = nmz_net_input_size(c->net), nout = nmz_net_output_size(c->net);
            float *x = malloc(sizeof(float) * (size_t)n * (size_t)nin),
                  *y = calloc((size_t)n * (size_t)nout, sizeof(float));
            int64_t j;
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
    c->steps = case_steps(c->net, c->o.seq_len);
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
    return (size_t)d->n_samples * (((size_t)d->n_inputs + yw) * sizeof(float) + sizeof(int64_t)); /* the order: rows */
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
    *est = nmz__train_need(c->net, &c->o, c->ds, c->ds->n_samples, 0,
                           !nmz__train_measures(c->net, &c->o, (const nmz_dataset *const *)&c->ds, 1),
                           device); /* as the run checks it (one epoch, no validation: measured as it trains, no pass) */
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

/* ------------------------------------------------------------ the views' passes */

static const char *const k_pass_names[MEM_PASSES] = {"attention", "gates", "compare", "trace", "step", "gradcheck"};

const char *mem_pass_name(mem_pass k) { return k >= 0 && k < MEM_PASSES ? k_pass_names[k] : "?"; }

#define PASS_DECODERS (TEST_SANITIZED ? 0 : 2) /* SmolLM's and GPT-2's shapes, left out under the sanitizers */
#define PASS_STEPS 256 /* a decoder's text */

/* the models NMZ_MEMORY_MODELS names: their count, or the i-th path into buf */
static int named_models(int i, char *buf, size_t n) {
    const char *e = getenv("NMZ_MEMORY_MODELS"), *p = e;
    int k = 0;
    while (p && *p) {
        const char *q = strchr(p, ';');
        size_t len = q ? (size_t)(q - p) : strlen(p);
        if (len && k++ == i && buf) {
            snprintf(buf, n, "%.*s", (int)len, p);
            return 1;
        }
        p = q ? q + 1 : NULL;
    }
    return buf ? 0 : k;
}

int mem_pass_case_count(void) { return mem_case_count() + PASS_DECODERS + named_models(0, NULL, 0); }

/* SmolLM-135M's shape (gpt2 0) or GPT-2's (1), as llama.c and gpt2.c build them, with two of their blocks; a
 * vocabulary of their size */
static nmz_status decoder(int gpt2, nmz_net **out) {
    const int V = gpt2 ? 50257 : 49152, D = gpt2 ? 768 : 576, blocks = 2;
    int b;
    int64_t shape[1] = {NMZ_ANY_LENGTH};
    uint32_t *cps = malloc(sizeof *cps * (size_t)V);
    nmz_vocab *v = NULL;
    nmz_net *net = NULL;
    nmz_status s = cps ? nmz_net_create(&net, 1, shape, 7) : NMZ_ERR_NOMEM;
    if (s == NMZ_OK) s = nmz_net_add(net, nmz_layer_embedding(V, D, NMZ_INIT_AUTO));
    if (s == NMZ_OK && gpt2) s = nmz_net_add(net, nmz_layer_posenc(NMZ_POS_LEARNED, 1024));
    for (b = 0; b < blocks && s == NMZ_OK; b++) {
        if (gpt2) {
            s = nmz_net_add(net, nmz_layer_block(12, 64, 4 * D, NMZ_ACT_GELU, 0.0f));
        } else {
            nmz_layer *a[2], *f[2];
            a[0] = nmz_layer_rmsnorm(1e-5);
            a[1] = nmz_layer_rope_attention(9, 3, 64, 10000.0, 2048, 0);
            f[0] = nmz_layer_rmsnorm(1e-5);
            f[1] = nmz_layer_glu_ffn(1536, 0);
            if ((s = nmz_net_add(net, nmz_layer_residual(2, a))) == NMZ_OK)
                s = nmz_net_add(net, nmz_layer_residual(2, f));
        }
    }
    if (s == NMZ_OK) s = nmz_net_add(net, gpt2 ? nmz_layer_layernorm() : nmz_layer_rmsnorm(1e-5));
    if (s == NMZ_OK) s = nmz_net_add(net, nmz_layer_tied_output_nobias(V));
    if (s == NMZ_OK) s = nmz_net_add(net, nmz_layer_activation(NMZ_ACT_SOFTMAX, 0));
    if (s == NMZ_OK) s = nmz_net_set_loss(net, NMZ_LOSS_CROSS_ENTROPY);
    if (s == NMZ_OK) s = nmz_net_build(net);
    if (s == NMZ_OK) { /* V characters of the supplementary planes: one unit per output */
        for (b = 0; b < V; b++) cps[b] = 0x10000u + (uint32_t)b;
        if ((s = nmz_vocab_build(&v, cps, (size_t)V)) == NMZ_OK) s = nmz_net_set_vocab(net, v);
    }
    nmz_vocab_free(v);
    free(cps);
    if (s != NMZ_OK) {
        nmz_net_free(net);
        return s;
    }
    *out = net;
    return NMZ_OK;
}

int mem_pass_case_make(int i, mem_case *c) {
    char path[1024];
    if (i < mem_case_count()) /* its input normalization fitted, as training fits it */
        return mem_case_make(i, c) ||
                       (c->net->norm != NMZ_NORM_NONE && nmz_net_fit_normalization(c->net, c->ds) != NMZ_OK)
                   ? -1
                   : 0;
    memset(c, 0, sizeof *c);
    i -= mem_case_count();
    if (i < PASS_DECODERS) {
        snprintf(c->label, sizeof c->label, "%s (2 blocks)", i ? "gpt2" : "smollm");
        if (decoder(i, &c->net) != NMZ_OK) return -1;
    } else {
        const char *base;
        if (!named_models(i - PASS_DECODERS, path, sizeof path) || nmz_net_load(&c->net, path) != NMZ_OK) return -1;
        base = strrchr(path, '/') ? strrchr(path, '/') + 1 : path;
        if (strrchr(base, '\\')) base = strrchr(base, '\\') + 1;
        snprintf(c->label, sizeof c->label, "%.*s", (int)sizeof c->label - 1, base);
    }
    c->o = *nmz_net_train_config(c->net);
    c->steps = PASS_STEPS;
    return 0;
}

/* a text model: its units are its outputs */
static int is_text(const nmz_net *net) {
    return nmz_net_is_sequence(net) && nmz_net_unit_count(net) > 0 &&
           nmz_net_unit_count(net) == nmz_net_output_size(net);
}

static int has_layer(const nmz_net *net, int attention, int gated) {
    int i;
    for (i = 0; i < nmz_net_layer_count(net); i++) {
        nmz_layer *l = nmz_net_layer((nmz_net *)net, i);
        const char *ty = nmz_layer_type(l);
        if (attention && nmz_layer_has_attention(l)) return i;
        if (gated && (!strcmp(ty, "lstm") || !strcmp(ty, "gru"))) return i;
        if (!attention && !gated && nmz_layer_is_recurrent(l)) return i;
    }
    return -1;
}

int mem_case_has_pass(const mem_case *c, mem_pass k) {
    switch (k) {
    case MEM_ATTENTION: return is_text(c->net) && has_layer(c->net, 1, 0) >= 0;
    case MEM_GATES: return is_text(c->net) && has_layer(c->net, 0, 1) >= 0;
    case MEM_COMPARE: return is_text(c->net) && (has_layer(c->net, 1, 0) >= 0 || has_layer(c->net, 0, 0) >= 0);
    case MEM_GRADCHECK: return nmz_net_param_count(c->net) <= 100000;
    default: return 1;
    }
}

/* the pass's input and targets: a text of T + 1 units (ids), the first T as input and the next as targets; else a
 * sample of the input's shape and one target row */
static nmz_status pass_data(const mem_case *c, int **ids, nmz_tensor *x, nmz_tensor *t) {
    const nmz_net *net = c->net;
    const int64_t T = c->steps;
    int64_t k;
    int64_t shape[NMZ_MAX_RANK + 1];
    nmz_status s;
    if (is_text(net)) {
        const int64_t V = nmz_net_output_size(net);
        if (!(*ids = malloc(sizeof **ids * (size_t)(T + 1)))) return NMZ_ERR_NOMEM;
        for (k = 0; k <= T; k++) (*ids)[k] = (int)((k * 7919 + 13) % V);
        shape[0] = 1;
        shape[1] = T;
        shape[2] = V;
        if ((s = nmz_tensor_init(x, 2, shape)) != NMZ_OK || (s = nmz_tensor_init(t, 3, shape)) != NMZ_OK) return s;
        for (k = 0; k < T; k++) {
            x->data[k] = (float)(*ids)[k];
            t->data[(size_t)k * V + (size_t)(*ids)[k + 1]] = 1.0f;
        }
        return NMZ_OK;
    }
    shape[0] = 1;
    for (k = 0; k < net->in_rank; k++) shape[k + 1] = net->in_shape[k] == NMZ_ANY_LENGTH ? T : net->in_shape[k];
    if ((s = nmz_tensor_init(x, net->in_rank + 1, shape)) != NMZ_OK) return s;
    for (k = 0; k < x->size; k++) x->data[k] = (float)((k * 7919) % 100) / 100.0f;
    shape[1] = nmz_net_output_size(net);
    if ((s = nmz_tensor_init(t, 2, shape)) != NMZ_OK) return s;
    t->data[0] = 1.0f;
    return NMZ_OK;
}

nmz_status mem_case_pass(mem_case *c, mem_pass k, int device, size_t est[2], size_t real[2]) {
    nmz_tensor x = NMZ_TENSOR_EMPTY, t = NMZ_TENSOR_EMPTY;
    nmz_explain_opts eo = nmz_explain_defaults();
    nmz_attn_stats as;
    nmz_gate_stats gs;
    nmz_survival sv;
    nmz_trace_pass tp;
    nmz_gradcheck_result gr;
    int *ids = NULL;
    size_t host0, dev0 = 0, ws0 = 0, ws1 = 0;
    double loss = 0;
    nmz_status s;
    est[0] = est[1] = real[0] = real[1] = 0;
    if ((s = pass_data(c, &ids, &x, &t)) != NMZ_OK) goto out;
    nmz__fast_pool_release(); /* the pass's work space from nothing, as the estimate counts it */
    host0 = nmz_memory_used();
    nmz_memory_peak_reset();
    if (device) {
        dev0 = device_now(&ws0);
        nmz_backend_thread_peak_reset();
    }
    switch (k) {
    case MEM_ATTENTION:
        if ((s = nmz_net_attention_stats(c->net, ids, c->steps, has_layer(c->net, 1, 0), 0, &as)) == NMZ_OK)
            nmz_attn_stats_free(&as);
        break;
    case MEM_GATES:
        if ((s = nmz_net_gate_stats(c->net, ids, c->steps, &gs)) == NMZ_OK) nmz_gate_stats_free(&gs);
        break;
    case MEM_COMPARE:
        if ((s = nmz_net_survival(c->net, ids, c->steps, 1, &sv, &loss)) == NMZ_OK) nmz_survival_free(&sv);
        break;
    case MEM_TRACE:
    case MEM_STEP:
        if ((s = nmz_net_trace_view(c->net, &x, &t, &c->o, k == MEM_STEP, &eo, NULL, &tp)) == NMZ_OK)
            nmz_trace_pass_free(&tp);
        break;
    default: s = nmz_net_gradcheck_mode(c->net, &x, &t, 1e-3, 0, 0, 0, &gr); break;
    }
    real[0] = nmz_memory_peak() - host0;
    if (device) {
        device_now(&ws1);
        real[1] = nmz_backend_thread_peak() - dev0 + (ws1 > ws0 ? ws1 - ws0 : 0);
    }
    nmz__view_last_need(&est[0], &est[1]); /* what the view's check worked out */
out:
    free(ids);
    nmz_tensor_free(&x);
    nmz_tensor_free(&t);
    return s;
}
