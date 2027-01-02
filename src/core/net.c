/* net.c — the network: a sequential stack of layers plus the buffers that
 * connect them.
 *
 *   acts[0]   = input x                 dacts[0]   = ∂L/∂x
 *   acts[i+1] = layer_i(acts[i])        dacts[i+1] = ∂L/∂acts[i+1]
 *
 * backward() computes EVERY gradient first; update() changes weights in a
 * separate pass, so no gradient is ever computed from already-updated
 * weights (a v1 bug).
 *
 * Every computation goes through the backend the net is on (net->be, which
 * follows nmz_backend_select): layers get it in their nmz_ctx, and the
 * optimizer and clipping call its ops. On the CPU these are the reference
 * loops; nothing else changes. */
#include "internal.h"

#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ----------------------------------------------------------- layer helpers */

nmz_layer *nmz_layer_alloc(const nmz_layer_ops *ops, void *self) {
    nmz_layer *l = calloc(1, sizeof *l);
    if (!l) {
        nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        return NULL;
    }
    l->ops = ops;
    l->self = self;
    return l;
}

void nmz_layer_free(nmz_layer *l) {
    if (!l) return;
    if (l->ops && l->ops->destroy) l->ops->destroy(l);
    free(l);
}

const char *nmz_layer_type(const nmz_layer *l) { return l && l->ops ? l->ops->type : "?"; }

static void describe_in(const nmz_layer *l, char *buf, size_t n) {
    buf[0] = '\0';
    if (!l || !l->ops || !l->ops->describe)
        snprintf(buf, n, "?");
    else
        l->ops->describe(l, buf, n);
}

/* the layer's description whole: its describe op writes into a buffer of n bytes (cutting, like snprintf), so the
 * buffer grows until the text leaves room (malloc'd; NULL: no memory) */
char *nmz__layer_describe_dup(const nmz_layer *l) {
    size_t n = 128;
    for (;;) {
        char *buf = malloc(n);
        if (!buf) return NULL;
        describe_in(l, buf, n);
        if (strlen(buf) + 1 < n || n > (size_t)INT_MAX) return buf;
        free(buf);
        n *= 2;
    }
}

int nmz_layer_describe(const nmz_layer *l, char *buf, size_t n) {
    char *d = nmz__layer_describe_dup(l);
    size_t len;
    if (!d) { /* no memory: what fits */
        if (!buf || n == 0) return 0;
        describe_in(l, buf, n);
        return (int)strlen(buf);
    }
    len = strlen(d);
    if (buf && n) snprintf(buf, n, "%s", d);
    free(d);
    return len > (size_t)INT_MAX ? INT_MAX : (int)len;
}

int nmz_layer_param_count(const nmz_layer *l) {
    return l && l->ops ? l->ops->param_count(l) : 0;
}

static nmz_param layer_param(const nmz_layer *l, int i) {
    nmz_param none = {NULL, NULL, NULL};
    if (!l || i < 0 || i >= nmz_layer_param_count(l)) return none;
    return l->ops->param((nmz_layer *)l, i);
}

nmz_param nmz__param(const nmz_layer *l, int i) { return layer_param(l, i); }

const char *nmz_layer_param_name(const nmz_layer *l, int i) { return layer_param(l, i).name; }
/* The public accessors hand out host data the caller may change: the host
 * copy becomes the newer one (a device copy is refreshed before its next
 * use). */
nmz_tensor *nmz_layer_param_value(nmz_layer *l, int i) {
    nmz_tensor *t = layer_param(l, i).value;
    nmz__hu(t);
    return t;
}
nmz_tensor *nmz_layer_param_grad(nmz_layer *l, int i) {
    nmz_tensor *t = layer_param(l, i).grad;
    if (!t || !nmz__tensor_stored(t)) return NULL; /* no backward pass yet: no gradient */
    nmz__hu(t);
    return t;
}

int nmz_layer_activation_kind(const nmz_layer *l) {
    if (!l || l->ops != &nmz__activation_ops) return -1;
    return (int)nmz__activation_layer_act(l);
}

/* Product of the dimensions; NMZ_ANY_LENGTH (0) dims count as 1, so for
 * sequence nets sizes are "per time step". */
static int64_t shape_prod(int rank, const int64_t *shape) {
    int64_t p = 1;
    int i;
    for (i = 0; i < rank; i++) p *= shape[i] ? shape[i] : 1;
    return p;
}

int64_t nmz_layer_output_size(const nmz_layer *l) { return l ? shape_prod(l->out_rank, l->out_shape) : 0; }
int64_t nmz_layer_input_size(const nmz_layer *l) { return l ? shape_prod(l->in_rank, l->in_shape) : 0; }

/* ------------------------------------------------------------- lifecycle */

nmz_train_opts nmz_train_defaults(void) {
    nmz_train_opts o;
    memset(&o, 0, sizeof o);
    o.max_epochs = 1000;
    o.batch_size = 32;
    o.learning_rate = 0.1f;
    o.momentum = 0.9f;
    o.shuffle = 1;
    o.target_loss = 1e-3;
    o.optimizer = NMZ_OPT_SGD;
    o.beta1 = 0.9f;
    o.beta2 = 0.999f;
    o.epsilon = 1e-8f;
    o.schedule = NMZ_SCHED_CONSTANT;
    o.step_size = 10;
    o.gamma = 0.5f;
    o.min_lr = 0.0f;
    o.val_fraction = 0.0f;
    o.clip_norm = 0.0f;
    o.carry_state = 0;
    o.seq_len = 0;
    o.patience = 0;
    return o;
}

nmz_status nmz_net_create(nmz_net **out, int input_rank, const int64_t *input_shape, uint64_t seed) {
    nmz_net *net;
    int64_t n;
    nmz_status s;
    int i;
    if (!out) return nmz__fail(NMZ_ERR_ARG, "out is NULL");
    *out = NULL;
    if (input_rank < 1 || input_rank > NMZ_MAX_RANK - 1)
        return nmz__fail(NMZ_ERR_ARG, "input rank must be 1..%d (batch dim is added)", NMZ_MAX_RANK - 1);
    if (!input_shape) return nmz__fail(NMZ_ERR_ARG, "input shape is NULL");
    if (input_shape[0] == NMZ_ANY_LENGTH) { /* sequence: any number of time steps */
        if (input_rank > 1 && (s = nmz__shape_size(input_rank - 1, input_shape + 1, &n)) != NMZ_OK) return s;
    } else if ((s = nmz__shape_size(input_rank, input_shape, &n)) != NMZ_OK) {
        return s;
    }
    net = calloc(1, sizeof *net);
    if (!net) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    net->in_rank = input_rank;
    for (i = 0; i < input_rank; i++) net->in_shape[i] = input_shape[i];
    net->be = &nmz__cpu_backend;
    net->loss = NMZ_LOSS_MSE;
    net->train = nmz_train_defaults();
    net->opt_kind = -1;
    nmz_rng_seed(&net->rng, seed, 0x4e4d5aULL /* "NMZ" stream */);
    *out = net;
    return NMZ_OK;
}

static void free_buffers(nmz_net *net) {
    int i;
    if (net->acts)
        for (i = 0; i <= net->n_layers; i++) nmz_tensor_free(&net->acts[i]);
    if (net->dacts)
        for (i = 0; i <= net->n_layers; i++) nmz_tensor_free(&net->dacts[i]);
    for (i = 0; i < net->n_params; i++) {
        if (net->opt_m) nmz_tensor_free(&net->opt_m[i]);
        if (net->opt_v) nmz_tensor_free(&net->opt_v[i]);
    }
    free(net->acts);
    free(net->dacts);
    free(net->opt_m);
    free(net->opt_v);
    free(net->param_refs);
    net->acts = net->dacts = net->opt_m = net->opt_v = NULL;
    net->param_refs = NULL;
    net->n_params = 0;
    net->pass_be = NULL;
    nmz__net_forget_opt_file(net);
}

void nmz__net_forget_opt_file(nmz_net *net) {
    free(net->opt_file);
    net->opt_file = NULL;
    net->opt_file_at = 0;
    net->opt_file_len = 0;
    net->opt_file_crc = 0;
    net->opt_file_wide = 0;
}

nmz_status nmz__net_grads(nmz_net *net) {
    nmz_status s;
    int k;
    for (k = 0; k < net->n_params; k++) {
        nmz_tensor *g = layer_param(net->layers[net->param_refs[k].layer], net->param_refs[k].index).grad;
        if (g && (s = nmz__tensor_storage(g)) != NMZ_OK) return s;
    }
    return NMZ_OK;
}

nmz_status nmz__net_moments(nmz_net *net, int optimizer, int restore) {
    nmz_status s;
    int k;
    for (k = 0; k < net->n_params; k++)
        if ((s = nmz__tensor_storage(&net->opt_m[k])) != NMZ_OK ||
            (nmz__optimizer_uses_v(optimizer) && (s = nmz__tensor_storage(&net->opt_v[k])) != NMZ_OK))
            return s;
    return restore && net->opt_file && net->opt_kind == optimizer ? nmz__optimizer_read_back(net) : NMZ_OK;
}

void nmz_net_free(nmz_net *net) {
    int i;
    if (!net) return;
    free_buffers(net);
    for (i = 0; i < net->n_layers; i++) nmz_layer_free(net->layers[i]);
    free(net->layers);
    for (i = 0; i < net->n_classes; i++) free(net->class_names[i]);
    free(net->class_names);
    for (i = 0; i < 6; i++) nmz_tensor_free(&net->scratch[i]);
    nmz__norm_free(net);
    nmz_tensor_free(&net->in1);
    nmz_tensor_free(&net->out1);
    nmz_tensor_free(&net->norm_t);
    nmz_tensor_free(&net->tgt);
    nmz_vocab_free(net->vocab);
    nmz_bpe_free(net->bpe);
    free(net->data_path);
    free(net->item_hash);
    free(net->gen_end);
    free(net->chat_user);
    free(net->chat_agent);
    free(net->ctx_layout);
    free(net->ctx_item);
    free(net->app_data);
    nmz__loss_heads_free(net);
    nmz__net_lr_free(net); /* (its lists of steps) */
    nmz__stages_free(net->stages);
    free(net);
}

nmz_status nmz_net_add(nmz_net *net, nmz_layer *layer) {
    const int64_t *in_shape;
    int in_rank;
    nmz_status s;
    if (!layer) return nmz__fail(NMZ_ERR_ARG, "layer is NULL (did its factory fail?)");
    if (!net) {
        nmz_layer_free(layer);
        return nmz__fail(NMZ_ERR_ARG, "net is NULL");
    }
    if (net->built) {
        nmz_layer_free(layer);
        return nmz__fail(NMZ_ERR_STATE, "cannot add layers after the network was built");
    }
    if (net->n_layers == net->cap_layers) {
        int cap = net->cap_layers ? net->cap_layers * 2 : 8;
        nmz_layer **p = realloc(net->layers, (size_t)cap * sizeof *p);
        if (!p) {
            nmz_layer_free(layer);
            return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        }
        net->layers = p;
        net->cap_layers = cap;
    }
    if (net->n_layers == 0) {
        in_rank = net->in_rank;
        in_shape = net->in_shape;
    } else {
        nmz_layer *prev = net->layers[net->n_layers - 1];
        in_rank = prev->out_rank;
        in_shape = prev->out_shape;
    }
    layer->in_rank = in_rank;
    memcpy(layer->in_shape, in_shape, sizeof *layer->in_shape * (size_t)in_rank);
    s = layer->ops->setup(layer, in_rank, in_shape, &layer->out_rank, layer->out_shape);
    if (s != NMZ_OK) {
        nmz_layer_free(layer);
        return s;
    }
    net->layers[net->n_layers++] = layer;
    return NMZ_OK;
}

nmz_status nmz_net_add_dense(nmz_net *net, int64_t units, nmz_act act, nmz_init init) {
    nmz_status s = nmz_net_add(net, nmz_layer_dense(units, init));
    if (s != NMZ_OK || act == NMZ_ACT_LINEAR) return s;
    return nmz_net_add(net, nmz_layer_activation(act, 0.0f));
}

nmz_status nmz_net_set_loss(nmz_net *net, nmz_loss loss) {
    if (!net) return nmz__fail(NMZ_ERR_ARG, "net is NULL");
    if ((int)loss < 0 || loss >= NMZ_LOSS_COUNT) return nmz__fail(NMZ_ERR_ARG, "invalid loss");
    if (loss == NMZ_LOSS_MSE && nmz_net_image_output(net, NULL, NULL, NULL)) loss = NMZ_LOSS_IMAGE_MSE; /* its values' mean */
    if (NMZ__HOST_LOSS(loss)) return nmz__net_set_host_loss(net, loss); /* loss_heads.c */
    if (loss == NMZ_LOSS_CROSS_ENTROPY && net->built && !nmz__net_fused_ce_possible(net))
        return nmz__fail(NMZ_ERR_ARG, "cross_entropy requires a softmax output layer");
    net->loss = loss;
    nmz__loss_heads_free(net);
    return NMZ_OK;
}

int nmz__net_fused_ce_possible(const nmz_net *net) {
    return net->n_layers >= 1 &&
           nmz_layer_activation_kind(net->layers[net->n_layers - 1]) == NMZ_ACT_SOFTMAX;
}

int nmz__net_fused_ce(const nmz_net *net) {
    return net->loss == NMZ_LOSS_CROSS_ENTROPY && nmz__net_fused_ce_possible(net);
}

nmz_status nmz__net_finish_build(nmz_net *net) {
    int i, j, k;
    nmz_status s;
    if (net->n_layers < 1) return nmz__fail(NMZ_ERR_STATE, "the network has no layers");
    if (net->loss == NMZ_LOSS_CROSS_ENTROPY && !nmz__net_fused_ce_possible(net))
        return nmz__fail(NMZ_ERR_ARG,
                         "cross_entropy requires a softmax output layer (it is computed fused "
                         "with softmax); use --loss mse or make the last activation softmax");
    if (NMZ__HOST_LOSS(net->loss) && (s = nmz__loss_check(net)) != NMZ_OK) return s; /* the heads fit the outputs */
    net->prefix = 0;
    for (i = 0; i < net->n_layers; i++) { /* layers that use another layer's parameter (tied weights); the prefix */
        nmz_layer *l = net->layers[i];
        if (l->ops->bind && (s = l->ops->bind(l, net->layers, net->n_layers, i)) != NMZ_OK) return s;
        if (l->ops->flags & NMZ_LAYER_PREFIX) net->prefix = nmz__layer_prefix(l);
    }
    free_buffers(net);
    net->acts = calloc((size_t)net->n_layers + 1, sizeof *net->acts);
    net->dacts = calloc((size_t)net->n_layers + 1, sizeof *net->dacts);
    if (!net->acts || !net->dacts) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    for (i = 0; i < net->n_layers; i++) net->n_params += nmz_layer_param_count(net->layers[i]);
    if (net->n_params > 0) {
        net->param_refs = calloc((size_t)net->n_params, sizeof *net->param_refs);
        net->opt_m = calloc((size_t)net->n_params, sizeof *net->opt_m);
        net->opt_v = calloc((size_t)net->n_params, sizeof *net->opt_v);
        if (!net->param_refs || !net->opt_m || !net->opt_v) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    }
    for (i = 0, k = 0; i < net->n_layers; i++) {
        int np = nmz_layer_param_count(net->layers[i]);
        for (j = 0; j < np; j++, k++) {
            nmz_tensor *v = layer_param(net->layers[i], j).value;
            net->param_refs[k].layer = i;
            net->param_refs[k].index = j;
            if ((s = nmz__tensor_shape_only(&net->opt_m[k], v->rank, v->shape)) != NMZ_OK ||
                (s = nmz__tensor_shape_only(&net->opt_v[k], v->rank, v->shape)) != NMZ_OK)
                return s;
        }
    }
    net->built = 1;
    net->have_forward = net->have_grads = 0;
    return NMZ_OK;
}

static nmz_status init_all_params(nmz_net *net) {
    int i;
    for (i = 0; i < net->n_layers; i++) {
        nmz_layer *next = i + 1 < net->n_layers ? net->layers[i + 1] : NULL;
        nmz_status s = net->layers[i]->ops->init_params(net->layers[i], &net->rng, next);
        if (s != NMZ_OK) return s;
    }
    for (i = 0; i < net->n_params; i++) { /* a fresh start: no optimizer state (given back when it was stored) */
        nmz__tensor_unstore(&net->opt_m[i]);
        nmz__tensor_unstore(&net->opt_v[i]);
    }
    net->opt_kind = -1;
    net->opt_t = 0;
    nmz__net_forget_opt_file(net);
    return NMZ_OK;
}

nmz_status nmz_net_build(nmz_net *net) {
    nmz_status s;
    if (!net) return nmz__fail(NMZ_ERR_ARG, "net is NULL");
    if (net->built) return NMZ_OK;
    if ((s = nmz__net_finish_build(net)) != NMZ_OK) return s;
    if ((s = init_all_params(net)) != NMZ_OK) {
        net->built = 0;
        return s;
    }
    return NMZ_OK;
}

nmz_status nmz_net_reinit(nmz_net *net, uint64_t seed) {
    nmz_status s;
    if (!net) return nmz__fail(NMZ_ERR_ARG, "net is NULL");
    if ((s = nmz_net_build(net)) != NMZ_OK) return s;
    nmz_rng_seed(&net->rng, seed, 0x4e4d5aULL);
    net->step = 0;
    net->have_forward = net->have_grads = 0;
    return init_all_params(net);
}

/* add blocks after the last one, each passing its input through (nmz__block_identity): the net computes what it did.
 * The parameters there were keep their optimizer state, under their new numbers; the new ones start with none (zero). */
nmz_status nmz_net_grow(nmz_net *net, int add) {
    nmz_layer **layers;
    nmz_tensor *old_m, *old_v;
    nmz__param_ref *old_refs;
    nmz_layer **old_layer;
    int last = -1, old_n, i, j, k, stored;
    nmz_status s;
    if (!net) return nmz__fail(NMZ_ERR_ARG, "net is NULL");
    if (add < 1) return nmz__fail(NMZ_ERR_ARG, "the blocks to add: 1 or more, not %d", add);
    if ((s = nmz_net_build(net)) != NMZ_OK) return s;
    for (i = 0; i < net->n_layers; i++)
        if (net->layers[i]->ops == &nmz__block_ops) last = i;
    if (last < 0) return nmz__fail(NMZ_ERR_ARG, "the model has no Transformer blocks to add to");
    if (add > INT_MAX - net->n_layers) return nmz__fail(NMZ_ERR_ARG, "too many layers: %d and %d more", net->n_layers, add);
    { /* the new blocks' memory (their parameters, gradients and, kept, the optimizer's state) before they are made:
       * the only bound on how many */
        size_t one = nmz__block_measure(net->layers[last]), need = nmz__mul_sat(one, (size_t)add);
        if (net->n_params > 0 && nmz__tensor_stored(&net->opt_m[0])) need = nmz__mul_sat(need, 2);
        if ((s = nmz__host_memory_check(need, "the blocks to add")) != NMZ_OK) return s;
    }
    if ((s = nmz_net_release_device(net)) != NMZ_OK) return s;
    if (net->opt_file && (s = nmz__net_moments(net, net->opt_kind, 1)) != NMZ_OK) return s; /* the state read now */
    if (!(layers = malloc((size_t)(net->n_layers + add) * sizeof *layers)) ||
        !(old_layer = malloc((size_t)(net->n_params + 1) * sizeof *old_layer))) {
        free(layers);
        return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    }
    memcpy(layers, net->layers, (size_t)(last + 1) * sizeof *layers);
    for (k = 0; k < add; k++)
        if (!(layers[last + 1 + k] = nmz__block_identity(net->layers[last], &net->rng,
                                                          last + 1 < net->n_layers ? net->layers[last + 1] : NULL))) {
            while (k--) nmz_layer_free(layers[last + 1 + k]);
            free(layers);
            free(old_layer);
            return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        }
    memcpy(layers + last + 1 + add, net->layers + last + 1, (size_t)(net->n_layers - last - 1) * sizeof *layers);
    /* the optimizer state, by layer and parameter, taken before the net is built again */
    old_n = net->n_params;
    old_m = net->opt_m;
    old_v = net->opt_v;
    old_refs = net->param_refs;
    for (k = 0; k < old_n; k++) old_layer[k] = net->layers[old_refs[k].layer];
    stored = old_n > 0 && nmz__tensor_stored(&old_m[0]);
    net->opt_m = net->opt_v = NULL;
    net->param_refs = NULL;
    net->n_params = 0;
    for (i = 0; net->acts && i <= net->n_layers; i++) { /* sized by the layers there were */
        nmz_tensor_free(&net->acts[i]);
        nmz_tensor_free(&net->dacts[i]);
    }
    free(net->acts);
    free(net->dacts);
    net->acts = net->dacts = NULL;
    free(net->layers);
    net->layers = layers;
    net->n_layers += add;
    net->cap_layers = net->n_layers;
    s = nmz__net_finish_build(net);
    for (k = 0, j = 0; s == NMZ_OK && k < net->n_params; k++) {
        nmz_layer *l = net->layers[net->param_refs[k].layer];
        if (j < old_n && old_layer[j] == l && old_refs[j].index == net->param_refs[k].index) { /* an old parameter */
            nmz_tensor_free(&net->opt_m[k]);
            nmz_tensor_free(&net->opt_v[k]);
            net->opt_m[k] = old_m[j];
            net->opt_v[k] = old_v[j];
            memset(&old_m[j], 0, sizeof old_m[j]);
            memset(&old_v[j], 0, sizeof old_v[j]);
            j++;
        } else if (stored && ((s = nmz__tensor_storage(&net->opt_m[k])) != NMZ_OK ||
                              (nmz__optimizer_uses_v(net->opt_kind) && (s = nmz__tensor_storage(&net->opt_v[k])) != NMZ_OK))) {
            break;
        }
    }
    for (k = 0; k < old_n; k++) {
        nmz_tensor_free(&old_m[k]);
        nmz_tensor_free(&old_v[k]);
    }
    free(old_m);
    free(old_v);
    free(old_refs);
    free(old_layer);
    return s;
}

/* ------------------------------------------------------------ accessors */

int nmz_net_layer_count(const nmz_net *net) { return net ? net->n_layers : 0; }

nmz_layer *nmz_net_layer(nmz_net *net, int i) {
    if (!net || i < 0 || i >= net->n_layers) return NULL;
    return net->layers[i];
}

int64_t nmz_net_input_size(const nmz_net *net) { return net ? shape_prod(net->in_rank, net->in_shape) : 0; }

int64_t nmz_net_output_size(const nmz_net *net) {
    if (!net) return 0;
    if (net->n_layers == 0) return nmz_net_input_size(net);
    return nmz_layer_output_size(net->layers[net->n_layers - 1]);
}

int nmz_net_image_output(const nmz_net *net, int64_t *c, int64_t *h, int64_t *w) {
    const nmz_layer *l = net && net->n_layers ? net->layers[net->n_layers - 1] : NULL;
    if (!l || l->out_rank != 3 || l->out_shape[0] == NMZ_ANY_LENGTH) return 0; /* (a dense output has rank 1, a text's 2) */
    if (c) *c = l->out_shape[0];
    if (h) *h = l->out_shape[1];
    if (w) *w = l->out_shape[2];
    return 1;
}

nmz_loss nmz_net_loss_kind(const nmz_net *net) { return net ? net->loss : NMZ_LOSS_MSE; }
int nmz_net_is_built(const nmz_net *net) { return net ? net->built : 0; }
int64_t nmz_net_step(const nmz_net *net) { return net ? net->step : 0; }
nmz_train_opts *nmz_net_train_config(nmz_net *net) { return net ? &net->train : NULL; }

int64_t nmz_net_param_count(const nmz_net *net) {
    int64_t total = 0;
    int i, j;
    if (!net) return 0;
    for (i = 0; i < net->n_layers; i++)
        for (j = 0; j < nmz_layer_param_count(net->layers[i]); j++)
            total += layer_param(net->layers[i], j).value->size;
    return total;
}

size_t nmz_net_param_bytes(const nmz_net *net) {
    return (size_t)nmz_net_param_count(net) * sizeof(float); /* (every value is a float) */
}

nmz_status nmz_net_set_class_names(nmz_net *net, int n, const char *const *names) {
    char **copy = NULL;
    int i;
    if (!net || n < 0 || (n > 0 && !names)) return nmz__fail(NMZ_ERR_ARG, "invalid class names");
    if (n > 0) {
        copy = calloc((size_t)n, sizeof *copy);
        if (!copy) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        for (i = 0; i < n; i++) {
            copy[i] = nmz__strdup(names[i] ? names[i] : "");
            if (!copy[i]) {
                while (i--) free(copy[i]);
                free(copy);
                return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
            }
        }
    }
    for (i = 0; i < net->n_classes; i++) free(net->class_names[i]);
    free(net->class_names);
    net->class_names = copy;
    net->n_classes = n;
    return NMZ_OK;
}

int nmz_net_class_count(const nmz_net *net) { return net ? net->n_classes : 0; }

const char *nmz_net_class_name(const nmz_net *net, int i) {
    if (!net || i < 0 || i >= net->n_classes) return NULL;
    return net->class_names[i];
}

void nmz_net_set_trace(nmz_net *net, nmz_trace_fn fn, void *user) {
    if (!net) return;
    net->trace = fn;
    net->trace_user = user;
}

/* host copies are brought up to date (the tensors are the net's own) */
const nmz_tensor *nmz_net_input_grad(const nmz_net *net) {
    if (!net || !net->have_grads) return NULL;
    nmz__hr(&net->dacts[0]);
    return &net->dacts[0];
}

const nmz_tensor *nmz_net_activation(const nmz_net *net, int i) {
    if (!net || !net->have_forward || i < -1 || i >= net->n_layers) return NULL;
    nmz__hr(&net->acts[i + 1]);
    return &net->acts[i + 1];
}

const nmz_tensor *nmz_net_activation_grad(const nmz_net *net, int i) {
    if (!net || !net->have_grads || i < -1 || i >= net->n_layers) return NULL;
    nmz__hr(&net->dacts[i + 1]);
    return &net->dacts[i + 1];
}

int nmz_layer_param_decays(const nmz_layer *l, int i, int decay_all) {
    const nmz_tensor *v;
    if (!l || i < 0 || i >= nmz_layer_param_count(l)) return 0;
    if (decay_all) return 1;
    if (l->ops == &nmz__join_ops) { /* its parts' own */
        int k = 0;
        const nmz_layer *part = nmz__join_param_part(l, i, &k);
        return part && nmz_layer_param_decays(part, k, 0);
    }
    /* embeddings and position tables are looked up, not multiplied: decaying
     * them pulls rarely seen characters/positions towards 0 */
    if (l->ops->flags & (NMZ_LAYER_DISCRETE_INPUT | NMZ_LAYER_NO_DECAY)) return 0;
    v = layer_param(l, i).value;
    return v && v->rank >= 2; /* weight matrices; biases and LayerNorm gains are vectors */
}

/* -------------------------------------------------------------- compute */

/* Trace events carry the 1-based number of the forward/backward pass they
 * belong to: a forward pass is numbered step+1 (the backward pass that
 * follows it will increment step to that number). */
static nmz_ctx make_ctx_step(nmz_net *net, int layer, int training, int64_t step) {
    nmz_ctx c;
    c.backend = net->be;
    c.rng = &net->rng;
    c.carry = net->carry;
    c.trace = net->trace;
    c.trace_user = net->trace_user;
    c.step = step;
    c.layer_index = layer;
    c.training = training;
    c.prefix = net->prefix;
    return c;
}

static nmz_ctx make_ctx(nmz_net *net, int layer, int training) {
    nmz_ctx c;
    c.backend = net->be;
    c.rng = &net->rng;
    c.carry = net->carry;
    c.trace = net->trace;
    c.trace_user = net->trace_user;
    c.step = net->step;
    c.layer_index = layer;
    c.training = training;
    c.prefix = net->prefix;
    return c;
}

int64_t nmz__net_steps(const nmz_net *net, const nmz_tensor *x) {
    int64_t steps;
    int i;
    if (!nmz_net_is_sequence(net) || x->rank < 2) return 1;
    for (i = 0, steps = x->shape[1]; i < net->n_layers; i++)
        steps = nmz__layer_out_steps(net->layers[i], x->shape[0], steps, net->carry);
    return steps;
}

/* [batch, shape...]; NMZ_ANY_LENGTH dims become `steps` (the actual T). */
static nmz_status shape_with_batch_t(int64_t batch, int64_t steps, int rank, const int64_t *shape, int64_t *out) {
    int i;
    if (rank + 1 > NMZ_MAX_RANK) return nmz__fail(NMZ_ERR_SHAPE, "rank too large");
    out[0] = batch;
    for (i = 0; i < rank; i++) out[i + 1] = shape[i] == NMZ_ANY_LENGTH ? steps : shape[i];
    return NMZ_OK;
}

static nmz_status shape_with_batch(int64_t batch, int rank, const int64_t *shape, int64_t *out) {
    return shape_with_batch_t(batch, 1, rank, shape, out);
}

/* does x fit the per-sample input shape (wildcard dims accept any size)? */
static int input_fits(const nmz_net *net, const nmz_tensor *x) {
    int d;
    if (x->rank != net->in_rank + 1) return 0;
    for (d = 0; d < net->in_rank; d++)
        if (net->in_shape[d] != NMZ_ANY_LENGTH && x->shape[d + 1] != net->in_shape[d]) return 0;
    return 1;
}

/* ------------------------------------------------------------- backends */

nmz_tensor **nmz__tensors_of(nmz__tensor_list_fn fn, nmz_layer *l, nmz_tensor **stack, int room, int *n) {
    nmz_tensor **list;
    int k = fn(l, stack, room);
    *n = k > 0 ? k : 0;
    if (*n <= room) return stack;
    if ((size_t)*n > SIZE_MAX / sizeof *list || !(list = malloc((size_t)*n * sizeof *list))) return NULL;
    k = fn(l, list, *n);
    if (k < *n) *n = k > 0 ? k : 0;
    return list;
}

static nmz_tensor **layer_buffers(nmz_layer *l, nmz_tensor **stack, int room, int *n) {
    *n = 0;
    return l->ops->buffers ? nmz__tensors_of(l->ops->buffers, l, stack, room, n) : stack;
}

/* Give device memory back: the activations and the layers' caches (keep:
 * their contents come to the host first) and, unless only_buffers, the
 * parameters, gradients and optimizer state (always kept). */
static void release_device(nmz_net *net, int only_buffers, int keep) {
    int i, j, n;
    net->pass_be = NULL; /* its passes are planned again */
    for (i = 0; net->acts && i <= net->n_layers; i++) {
        nmz__tensor_drop_device(&net->acts[i], keep);
        nmz__tensor_drop_device(&net->dacts[i], keep);
    }
    for (i = 0; i < 6; i++) nmz__tensor_drop_device(&net->scratch[i], keep);
    nmz__tensor_drop_device(&net->tgt, keep);
    for (i = 0; i < net->n_layers; i++) {
        nmz_layer *l = net->layers[i];
        nmz_tensor *stack[64], **buf = layer_buffers(l, stack, 64, &n);
        if (!buf) buf = stack, n = 64; /* no memory even for the list: the ones that fit (all stays correct) */
        for (j = 0; j < n; j++) nmz__tensor_drop_device(buf[j], keep);
        if (buf != stack) free(buf);
    }
    if (only_buffers) return;
    for (i = 0; i < net->n_params; i++) {
        nmz__tensor_to_host(&net->opt_m[i]);
        nmz__tensor_to_host(&net->opt_v[i]);
    }
    for (i = 0; i < net->n_layers; i++)
        for (j = 0; j < nmz_layer_param_count(net->layers[i]); j++) {
            nmz_param p = layer_param(net->layers[i], j);
            nmz__tensor_to_host(p.value);
            nmz__tensor_to_host(p.grad);
        }
    nmz__tensor_to_host(&net->norm_t);
}

/* Moving to a host backend: every tensor comes back to the host. */
static void to_host(nmz_net *net) { release_device(net, 0, 1); }

nmz_status nmz_net_release_device(nmz_net *net) {
    if (!net) return nmz__fail(NMZ_ERR_ARG, "net is NULL");
    release_device(net, 1, 0); /* activations and caches: their contents are not needed */
    release_device(net, 0, 1); /* parameters, gradients, optimizer state: the newest to the host */
    return NMZ_OK;
}

nmz_status nmz_net_drop_training_state(nmz_net *net) {
    int i, j;
    if (!net) return nmz__fail(NMZ_ERR_ARG, "net is NULL");
    if (!net->built) return nmz__fail(NMZ_ERR_STATE, "network is not built");
    for (i = 0; i < net->n_layers; i++)
        for (j = 0; j < nmz_layer_param_count(net->layers[i]); j++) {
            nmz_tensor *g = layer_param(net->layers[i], j).grad;
            if (g) nmz__tensor_unstore(g);
        }
    for (i = 0; i < net->n_params; i++) {
        nmz__tensor_unstore(&net->opt_m[i]);
        nmz__tensor_unstore(&net->opt_v[i]);
    }
    for (i = 0; net->dacts && i <= net->n_layers; i++) nmz_tensor_free(&net->dacts[i]);
    nmz__net_forget_opt_file(net);
    net->pass_be = NULL;
    net->have_grads = 0;
    net->inference_only = 1;
    return NMZ_OK;
}

int nmz_net_is_structure_only(const nmz_net *net) { return net && net->structure_only; }

static size_t tensor_bytes(const nmz_tensor *t) { return t ? (size_t)t->capacity * sizeof(float) : 0; }

size_t nmz_net_host_bytes(const nmz_net *net) {
    size_t b = 0;
    int i, j, n;
    if (!net) return 0;
    for (i = 0; net->acts && i <= net->n_layers; i++) b += tensor_bytes(&net->acts[i]) + tensor_bytes(&net->dacts[i]);
    for (i = 0; i < net->n_params; i++) {
        if (net->opt_m) b += tensor_bytes(&net->opt_m[i]);
        if (net->opt_v) b += tensor_bytes(&net->opt_v[i]);
    }
    for (i = 0; i < 6; i++) b += tensor_bytes(&net->scratch[i]);
    b += tensor_bytes(&net->norm_t) + tensor_bytes(&net->in1) + tensor_bytes(&net->out1) + tensor_bytes(&net->tgt);
    for (i = 0; i < net->n_layers; i++) {
        nmz_layer *l = net->layers[i];
        nmz_tensor *stack[64], **buf;
        for (j = 0; j < nmz_layer_param_count(l); j++) {
            nmz_param p = layer_param(l, j);
            b += tensor_bytes(p.value) + tensor_bytes(p.grad);
        }
        if (!(buf = layer_buffers(l, stack, 64, &n))) buf = stack, n = 64; /* (no memory for the list: those) */
        for (j = 0; j < n; j++) b += tensor_bytes(buf[j]);
        if (buf != stack) free(buf);
    }
    return b;
}

void nmz__net_drop_buffers(nmz_net *net) {
    if (net && !net->be->host_memory) release_device(net, 1, 0);
}

const nmz_backend *nmz__traced_backend(const nmz_backend *be) {
    return be == &nmz__cpu_fast_backend ? &nmz__cpu_backend : be; /* a traced pass: the reference */
}

const nmz_backend *nmz__net_backend(nmz_net *net) {
    const nmz_backend *be = nmz_backend_current();
    if (net->trace) be = nmz__traced_backend(be);
    if (net->be != be) {
        if (!net->be->host_memory && be->host_memory) to_host(net);
        net->be = be;
        net->pass_be = NULL; /* its passes are planned there */
    }
    return be;
}

/* the normalization's offset and scale in be's memory */
static nmz_status norm_ptrs(nmz_net *net, const nmz_backend *be, const float **off, const float **sc) {
    if (be->host_memory) {
        *off = net->norm_offset;
        *sc = net->norm_scale;
        return NMZ_OK;
    }
    if (net->norm_t_ver != net->norm_ver || net->norm_t.size != 2 * net->norm_groups) {
        int64_t n = 2 * net->norm_groups;
        nmz_status s;
        float *h;
        if ((s = nmz_tensor_reshape(&net->norm_t, 1, &n)) != NMZ_OK) return s;
        h = nmz__hw(&net->norm_t);
        memcpy(h, net->norm_offset, (size_t)net->norm_groups * sizeof(float));
        memcpy(h + net->norm_groups, net->norm_scale, (size_t)net->norm_groups * sizeof(float));
        net->norm_t_ver = net->norm_ver;
    }
    *off = nmz__r(be, &net->norm_t);
    *sc = *off ? *off + net->norm_groups : NULL;
    return *off ? NMZ_OK : nmz__op_failed();
}

static nmz_status norm_apply(nmz_net *net, const nmz_backend *be, nmz_tensor *t, int grad) {
    const float *off, *sc;
    size_t per = 1, div = 1;
    float *p;
    nmz_status s;
    int i;
    if (!net->norm_fitted || net->norm == NMZ_NORM_NONE) return NMZ_OK;
    for (i = 0; i < net->in_rank; i++) per *= (size_t)net->in_shape[i];
    if (net->in_rank == 3 && !net->norm_per_element) div = (size_t)net->in_shape[1] * (size_t)net->in_shape[2];
    if ((s = norm_ptrs(net, be, &off, &sc)) != NMZ_OK) return s;
    if (!(p = nmz__u(be, t))) return nmz__op_failed();
    return be->norm_apply(be, (size_t)t->size, per, div, net->norm_groups, off, sc, p, grad);
}

/* A layer without NMZ_LAYER_BACKEND is host code: on a device, its input
 * (and gradient) and parameters come to the host first, and what it writes
 * is marked as changed there. */
static int host_layer(const nmz_net *net, const nmz_layer *l) {
    return !net->be->host_memory && !(l->ops->flags & NMZ_LAYER_BACKEND);
}

static void layer_params_to_host(nmz_layer *l, int grads) {
    int j;
    for (j = 0; j < nmz_layer_param_count(l); j++) {
        nmz_param p = layer_param(l, j);
        nmz__hu(p.value);
        if (grads) nmz__hu(p.grad);
    }
}

nmz_status nmz__net_forward(nmz_net *net, const nmz_tensor *x, int training,
                            const nmz_tensor **y) {
    int64_t steps, shape[NMZ_MAX_RANK];
    int i;
    nmz_status s;
    if (!net || !x) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    if (net->structure_only) return nmz__fail(NMZ_ERR_STATE, NMZ__STRUCTURE_ONLY); /* no parameter values */
    if ((s = nmz_net_build(net)) != NMZ_OK) return s;
    nmz__net_backend(net);
    if (!input_fits(net, x)) {
        if (nmz_net_is_sequence(net))
            return nmz__fail(NMZ_ERR_SHAPE, "a sequence net needs input of shape [batch, steps%s]",
                             net->in_rank > 1 ? ", ..." : "");
        return nmz__fail(NMZ_ERR_SHAPE,
                         "input must have shape [batch, %" PRId64 "] (got %" PRId64 " values per sample)",
                         nmz_net_input_size(net), x->rank >= 1 && x->shape[0] > 0 ? x->size / x->shape[0] : 0);
    }
    if (nmz__net_steps(net, x) < 1) { /* a join's row: shorter than its image */
        int64_t c = 0, h = 0, w = 0;
        nmz_net_image_input(net, &c, &h, &w, NULL);
        return nmz__fail(NMZ_ERR_SHAPE,
                         "a row of %" PRId64 " values: the model reads its image's %" PRId64 " values, then "
                         "the text's ids",
                         x->shape[1], c * h * w);
    }
    if (training && !net->inference_only) /* a training pass, its step's state too: refused before it allocates */
        s = nmz__pass_check(net, x->shape[0], nmz__net_steps(net, x), 1,
                            (int)net->train.optimizer, 0);
    else /* the first pass on a device: the weights and the pass */
        s = net->be->host_memory ? NMZ_OK : nmz__device_entry_check(net, x);
    if (s != NMZ_OK) return s;
    net->have_forward = net->have_grads = 0;
    if (!net->be->host_memory && !x->dev && (net->layers[0]->ops->flags & NMZ_LAYER_DISCRETE_INPUT) &&
        (s = nmz__input_check_ids(net->layers[0], x->data, (size_t)x->shape[0], (size_t)(x->size / x->shape[0]))) !=
            NMZ_OK)
        return s; /* a device kernel cannot report a bad id */
    if ((s = nmz_tensor_copy(&net->acts[0], x)) != NMZ_OK) return s;
    if (net->norm != NMZ_NORM_NONE) {
        if (!net->norm_fitted)
            return nmz__fail(NMZ_ERR_STATE, "input normalization (%s) is not fitted yet: train the network first "
                                            "(or call nmz_net_fit_normalization)", nmz_norm_name(net->norm));
        if ((s = norm_apply(net, net->be, &net->acts[0], 0)) != NMZ_OK) return s;
        if (net->trace) {
            nmz_ctx ctx = make_ctx_step(net, -1, training, net->step + 1);
            nmz_tensor off, sc;
            memset(&off, 0, sizeof off);
            off.rank = 1;
            off.shape[0] = net->norm_groups;
            off.size = off.capacity = net->norm_groups;
            sc = off;
            off.data = net->norm_offset; /* views, never freed */
            sc.data = net->norm_scale;
            {
                nmz_trace_item it[4] = {{"x", x}, {"offset", &off}, {"scale", &sc}, {"x_norm", &net->acts[0]}};
                nmz_trace_emit(&ctx, NMZ_TRACE_FORWARD, "normalize", nmz_norm_name(net->norm), 0, NULL, 4, it);
            }
        }
    }
    for (i = 0, steps = x->rank > 1 ? x->shape[1] : 1; i < net->n_layers; i++) {
        nmz_layer *l = net->layers[i];
        nmz_ctx ctx = make_ctx_step(net, i, training, net->step + 1);
        steps = nmz__layer_out_steps(l, x->shape[0], steps, ctx.carry); /* (a join's images and text) */
        if ((s = shape_with_batch_t(x->shape[0], steps, l->out_rank, l->out_shape, shape)) != NMZ_OK) return s;
        if ((s = nmz_tensor_reshape(&net->acts[i + 1], l->out_rank + 1, shape)) != NMZ_OK) return s;
        if (net->be == &nmz__cpu_fast_backend && !net->trace && i + 1 < net->n_layers && l->ops == &nmz__dense_ops &&
            net->layers[i + 1]->ops == &nmz__activation_ops &&
            nmz__activation_layer_act(net->layers[i + 1]) != NMZ_ACT_SOFTMAX) {
            /* the fast kernels: dense and its activation in one pass; acts[i+1] is z, acts[i+2] act(z) */
            nmz_layer *an = net->layers[i + 1];
            if ((s = nmz_tensor_reshape(&net->acts[i + 2], an->out_rank + 1, shape)) != NMZ_OK) return s;
            nmz__dense_act_fused(l, an, &net->acts[i], &net->acts[i + 1], &net->acts[i + 2], &s);
            if (s != NMZ_OK) return s;
            i++;
            continue;
        }
        if (host_layer(net, l)) {
            nmz__hr(&net->acts[i]);
            layer_params_to_host(l, 0);
            nmz__hw(&net->acts[i + 1]);
            ctx.backend = &nmz__cpu_backend;
        }
        if ((s = l->ops->forward(l, &net->acts[i], &net->acts[i + 1], &ctx)) != NMZ_OK) return s;
    }
    net->have_forward = 1;
    if (y) *y = &net->acts[net->n_layers];
    return NMZ_OK;
}

nmz_status nmz_net_forward(nmz_net *net, const nmz_tensor *x, const nmz_tensor **y) {
    nmz_status s = nmz__net_forward(net, x, 0, y);
    if (s == NMZ_OK && y) nmz__hr(*y); /* the caller reads the output on the host */
    return s;
}

nmz_status nmz_net_forward_mode(nmz_net *net, const nmz_tensor *x, int training, const nmz_tensor **y) {
    nmz_status s;
    if (!net) return nmz__fail(NMZ_ERR_ARG, "net is NULL");
    s = nmz__net_forward(net, x, training != 0, y);
    net->training = training != 0; /* the backward pass that follows is traced with the same mode */
    if (s == NMZ_OK && y) nmz__hr(*y);
    return s;
}

/* links: apply the loss's output links (huber, gaussian_nll, heads) */
static nmz_status predict(nmz_net *net, const float *x, float *y, int links) {
    const nmz_tensor *out;
    int64_t shape[NMZ_MAX_RANK];
    nmz_status s;
    if (!net || !x || !y) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    if (nmz_net_is_sequence(net))
        return nmz__fail(NMZ_ERR_UNSUPPORTED, "predict takes one fixed-size sample; for a sequence net use "
                                              "nmz_net_forward with [1, steps] or nmz_net_generate");
    if ((s = shape_with_batch(1, net->in_rank, net->in_shape, shape)) != NMZ_OK) return s;
    if ((s = nmz_tensor_reshape(&net->in1, net->in_rank + 1, shape)) != NMZ_OK) return s;
    memcpy(nmz__hw(&net->in1), x, (size_t)net->in1.size * sizeof(float));
    if ((s = nmz_net_forward(net, &net->in1, &out)) != NMZ_OK) return s;
    memcpy(y, nmz__hr(out), (size_t)out->size * sizeof(float));
    if (links && NMZ__HOST_LOSS(net->loss))
        return nmz_net_output_links(net, (size_t)(out->size / nmz__net_out_cols(net)), y, y);
    return NMZ_OK;
}

nmz_status nmz_net_predict(nmz_net *net, const float *x, float *y) { return predict(net, x, y, 1); }
nmz_status nmz_net_predict_raw(nmz_net *net, const float *x, float *y) { return predict(net, x, y, 0); }

static nmz_status check_target(const nmz_net *net, const nmz_tensor *t) {
    const nmz_tensor *y = &net->acts[net->n_layers];
    if (!t) return nmz__fail(NMZ_ERR_ARG, "target is NULL");
    if (NMZ__HOST_LOSS(net->loss)) { /* the output's shape with the targets per row last */
        int64_t shape[NMZ_MAX_RANK];
        int d;
        for (d = 0; d < y->rank; d++) shape[d] = y->shape[d];
        if (y->rank > 0) shape[y->rank - 1] = nmz__net_target_cols(net);
        if (!nmz__shape_equal(y->rank, shape, t->rank, t->shape))
            return nmz__fail(NMZ_ERR_SHAPE, "target must have shape [batch, %" PRId64 "]: the loss %s reads %" PRId64
                                            " target(s) per row (the net has %" PRId64 " outputs)",
                             nmz_net_target_size(net), nmz_loss_name(net->loss), nmz__net_target_cols(net),
                             nmz_net_output_size(net));
        return NMZ_OK;
    }
    if (!nmz__shape_equal(y->rank, y->shape, t->rank, t->shape))
        return nmz__fail(NMZ_ERR_SHAPE, "target must have shape [batch, %" PRId64 "] like the output",
                         nmz_net_output_size(net));
    return NMZ_OK;
}

/* The target in the net's memory: a caller's host tensor is copied into the
 * net (never given a device copy of its own: the caller owns it). */
static const nmz_tensor *target_on(nmz_net *net, const nmz_tensor *t, nmz_status *s) {
    *s = NMZ_OK;
    if (net->be->host_memory || t->dev) return t;
    *s = nmz_tensor_copy(&net->tgt, t);
    return &net->tgt;
}

nmz_status nmz_net_compute_loss(nmz_net *net, const nmz_tensor *t, double *loss) {
    const nmz_tensor *z;
    nmz_status s;
    if (!net || !loss) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    if (!net->have_forward) return nmz__fail(NMZ_ERR_STATE, "call forward before computing the loss");
    if ((s = check_target(net, t)) != NMZ_OK) return s;
    if (NMZ__HOST_LOSS(net->loss)) return nmz__host_loss_value(net, t, loss); /* loss_heads.c */
    t = target_on(net, t, &s);
    if (s != NMZ_OK) return s;
    z = nmz__net_fused_ce(net) ? &net->acts[net->n_layers - 1] : NULL;
    return nmz__loss_value(net->be, net->loss, &net->acts[net->n_layers], t, z, loss);
}

/* steps 1 and 2 of the backward pass for the losses computed on the host */
static nmz_status host_loss_backward(nmz_net *net, const nmz_tensor *t, double *L) {
    const nmz_tensor *y = &net->acts[net->n_layers];
    nmz_status s;
    int i;
    net->step++;
    for (i = 0; i < net->n_params && !net->keep_grads; i++)
        if ((s = nmz__zero_on(net->be, layer_param(net->layers[net->param_refs[i].layer], net->param_refs[i].index).grad)) !=
            NMZ_OK)
            return s;
    if ((s = nmz__host_loss_grad(net, t, L)) != NMZ_OK) return s;
    if (net->trace) { /* the detail is the loss's spec ("bce", "mse:0-1,bce:2"): what a reader needs to show each head */
        nmz_ctx ctx = make_ctx(net, -1, net->training);
        nmz_trace_scalar sc = {"L", *L};
        nmz_trace_item it[2] = {{"y", y}, {"t", t}}, it3[3] = {{"y", y}, {"t", t}, {"dL/dy", &net->dacts[net->n_layers]}};
        int k = nmz_net_loss_spec(net, NULL, 0);
        char *spec = k > 0 ? malloc((size_t)k + 1) : NULL; /* (whole: a reader shows each head from it) */
        if (spec) nmz_net_loss_spec(net, spec, (size_t)k + 1);
        nmz_trace_emit(&ctx, NMZ_TRACE_LOSS, "loss", spec ? spec : nmz_loss_name(net->loss), 1, &sc, 2, it);
        nmz_trace_emit(&ctx, NMZ_TRACE_BACKWARD, "loss", spec ? spec : nmz_loss_name(net->loss), 0, NULL, 3, it3);
        free(spec);
    }
    return NMZ_OK;
}

/* masked one-hot targets: the backend's loss and gradient are means over all the rows, and a target
 * row of zeros adds nothing to either; the loss is the mean over the counted rows, so both are scaled by
 * rows / counted. (Class ids carry their mask: those ops count the rows themselves, on the device.) */
static nmz_status masked_scale(nmz_net *net, nmz_tensor *g, double *L) {
    double f;
    float *p;
    size_t n;
    if (net->loss_count <= 0.0) return NMZ_OK;
    f = (double)nmz_tensor_rows(&net->acts[net->n_layers]) / net->loss_count;
    *L *= f;
    if (!(p = nmz__u(net->be, g)) && g->size) return nmz__op_failed();
    n = (size_t)g->size;
    return net->be->scale(net->be, 1, &p, &n, f);
}

/* the pass's right answers counted, as an evaluation's chunk counts them (net->right_mode), and kept on the device:
 * the training loop reads them after the epoch (a run of one epoch measured as it trains) */
static nmz_status count_right(nmz_net *net, const nmz_tensor *y, const nmz_tensor *t, int ids) {
    const nmz_backend *be = net->be;
    const float *py = nmz__r(be, y), *pt = nmz__r(be, t);
    size_t rows = (size_t)nmz_tensor_rows(y);
    int64_t cols = rows ? (int64_t)((size_t)y->size / rows) : 0;
    nmz_status s;
    if (!py || !pt) return nmz__op_failed();
    s = ids ? be->ce_ids_correct(be, rows, cols, py, pt, &net->right_q)
            : be->count_correct(be, net->right_mode, rows, cols, py, pt, &net->right_q);
    return s != NMZ_OK ? s : be->keep(be, &net->right_q);
}

/* ids: t holds one class id per output row on the device (the training loop's) */
static nmz_status backward_pass(nmz_net *net, const nmz_tensor *t, double *loss, int ids) {
    int i, start, fused;
    double L = 0.0;
    nmz_status s;
    const nmz_tensor *y;
    if (!net) return nmz__fail(NMZ_ERR_ARG, "net is NULL");
    if (net->inference_only) return nmz__fail(NMZ_ERR_STATE, NMZ__INFERENCE_ONLY);
    if (!net->have_forward) return nmz__fail(NMZ_ERR_STATE, "call forward before backward");
    if (ids) {
        if (!t || !t->dev || !nmz__net_fused_ce(net) || t->size != nmz_tensor_rows(&net->acts[net->n_layers]))
            return nmz__fail(NMZ_ERR_ARG, "class-id targets need one id per output row on the device and "
                                          "cross-entropy after a softmax");
    } else if ((s = check_target(net, t)) != NMZ_OK) {
        return s;
    }
    { /* the backward's memory checked before it allocates (passed at once after a training pass's check), then the
       * gradients stored: the net's first backward pass */
        const nmz_tensor *x = &net->acts[0];
        if ((s = nmz__pass_check(net, x->shape[0], nmz__net_steps(net, x), 1, -1,
                                 0)) != NMZ_OK ||
            (s = nmz__net_grads(net)) != NMZ_OK)
            return s;
    }
    y = &net->acts[net->n_layers];
    fused = nmz__net_fused_ce(net);
    if (NMZ__HOST_LOSS(net->loss)) { /* huber, gaussian_nll, heads: on the host (loss_heads.c) */
        if ((s = host_loss_backward(net, t, &L)) != NMZ_OK) return s;
        start = net->n_layers - 1;
    } else { /* mse, cross_entropy: the backend's loss ops */
    {
        const nmz_tensor *user_t = t;
        t = target_on(net, t, &s);
        if (s != NMZ_OK) return s;
        net->step++;
        /* 1. zero every gradient: layers ADD into them (accumulating: they keep what they have) */
        for (i = 0; i < net->n_params && !net->keep_grads; i++)
            if ((s = nmz__zero_on(net->be, layer_param(net->layers[net->param_refs[i].layer], net->param_refs[i].index)
                                          .grad)) != NMZ_OK)
                return s;
        /* 2. loss and its gradient (while a graph is recorded the value is queued: it arrives
         * at the sync after the graph ran) */
        if (ids) {
            s = nmz__ce_ids_value_queued(net->be, y, t, &net->acts[net->n_layers - 1],
                                         net->recording ? &net->loss_pending : &L);
            if (s == NMZ_OK && !net->recording) s = net->be->sync(net->be);
        } else if (net->recording) {
            s = nmz__loss_value_queued(net->be, net->loss, y, t, fused ? &net->acts[net->n_layers - 1] : NULL,
                                       &net->loss_pending);
        } else {
            s = nmz__loss_value(net->be, net->loss, y, t, fused ? &net->acts[net->n_layers - 1] : NULL, &L);
        }
        if (s != NMZ_OK) return s;
        if (net->right_mode > 0 && (s = count_right(net, y, t, ids)) != NMZ_OK) return s;
        t = net->trace ? user_t : t; /* trace items: the caller's own tensor */
    }
    if (net->trace) {
        nmz_ctx ctx = make_ctx(net, -1, net->training);
        nmz_trace_scalar sc = {"L", L};
        nmz_trace_item it[2] = {{"y", y}, {"t", t}};
        nmz_trace_emit(&ctx, NMZ_TRACE_LOSS, "loss", nmz_loss_name(net->loss), 1, &sc, 2, it);
    }
    if (fused) {
        /* ∂L/∂z for the softmax input; the softmax layer itself is skipped */
        start = net->n_layers - 2;
        if ((s = ids ? nmz__ce_ids_grad(net->be, y, t, &net->dacts[net->n_layers - 1])
                     : nmz__loss_grad(net->be, net->loss, y, target_on(net, t, &s), &net->dacts[net->n_layers - 1])) !=
            NMZ_OK)
            return s;
        if (!ids && (s = masked_scale(net, &net->dacts[net->n_layers - 1], &L)) != NMZ_OK) return s;
        if (net->trace) {
            nmz_ctx ctx = make_ctx(net, -1, net->training);
            nmz_trace_item it[3] = {{"p", y}, {"t", t}, {"dL/dz", &net->dacts[net->n_layers - 1]}};
            nmz_trace_emit(&ctx, NMZ_TRACE_BACKWARD, "loss", "softmax+cross_entropy", 0, NULL, 3, it);
        }
    } else {
        start = net->n_layers - 1;
        if ((s = nmz__loss_grad(net->be, net->loss, y, target_on(net, t, &s), &net->dacts[net->n_layers])) != NMZ_OK)
            return s;
        if ((s = masked_scale(net, &net->dacts[net->n_layers], &L)) != NMZ_OK) return s;
        if (net->trace) {
            nmz_ctx ctx = make_ctx(net, -1, net->training);
            nmz_trace_item it[3] = {{"y", y}, {"t", t}, {"dL/dy", &net->dacts[net->n_layers]}};
            nmz_trace_emit(&ctx, NMZ_TRACE_BACKWARD, "loss", nmz_loss_name(net->loss), 0, NULL, 3, it);
        }
    }
    }

    /* 3. walk the stack backwards; every layer gets ∂L/∂(its output) */
    for (i = start; i >= 0; i--) {
        nmz_layer *l = net->layers[i];
        nmz_ctx ctx = make_ctx(net, i, net->training);
        if ((s = nmz_tensor_reshape(&net->dacts[i], net->acts[i].rank, net->acts[i].shape)) != NMZ_OK)
            return s;
        if (host_layer(net, l)) {
            nmz__hr(&net->acts[i]);
            nmz__hr(&net->acts[i + 1]);
            nmz__hr(&net->dacts[i + 1]);
            layer_params_to_host(l, 1);
            nmz__hw(&net->dacts[i]);
            ctx.backend = &nmz__cpu_backend;
        }
        s = l->ops->backward(l, &net->acts[i], &net->acts[i + 1], &net->dacts[i + 1], &net->dacts[i], &ctx);
        if (s != NMZ_OK) return s;
    }
    if ((s = norm_apply(net, net->be, &net->dacts[0], 1)) != NMZ_OK) return s; /* ∂L/∂(raw input) */
    net->have_grads = 1;
    if (net->recording) return NMZ_OK; /* the value is not known yet: the caller checks it after the run */
    if (loss) *loss = L;
    if (!isfinite(L)) return nmz__fail(NMZ_ERR_NUMERIC, "loss became %g (try a smaller learning rate)", L);
    return NMZ_OK;
}

/* a backward pass that fails (out of memory, a loss that is not finite) is no step: the step counter as before */
static nmz_status net_backward(nmz_net *net, const nmz_tensor *t, double *loss, int ids) {
    int64_t step = net ? net->step : 0;
    nmz_status s = backward_pass(net, t, loss, ids);
    if (s != NMZ_OK && net && !net->recording) net->step = step;
    return s;
}

nmz_status nmz_net_backward(nmz_net *net, const nmz_tensor *t, double *loss) { return net_backward(net, t, loss, 0); }

nmz_status nmz_net_backward_view(nmz_net *net, const nmz_tensor *t, double *loss) {
    int64_t step = net ? net->step : 0;
    nmz_status s = net_backward(net, t, loss, 0);
    if (net) net->step = step; /* a view, not a training step */
    return s;
}

nmz_status nmz__net_backward_ids(nmz_net *net, const nmz_tensor *ids, double *loss) {
    return net_backward(net, ids, loss, 1);
}

/* --------------------------------------------------------------- optimizers
 *
 * SGD + momentum:  v ← μ·v − η·g ;  w ← w + v
 * Adam:            t ← t + 1
 *                  m ← β1·m + (1−β1)·g        v ← β2·v + (1−β2)·g²
 *                  m̂ = m/(1−β1^t)             v̂ = v/(1−β2^t)      (bias correction)
 *                  w ← w − η·m̂/(√v̂ + ε)
 * With apply == 0 ("preview") the same numbers are computed into scratch
 * tensors and traced; weights and optimizer state stay untouched. */

/* fresh: treat the stored state as zero (preview after an optimizer switch) */
static nmz_status sgd_param(nmz_net *net, int k, float lr, float mu, int apply, int fresh) {
    const nmz_backend *be = net->be;
    nmz_layer *l = net->layers[net->param_refs[k].layer];
    int pi = net->param_refs[k].index;
    nmz_param pr = layer_param(l, pi);
    nmz_tensor *w = pr.value, *g = pr.grad;
    nmz_tensor *v = &net->opt_m[k], *v_new = v;
    const nmz_tensor *v_prev = v;
    const float *pg, *pv;
    float *pn;
    nmz_status s;
    if (!w || !g) return nmz__fail(NMZ_ERR_STATE, "layer %d returned no parameter %d", net->param_refs[k].layer, pi);
    if (net->recording && apply && !net->trace && net->be->sgd_update) { /* a recorded step: the velocity and the
                                                                              weights in one op (the same numbers) */
        float *pw = nmz__u(be, w), *pu = nmz__u(be, v);
        pg = nmz__r(be, g);
        if (!pw || !pu || !pg) return nmz__op_failed();
        return be->sgd_update(be, (size_t)w->size, lr, mu, fresh, pg, pu, pw);
    }
    if (net->trace) {
        /* keep a copy of the old velocity (apply) or compute the new one aside (preview) */
        if ((s = nmz_tensor_copy(&net->scratch[0], v)) != NMZ_OK) return s;
        if (fresh) nmz_tensor_zero(&net->scratch[0]);
        if (apply)
            v_prev = &net->scratch[0];
        else
            v_new = &net->scratch[0];
    }
    pg = nmz__r(be, g);
    pv = nmz__r(be, v_prev);
    pn = v_new == v_prev ? nmz__u(be, v_new) : nmz__w(be, v_new);
    if (!pg || !pv || !pn) return nmz__op_failed();
    if ((s = be->sgd_velocity(be, (size_t)w->size, lr, mu, fresh, pg, pv, pn)) != NMZ_OK) return s;
    if (net->trace) {
        nmz_ctx ctx = make_ctx(net, net->param_refs[k].layer, 1);
        nmz_trace_scalar sc[2] = {{"lr", lr}, {"momentum", mu}};
        nmz_trace_item it[4] = {{"value", w}, {"grad", g}, {"velocity_prev", v_prev}, {"delta", v_new}};
        nmz_trace_emit(&ctx, NMZ_TRACE_UPDATE, nmz_layer_type(l), nmz_layer_param_name(l, pi), 2, sc, 4, it);
    }
    if (apply) {
        float *pw = nmz__u(be, w);
        const float *pvel = nmz__r(be, v);
        if (!pw || !pvel) return nmz__op_failed();
        return be->add(be, (size_t)w->size, pw, pvel, pw);
    }
    return NMZ_OK;
}

/* AdamW (decay > 0): the decoupled weight decay λ·w is added to the Adam
 * step, using the weight before the step: Δ = −η·(m̂/(√v̂ + ε) + λ·w). */
static nmz_status adam_param(nmz_net *net, int k, const nmz_train_opts *o, float lr, int64_t t, int apply,
                             int fresh, double decay) {
    const nmz_backend *be = net->be;
    nmz_layer *l = net->layers[net->param_refs[k].layer];
    int pi = net->param_refs[k].index, j;
    nmz_param pr = layer_param(l, pi);
    nmz_tensor *w = pr.value, *g = pr.grad;
    nmz_tensor *m = &net->opt_m[k], *v = &net->opt_v[k];
    const double b1 = o->beta1, b2 = o->beta2, eps = o->epsilon;
    const double bc1 = 1.0 - pow(b1, (double)t), bc2 = 1.0 - pow(b2, (double)t);
    float *sp[5];
    nmz_status s;
    if (!w || !g) return nmz__fail(NMZ_ERR_STATE, "layer %d returned no parameter %d", net->param_refs[k].layer, pi);
    if (!net->trace) {
        float *pw, *pm, *pv;
        const float *pg;
        if (!apply) return NMZ_OK;
        pw = nmz__u(be, w); /* fast path: in place */
        pg = nmz__r(be, g);
        pm = nmz__u(be, m);
        pv = nmz__u(be, v);
        if (!pw || !pg || !pm || !pv) return nmz__op_failed();
        return be->adam_update(be, (size_t)w->size, (double)lr, b1, b2, eps, bc1, bc2, decay, pw, pg, pm, pv);
    }
    /* traced (or preview): compute m, v, m̂, v̂, Δ aside, emit, then apply */
    for (j = 0; j < 5; j++) {
        if ((s = nmz_tensor_reshape(&net->scratch[j], w->rank, w->shape)) != NMZ_OK) return s;
        if (!(sp[j] = nmz__w(be, &net->scratch[j]))) return nmz__op_failed();
    }
    {
        const float *pw = nmz__r(be, w), *pg = nmz__r(be, g), *pm = nmz__r(be, m), *pv = nmz__r(be, v);
        if (!pw || !pg || !pm || !pv) return nmz__op_failed();
        if ((s = be->adam_preview(be, (size_t)w->size, (double)lr, b1, b2, eps, bc1, bc2, decay, fresh, pw, pg, pm, pv,
                                  sp[0], sp[1], sp[2], sp[3], sp[4])) != NMZ_OK)
            return s;
    }
    {
        nmz_ctx ctx = make_ctx(net, net->param_refs[k].layer, 1);
        nmz_trace_scalar sc[6] = {{"lr", lr}, {"beta1", b1}, {"beta2", b2}, {"epsilon", eps}, {"t", (double)t},
                                  {"weight_decay", decay}};
        nmz_trace_item it[7] = {{"value", w},         {"grad", g},           {"m", &net->scratch[0]},
                                {"v", &net->scratch[1]}, {"m_hat", &net->scratch[2]}, {"v_hat", &net->scratch[3]},
                                {"delta", &net->scratch[4]}};
        nmz_trace_emit(&ctx, NMZ_TRACE_UPDATE, nmz_layer_type(l), nmz_layer_param_name(l, pi),
                       o->optimizer == NMZ_OPT_ADAMW ? 6 : 5, sc, 7, it);
    }
    if (apply) {
        size_t n = (size_t)w->size;
        float *pm = nmz__w(be, m), *pv = nmz__w(be, v), *pw = nmz__u(be, w);
        const float *s0 = nmz__r(be, &net->scratch[0]), *s1 = nmz__r(be, &net->scratch[1]),
                    *s4 = nmz__r(be, &net->scratch[4]);
        if (!pm || !pv || !pw || !s0 || !s1 || !s4) return nmz__op_failed();
        if ((s = be->copy(be, 1, n, s0, n, pm, n)) != NMZ_OK || (s = be->copy(be, 1, n, s1, n, pv, n)) != NMZ_OK)
            return s;
        return be->add(be, n, pw, s4, pw);
    }
    return NMZ_OK;
}

static nmz_status optimize(nmz_net *net, const nmz_train_opts *o, float lr, int apply) {
    int k, fresh;
    int64_t t;
    nmz_status s;
    if (!net || !o) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    if (!net->built) return nmz__fail(NMZ_ERR_STATE, "network is not built");
    if (net->inference_only) return nmz__fail(NMZ_ERR_STATE, NMZ__INFERENCE_ONLY);
    nmz__net_backend(net);
    if (!(lr > 0.0f) || !isfinite(lr)) return nmz__fail(NMZ_ERR_ARG, "learning rate must be > 0");
    if ((int)o->optimizer < 0 || o->optimizer >= NMZ_OPT_COUNT) return nmz__fail(NMZ_ERR_ARG, "invalid optimizer");
    if (o->optimizer == NMZ_OPT_SGD && !(o->momentum >= 0.0f && o->momentum < 1.0f))
        return nmz__fail(NMZ_ERR_ARG, "momentum must be in [0, 1)");
    if (o->optimizer != NMZ_OPT_SGD && !(o->beta1 >= 0.0f && o->beta1 < 1.0f && o->beta2 >= 0.0f &&
                                         o->beta2 < 1.0f && o->epsilon > 0.0f))
        return nmz__fail(NMZ_ERR_ARG, "Adam needs 0 <= beta1, beta2 < 1 and epsilon > 0");
    if (o->optimizer == NMZ_OPT_ADAMW && !(o->weight_decay >= 0.0f && o->weight_decay < 10.0f))
        return nmz__fail(NMZ_ERR_ARG, "weight decay must be in [0, 10)");
    if (!apply && !net->trace) return NMZ_OK;
    fresh = net->opt_kind != (int)o->optimizer;
    /* the optimizer's state, checked first and stored at its first step (with the gradients, zero without a backward
     * pass); a model file's state of this optimizer is read back */
    if ((s = nmz__moments_check(net, (int)o->optimizer)) != NMZ_OK || (s = nmz__net_grads(net)) != NMZ_OK ||
        (s = nmz__net_moments(net, (int)o->optimizer, !fresh)) != NMZ_OK)
        return s;
    if (fresh && apply) {
        /* the stored state belongs to another optimizer (or none): start over */
        for (k = 0; k < net->n_params; k++) {
            if ((s = nmz__zero_on(net->be, &net->opt_m[k])) != NMZ_OK ||
                (nmz__optimizer_uses_v((int)o->optimizer) && (s = nmz__zero_on(net->be, &net->opt_v[k])) != NMZ_OK))
                return s;
        }
        net->opt_t = 0;
        net->opt_kind = (int)o->optimizer;
        nmz__net_forget_opt_file(net); /* (the file's state was another optimizer's) */
        fresh = 0; /* the state is now genuinely zero */
    }
    t = (fresh ? 0 : net->opt_t) + 1;
    for (k = 0; apply && k < net->n_params; k++) { /* every tensor the update touches where it computes, before any
                                                    * changes: running out of memory there leaves all the weights as
                                                    * they were, not some of them updated */
        nmz_param pr = layer_param(net->layers[net->param_refs[k].layer], net->param_refs[k].index);
        if (pr.value && pr.grad &&
            (!nmz__u(net->be, pr.value) || !nmz__r(net->be, pr.grad) || !nmz__u(net->be, &net->opt_m[k]) ||
             (o->optimizer != NMZ_OPT_SGD && !nmz__u(net->be, &net->opt_v[k]))))
            return nmz__op_failed();
    }
    for (k = 0; k < net->n_params; k++) {
        if (o->optimizer == NMZ_OPT_SGD) {
            s = sgd_param(net, k, lr, o->momentum, apply, fresh);
        } else {
            double decay = 0.0;
            if (o->optimizer == NMZ_OPT_ADAMW &&
                nmz_layer_param_decays(net->layers[net->param_refs[k].layer], net->param_refs[k].index, o->decay_all))
                decay = o->weight_decay;
            s = adam_param(net, k, o, lr, t, apply, fresh, decay);
        }
        if (s != NMZ_OK) return s;
    }
    if (apply) {
        if (o->optimizer != NMZ_OPT_SGD) net->opt_t = t;
        net->have_forward = 0; /* cached activations no longer match the weights */
    }
    return NMZ_OK;
}

nmz_status nmz_net_optimizer_step(nmz_net *net, const nmz_train_opts *o, float learning_rate) {
    return optimize(net, o, learning_rate, 1);
}

nmz_status nmz_net_optimizer_preview(nmz_net *net, const nmz_train_opts *o, float learning_rate) {
    return optimize(net, o, learning_rate, 0);
}

static nmz_train_opts sgd_opts(float momentum) {
    nmz_train_opts o = nmz_train_defaults();
    o.optimizer = NMZ_OPT_SGD;
    o.momentum = momentum;
    return o;
}

nmz_status nmz_net_update(nmz_net *net, float learning_rate, float momentum) {
    nmz_train_opts o = sgd_opts(momentum);
    return optimize(net, &o, learning_rate, 1);
}

nmz_status nmz_net_preview_update(nmz_net *net, float learning_rate, float momentum) {
    nmz_train_opts o = sgd_opts(momentum);
    return optimize(net, &o, learning_rate, 0);
}

int nmz_net_optimizer_state(const nmz_net *net, int64_t *t) {
    if (t) *t = net ? net->opt_t : 0;
    return net ? net->opt_kind : -1;
}

/* every gradient: its pointer on the backend and its size (*gp, *gn: stack_p, stack_n when 64 do) */
static nmz_status grads_list(nmz_net *net, const nmz_backend *be, float **stack_p, size_t *stack_n, float ***gp,
                             size_t **gn) {
    nmz_status s = NMZ_OK;
    int k;
    *gp = stack_p;
    *gn = stack_n;
    if (net->n_params > 64) {
        *gp = malloc((size_t)net->n_params * sizeof **gp);
        *gn = malloc((size_t)net->n_params * sizeof **gn);
        if (!*gp || !*gn) {
            free(*gp);
            free(*gn);
            *gp = stack_p;
            *gn = stack_n;
            return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        }
    }
    for (k = 0; k < net->n_params && s == NMZ_OK; k++) {
        nmz_tensor *g = layer_param(net->layers[net->param_refs[k].layer], net->param_refs[k].index).grad;
        (*gn)[k] = (size_t)g->size;
        if (!((*gp)[k] = nmz__u(be, g)) && g->size) s = nmz__op_failed();
    }
    return s;
}

nmz_status nmz__net_scale_grads(nmz_net *net, double f) {
    float *stack_p[64], **gp;
    size_t stack_n[64], *gn;
    const nmz_backend *be = nmz__net_backend(net);
    nmz_status s = grads_list(net, be, stack_p, stack_n, &gp, &gn);
    if (s == NMZ_OK) s = be->scale(be, net->n_params, gp, gn, f);
    if (gp != stack_p) free(gp);
    if (gn != stack_n) free(gn);
    return s;
}

nmz_status nmz_net_clip_gradients(nmz_net *net, double max_norm, double *norm, double *scale) {
    double sq = 0.0, n, f = 1.0;
    float *stack_p[64], **gp;
    size_t stack_n[64], *gn;
    const nmz_backend *be;
    nmz_status s = NMZ_OK;
    if (!net || !(max_norm > 0)) return nmz__fail(NMZ_ERR_ARG, "clip norm must be > 0");
    if (!net->built) return nmz__fail(NMZ_ERR_STATE, "network is not built");
    if (net->inference_only) return nmz__fail(NMZ_ERR_STATE, NMZ__INFERENCE_ONLY);
    be = nmz__net_backend(net);
    if ((s = nmz__net_grads(net)) != NMZ_OK) return s; /* (zero before a backward pass: nothing to clip) */
    s = grads_list(net, be, stack_p, stack_n, &gp, &gn);
    if (s == NMZ_OK && (s = be->sumsq(be, net->n_params, gp, gn, &sq)) == NMZ_OK) s = be->sync(be);
    n = sqrt(sq);
    if (s == NMZ_OK && n > max_norm) {
        f = max_norm / n;
        s = be->scale(be, net->n_params, gp, gn, f);
    }
    if (gp != stack_p) free(gp);
    if (gn != stack_n) free(gn);
    if (s != NMZ_OK) return s;
    if (net->trace) {
        nmz_ctx ctx = make_ctx(net, -1, 1);
        nmz_trace_scalar sc[3] = {{"norm", n}, {"max_norm", max_norm}, {"scale", f}};
        nmz_trace_emit(&ctx, NMZ_TRACE_UPDATE, "clip", f < 1.0 ? "clipped" : "unchanged", 3, sc, 0, NULL);
    }
    if (norm) *norm = n;
    if (scale) *scale = f;
    return NMZ_OK;
}

void nmz_net_set_carry(nmz_net *net, int on) {
    if (net) net->carry = on != 0;
}

void nmz_net_reset_state(nmz_net *net) {
    int i;
    if (!net) return;
    for (i = 0; i < net->n_layers; i++) {
        nmz_layer *l = net->layers[i];
        if (l->ops->state) nmz_tensor_free(l->ops->state(l));
    }
}

nmz_status nmz_net_set_vocab(nmz_net *net, const nmz_vocab *v) {
    nmz_vocab *copy = NULL;
    nmz_status s;
    if (!net) return nmz__fail(NMZ_ERR_ARG, "net is NULL");
    if (v && (s = nmz_vocab_copy(&copy, v)) != NMZ_OK) return s;
    nmz_vocab_free(net->vocab);
    net->vocab = copy;
    return NMZ_OK;
}

const nmz_vocab *nmz_net_vocab(const nmz_net *net) { return net ? net->vocab : NULL; }

nmz_status nmz_net_set_tokenizer(nmz_net *net, const nmz_bpe *b) {
    nmz_bpe *copy = NULL;
    nmz_status s;
    if (!net) return nmz__fail(NMZ_ERR_ARG, "net is NULL");
    if (b && (s = nmz_bpe_copy(&copy, b)) != NMZ_OK) return s;
    nmz_bpe_free(net->bpe);
    net->bpe = copy;
    return NMZ_OK;
}

const nmz_bpe *nmz_net_tokenizer(const nmz_net *net) { return net ? net->bpe : NULL; }

/* ------------------------------------------------- training data source
 * The CLI's `generate --new-only` needs to know which items the model saw.
 * Keeping 8 bytes per item (not the items) keeps model files small and
 * private enough to share; a false "known" needs a 64-bit collision
 * (≈ n²/2⁶⁵, about 10⁻¹¹ for 20 000 names). */
static uint64_t item_hash(const void *item, size_t n) { /* every byte, a zero byte too (round 6c) */
    const unsigned char *s = item;
    uint64_t h = 14695981039346656037ull; /* FNV-1a 64 */
    size_t i;
    for (i = 0; i < n; i++) h = (h ^ s[i]) * 1099511628211ull;
    return h;
}

static int cmp_u64(const void *a, const void *b) {
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}

void nmz__net_set_item_hashes(nmz_net *net, uint64_t *h, int64_t n) {
    free(net->item_hash);
    net->item_hash = h;
    net->n_item_hash = h ? n : 0;
}

nmz_status nmz_net_set_data_source(nmz_net *net, const char *path, const char *const *items, int64_t n_items) {
    return nmz_net_set_data_source_n(net, path, items, NULL, n_items);
}

nmz_status nmz_net_set_data_source_n(nmz_net *net, const char *path, const char *const *items, const size_t *lens,
                                     int64_t n_items) {
    char *p = NULL;
    uint64_t *h = NULL;
    int64_t i, n = 0;
    if (!net || n_items < 0 || (n_items > 0 && !items)) return nmz__fail(NMZ_ERR_ARG, "bad data source arguments");
    if ((size_t)n_items > SIZE_MAX / sizeof *h) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    if (path && !(p = nmz__strdup(path))) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    if (n_items > 0) {
        if (!(h = malloc((size_t)n_items * sizeof *h))) {
            free(p);
            return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        }
        for (i = 0; i < n_items; i++) {
            if (!items[i]) {
                free(p);
                free(h);
                return nmz__fail(NMZ_ERR_ARG, "item %" PRId64 " is NULL", i);
            }
            h[i] = item_hash(items[i], lens ? lens[i] : strlen(items[i]));
        }
        qsort(h, (size_t)n_items, sizeof *h, cmp_u64);
        for (i = 0; i < n_items; i++)
            if (n == 0 || h[i] != h[n - 1]) h[n++] = h[i];
    }
    free(net->data_path);
    net->data_path = p;
    nmz__net_set_item_hashes(net, h, n);
    return NMZ_OK;
}

const char *nmz_net_data_path(const nmz_net *net) { return net ? net->data_path : NULL; }

int64_t nmz_net_item_count(const nmz_net *net) { return net ? net->n_item_hash : 0; }

/* ---------------------------------------------- a text model in a line */

/* "text 320 -> embed 64 -> block 64 -> block 64 -> out 96": the length, then the layers as `new text`
 * (a join's: "join( image 3x64x64 + text 320 ) 512 -> block 512 attn=prefix x2 -> out 96", its parts as written; a
 * diffusion model's "join( text 40 + image 3x32x32 + timestep ) 256 -> block 256 attn=full x6 -> unpatch 3x32x32")
 * writes them (positions, dropout and the output's LayerNorm are parts of the others; a block's attention mode when
 * it is not causal, "block 64 attn=full"); three or more equal ones in a row as "block 768 x12" */
/* the line's items, each whole (malloc'd), and the line itself */
typedef struct {
    char **item;
    int n, cap, oom;
} line_items;

static void item_add(line_items *it, char *text) {
    if (!text || it->oom) {
        free(text);
        it->oom = 1;
        return;
    }
    if (it->n == it->cap) {
        int cap = it->cap ? (it->cap > INT_MAX / 2 ? INT_MAX : it->cap * 2) : 16;
        char **g = cap > it->cap && (size_t)cap <= SIZE_MAX / sizeof *g ? realloc(it->item, (size_t)cap * sizeof *g) : NULL;
        if (!g) {
            free(text);
            it->oom = 1;
            return;
        }
        it->item = g;
        it->cap = cap;
    }
    it->item[it->n++] = text;
}

int nmz_net_text_line(const nmz_net *net, char *buf, size_t n) {
    line_items it = {NULL, 0, 0, 0};
    nmz__sb line = {NULL, 0, 0, 0};
    int64_t len;
    int i, k;
    if (n) buf[0] = '\0';
    if (!net || (!net->vocab && !net->bpe) || !nmz_net_is_sequence(net)) return 0;
    len = nmz_net_context_length(net);
    if (len <= 0) len = net->train.seq_len;
    for (i = 0; i < net->n_layers && !it.oom; i++) {
        const nmz_layer *l = net->layers[i];
        const char *t = l->ops->type;
        int64_t last = l->out_rank > 0 ? l->out_shape[l->out_rank - 1] : 0,
                inw = l->in_rank > 0 ? l->in_shape[l->in_rank - 1] : 0;
        int is_last = i == net->n_layers - 1 || (i == net->n_layers - 2 && !strcmp(net->layers[i + 1]->ops->type, "activation"));
        if (!strcmp(t, "posenc") || !strcmp(t, "dropout") || !strcmp(t, "activation") || !strcmp(t, "join")) continue;
        if ((!strcmp(t, "layernorm") || !strcmp(t, "rmsnorm")) && i + 1 < net->n_layers &&
            (!strcmp(net->layers[i + 1]->ops->type, "tied_output") || !strcmp(net->layers[i + 1]->ops->type, "dense")))
            continue; /* the output's */
        if (!strcmp(t, "dense") && i + 1 < net->n_layers && net->layers[i + 1]->ops == &nmz__unpatch_ops) continue; /* its */
        if (l->ops == &nmz__unpatch_ops)
            item_add(&it, nmz__aprintf("unpatch %" PRId64 "x%" PRId64 "x%" PRId64, l->out_shape[0], l->out_shape[1],
                                       l->out_shape[2]));
        else if (!strcmp(t, "embedding")) item_add(&it, nmz__aprintf("embed %" PRId64, last));
        else if (!strcmp(t, "block") && nmz_layer_attention_mode(l) != NMZ_ATTN_CAUSAL)
            item_add(&it, nmz__aprintf("block %" PRId64 " attn=%s", inw,
                                       nmz_attn_mode_name((nmz_attn_mode)nmz_layer_attention_mode(l))));
        else if (!strcmp(t, "block")) item_add(&it, nmz__aprintf("block %" PRId64, inw));
        else if (!strcmp(t, "rnn") || !strcmp(t, "lstm") || !strcmp(t, "gru"))
            item_add(&it, nmz__aprintf("%s %" PRId64, t, last));
        else if (is_last && (!strcmp(t, "tied_output") || !strcmp(t, "dense")))
            item_add(&it, nmz__aprintf("out %" PRId64, last));
        else item_add(&it, nmz__aprintf("%s %" PRId64, t, last));
    }
    if (nmz_layer_join_count(net->layers[0])) { /* its inputs as written */
        for (i = 0; i < nmz_layer_join_count(net->layers[0]); i++) {
            const nmz_join_branch *b = nmz_layer_join_branch(net->layers[0], i);
            const char *sep = i ? " + " : "join( ";
            if (b->rank == 3)
                nmz__sb_add(&line, "%simage %" PRId64 "x%" PRId64 "x%" PRId64, sep, b->shape[0], b->shape[1],
                            b->shape[2]);
            else if (b->shape[0] == NMZ_ANY_LENGTH)
                nmz__sb_add(&line, "%stext %" PRId64, sep, len);
            else
                nmz__sb_add(&line, "%stimestep", sep);
        }
        nmz__sb_add(&line, " ) %" PRId64, net->layers[0]->out_shape[1]);
    } else {
        nmz__sb_add(&line, "text %" PRId64, len);
    }
    for (i = 0; i < it.n; i = k) {
        for (k = i + 1; k < it.n && !strcmp(it.item[k], it.item[i]); k++) {
        }
        if (k - i >= 3)
            nmz__sb_add(&line, " -> %s x%d", it.item[i], k - i);
        else {
            int r;
            for (r = i; r < k; r++) nmz__sb_add(&line, " -> %s", it.item[r]);
        }
    }
    for (i = 0; i < it.n; i++) free(it.item[i]);
    free(it.item);
    if (it.oom || line.oom || line.len > (size_t)INT_MAX) { /* no memory for the whole line (or longer than an int) */
        nmz__sb_free(&line);
        nmz__fail(NMZ_ERR_NOMEM, "out of memory (the model's line)");
        return 0;
    }
    if (n) snprintf(buf, n, "%s", nmz__sb_str(&line));
    k = (int)line.len;
    nmz__sb_free(&line);
    return k;
}

/* ------------------------------------------------- generation settings */

nmz_status nmz_net_set_gen_length(nmz_net *net, int64_t length) {
    if (!net) return nmz__fail(NMZ_ERR_ARG, "net is NULL");
    if (length < 0) return nmz__fail(NMZ_ERR_ARG, "the output length is >= 1 (0: none), got %" PRId64, length);
    net->gen_length = length;
    return NMZ_OK;
}

nmz_status nmz_net_set_gen_temperature(nmz_net *net, float temperature) {
    if (!net) return nmz__fail(NMZ_ERR_ARG, "net is NULL");
    if (!(temperature >= 0.0f) || !isfinite(temperature))
        return nmz__fail(NMZ_ERR_ARG, "the temperature is > 0 (0: none), got %g", (double)temperature);
    net->gen_temperature = temperature;
    return NMZ_OK;
}

nmz_status nmz_net_set_gen_end(nmz_net *net, const char *end) {
    char *p = NULL;
    if (!net) return nmz__fail(NMZ_ERR_ARG, "net is NULL");
    if (end && *end) {
        size_t n = strlen(end);
        if (!(p = malloc(n + 1))) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        memcpy(p, end, n + 1);
    }
    free(net->gen_end);
    net->gen_end = p;
    return NMZ_OK;
}

/* a stored text: a copy of s (NULL or "": none) */
static nmz_status set_text(char **slot, const char *s) {
    char *p = NULL;
    if (s && *s) {
        size_t n = strlen(s);
        if (!(p = malloc(n + 1))) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        memcpy(p, s, n + 1);
    }
    free(*slot);
    *slot = p;
    return NMZ_OK;
}

nmz_status nmz_net_set_chat_user(nmz_net *net, const char *prefix) {
    if (!net) return nmz__fail(NMZ_ERR_ARG, "net is NULL");
    return set_text(&net->chat_user, prefix);
}

nmz_status nmz_net_set_chat_agent(nmz_net *net, const char *prefix) {
    if (!net) return nmz__fail(NMZ_ERR_ARG, "net is NULL");
    return set_text(&net->chat_agent, prefix);
}

nmz_status nmz_net_set_app_data(nmz_net *net, const char *text) {
    if (!net) return nmz__fail(NMZ_ERR_ARG, "net is NULL");
    return set_text(&net->app_data, text);
}

const char *nmz_net_app_data(const nmz_net *net) { return net ? net->app_data : NULL; }

void nmz_train_checkpoint_request(nmz_net *net) {
    if (net) net->ckpt_request = 1;
}

int nmz_net_checkpoint_position(const nmz_net *net, int *epoch, int64_t *batch) {
    if (!net || !net->resumed.valid) return 0;
    if (epoch) *epoch = net->resumed.epoch;
    if (batch) *batch = net->resumed.batch;
    return 1;
}

nmz_status nmz_net_set_context_layout(nmz_net *net, const char *layout) {
    if (!net) return nmz__fail(NMZ_ERR_ARG, "net is NULL");
    return set_text(&net->ctx_layout, layout);
}

nmz_status nmz_net_set_context_item(nmz_net *net, const char *item) {
    if (!net) return nmz__fail(NMZ_ERR_ARG, "net is NULL");
    return set_text(&net->ctx_item, item);
}

nmz_status nmz_net_set_context_k(nmz_net *net, int64_t k) {
    if (!net) return nmz__fail(NMZ_ERR_ARG, "net is NULL");
    if (k < 0) return nmz__fail(NMZ_ERR_ARG, "the context's items are 1 or more (0: unset), not %" PRId64, k);
    net->ctx_k = k;
    return NMZ_OK;
}

const char *nmz_net_context_layout(const nmz_net *net) { return net ? net->ctx_layout : NULL; }
const char *nmz_net_context_item(const nmz_net *net) { return net ? net->ctx_item : NULL; }
int64_t nmz_net_context_k(const nmz_net *net) { return net ? net->ctx_k : 0; }

const char *nmz_net_chat_user(const nmz_net *net) { return net ? net->chat_user : NULL; }
const char *nmz_net_chat_agent(const nmz_net *net) { return net ? net->chat_agent : NULL; }

int64_t nmz_net_gen_length(const nmz_net *net) { return net ? net->gen_length : 0; }
float nmz_net_gen_temperature(const nmz_net *net) { return net ? net->gen_temperature : 0.0f; }
const char *nmz_net_gen_end(const nmz_net *net) { return net ? net->gen_end : NULL; }

nmz_gen_opts nmz_net_gen_opts(const nmz_net *net) {
    nmz_gen_opts o = nmz_gen_defaults();
    o.length = net ? net->gen_length : 0;
    o.temperature = net && net->gen_temperature > 0.0f ? net->gen_temperature : NMZ_GEN_TEMPERATURE;
    o.stop = net ? net->gen_end : NULL;
    return o;
}

int nmz_net_knows_item(const nmz_net *net, const char *item) {
    return item ? nmz_net_knows_item_n(net, item, strlen(item)) : -1;
}

int nmz_net_knows_item_n(const nmz_net *net, const void *item, size_t len) {
    uint64_t h;
    if (!net || !net->item_hash || (!item && len)) return -1;
    h = item_hash(item ? item : "", len);
    return bsearch(&h, net->item_hash, (size_t)net->n_item_hash, sizeof h, cmp_u64) != NULL;
}

int nmz_net_is_sequence(const nmz_net *net) { return net && net->in_shape[0] == NMZ_ANY_LENGTH; }

/* -------------------------------------------------------------- summary */

int nmz_net_summary(const nmz_net *net, char *buf, size_t n) {
    int i, len = 0, w;
    char *desc;
#define APPEND(...)                                                                    \
    do {                                                                               \
        w = snprintf(buf ? buf + ((size_t)len < n ? (size_t)len : n) : NULL,           \
                     buf && (size_t)len < n ? n - (size_t)len : 0, __VA_ARGS__);       \
        if (w > 0) len += w;                                                           \
    } while (0)
    if (!net) return 0;
    if (buf && n) buf[0] = '\0';
    APPEND("input: %" PRId64 " value(s) per sample\n", nmz_net_input_size(net));
    for (i = 0; i < net->n_layers; i++) {
        const nmz_layer *l = net->layers[i];
        int p, np = nmz_layer_param_count(l);
        size_t count = 0;
        for (p = 0; p < np; p++) count += (size_t)layer_param(l, p).value->size;
        desc = nmz__layer_describe_dup(l);
        APPEND("  [%d] %-40s out=%-5" PRId64 " params=%zu\n", i, desc ? desc : "(no memory for its description)",
               nmz_layer_output_size(l), count);
        free(desc);
    }
    if (NMZ__HOST_LOSS(net->loss)) { /* the loss with its parameters */
        int k = nmz_net_loss_spec(net, NULL, 0);
        char *spec = k > 0 ? malloc((size_t)k + 1) : NULL;
        if (spec) nmz_net_loss_spec(net, spec, (size_t)k + 1);
        APPEND("loss: %s\n", spec ? spec : nmz_loss_name(net->loss));
        free(spec);
    } else {
        APPEND("loss: %s\n", nmz_loss_name(net->loss));
    }
    APPEND("parameters: %" PRId64 "\n", nmz_net_param_count(net));
#undef APPEND
    return len;
}
