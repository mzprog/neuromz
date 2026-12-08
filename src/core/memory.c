/* memory.c — what a computation needs in memory, worked out before anything is allocated, against what is
 * available where it runs: on the CPU the memory available now (nmz_memory_available: MemAvailable, the
 * available physical memory), on a device its free memory (CUDA's) within the library's own limit. Sizes add
 * and multiply saturating at SIZE_MAX, so an absurd description is refused as too large, never wrapped.
 *
 * Measuring: between nmz__measure_begin and nmz__measure_end, tensors are shaped but nothing is allocated;
 * the bytes they would take are added up. Building a net or reading a model file this way first (their
 * layers' setup) gives the exact memory of the parameters and their gradients before the real build. */
#include "internal.h"

#include <stdio.h>
#include <string.h>

static size_t g_limit; /* nmz_memory_limit: 0 = what the system says */
static NMZ_THREAD_LOCAL int t_measuring;
static NMZ_THREAD_LOCAL size_t t_measured;

size_t nmz__add_sat(size_t a, size_t b) { return a > SIZE_MAX - b ? SIZE_MAX : a + b; }

size_t nmz__mul_sat(size_t a, size_t b) { return a && b > SIZE_MAX / a ? SIZE_MAX : a * b; }

void nmz__measure_begin(void) {
    t_measuring = 1;
    t_measured = 0;
}

size_t nmz__measure_end(void) {
    t_measuring = 0;
    return t_measured;
}

int nmz__measuring(void) { return t_measuring; }

void nmz__measure_add(size_t bytes) { t_measured = nmz__add_sat(t_measured, bytes); }

/* bytes in words: "512.0 MiB", "1.5 GiB" */
static const char *size_text(size_t b, char *buf, size_t n) {
    if (b == SIZE_MAX) snprintf(buf, n, "more than can be counted");
    else if (b >= ((size_t)1 << 30)) snprintf(buf, n, "%.1f GiB", (double)b / 1073741824.0);
    else snprintf(buf, n, "%.1f MiB", (double)b / 1048576.0);
    return buf;
}

/* the computation's device: 1 for a device (its memory is the device's), 0 for the CPU */
static int on_device(nmz_device_info *d) { return nmz_backend_info(d) == NMZ_OK && d->mem_total > 0; }

void nmz_memory_limit(size_t bytes) { g_limit = bytes; }

size_t nmz__memory_room(int *device) {
    nmz_device_info d;
    size_t room;
    memset(&d, 0, sizeof d);
    *device = on_device(&d);
    if (!*device) {
        room = nmz_memory_available();
        return g_limit && (room == 0 || g_limit < room) ? g_limit : room;
    }
    room = d.mem_free; /* the device's free memory, from its driver */
    if (d.mem_limit && d.mem_limit > d.mem_used && d.mem_limit - d.mem_used < room) room = d.mem_limit - d.mem_used;
    if (d.mem_limit && d.mem_limit <= d.mem_used) room = 0;
    return room;
}

nmz_status nmz__memory_check(size_t need, const char *what) {
    int device = 0;
    size_t room = nmz__memory_room(&device);
    char a[48], b[48];
    if (need <= room || (!device && room == 0 && need != SIZE_MAX)) return NMZ_OK; /* (0 on the CPU: not known) */
    return nmz__fail(NMZ_ERR_NOMEM, "%s needs %s of %s; %s is available", what, size_text(need, a, sizeof a),
                     device ? "the GPU's memory" : "memory", size_text(room, b, sizeof b));
}

/* the elements of a shape per sample, a sequence's any-length dimension counted as T */
static size_t shape_elems(int rank, const int *shape, int T) {
    size_t n = 1;
    int i;
    for (i = 0; i < rank; i++) n = nmz__mul_sat(n, (size_t)(shape[i] == NMZ_ANY_LENGTH ? T : shape[i]));
    return n;
}

size_t nmz_net_train_memory(nmz_net *net, int batch, int seq_len) {
    size_t need = 0, params = 0, act = 0;
    int i, T, state = 0;
    if (!net || batch < 1) return 0;
    T = seq_len > 0 ? seq_len : net->train.seq_len > 0 ? net->train.seq_len : 1;
    for (i = 0; i < net->n_layers; i++) {
        nmz_layer *l = net->layers[i];
        int p;
        for (p = 0; p < nmz_layer_param_count(l); p++) params = nmz__add_sat(params, nmz_layer_param_value(l, p)->size);
        /* a layer's output, its gradient and what it keeps for the backward pass: about three times its output */
        act = nmz__add_sat(act, nmz__mul_sat(3, shape_elems(l->out_rank, l->out_shape, T)));
        if (nmz_layer_has_attention(l)) { /* the scores and the weights of every head: T x T each */
            int heads = nmz__attention_heads(l);
            act = nmz__add_sat(act, nmz__mul_sat(nmz__mul_sat(2, (size_t)(heads > 0 ? heads : 1)),
                                                 nmz__mul_sat((size_t)T, (size_t)T)));
        }
    }
    if (net->opt_kind < 0) /* the optimizer's state, made at the first step: momentum one copy, Adam two */
        state = net->train.optimizer == NMZ_OPT_ADAM || net->train.optimizer == NMZ_OPT_ADAMW ? 2
                : net->train.momentum > 0                                                       ? 1
                                                                                                : 0;
    need = nmz__mul_sat(params, (size_t)state);
    need = nmz__add_sat(need, nmz__mul_sat(act, (size_t)batch));
    return nmz__mul_sat(need, sizeof(float));
}

nmz_status nmz__dataset_memory_check(size_t samples, size_t inputs, size_t outputs) {
    char what[160];
    snprintf(what, sizeof what, "the dataset (%zu samples of %zu inputs and %zu outputs)", samples, inputs, outputs);
    return nmz__memory_check(nmz__mul_sat(nmz__mul_sat(samples, nmz__add_sat(inputs, outputs)), sizeof(float)), what);
}

nmz_status nmz__file_memory_check(const char *path) {
    char what[600];
    int64_t n;
    FILE *f = nmz__fopen(path, "rb");
    if (!f) return NMZ_OK; /* the reader says why */
    n = nmz__fseek64(f, 0, SEEK_END) == 0 ? nmz__ftell64(f) : -1;
    fclose(f);
    if (n <= 0) return NMZ_OK;
    snprintf(what, sizeof what, "reading '%.500s'", path);
    return nmz__memory_check((size_t)n, what);
}

/* the weights a device does not hold yet (bytes); grads too when with_grads */
static size_t not_on_device(nmz_net *net, int with_grads) {
    size_t need = 0;
    int i, p;
    for (i = 0; i < net->n_layers; i++)
        for (p = 0; p < nmz_layer_param_count(net->layers[i]); p++) {
            nmz_param pr = nmz__param(net->layers[i], p);
            if (pr.value && !(pr.value->dev && pr.value->dev->ptr))
                need = nmz__add_sat(need, nmz__mul_sat(pr.value->size, sizeof(float)));
            if (with_grads && pr.grad && !(pr.grad->dev && pr.grad->dev->ptr))
                need = nmz__add_sat(need, nmz__mul_sat(pr.grad->size, sizeof(float)));
        }
    return need;
}

nmz_status nmz__device_entry_check(nmz_net *net, const nmz_tensor *x) {
    size_t need, act = 0;
    int i, T = x->rank > 1 ? x->shape[1] : 1, B = x->rank > 0 ? x->shape[0] : 1;
    if (!net->n_layers || !(need = not_on_device(net, 0))) return NMZ_OK; /* its weights are there: it ran there */
    for (i = 0; i < net->n_layers; i++) { /* a forward pass's outputs, and attention's T x T per head */
        nmz_layer *l = net->layers[i];
        act = nmz__add_sat(act, shape_elems(l->out_rank, l->out_shape, T));
        if (nmz_layer_has_attention(l)) {
            int heads = nmz__attention_heads(l);
            act = nmz__add_sat(act, nmz__mul_sat((size_t)(heads > 0 ? heads : 1), nmz__mul_sat((size_t)T, (size_t)T)));
        }
    }
    need = nmz__add_sat(need, nmz__mul_sat(nmz__mul_sat(act, (size_t)(B > 0 ? B : 1)), sizeof(float)));
    return nmz__memory_check(need, "the model on the GPU (its weights and a pass's activations)");
}

nmz_status nmz__train_memory_check(nmz_net *net, int batch, int seq_len) {
    size_t need = nmz_net_train_memory(net, batch, seq_len);
    int device = 0;
    nmz__memory_room(&device);
    if (device) need = nmz__add_sat(need, not_on_device(net, 1)); /* the weights and gradients go there too */
    return nmz__memory_check(need, "training (gradients, the optimizer's state and a batch's activations)");
}
