/* memory.c — what a computation needs in memory, worked out before anything is allocated, against what is
 * available where it runs: on the CPU the memory available now (nmz_memory_available: MemAvailable, the
 * available physical memory), on a device its free memory (CUDA's) within the library's own limit. Sizes add
 * and multiply saturating at SIZE_MAX, so an absurd description is refused as too large, never wrapped.
 *
 * Measuring: between nmz__measure_begin and nmz__measure_end, tensors are shaped but nothing is allocated;
 * the bytes they would take are added up. Building a net or reading a model file this way first (their
 * layers' setup) gives the exact memory of the parameters and their gradients before the real build. */
#include "internal.h"

#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static size_t g_limit; /* nmz_memory_limit: 0 = what the system says */
static size_t g_live, g_peak; /* the library's host memory in use (tensors, workspaces) and its peak; nmz__lock */

int nmz__mem_take(size_t bytes) {
    int ok;
    nmz__lock();
    ok = !g_limit || (g_live <= g_limit && bytes <= g_limit - g_live);
    if (ok) {
        g_live += bytes;
        if (g_live > g_peak) g_peak = g_live;
    }
    nmz__unlock();
    return ok ? 0 : -1;
}

void nmz__mem_give(size_t bytes) {
    nmz__lock();
    g_live = bytes > g_live ? 0 : g_live - bytes;
    nmz__unlock();
}

size_t nmz_memory_used(void) {
    size_t v;
    nmz__lock();
    v = g_live;
    nmz__unlock();
    return v;
}

size_t nmz_memory_peak(void) {
    size_t v;
    nmz__lock();
    v = g_peak;
    nmz__unlock();
    return v;
}

void nmz_memory_peak_reset(void) {
    nmz__lock();
    g_peak = g_live;
    nmz__unlock();
}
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

/* the host's room: the system's available memory, within the library's own limit less what it holds */
static size_t host_room(void) {
    size_t live = nmz_memory_used(), left = g_limit > live ? g_limit - live : 0, room = nmz_memory_available();
    return g_limit && (room == 0 || left < room) ? left : room;
}

size_t nmz__memory_room(int *device) {
    nmz_device_info d;
    size_t room;
    memset(&d, 0, sizeof d);
    *device = on_device(&d);
    if (!*device) return host_room();
    room = d.mem_free; /* the device's free memory, from its driver */
    if (d.mem_limit && d.mem_limit > d.mem_used && d.mem_limit - d.mem_used < room) room = d.mem_limit - d.mem_used;
    if (d.mem_limit && d.mem_limit <= d.mem_used) room = 0;
    return room;
}

static nmz_status room_check(size_t need, size_t room, int device, const char *what) {
    char a[48], b[48];
    if (need <= room || (!device && !g_limit && room == 0 && need != SIZE_MAX))
        return NMZ_OK; /* (0 on the CPU without a limit: not known) */
    return nmz__fail(NMZ_ERR_NOMEM, "%s needs %s of %s; %s is available", what, size_text(need, a, sizeof a),
                     device ? "the GPU's memory" : "memory", size_text(room, b, sizeof b));
}

nmz_status nmz__memory_check(size_t need, const char *what) {
    int device = 0;
    size_t room = nmz__memory_room(&device);
    return room_check(need, room, device, what);
}

nmz_status nmz__host_memory_check(size_t need, const char *what) { return room_check(need, host_room(), 0, what); }

/* ------------------------------------------------------------ a pass's plan
 * Every tensor a pass shapes, at the largest size the passes of a run give it (keyed by the tensor: the
 * training steps and the evaluations share the activations and the layers' buffers), the device's shared
 * backward buffers by slot, and the backends' work space: the buffers an op holds at once, by the backend's
 * index, a kept one at the largest any op asks (as the fast kernels' pool and a device's buffers settle), less
 * what the thread holds already. */
#define PLAN_BLOCKS 64

typedef struct plan_tensor {
    const nmz_tensor *t; /* NULL: a tensor of the run's own (a batch), counted whole */
    size_t n;            /* floats at its largest */
    int slot;            /* a device backend's shared slot (PLAN_BACKEND_SLOT: a buffer of its own), -1 own memory */
} plan_tensor;
#define PLAN_BACKEND_SLOT NMZ_WORKSPACE_SLOTS /* a device backend's own buffer, shared by every layer, no host copy */

static void batch_shape(int rows, int rank, const int *in, int T, int *out);

struct nmz_memory_plan {
    const nmz_backend *be; /* where the layer planned now computes */
    plan_tensor *t;
    int n, cap;
    size_t blocks[PLAN_BLOCKS]; /* the work space a backend keeps (its pool, its buffers), by its index */
    int n_blocks;
    size_t scratch_op;   /* the pass's largest work space a backend frees after each op */
    size_t batch;        /* the pass's batch (inputs and targets): the evaluation's lasts only while it runs */
    size_t passing;      /* the most at once of what lasts only while a pass runs */
    int carry;  /* the recurrent layers carry their state from pass to pass */
    int ids;    /* the targets are class ids on the device: one per step */
    int failed; /* out of memory while planning: the plan is not known */
};

static size_t shape_floats(int rank, const int *shape) {
    size_t n = 1;
    int i;
    for (i = 0; i < rank; i++) n = nmz__mul_sat(n, (size_t)(shape[i] > 0 ? shape[i] : 0));
    return n;
}

static void plan_add(nmz_memory_plan *p, const nmz_tensor *t, size_t n, int slot) {
    int i;
    if (!p || p->failed) return;
    if (t)
        for (i = 0; i < p->n; i++)
            if (p->t[i].t == t) {
                if (n > p->t[i].n) p->t[i].n = n;
                if (slot >= 0) p->t[i].slot = slot;
                return;
            }
    if (p->n == p->cap) {
        int cap = p->cap ? 2 * p->cap : 64;
        plan_tensor *q = realloc(p->t, (size_t)cap * sizeof *q);
        if (!q) {
            p->failed = 1;
            return;
        }
        p->t = q;
        p->cap = cap;
    }
    p->t[p->n].t = t;
    p->t[p->n].n = n;
    p->t[p->n].slot = slot;
    p->n++;
}

void nmz_plan_tensor(nmz_memory_plan *p, const nmz_tensor *t, int rank, const int *shape) {
    plan_add(p, t, shape_floats(rank, shape), -1);
}

void nmz__plan_transient(nmz_memory_plan *p, const nmz_tensor *t, int rank, const int *shape, int slot) {
    const nmz_backend *be = p ? p->be : NULL;
    int shared = be && !be->host_memory && be->workspace && slot >= 0 && slot < NMZ_WORKSPACE_SLOTS;
    plan_add(p, t, shape_floats(rank, shape), shared ? slot : -1); /* (as nmz__transient: untraced) */
}

void nmz__plan_device_buffer(nmz_memory_plan *p, size_t floats) { plan_add(p, NULL, floats, PLAN_BACKEND_SLOT); }

const nmz_backend *nmz__plan_backend(const nmz_memory_plan *p) { return p->be; }

int nmz__plan_carry(const nmz_memory_plan *p) { return p->carry; }

void nmz__plan_batch(nmz_memory_plan *p, const nmz_tensor *t, int rows, int rank, const int *shape, int T) {
    int full[NMZ_MAX_RANK + 1];
    batch_shape(rows, rank, shape, T, full);
    nmz_plan_tensor(p, t, rank + 1, full);
}

int nmz__plan_rows(const nmz_layer *l, int rows, int T) {
    int i;
    for (i = 0; i + 1 < l->in_rank; i++) rows *= l->in_shape[i] == NMZ_ANY_LENGTH ? T : l->in_shape[i];
    return rows;
}

int nmz__plan_scratch(nmz_memory_plan *p, int op, const long *arg) {
    size_t b[PLAN_BLOCKS];
    int n, i;
    if (!p || p->failed || !p->be || !p->be->scratch) return 1;
    n = p->be->scratch(p->be, op, arg, b, PLAN_BLOCKS);
    if (n < 0) return 0; /* declined: the layer's generic ops run */
    if (n > PLAN_BLOCKS) n = PLAN_BLOCKS;
    if (!p->be->scratch_kept) { /* freed when the op returns: the pass's largest op */
        size_t sum = 0;
        for (i = 0; i < n; i++) sum = nmz__add_sat(sum, b[i]);
        if (sum > p->scratch_op) p->scratch_op = sum;
        return 1;
    }
    for (i = 0; i < n; i++) /* each buffer at the largest any op asks of it */
        if (b[i] > p->blocks[i]) p->blocks[i] = b[i];
    if (n > p->n_blocks) p->n_blocks = n;
    return 1;
}

void nmz__plan_attention(nmz_memory_plan *p, int B, int H, int G, int T, int d, int training) {
    long a[6];
    a[0] = B, a[1] = H, a[2] = G, a[3] = T, a[4] = T, a[5] = d;
    nmz__plan_scratch(p, NMZ_SCRATCH_ATTENTION_FORWARD, a);
    if (training) nmz__plan_scratch(p, NMZ_SCRATCH_ATTENTION_BACKWARD, a);
}

void nmz_plan_gemm(nmz_memory_plan *p, unsigned flags, int M, int N, int K, int lda, int ldb, int ldc) {
    long a[7];
    a[0] = (long)flags;
    a[1] = M;
    a[2] = N;
    a[3] = K;
    a[4] = lda;
    a[5] = ldb;
    a[6] = ldc;
    nmz__plan_scratch(p, NMZ_SCRATCH_GEMM, a);
}

/* the shape [rows, a layer's or the input's shape], a sequence's any-length dimension as T */
static void batch_shape(int rows, int rank, const int *in, int T, int *out) {
    int i;
    out[0] = rows;
    for (i = 0; i < rank; i++) out[i + 1] = in[i] == NMZ_ANY_LENGTH ? T : in[i];
}

/* the steps of a layer's input [steps, features]: a sequence's any-length dimension is T (1 without steps) */
static int layer_steps(const nmz_layer *l, int T) {
    if (l->in_rank < 2) return 1;
    return l->in_shape[0] == NMZ_ANY_LENGTH ? T : l->in_shape[0];
}

/* one pass over rows samples (T steps): the engine's activations (and their gradients when training), what
 * every layer says it shapes and runs, and the batch the run gathers (input and targets) */
static void plan_pass(nmz_net *net, nmz_memory_plan *p, int rows, int T, int training) {
    int shape[NMZ_MAX_RANK + 1], i, n = net->n_layers, fused = nmz__net_fused_ce(net);
    batch_shape(rows, net->in_rank, net->in_shape, T, shape);
    nmz_plan_tensor(p, &net->acts[0], net->in_rank + 1, shape);
    if (training) nmz_plan_tensor(p, &net->dacts[0], net->in_rank + 1, shape);
    p->scratch_op = 0;
    p->batch = shape_floats(net->in_rank + 1, shape); /* the batch's inputs */
    for (i = 0; i < n; i++) {
        nmz_layer *l = net->layers[i];
        batch_shape(rows, l->out_rank, l->out_shape, T, shape);
        nmz_plan_tensor(p, &net->acts[i + 1], l->out_rank + 1, shape);
        if (training && (i + 1 < n || !fused)) nmz_plan_tensor(p, &net->dacts[i + 1], l->out_rank + 1, shape);
        if (i + 1 == n) { /* the batch's targets: a row of the output's, of the loss's columns, or a class id */
            const size_t out = shape_floats(l->out_rank + 1, shape),
                         out_rows = out / (size_t)(shape[l->out_rank] > 0 ? shape[l->out_rank] : 1);
            size_t nt = out;
            if (p->ids) nt = out_rows;
            else if (NMZ__HOST_LOSS(net->loss)) nt = nmz__mul_sat(out_rows, (size_t)nmz__net_target_cols(net));
            p->batch = nmz__add_sat(p->batch, nt);
            if (!NMZ__HOST_LOSS(net->loss)) { /* the loss and its gradient on the net's backend */
                long a[2];
                a[0] = (long)out_rows;
                a[1] = shape[l->out_rank];
                p->be = net->be;
                nmz__plan_scratch(p, NMZ_SCRATCH_LOSS, a);
            }
        }
        p->be = !net->be->host_memory && !(l->ops->flags & NMZ_LAYER_BACKEND) ? &nmz__cpu_backend : net->be;
        if (l->ops->memory) l->ops->memory(l, rows, layer_steps(l, T), training, p);
    }
    p->be = net->be;
    if (training) { /* the training batch lasts the whole run */
        plan_add(p, NULL, p->batch, -1);
        if (p->scratch_op > p->passing) p->passing = p->scratch_op;
    } else if (nmz__add_sat(p->batch, p->scratch_op) > p->passing) {
        p->passing = nmz__add_sat(p->batch, p->scratch_op);
    }
}

/* the bytes n floats take as one allocation: on a device (be) as its allocator gives them (whole pages), on the
 * host (be NULL) n floats */
static size_t taken(const nmz_backend *be, size_t n) {
    const size_t b = nmz__mul_sat(n, sizeof(float));
    return be && be->allocated && n && b < SIZE_MAX ? be->allocated(be, b) : b;
}

/* the bytes the planned tensors and buffers take beyond what they hold now, on the host (device 0) or the device:
 * a device backend's buffers 0 … PLAN_BACKEND_SLOT are its slots */
static size_t plan_more(const nmz_memory_plan *p, int device) {
    const nmz_backend *dev = device ? p->be : NULL;
    size_t more = 0, slot[PLAN_BACKEND_SLOT + 1], held[PLAN_BLOCKS];
    int i, n_held = 0;
    memset(slot, 0, sizeof slot);
    for (i = 0; i < p->n; i++) {
        const plan_tensor *e = &p->t[i];
        size_t have = !e->t ? 0 : !device ? e->t->capacity : e->t->dev && !e->t->dev->borrowed ? e->t->dev->cap : 0;
        if (e->slot == PLAN_BACKEND_SLOT && !device) continue; /* the device's alone */
        if (device && e->slot >= 0) {
            if (e->n > slot[e->slot]) slot[e->slot] = e->n;
            continue;
        }
        if (e->n > have) more = nmz__add_sat(more, taken(dev, e->n) - taken(dev, have));
    }
    if (p->be && p->be->scratch && p->be->scratch_kept) n_held = p->be->scratch(p->be, NMZ_SCRATCH_HELD, NULL, held, PLAN_BLOCKS);
    if (n_held > PLAN_BLOCKS) n_held = PLAN_BLOCKS;
    for (i = 0; i < PLAN_BLOCKS; i++) {
        size_t need = i < p->n_blocks ? p->blocks[i] : 0, have = i < n_held ? held[i] : 0;
        if (device && i <= PLAN_BACKEND_SLOT && slot[i] > need) need = slot[i];
        if (need > have) more = nmz__add_sat(more, taken(dev, need) - taken(dev, have));
    }
    if (!device) more = nmz__add_sat(more, taken(NULL, p->passing));
    return more;
}

/* the bytes of a run's peak beyond what the net holds: training steps on batches of `batch` samples (T steps),
 * and the evaluations after each epoch in chunks of `chunk`; on the device (device 1) or the host */
static size_t run_more(nmz_net *net, int batch, int chunk, int T, int carry, int ids, int device) {
    nmz_memory_plan p;
    size_t more;
    memset(&p, 0, sizeof p);
    p.be = net->be;
    p.carry = carry;
    p.ids = ids;
    plan_pass(net, &p, batch, T, 1);
    plan_pass(net, &p, chunk, T, 0);
    more = p.failed ? SIZE_MAX : plan_more(&p, device);
    free(p.t);
    return more;
}

/* an evaluation's rows per pass during training (train.c, evaluate_range_ex): 256 (64 for sequences, 1 carrying
 * state); on a device or with the fast kernels no more than the batch */
static int eval_chunk(const nmz_net *net, int batch, int carry, int max_rows) {
    int chunk = carry ? 1 : nmz_net_is_sequence(net) ? 64 : 256;
    if ((!net->be->host_memory || net->be == &nmz__cpu_fast_backend) && chunk > batch) chunk = batch;
    return chunk < max_rows ? chunk : max_rows;
}

size_t nmz__train_memory(nmz_net *net, int batch, int seq_len, int carry, const nmz_dataset *ds, int max_rows,
                         int device) {
    int T, ids;
    if (!net || batch < 1 || max_rows < 1 || nmz_net_build(net) != NMZ_OK) return 0;
    nmz__net_backend(net);
    ids = device && ds && nmz__class_ids(net, ds); /* (as the net's backend decides) */
    T = !nmz_net_is_sequence(net) ? 1 : seq_len > 0 ? seq_len : net->train.seq_len > 0 ? net->train.seq_len : 1;
    if (batch > max_rows) batch = max_rows;
    carry = carry && nmz_net_is_sequence(net);
    return run_more(net, batch, eval_chunk(net, batch, carry, max_rows), T, carry, ids, device);
}

size_t nmz_net_train_memory(nmz_net *net, int batch, int seq_len) {
    nmz_device_info d;
    nmz_train_opts o;
    if (!net || batch < 1 || nmz_net_build(net) != NMZ_OK) return 0;
    memset(&d, 0, sizeof d);
    o = net->train;
    o.batch_size = batch;
    o.seq_len = seq_len;
    return nmz__train_need(net, &o, NULL, INT_MAX, 0, on_device(&d));
}

nmz_status nmz__dataset_memory_check(size_t samples, size_t inputs, size_t outputs) {
    char what[160];
    snprintf(what, sizeof what, "the dataset (%zu samples of %zu inputs and %zu outputs)", samples, inputs, outputs);
    return nmz__host_memory_check(nmz__mul_sat(nmz__mul_sat(samples, nmz__add_sat(inputs, outputs)), sizeof(float)),
                                  what);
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
    return nmz__host_memory_check((size_t)n, what);
}

int nmz__optimizer_uses_v(int optimizer) { return optimizer == NMZ_OPT_ADAM || optimizer == NMZ_OPT_ADAMW; }

/* the optimizer's state tensors of parameter k that `optimizer` uses (none for -1) */
static int moments_of(nmz_net *net, int k, int optimizer, const nmz_tensor **out) {
    int n = 0;
    if (optimizer < 0 || !net->opt_m) return 0;
    out[n++] = &net->opt_m[k];
    if (nmz__optimizer_uses_v(optimizer)) out[n++] = &net->opt_v[k];
    return n;
}

/* bytes of what a device does not hold yet (none for the host): the weights; with training, their gradients and the
 * state of `optimizer` (-1: none) */
static size_t not_on_device(nmz_net *net, int training, int optimizer) {
    size_t need = 0;
    int i, p, j, n;
    if (net->be->host_memory) return 0;
    for (i = 0; i < net->n_layers; i++)
        for (p = 0; p < nmz_layer_param_count(net->layers[i]); p++) {
            nmz_param pr = nmz__param(net->layers[i], p);
            if (pr.value && !(pr.value->dev && pr.value->dev->ptr))
                need = nmz__add_sat(need, taken(net->be, pr.value->size));
            if (training && pr.grad && !(pr.grad->dev && pr.grad->dev->ptr))
                need = nmz__add_sat(need, taken(net->be, pr.grad->size));
        }
    for (i = 0; training && i < net->n_params; i++) {
        const nmz_tensor *m[2];
        for (j = 0, n = moments_of(net, i, optimizer, m); j < n; j++)
            if (m[j]->size && !(m[j]->dev && m[j]->dev->ptr)) need = nmz__add_sat(need, taken(net->be, m[j]->size));
    }
    return need;
}

/* bytes of the training state the host does not store yet: the gradients (grads) and the state of `optimizer` */
static size_t not_stored(nmz_net *net, int grads, int optimizer) {
    size_t need = 0;
    int k, j, n;
    for (k = 0; k < net->n_params; k++) {
        const nmz_tensor *g = nmz__param(net->layers[net->param_refs[k].layer], net->param_refs[k].index).grad, *m[2];
        if (grads && g && !nmz__tensor_stored(g)) need = nmz__add_sat(need, nmz__mul_sat(g->size, sizeof(float)));
        for (j = 0, n = moments_of(net, k, optimizer, m); j < n; j++)
            if (!nmz__tensor_stored(m[j])) need = nmz__add_sat(need, nmz__mul_sat(m[j]->size, sizeof(float)));
    }
    return need;
}

/* `need` on the net's device (when it computes on one) and `host` on the host, each against its room (not asked
 * for when nothing more is needed: a recorded step asks the device nothing) */
static nmz_status both_check(nmz_net *net, size_t need, size_t host, const char *what) {
    nmz_status s;
    if (!net->be->host_memory && need && (s = nmz__memory_check(need, what)) != NMZ_OK) return s;
    return host ? nmz__host_memory_check(host, what) : NMZ_OK;
}

static const char *pass_what(int training, int optimizer) {
    if (!training) return "the model on the GPU (its weights and a pass's activations)";
    if (optimizer < 0)
        return "a backward pass (the gradients, and a batch's activations, their gradients and the layers' buffers; a "
               "smaller batch needs less)";
    return "a training step (the gradients, the optimizer's state, and a batch's activations, their gradients and the "
           "layers' buffers; a smaller batch needs less)";
}

static nmz_status pass_check(nmz_net *net, int rows, int steps, int training, int optimizer, size_t extra,
                             const char *what) {
    nmz_memory_plan p;
    size_t dev = 0, host = extra, more;
    nmz_status s;
    if (!net->n_layers) return NMZ_OK;
    if (rows < 1) rows = 1;
    if (steps < 1) steps = 1;
    if (training && !extra && net->pass_be == net->be && rows <= net->pass_rows && steps <= net->pass_steps)
        return NMZ_OK; /* a pass this size has fitted here: it holds what the pass needs */
    memset(&p, 0, sizeof p);
    p.be = net->be;
    plan_pass(net, &p, rows, steps, training);
    more = p.failed ? SIZE_MAX : plan_more(&p, !net->be->host_memory);
    free(p.t);
    if (!net->be->host_memory) dev = nmz__add_sat(not_on_device(net, training, optimizer), more);
    else host = nmz__add_sat(host, more);
    if (training) host = nmz__add_sat(host, not_stored(net, 1, optimizer)); /* the state's host copy, on a device too */
    if ((s = both_check(net, dev, host, what)) != NMZ_OK) return s;
    if (training) {
        net->pass_be = net->be;
        net->pass_rows = rows > net->pass_rows ? rows : net->pass_rows;
        net->pass_steps = steps > net->pass_steps ? steps : net->pass_steps;
    }
    return NMZ_OK;
}

nmz_status nmz__pass_check(nmz_net *net, int rows, int steps, int training, int optimizer, size_t extra) {
    return pass_check(net, rows, steps, training, optimizer, extra, pass_what(training, optimizer));
}

/* what a traced training pass records beyond the pass itself, in bytes: the trace's copy of the pass's values (its
 * activations, their gradients and the layers' buffers, as planned) and of each weight's update (the weight, its
 * gradient and the optimizer's terms: Adam's m, v, m-hat, v-hat and delta, SGD's two velocities; per_weight values of
 * each at most), and the update's terms computed aside for the largest weight */
static size_t trace_bytes(nmz_net *net, int rows, int steps, int optimizer, size_t per_weight) {
    nmz_memory_plan p;
    size_t floats = 0, largest = 0;
    const int adam = nmz__optimizer_uses_v(optimizer), copies = adam ? 7 : 4, aside = adam ? 5 : 1;
    int i;
    memset(&p, 0, sizeof p);
    p.be = net->be;
    plan_pass(net, &p, rows < 1 ? 1 : rows, steps < 1 ? 1 : steps, 1);
    for (i = 0; !p.failed && i < p.n; i++) floats = nmz__add_sat(floats, p.t[i].n);
    free(p.t);
    if (p.failed) return SIZE_MAX;
    for (i = 0; i < net->n_params; i++) {
        const nmz_tensor *w = nmz__param(net->layers[net->param_refs[i].layer], net->param_refs[i].index).value;
        size_t n = w ? w->size : 0;
        floats = nmz__add_sat(floats, nmz__mul_sat(n < per_weight ? n : per_weight, (size_t)copies));
        if (n > largest) largest = n;
    }
    for (i = 0; i < aside; i++)
        if (largest > net->scratch[i].capacity) floats = nmz__add_sat(floats, largest - net->scratch[i].capacity);
    return nmz__mul_sat(floats, sizeof(float));
}

nmz_status nmz__trace_check(nmz_net *net, int rows, int steps, int optimizer, size_t per_weight) {
    return pass_check(net, rows, steps, 1, optimizer, trace_bytes(net, rows, steps, optimizer, per_weight),
                      "a traced training pass (the gradients, the optimizer's state, a batch's activations, their "
                      "gradients and the layers' buffers, and the trace's copy of each value it records)");
}

nmz_status nmz__moments_check(nmz_net *net, int optimizer) {
    return both_check(net, not_on_device(net, 1, optimizer), not_stored(net, 1, optimizer),
                      nmz__optimizer_uses_v(optimizer) ? "an optimizer step (the gradients and Adam's two moments of "
                                                         "every weight)"
                                                       : "an optimizer step (the gradients and SGD's velocity of every "
                                                         "weight)");
}

nmz_status nmz__device_entry_check(nmz_net *net, const nmz_tensor *x) {
    int B = x->rank > 0 ? x->shape[0] : 1, T = nmz_net_is_sequence(net) && x->rank > 1 ? x->shape[1] : 1;
    if (!net->n_layers || !not_on_device(net, 0, -1)) return NMZ_OK; /* its weights are there: it ran there */
    return nmz__pass_check(net, B, T, 0, -1, 0);
}

size_t nmz__train_need(nmz_net *net, const nmz_train_opts *o, const nmz_dataset *ds, int max_rows, int keep_best,
                       int device) {
    size_t need = nmz__train_memory(net, o->batch_size, o->seq_len, o->carry_state, ds, max_rows, device);
    /* the gradients and the optimizer's state: on a device the device's copies (and the weights it does not hold),
     * on the host what is not stored yet */
    need = nmz__add_sat(need, device ? not_on_device(net, 1, (int)o->optimizer) : not_stored(net, 1, (int)o->optimizer));
    if (keep_best && !device) /* the best epoch's weights, kept on the host */
        need = nmz__add_sat(need, nmz__mul_sat(nmz__add_sat(nmz_net_param_count(net), 1), sizeof(float)));
    return need;
}

nmz_status nmz__train_memory_check(nmz_net *net, const nmz_train_opts *o, const nmz_dataset *ds, int max_rows,
                                   int keep_best) {
    static const char what[] = "training (the gradients, the optimizer's state, and a batch's activations, their "
                               "gradients and the layers' buffers; a smaller batch needs less)";
    int device = 0;
    size_t host;
    nmz_status s;
    nmz__memory_room(&device);
    if ((s = nmz__memory_check(nmz__train_need(net, o, ds, max_rows, keep_best, device), what)) != NMZ_OK || !device)
        return s;
    host = nmz__add_sat(not_stored(net, 1, (int)o->optimizer), /* on a device: the state's host copies, the best */
                        keep_best ? nmz__mul_sat(nmz__add_sat(nmz_net_param_count(net), 1), sizeof(float)) : 0);
    return nmz__host_memory_check(host, what);
}
