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
static NMZ_THREAD_LOCAL size_t t_live, t_peak; /* the same, of what this thread took and gave back */

int nmz__mem_take(size_t bytes) {
    int ok;
    nmz__lock();
    ok = !g_limit || (g_live <= g_limit && bytes <= g_limit - g_live);
    if (ok) {
        g_live += bytes;
        if (g_live > g_peak) g_peak = g_live;
    }
    nmz__unlock();
    if (ok) {
        t_live += bytes;
        if (t_live > t_peak) t_peak = t_live;
    }
    return ok ? 0 : -1;
}

void nmz__mem_give(size_t bytes) {
    nmz__lock();
    g_live = bytes > g_live ? 0 : g_live - bytes;
    nmz__unlock();
    t_live = bytes > t_live ? 0 : t_live - bytes; /* (what another thread took: this one's count stays at 0) */
}

size_t nmz_memory_thread_used(void) { return t_live; }
size_t nmz_memory_thread_peak(void) { return t_peak; }
void nmz_memory_thread_peak_reset(void) { t_peak = t_live; }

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
    room = d.mem_free > d.mem_reserve ? d.mem_free - d.mem_reserve : 0; /* the driver's free memory, less what the
                                                                        * device's allocations leave free (2.3.0) */
    if (d.mem_limit && d.mem_limit > d.mem_used && d.mem_limit - d.mem_used < room) room = d.mem_limit - d.mem_used;
    if (d.mem_limit && d.mem_limit <= d.mem_used) room = 0;
    return room;
}

static nmz_reclaim_fn g_reclaim;
static void *g_reclaim_user;
static NMZ_THREAD_LOCAL int t_reclaiming; /* a reclaim's own checks do not reclaim */

void nmz_memory_set_reclaim(nmz_reclaim_fn fn, void *user) {
    g_reclaim = fn;
    g_reclaim_user = user;
}

/* the room once what nothing uses now went, each only while the room is short: on a device the per-thread states
 * no thread holds, then what the program keeps idle there (nmz_memory_set_reclaim) */
static size_t reclaimed_room(int device, size_t need, size_t room) {
    const nmz_backend *be = nmz_backend_current();
    int on = device;
    if (t_reclaiming) return room;
    t_reclaiming = 1;
    if (device && be->trim_unheld && be->trim_unheld(be) > 0) room = nmz__memory_room(&on);
    if (need > room && g_reclaim) {
        g_reclaim(device, need, room, g_reclaim_user);
        room = device ? nmz__memory_room(&on) : host_room();
    }
    t_reclaiming = 0;
    return room;
}

static nmz_status room_check_at(size_t need, size_t room, int device, const char *what, size_t *after) {
    char a[48], b[48];
    if (after) *after = room;
    if (need <= room || (!device && !g_limit && room == 0 && need != SIZE_MAX))
        return NMZ_OK; /* (0 on the CPU without a limit: not known) */
    room = reclaimed_room(device, need, room);
    if (after) *after = room;
    if (need <= room) return NMZ_OK;
    return nmz__fail(NMZ_ERR_NOMEM, "%s needs %s of %s; %s is available", what, size_text(need, a, sizeof a),
                     device ? "the GPU's memory" : "memory", size_text(room, b, sizeof b));
}

static nmz_status room_check(size_t need, size_t room, int device, const char *what) {
    return room_check_at(need, room, device, what, NULL);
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
#define PLAN_BLOCKS 64 /* the buffers asked of a backend at first: it says how many there are, and is asked again */

typedef struct plan_tensor {
    const nmz_tensor *t; /* NULL: a tensor of the run's own (a batch), counted whole */
    size_t n;            /* floats at its largest */
    int slot;            /* a device backend's shared slot (PLAN_BACKEND_SLOT: a buffer of its own), -1 own memory */
    int dev;             /* in the device's memory (1) or the host's (0): a tensor can have both */
} plan_tensor;
#define PLAN_BACKEND_SLOT NMZ_WORKSPACE_SLOTS /* a device backend's own buffer, shared by every layer, no host copy */

/* a trace event a layer reports (nmz__plan_event): steps 0 for one event, else one per time step */
typedef struct plan_event {
    nmz_trace_phase phase;
    int layer, n, backward; /* backward: replayed after every forward event, the layers in reverse */
    int64_t steps, order;
    const char *type, *detail;
    nmz__plan_item items[NMZ_TRACE_MAX_ITEMS];
} plan_event;

/* an op of a pass's forward that frees its work space: a layer's training report repeats it, the backward counts
 * it once */
typedef struct plan_op {
    int layer, op, used;
    size_t floats;
} plan_op;

enum { PLAN_FORWARD = 1, PLAN_BACKWARD };

static void batch_shape(int64_t rows, int rank, const int64_t *in, int64_t T, int64_t *out);

struct nmz_memory_plan {
    const nmz_backend *be; /* where the layer planned now computes */
    const nmz_backend *dev; /* the net's device (NULL on the CPU) */
    plan_tensor *t;
    int n, cap;
    size_t *blocks[2]; /* the work space a backend keeps (its pool, its buffers), by its index: [0] a host backend's,
                        * [1] the device's (n_blocks of them, malloc'd) */
    const nmz_backend *blocks_be[2];
    int n_blocks[2];
    /* the planned tensors' bytes beyond what they hold, as planned so far (host, device): what an op that frees its
     * work space when it returns finds there, and the most of that and its work space at once */
    size_t live[2], op_peak[2];
    size_t pass_batch; /* the evaluation's batch while it runs (floats; a training batch lasts the run: planned) */
    size_t passing;    /* the most at once of what lasts only while a pass runs (floats) */
    int carry;  /* the recurrent layers carry their state from pass to pass */
    int ids;    /* the targets are class ids on the device: one per step */
    int failed; /* out of memory while planning: the plan is not known */
    int view;   /* a view's passes: the caller holds their inputs and targets */
    int again;  /* a training pass planned again, as the run's later steps run: every tensor made (none added) */
    /* a traced pass: its events, and what a recorder copies of them */
    int traced;
    const nmz_tensor *io[4]; /* the layer planned now: its input, output, output's gradient, input's gradient */
    size_t io_n[4];          /* their floats */
    int layer;               /* its index in the net */
    plan_event *ev;
    int n_ev, cap_ev;
    int64_t order;
    size_t recorded; /* floats a recorder holds at the end of the passes planned */
    /* the part of the pass planned now (PLAN_FORWARD, PLAN_BACKWARD; 0: neither), its forward's ops, and whether
     * the layers' events are left to a later report (quiet) */
    int phase, quiet;
    plan_op *ops;
    int n_ops, cap_ops;
    /* the weights the layers that compute on the host of a device's net use there: no device copy for them; whether
     * a layer planned since nmz__plan_hosted asked last computed on the host */
    const nmz_tensor **host_w;
    int n_host_w, cap_host_w, hosted;
};

static size_t shape_floats(int rank, const int64_t *shape) {
    size_t n = 1;
    int i;
    for (i = 0; i < rank; i++) n = nmz__mul_sat(n, (size_t)(shape[i] > 0 ? shape[i] : 0));
    return n;
}

/* t at n floats in the device's memory (dev) or the host's */
static size_t taken(const nmz_backend *be, size_t n);

/* the bytes a planned tensor takes beyond what it holds now (0 for a slot of a device backend's: planned per slot) */
static size_t entry_more(const nmz_memory_plan *p, const plan_tensor *e) {
    size_t have;
    if (e->dev && e->slot >= 0) return 0;
    have = !e->t ? 0 : !e->dev ? (size_t)e->t->capacity : e->t->dev && !e->t->dev->borrowed ? e->t->dev->cap : 0;
    return e->n > have ? taken(e->dev ? p->dev : NULL, e->n) - taken(e->dev ? p->dev : NULL, have) : 0;
}

static void plan_add_in(nmz_memory_plan *p, const nmz_tensor *t, size_t n, int slot, int dev) {
    int i;
    if (!p || p->failed || p->again) return; /* (planned again: each was made by the first step, the same) */
    if (t)
        for (i = 0; i < p->n; i++)
            if (p->t[i].t == t && p->t[i].dev == dev) {
                plan_tensor *e = &p->t[i];
                p->live[dev] -= entry_more(p, e);
                if (n > e->n) e->n = n;
                if (slot >= 0) e->slot = slot;
                p->live[dev] = nmz__add_sat(p->live[dev], entry_more(p, e));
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
    p->t[p->n].dev = dev;
    p->live[dev] = nmz__add_sat(p->live[dev], entry_more(p, &p->t[p->n]));
    p->n++;
}

/* where the layer planned now computes: its tensors' memory */
static int plan_on_device(const nmz_memory_plan *p) { return p->be && !p->be->host_memory; }

static void plan_add(nmz_memory_plan *p, const nmz_tensor *t, size_t n, int slot) {
    plan_add_in(p, t, n, slot, p && (slot == PLAN_BACKEND_SLOT || plan_on_device(p)));
}

void nmz_plan_tensor(nmz_memory_plan *p, const nmz_tensor *t, int rank, const int64_t *shape) {
    plan_add(p, t, shape_floats(rank, shape), -1);
}

void nmz__plan_floats_of(nmz_memory_plan *p, const nmz_tensor *t, size_t floats) { plan_add(p, t, floats, -1); }

void nmz__plan_transient(nmz_memory_plan *p, const nmz_tensor *t, int rank, const int64_t *shape, int slot) {
    const nmz_backend *be = p ? p->be : NULL;
    int shared = be && !be->host_memory && be->workspace && !p->traced && slot >= 0 && slot < NMZ_WORKSPACE_SLOTS;
    plan_add(p, t, shape_floats(rank, shape), shared ? slot : -1); /* (as nmz__transient: a traced pass's own) */
}

void nmz__plan_device_buffer(nmz_memory_plan *p, size_t floats) { plan_add(p, NULL, floats, PLAN_BACKEND_SLOT); }

const nmz_backend *nmz__plan_backend(const nmz_memory_plan *p) { return p->be; }

void nmz__plan_compute_on(nmz_memory_plan *p, const nmz_backend *be) { p->be = be; }

int nmz__plan_carry(const nmz_memory_plan *p) { return p->carry; }

int nmz__plan_traced(const nmz_memory_plan *p) { return p->traced; }

/* a host copy of a device tensor (the host path of a layer reads it, a trace event shows it) */
static void plan_mirror(nmz_memory_plan *p, const nmz_tensor *t, size_t n) {
    if (p->dev && t) plan_add_in(p, t, n, -1, 0);
}

void nmz__plan_host(nmz_memory_plan *p, const nmz_tensor *t, size_t floats) {
    if (t) plan_add_in(p, t, floats, -1, 0);
}

nmz__plan_item nmz__plan_io(const nmz_memory_plan *p, const char *name, int which) {
    nmz__plan_item it;
    it.name = name;
    it.t = p->io[which];
    it.n = p->io[which] ? p->io_n[which] : 0;
    return it;
}

nmz__plan_item nmz__plan_it(const char *name, const nmz_tensor *t, size_t n) {
    nmz__plan_item it;
    it.name = name;
    it.t = t;
    it.n = n;
    return it;
}

nmz__plan_item nmz__plan_param(const char *name, const nmz_tensor *t) { return nmz__plan_it(name, t, (size_t)t->size); }

int nmz__plan_has_dx(const nmz_memory_plan *p) { return p->io[NMZ__IO_DX] != NULL; }

static void plan_host_weight(nmz_memory_plan *p, const nmz_tensor *t) {
    int i;
    if (!p->dev || !t || p->failed) return;
    for (i = 0; i < p->n_host_w; i++)
        if (p->host_w[i] == t) return;
    if (p->n_host_w == p->cap_host_w) {
        int cap = p->cap_host_w ? 2 * p->cap_host_w : 32;
        const nmz_tensor **q = realloc((void *)p->host_w, (size_t)cap * sizeof *q);
        if (!q) {
            p->failed = 1;
            return;
        }
        p->host_w = q;
        p->cap_host_w = cap;
    }
    p->host_w[p->n_host_w++] = t;
}

/* whether t is a weight only a layer computing on the host uses */
static int host_weight(const nmz_memory_plan *p, const nmz_tensor *t) {
    int i;
    for (i = 0; p && i < p->n_host_w; i++)
        if (p->host_w[i] == t) return 1;
    return 0;
}

const nmz_backend *nmz__plan_on_host(nmz_memory_plan *p, const nmz_layer *l, int training) {
    const nmz_backend *be = p->be;
    int j;
    p->be = &nmz__cpu_backend;
    for (j = 0; j < 4; j++) plan_mirror(p, p->io[j], p->io_n[j]);
    for (j = 0; j < nmz_layer_param_count(l); j++) {
        nmz_param pr = nmz__param((nmz_layer *)l, j);
        if (pr.value) plan_mirror(p, pr.value, (size_t)pr.value->size);
        if (training && pr.grad) plan_mirror(p, pr.grad, pr.value ? (size_t)pr.value->size : 0);
        plan_host_weight(p, pr.value);
    }
    p->hosted = 1;
    return be;
}

int nmz__plan_hosted(nmz_memory_plan *p) {
    const int h = p->hosted;
    p->hosted = 0;
    return h;
}

void nmz__plan_set_io(nmz_memory_plan *p, const nmz_tensor *x, size_t xn, const nmz_tensor *y, size_t yn,
                      const nmz_tensor *dy, const nmz_tensor *dx) {
    p->io[NMZ__IO_X] = x;
    p->io[NMZ__IO_Y] = y;
    p->io[NMZ__IO_DY] = dy;
    p->io[NMZ__IO_DX] = dx;
    p->io_n[NMZ__IO_X] = p->io_n[NMZ__IO_DX] = xn;
    p->io_n[NMZ__IO_Y] = p->io_n[NMZ__IO_DY] = yn;
}

void nmz__plan_get_io(const nmz_memory_plan *p, const nmz_tensor **io, size_t *n) {
    int i;
    for (i = 0; i < 4; i++) io[i] = p->io[i], n[i] = p->io_n[i];
}

void nmz__plan_put_io(nmz_memory_plan *p, const nmz_tensor *const *io, const size_t *n) {
    int i;
    for (i = 0; i < 4; i++) p->io[i] = io[i], p->io_n[i] = n[i];
}

void nmz__plan_event(nmz_memory_plan *p, nmz_trace_phase phase, const char *type, const char *detail, int64_t steps,
                     int n, const nmz__plan_item *items) {
    plan_event *e;
    int i;
    if (!p || p->failed || !p->traced || p->quiet) return;
    if (p->n_ev == p->cap_ev) {
        int cap = p->cap_ev ? 2 * p->cap_ev : 64;
        plan_event *q = realloc(p->ev, (size_t)cap * sizeof *q);
        if (!q) {
            p->failed = 1;
            return;
        }
        p->ev = q;
        p->cap_ev = cap;
    }
    e = &p->ev[p->n_ev++];
    memset(e, 0, sizeof *e);
    e->phase = phase;
    e->layer = p->layer;
    e->steps = steps;
    e->backward = phase == NMZ_TRACE_BACKWARD;
    e->order = p->order++;
    e->type = type ? type : "";
    e->detail = detail ? detail : "";
    e->n = n < NMZ_TRACE_MAX_ITEMS ? n : NMZ_TRACE_MAX_ITEMS;
    for (i = 0; i < e->n; i++) e->items[i] = items[i];
}

void nmz__plan_batch(nmz_memory_plan *p, const nmz_tensor *t, int64_t rows, int rank, const int64_t *shape, int64_t T) {
    int64_t full[NMZ_MAX_RANK + 1];
    batch_shape(rows, rank, shape, T, full);
    nmz_plan_tensor(p, t, rank + 1, full);
}

int64_t nmz__plan_rows(const nmz_layer *l, int64_t rows, int64_t T) {
    int i;
    for (i = 0; i + 1 < l->in_rank; i++) rows *= l->in_shape[i] == NMZ_ANY_LENGTH ? T : l->in_shape[i];
    return rows;
}

/* whether an op that frees its work space ran already: the forward's ops noted, a layer's backward report finds its
 * forward's among them */
static int plan_ran(nmz_memory_plan *p, int op, size_t floats) {
    int i;
    if (p->phase == PLAN_BACKWARD) {
        for (i = 0; i < p->n_ops; i++)
            if (!p->ops[i].used && p->ops[i].layer == p->layer && p->ops[i].op == op && p->ops[i].floats == floats)
                return p->ops[i].used = 1;
        return 0;
    }
    if (p->phase != PLAN_FORWARD) return 0;
    if (p->n_ops == p->cap_ops) {
        int cap = p->cap_ops ? 2 * p->cap_ops : 64;
        plan_op *q = realloc(p->ops, (size_t)cap * sizeof *q);
        if (!q) {
            p->failed = 1;
            return 0;
        }
        p->ops = q;
        p->cap_ops = cap;
    }
    p->ops[p->n_ops].layer = p->layer;
    p->ops[p->n_ops].op = op;
    p->ops[p->n_ops].used = 0;
    p->ops[p->n_ops++].floats = floats;
    return 0;
}

/* a backend's scratch(op, arg) buffers, all of them: in stack (PLAN_BLOCKS) when they fit, else malloc'd (free it
 * when it is not stack); *n < 0: declined; NULL: no memory for the list */
static size_t *scratch_blocks(const nmz_backend *be, int op, const int64_t *arg, size_t *stack, int *n) {
    size_t *b;
    int k;
    *n = be->scratch(be, op, arg, stack, PLAN_BLOCKS);
    if (*n <= PLAN_BLOCKS) return stack;
    if ((size_t)*n > SIZE_MAX / sizeof *b || !(b = calloc((size_t)*n, sizeof *b))) return NULL;
    k = be->scratch(be, op, arg, b, *n);
    if (k < *n) *n = k < 0 ? 0 : k;
    return b;
}

int nmz__plan_scratch(nmz_memory_plan *p, int op, const int64_t *arg) {
    size_t stack[PLAN_BLOCKS], *b;
    int n, i, d;
    if (!p || p->failed || !p->be || !p->be->scratch) return 1;
    b = scratch_blocks(p->be, op, arg, stack, &n);
    if (n < 0) return 0; /* declined: the layer's generic ops run */
    if (!b) {
        p->failed = 1;
        return 1;
    }
    d = plan_on_device(p);
    if (!p->be->scratch_kept) { /* freed when the op returns: on top of what is there when it runs */
        size_t sum = 0, at;
        for (i = 0; i < n; i++) sum = nmz__add_sat(sum, b[i]);
        if (b != stack) free(b);
        if (plan_ran(p, op, sum)) return 1;
        at = nmz__add_sat(p->live[d], taken(d ? p->dev : NULL, d ? sum : nmz__add_sat(sum, p->pass_batch)));
        if (at > p->op_peak[d]) p->op_peak[d] = at;
        return 1;
    }
    p->blocks_be[d] = p->be;
    if (n > p->n_blocks[d]) { /* room for them all, the new ones at 0 */
        size_t *g = (size_t)n <= SIZE_MAX / sizeof *g ? realloc(p->blocks[d], (size_t)n * sizeof *g) : NULL;
        if (!g) {
            if (b != stack) free(b);
            p->failed = 1;
            return 1;
        }
        memset(g + p->n_blocks[d], 0, (size_t)(n - p->n_blocks[d]) * sizeof *g);
        p->blocks[d] = g;
        p->n_blocks[d] = n;
    }
    for (i = 0; i < n; i++) /* each buffer at the largest any op asks of it */
        if (b[i] > p->blocks[d][i]) p->blocks[d][i] = b[i];
    if (b != stack) free(b);
    return 1;
}

void nmz__plan_attention(nmz_memory_plan *p, int64_t B, int64_t H, int64_t G, int64_t T, int64_t d, int training) {
    int64_t a[6];
    a[0] = B, a[1] = H, a[2] = G, a[3] = T, a[4] = T, a[5] = d;
    nmz__plan_scratch(p, NMZ_SCRATCH_ATTENTION_FORWARD, a);
    if (training) nmz__plan_scratch(p, NMZ_SCRATCH_ATTENTION_BACKWARD, a);
}

void nmz_plan_gemm(nmz_memory_plan *p, unsigned flags, int64_t M, int64_t N, int64_t K, int64_t lda, int64_t ldb,
                   int64_t ldc) {
    int64_t a[7];
    a[0] = (int64_t)flags;
    a[1] = M;
    a[2] = N;
    a[3] = K;
    a[4] = lda;
    a[5] = ldb;
    a[6] = ldc;
    nmz__plan_scratch(p, NMZ_SCRATCH_GEMM, a);
}

/* the shape [rows, a layer's or the input's shape], a sequence's any-length dimension as T */
static void batch_shape(int64_t rows, int rank, const int64_t *in, int64_t T, int64_t *out) {
    int i;
    out[0] = rows;
    for (i = 0; i < rank; i++) out[i + 1] = in[i] == NMZ_ANY_LENGTH ? T : in[i];
}

/* the steps of a layer's input [steps, features]: a sequence's any-length dimension is T (1 without steps) */
static int64_t layer_steps(const nmz_layer *l, int64_t T) {
    if (l->in_rank < 2) return l->in_shape[0] == NMZ_ANY_LENGTH ? T : 1; /* ids */
    return l->in_shape[0] == NMZ_ANY_LENGTH ? T : l->in_shape[0];
}

size_t nmz__plan_floats(int64_t rows, int rank, const int64_t *shape, int64_t T) {
    int64_t full[NMZ_MAX_RANK + 1];
    batch_shape(rows, rank, shape, T, full);
    return shape_floats(rank + 1, full);
}

/* layer i of a pass on be: its output (and when training the gradients of its output and input), what it says it
 * shapes and runs (training: its forward and backward); on the host of a device's net when it computes there */
static void plan_layer(nmz_net *net, nmz_memory_plan *p, const nmz_backend *be, int i, int64_t rows, int64_t T,
                       int training) {
    nmz_layer *l = net->layers[i];
    const int host = p->dev && !(l->ops->flags & NMZ_LAYER_BACKEND);
    const size_t xn = nmz__plan_floats(rows, l->in_rank, l->in_shape, nmz__layer_in_steps(l, T));
    int64_t shape[NMZ_MAX_RANK + 1];
    batch_shape(rows, l->out_rank, l->out_shape, T, shape);
    p->be = be;
    p->layer = i;
    nmz_plan_tensor(p, &net->acts[i + 1], l->out_rank + 1, shape);
    if (training) { /* the gradient it gets (the loss's: none when the loss fuses with it), the one it gives */
        if (i + 1 < net->n_layers || !nmz__net_fused_ce(net))
            nmz_plan_tensor(p, &net->dacts[i + 1], l->out_rank + 1, shape);
        nmz__plan_floats_of(p, &net->dacts[i], xn);
    }
    nmz__plan_set_io(p, &net->acts[i], xn, &net->acts[i + 1], shape_floats(l->out_rank + 1, shape),
                     training ? &net->dacts[i + 1] : NULL, training ? &net->dacts[i] : NULL);
    if (host) nmz__plan_on_host(p, l, training); /* (net.c, host_layer) */
    if (l->ops->memory) l->ops->memory(l, rows, layer_steps(l, T), training, p);
}

/* one pass over rows samples (T steps) in the order it runs: the forward (each layer's output, buffers and ops),
 * the loss, and when training the backward from the last layer (each layer's report for training: the gradients,
 * what it keeps for them, its backward's ops; its forward's ops ran already); an op that frees its work space
 * counts on what is there when it runs. The batch the run gathers (input and targets). A traced pass: the net's
 * own events (the input's normalization, the loss) besides the layers' (when training, as their training report
 * gives them). */
static void plan_pass(nmz_net *net, nmz_memory_plan *p, int64_t rows, int64_t T, int training) {
    const nmz_backend *be = p->traced ? nmz__traced_backend(net->be) : net->be; /* (net.c, nmz__net_backend) */
    int64_t shape[NMZ_MAX_RANK + 1];
    int i, n = net->n_layers, fused = nmz__net_fused_ce(net);
    size_t out = 0, out_rows = 0, inputs, targets = 0;
    p->be = be;
    batch_shape(rows, net->in_rank, net->in_shape, n ? nmz__layer_in_steps(net->layers[0], T) : T, shape);
    inputs = shape_floats(net->in_rank + 1, shape);
    nmz_plan_tensor(p, &net->acts[0], net->in_rank + 1, shape);
    if (n) { /* the batch's targets: a row of the output's, of the loss's columns, or a class id */
        const nmz_layer *l = net->layers[n - 1];
        batch_shape(rows, l->out_rank, l->out_shape, T, shape);
        out = shape_floats(l->out_rank + 1, shape);
        out_rows = out / (size_t)(shape[l->out_rank] > 0 ? shape[l->out_rank] : 1);
        targets = out;
        if (p->ids) targets = out_rows;
        else if (NMZ__HOST_LOSS(net->loss)) targets = nmz__mul_sat(out_rows, (size_t)nmz__net_target_cols(net));
    }
    /* the batch: a view's caller holds it; a training batch lasts the run, an evaluation's only while it runs */
    p->pass_batch = 0;
    if (!p->view && training) plan_add(p, NULL, nmz__add_sat(inputs, targets), -1);
    else if (!p->view) p->pass_batch = nmz__add_sat(inputs, targets);
    if (net->norm != NMZ_NORM_NONE) { /* the raw input, the offsets, the scales, the normalized input */
        nmz__plan_item it[4] = {{"x", NULL, 0}, {"offset", NULL, 0}, {"scale", NULL, 0}, {"x_norm", NULL, 0}};
        it[0].n = it[3].n = inputs;
        it[3].t = &net->acts[0];
        it[1].n = it[2].n = (size_t)net->norm_groups;
        p->layer = -1;
        nmz__plan_event(p, NMZ_TRACE_FORWARD, "normalize", nmz_norm_name(net->norm), 0, 4, it);
    }
    p->n_ops = 0;
    p->phase = PLAN_FORWARD;
    p->quiet = training;
    for (i = 0; i < n; i++) plan_layer(net, p, be, i, rows, T, 0);
    p->quiet = 0;
    p->be = be;
    p->layer = -1;
    if (n && !NMZ__HOST_LOSS(net->loss)) { /* the loss and its gradient on the net's backend */
        int64_t a[2];
        a[0] = (int64_t)out_rows;
        a[1] = out_rows ? (int64_t)(out / out_rows) : 0;
        nmz__plan_scratch(p, NMZ_SCRATCH_LOSS, a);
    }
    p->phase = PLAN_BACKWARD;
    for (i = n - 1; training && i >= 0; i--) plan_layer(net, p, be, i, rows, T, 1);
    p->phase = 0;
    p->be = be;
    if (p->traced && n) { /* the loss's events: the output and the targets, then the loss's gradient */
        nmz__plan_item it[3] = {{"y", NULL, 0}, {"t", NULL, 0}, {"dL/dy", NULL, 0}};
        it[0].t = &net->acts[n];
        it[0].n = out;
        it[1].n = NMZ__HOST_LOSS(net->loss) ? nmz__mul_sat(out_rows, (size_t)nmz__net_target_cols(net)) : out;
        p->layer = -1;
        nmz__plan_event(p, NMZ_TRACE_LOSS, "loss", "", 0, 2, it);
        if (training) {
            it[2].t = fused ? &net->dacts[n - 1] : &net->dacts[n];
            it[2].n = out;
            if (fused) it[0].name = "p", it[2].name = "dL/dz";
            nmz__plan_event(p, NMZ_TRACE_BACKWARD, "loss", "", 0, 3, it);
        }
    }
    if (p->pass_batch > p->passing) p->passing = p->pass_batch;
    p->pass_batch = 0;
}

/* the bytes n floats take as one allocation: on a device (be) as its allocator gives them (whole pages), on the
 * host (be NULL) n floats */
static size_t taken(const nmz_backend *be, size_t n) {
    const size_t b = nmz__mul_sat(n, sizeof(float));
    return be && be->allocated && n && b < SIZE_MAX ? be->allocated(be, b) : b;
}

/* the bytes the planned tensors and buffers take beyond what they hold now, on the device (*dev; a device
 * backend's buffers 0 … PLAN_BACKEND_SLOT are its slots) and on the host (*host): the tensors, with what lasts only
 * while a pass runs, or an op's work space on what was there when it ran, whichever is more; and the work space a
 * backend keeps. *dev_kept (may be NULL): the device's between ops (its tensors and the work space kept) */
static void plan_more(const nmz_memory_plan *p, size_t *dev_more, size_t *host_more, size_t *dev_kept,
                      size_t *tensors) {
    const nmz_backend *dev = p->dev;
    size_t more[2] = {0, 0}, kept[2], slot[PLAN_BACKEND_SLOT + 1], stack[PLAN_BLOCKS], *held;
    int i, d, n_held, m;
    memset(slot, 0, sizeof slot);
    for (i = 0; i < p->n; i++) {
        const plan_tensor *e = &p->t[i];
        if (e->dev && e->slot >= 0 && e->n > slot[e->slot]) slot[e->slot] = e->n;
        more[e->dev] = nmz__add_sat(more[e->dev], entry_more(p, e));
    }
    more[0] = nmz__add_sat(more[0], taken(NULL, p->passing));
    kept[0] = more[0];
    kept[1] = more[1];
    if (tensors) { /* (the rest: the work space) */
        tensors[0] = more[0];
        tensors[1] = more[1];
    }
    for (d = 0; d < 2; d++) {
        if (p->op_peak[d] > more[d]) more[d] = p->op_peak[d];
        const nmz_backend *be = p->blocks_be[d] ? p->blocks_be[d] : d ? dev : NULL;
        n_held = 0;
        held = stack;
        if (be && be->scratch && be->scratch_kept && !(held = scratch_blocks(be, NMZ_SCRATCH_HELD, NULL, stack, &n_held)))
            held = stack, n_held = PLAN_BLOCKS; /* (no memory for the list: the first ones, the others counted as not held) */
        if (n_held < 0) n_held = 0;
        m = p->n_blocks[d] > n_held ? p->n_blocks[d] : n_held;
        if (d && m < PLAN_BACKEND_SLOT + 1) m = PLAN_BACKEND_SLOT + 1;
        for (i = 0; i < m; i++) {
            size_t need = i < p->n_blocks[d] ? p->blocks[d][i] : 0, have = i < n_held ? held[i] : 0;
            if (d && i <= PLAN_BACKEND_SLOT && slot[i] > need) need = slot[i];
            if (need > have) {
                const size_t add = taken(d ? dev : NULL, need) - taken(d ? dev : NULL, have);
                more[d] = nmz__add_sat(more[d], add);
                kept[d] = nmz__add_sat(kept[d], add);
            }
        }
        if (held != stack) free(held);
    }
    *dev_more = more[1];
    *host_more = more[0];
    if (dev_kept) *dev_kept = kept[1];
}

/* the bytes of a run's peak beyond what the net holds: training steps on batches of `batch` samples (T steps),
 * and the evaluations after each epoch in chunks of `chunk` (chunk 0: none); on the device (device 1) or the host */
static size_t run_more(nmz_net *net, int64_t batch, int64_t chunk, int64_t T, int carry, int ids, int device,
                       size_t *tensors) {
    nmz_memory_plan p;
    size_t dev = 0, host = 0, ten[2] = {0, 0};
    memset(&p, 0, sizeof p);
    p.dev = device && !net->be->host_memory ? net->be : NULL;
    p.carry = carry;
    p.ids = ids;
    plan_pass(net, &p, batch, T, 1);
    if (chunk > 0) {
        plan_pass(net, &p, chunk, T, 0);
    } else { /* no pass after the training: its later steps' ops on every tensor the first one made (the pass's
              * ops would run on them too) */
        p.again = 1;
        plan_pass(net, &p, batch, T, 1);
    }
    if (!p.failed) plan_more(&p, &dev, &host, NULL, ten);
    if (tensors) *tensors = p.failed ? SIZE_MAX : device ? ten[1] : ten[0];
    free(p.t);
    free(p.ev);
    free(p.ops);
    free(p.blocks[0]);
    free(p.blocks[1]);
    free((void *)p.host_w);
    return p.failed ? SIZE_MAX : device ? dev : host;
}

/* an evaluation's rows per pass during training (train.c, evaluate_range_ex): 256 (64 for sequences, 1 carrying
 * state); on a device or with the fast kernels no more than the batch */
static int64_t eval_chunk(const nmz_net *net, int64_t batch, int carry, int64_t max_rows) {
    int64_t chunk = carry ? 1 : nmz_net_is_sequence(net) ? 64 : 256;
    if ((!net->be->host_memory || net->be == &nmz__cpu_fast_backend) && chunk > batch) chunk = batch;
    return chunk < max_rows ? chunk : max_rows;
}

size_t nmz__train_memory(nmz_net *net, int64_t batch, int64_t seq_len, int carry, const nmz_dataset *ds,
                         int64_t max_rows, int passes, int device, size_t *tensors) {
    int64_t T;
    int ids;
    if (tensors) *tensors = 0;
    if (!net || batch < 1 || max_rows < 1 || nmz_net_build(net) != NMZ_OK) return 0;
    nmz__net_backend(net);
    ids = device && ds && nmz__class_ids(net, ds); /* (as the net's backend decides) */
    T = !nmz_net_is_sequence(net) ? 1 : seq_len > 0 ? seq_len : net->train.seq_len > 0 ? net->train.seq_len : 1;
    if (batch > max_rows) batch = max_rows;
    carry = carry && nmz_net_is_sequence(net);
    return run_more(net, batch, passes ? eval_chunk(net, batch, carry, max_rows) : 0, T, carry, ids, device, tensors);
}

size_t nmz_net_train_memory(nmz_net *net, int64_t batch, int64_t seq_len) {
    nmz_device_info d;
    nmz_train_opts o;
    if (!net || batch < 1 || nmz_net_build(net) != NMZ_OK) return 0;
    memset(&d, 0, sizeof d);
    o = net->train;
    o.batch_size = batch;
    o.seq_len = seq_len;
    return nmz__train_need(net, &o, NULL, INT64_MAX, 0, 1, on_device(&d)); /* (with the passes: any run's) */
}

nmz_status nmz__dataset_memory_check(size_t samples, size_t inputs, size_t outputs) {
    char what[160];
    snprintf(what, sizeof what, "the dataset (%zu samples of %zu inputs and %zu outputs)", samples, inputs, outputs);
    return nmz__host_memory_check(nmz__mul_sat(nmz__mul_sat(samples, nmz__add_sat(inputs, outputs)), sizeof(float)),
                                  what);
}

nmz_status nmz__file_memory_check(const char *path) {
    char *what;
    int64_t n;
    nmz_status s;
    FILE *f = nmz__fopen(path, "rb");
    if (!f) return NMZ_OK; /* the reader says why */
    n = nmz__fseek64(f, 0, SEEK_END) == 0 ? nmz__ftell64(f) : -1;
    fclose(f);
    if (n <= 0) return NMZ_OK;
    what = nmz__aprintf("reading '%s'", path);
    s = nmz__host_memory_check((uint64_t)n > SIZE_MAX ? SIZE_MAX : (size_t)n, what ? what : "reading a file");
    free(what);
    return s;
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
 * state of `optimizer` (-1: none); of a plan's passes (p), not the weights only the host uses */
static size_t not_on_device(nmz_net *net, const nmz_memory_plan *p, int training, int optimizer) {
    size_t need = 0;
    int i, k, j, n;
    if (net->be->host_memory) return 0;
    for (i = 0; i < net->n_layers; i++)
        for (k = 0; k < nmz_layer_param_count(net->layers[i]); k++) {
            nmz_param pr = nmz__param(net->layers[i], k);
            if (pr.value && !(pr.value->dev && pr.value->dev->ptr) && !host_weight(p, pr.value))
                need = nmz__add_sat(need, taken(net->be, (size_t)pr.value->size));
            if (training && pr.grad && !(pr.grad->dev && pr.grad->dev->ptr))
                need = nmz__add_sat(need, taken(net->be, (size_t)pr.grad->size));
        }
    for (i = 0; training && i < net->n_params; i++) {
        const nmz_tensor *m[2];
        for (j = 0, n = moments_of(net, i, optimizer, m); j < n; j++)
            if (m[j]->size && !(m[j]->dev && m[j]->dev->ptr))
                need = nmz__add_sat(need, taken(net->be, (size_t)m[j]->size));
    }
    return need;
}

/* bytes of the training state the host does not store yet: the gradients (grads) and the state of `optimizer` */
static size_t not_stored(nmz_net *net, int grads, int optimizer) {
    size_t need = 0;
    int k, j, n;
    for (k = 0; k < net->n_params; k++) {
        const nmz_tensor *g = nmz__param(net->layers[net->param_refs[k].layer], net->param_refs[k].index).grad, *m[2];
        if (grads && g && !nmz__tensor_stored(g))
            need = nmz__add_sat(need, nmz__mul_sat((size_t)g->size, sizeof(float)));
        for (j = 0, n = moments_of(net, k, optimizer, m); j < n; j++)
            if (!nmz__tensor_stored(m[j])) need = nmz__add_sat(need, nmz__mul_sat((size_t)m[j]->size, sizeof(float)));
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

/* ------------------------------------------------------------ the views' passes
 * A view's passes (nmz__pass) planned together: every buffer at the largest any pass gives it, where it lives (a
 * device's net computes some layers on the host, and every layer a trace shows of a decoder's parts); the trace's
 * events as the layers report them, replayed in the pass's order through a recorder's filter (the host copies a
 * device's tensors get when an event shows them, the values the recorder copies); the update's terms computed
 * aside; the gradients and the optimizer's state; each pass's own extras. A recorder lives for its pass. */

/* an event's order: the forward's by layer (each layer's as reported), the loss, the backward's by layer from the
 * last (the loss's gradient first), the updates */
static int event_group(const plan_event *e) {
    if (e->phase == NMZ_TRACE_UPDATE) return 3;
    if (e->phase == NMZ_TRACE_LOSS) return 1;
    return e->backward ? 2 : 0;
}

static int event_cmp(const void *a, const void *b) {
    const plan_event *x = a, *y = b;
    int gx = event_group(x), gy = event_group(y);
    if (gx != gy) return gx < gy ? -1 : 1;
    if (gx == 0 && x->layer != y->layer) return x->layer < y->layer ? -1 : 1; /* (the input's normalization first) */
    if (gx == 2 && x->layer != y->layer) /* (the loss's gradient first) */
        return (x->layer < 0 ? INT_MAX : x->layer) > (y->layer < 0 ? INT_MAX : y->layer) ? -1 : 1;
    return x->order < y->order ? -1 : x->order > y->order;
}

/* the events of a pass replayed: the host copies of what they show (on a device), and the floats a recorder keeps
 * of them (ps->record), the layers' events and the update's */
static size_t plan_replay(nmz_net *net, nmz_memory_plan *p, const nmz__pass *ps) {
    const int fused = nmz__net_fused_ce(net), last = net->n_layers - 1;
    unsigned char *state = NULL;
    size_t kept = 0;
    int64_t k;
    int i, j;
    if (ps->record && ps->keep && ps->keep_size && !(state = malloc(ps->keep_size))) {
        p->failed = 1;
        return 0;
    }
    if (state) memcpy(state, ps->keep_state, ps->keep_size); /* the filter's state as the recorder starts it */
    if (p->n_ev > 1) qsort(p->ev, (size_t)p->n_ev, sizeof *p->ev, event_cmp);
    for (i = 0; i < p->n_ev; i++) {
        const plan_event *e = &p->ev[i];
        if (fused && e->backward && e->layer == last && !strcmp(e->type, "activation"))
            continue; /* the softmax's own backward: the loss's gradient is its input's */
        for (j = 0; j < e->n; j++) plan_mirror(p, e->items[j].t, e->items[j].n); /* (each step's in the same one) */
        if (!ps->record) continue;
        for (k = 0; k < (e->steps > 0 ? e->steps : 1); k++) {
            nmz_trace_event ev;
            unsigned char keep[NMZ_TRACE_MAX_ITEMS];
            nmz__trace_rows rows;
            memset(&ev, 0, sizeof ev);
            memset(&rows, 0, sizeof rows);
            memset(keep, 1, sizeof keep);
            ev.phase = e->phase;
            ev.layer = e->layer;
            ev.time_step = e->steps > 0 ? k : -1;
            ev.layer_type = e->type;
            ev.detail = e->detail;
            ev.n_items = e->n;
            for (j = 0; j < e->n; j++) ev.items[j].name = e->items[j].name;
            if (ps->keep) {
                int r;
                memset(keep, 0, sizeof keep);
                r = ps->keep(state, &ev, keep, &rows);
                nmz__trace_rows_free(&rows);
                if (r <= 0) continue;
            }
            for (j = 0; j < e->n; j++)
                if (keep[j]) kept = nmz__add_sat(kept, e->items[j].n);
        }
    }
    free(state);
    return kept;
}

/* a traced update (an optimizer's step or its preview): each weight's event (the weight, its gradient, the
 * optimizer's terms: Adam's m, v, m-hat, v-hat and delta, SGD's two velocities), the terms computed aside at the
 * largest weight's size; the floats a recorder keeps of the events */
static size_t plan_update(nmz_net *net, nmz_memory_plan *p, const nmz__pass *ps) {
    const int adam = nmz__optimizer_uses_v(ps->optimizer), aside = adam ? 5 : 1, items = adam ? 7 : 4;
    size_t largest = 0, kept = 0;
    int k;
    for (k = 0; k < net->n_params; k++) {
        nmz_param pr = nmz__param(net->layers[net->param_refs[k].layer], net->param_refs[k].index);
        const size_t n = pr.value ? (size_t)pr.value->size : 0;
        if (n > largest) largest = n;
        plan_mirror(p, pr.value, n);
        plan_mirror(p, pr.grad, n);
        if (!adam) plan_mirror(p, &net->opt_m[k], n);
        if (ps->record)
            kept = nmz__add_sat(kept, nmz__mul_sat((size_t)items, n < ps->update_rows ? n : ps->update_rows));
    }
    p->be = nmz__traced_backend(net->be); /* a traced update: on the kernels its pass ran on */
    for (k = 0; k < aside; k++) {
        plan_add(p, &net->scratch[k], largest, -1);
        plan_mirror(p, &net->scratch[k], largest);
    }
    return kept;
}

/* bytes of the passes' targets on the device: each backward on a device uploads its targets */
static size_t pass_targets(const nmz_net *net, const nmz__pass *ps) {
    const nmz_layer *l = net->layers[net->n_layers - 1];
    const int64_t cols = l->out_rank > 0 && l->out_shape[l->out_rank - 1] > 0 ? l->out_shape[l->out_rank - 1] : 1;
    size_t out = nmz__plan_floats(ps->rows, l->out_rank, l->out_shape, ps->steps);
    if (NMZ__HOST_LOSS(net->loss)) out = nmz__mul_sat(out / (size_t)cols, (size_t)nmz__net_target_cols(net));
    return out;
}

void nmz__view_need(nmz_net *net, const nmz__pass *ps, int n, size_t *dev, size_t *host) {
    nmz_memory_plan p;
    size_t more_dev = 0, more_host = 0, kept_dev = 0, extra_dev = 0, extra_host = 0;
    int i, backward = 0, optimizer = -1, update = 0;
    *dev = *host = 0;
    if (!net || !net->n_layers || nmz_net_build(net) != NMZ_OK) return;
    nmz__net_backend(net);
    memset(&p, 0, sizeof p);
    p.dev = net->be->host_memory ? NULL : net->be;
    p.view = 1;
    for (i = 0; i < n; i++) {
        const nmz__pass *s = &ps[i];
        size_t kept, pass_dev = s->device, pass_host = s->host;
        p.carry = s->carry;
        p.traced = s->traced;
        p.n_ev = 0;
        plan_pass(net, &p, s->rows > 0 ? s->rows : 1, s->steps > 0 ? s->steps : 1, s->backward);
        plan_mirror(&p, &net->acts[0], nmz__plan_floats(s->rows, net->in_rank, net->in_shape, s->steps)); /* x */
        kept = plan_replay(net, &p, s);
        if (s->traced && s->optimizer >= 0) kept = nmz__add_sat(kept, plan_update(net, &p, s));
        if (p.dev && s->backward) pass_dev = nmz__add_sat(pass_dev, taken(p.dev, pass_targets(net, s)));
        pass_host = nmz__add_sat(pass_host, nmz__mul_sat(kept, sizeof(float)));
        if (pass_dev > extra_dev) extra_dev = pass_dev;
        if (pass_host > extra_host) extra_host = pass_host;
        backward |= s->backward;
        /* a step, or a trace's update previewed by an optimizer that reads the weights (SGD's reads the gradients
         * and the velocity only) */
        update |= s->optimizer >= 0 && (s->apply || (s->traced && s->optimizer != NMZ_OPT_SGD));
        if (s->optimizer > optimizer) optimizer = s->optimizer;
    }
    if (!p.failed) {
        plan_more(&p, &more_dev, &more_host, &kept_dev, NULL);
        if (p.dev) { /* the weights the device's ops read; an update after the passes' ops reads every weight there */
            more_dev = nmz__add_sat(more_dev, not_on_device(net, &p, backward, optimizer));
            kept_dev = nmz__add_sat(kept_dev, not_on_device(net, NULL, backward, optimizer));
            if (update && kept_dev > more_dev) more_dev = kept_dev;
        }
    }
    free(p.t);
    free(p.ev);
    free(p.ops);
    free(p.blocks[0]);
    free(p.blocks[1]);
    free((void *)p.host_w);
    if (p.failed) {
        *dev = *host = SIZE_MAX;
        return;
    }
    if (p.dev) *dev = nmz__add_sat(more_dev, extra_dev);
    *host = nmz__add_sat(nmz__add_sat(more_host, extra_host), backward ? not_stored(net, 1, optimizer) : 0);
}

static NMZ_THREAD_LOCAL size_t t_view_need[2]; /* the last view check's on this thread: host, device */

nmz_status nmz__view_check(nmz_net *net, const nmz__pass *ps, int n, const char *what) {
    size_t dev = 0, host = 0;
    nmz_status s;
    nmz__view_need(net, ps, n, &dev, &host);
    t_view_need[0] = host;
    t_view_need[1] = net && net->be && !net->be->host_memory ? dev : 0;
    if ((s = both_check(net, dev, host, what)) != NMZ_OK) return s;
    net->view_checked++;
    return NMZ_OK;
}

void nmz__view_done(nmz_net *net) {
    if (net && net->view_checked > 0) net->view_checked--;
}

void nmz__view_last_need(size_t *host, size_t *dev) {
    *host = t_view_need[0];
    *dev = t_view_need[1];
}

/* a training pass's or an evaluation's, as nmz__pass_check describes it: what the view that runs it checked
 * already covers it */
static nmz_status pass_check(nmz_net *net, int64_t rows, int64_t steps, int training, int optimizer, size_t extra,
                             const char *what) {
    nmz__pass ps;
    size_t dev = 0, host = 0;
    nmz_status s;
    if (!net->n_layers || net->view_checked) return NMZ_OK;
    if (rows < 1) rows = 1;
    if (steps < 1) steps = 1;
    if (training && !extra && net->pass_be == net->be && rows <= net->pass_rows && steps <= net->pass_steps)
        return NMZ_OK; /* a pass this size has fitted here: it holds what the pass needs */
    memset(&ps, 0, sizeof ps);
    ps.rows = rows;
    ps.steps = steps;
    ps.backward = training;
    ps.optimizer = training ? optimizer : -1;
    ps.traced = net->trace != NULL;
    ps.host = extra;
    nmz__view_need(net, &ps, 1, &dev, &host);
    if ((s = both_check(net, dev, host, what)) != NMZ_OK) return s;
    if (training) {
        net->pass_be = net->be;
        net->pass_rows = rows > net->pass_rows ? rows : net->pass_rows;
        net->pass_steps = steps > net->pass_steps ? steps : net->pass_steps;
    }
    return NMZ_OK;
}

nmz_status nmz__pass_check(nmz_net *net, int64_t rows, int64_t steps, int training, int optimizer, size_t extra) {
    return pass_check(net, rows, steps, training, optimizer, extra, pass_what(training, optimizer));
}

nmz_status nmz__moments_check(nmz_net *net, int optimizer) {
    return both_check(net, not_on_device(net, NULL, 1, optimizer), not_stored(net, 1, optimizer),
                      nmz__optimizer_uses_v(optimizer) ? "an optimizer step (the gradients and Adam's two moments of "
                                                         "every weight)"
                                                       : "an optimizer step (the gradients and SGD's velocity of every "
                                                         "weight)");
}

int64_t nmz_net_fitting_rows(nmz_net *net, int64_t rows, int64_t steps) {
    nmz__pass ps;
    size_t dev, host, room;
    int device = 0;
    if (rows < 1) return 1;
    if (!net || nmz_net_build(net) != NMZ_OK) return rows;
    nmz__net_backend(net);
    memset(&ps, 0, sizeof ps);
    ps.steps = steps > 0 ? steps : 1;
    for (; rows > 1; rows = (rows + 1) / 2) {
        ps.rows = rows;
        nmz__view_need(net, &ps, 1, &dev, &host);
        room = nmz__memory_room(&device);
        if (device && !net->be->host_memory && dev > room) continue;
        room = host_room();
        if (host <= room || (!g_limit && room == 0 && host != SIZE_MAX)) break; /* (0 without a limit: not known) */
    }
    return rows;
}

nmz_status nmz__device_entry_check(nmz_net *net, const nmz_tensor *x) {
    int64_t B = x->rank > 0 ? x->shape[0] : 1, T = nmz__net_steps(net, x);
    if (!net->n_layers || !not_on_device(net, NULL, 0, -1)) return NMZ_OK; /* its weights are there: it ran there */
    return nmz__pass_check(net, B, T, 0, -1, 0);
}

/* nmz_backend_memory_uncounted: the least a device takes beyond what the library counts (set, else
 * NMZ_GPU_UNCOUNTED_MB, else 0) */
static size_t g_uncounted;
static int g_uncounted_set;

void nmz_backend_memory_uncounted(size_t bytes) {
    g_uncounted = bytes;
    g_uncounted_set = 1;
}

static size_t uncounted_floor(void) {
    const char *e;
    if (g_uncounted_set) return g_uncounted;
    e = getenv("NMZ_GPU_UNCOUNTED_MB");
    return e && atof(e) > 0.0 ? (size_t)(atof(e) * 1048576.0) : 0;
}

/* the device lists a run keeps (rs: its shape; NULL: none), in the device's memory: the results the device keeps
 * (keep: one list, grown to the largest a run asks: a measured epoch's counts, one a mini-batch; a pass's chunks'
 * loss and count; and its count), the graphs' indices (a step's batch, a pass's EVAL_GRAPH chunks) */
static size_t run_lists(nmz_net *net, const nmz_train_opts *o, int64_t max_rows, const nmz__run_shape *rs) {
    const nmz_backend *be = net->be;
    int64_t chunk = eval_chunk(net, o->batch_size > 0 ? o->batch_size : 1, o->carry_state && nmz_net_is_sequence(net),
                           max_rows > 0 ? max_rows : 1);
    size_t n = 0, k, lists = 0;
    if (!rs || be->host_memory || chunk < 1) return 0;
    if (rs->measured) n = (size_t)rs->batches + 1;
    if (rs->evaluates && (k = ((size_t)rs->train_rows / (size_t)chunk + 2) * 2) > n) n = k;
    if (rs->validates && (k = ((size_t)rs->val_rows / (size_t)chunk + 2) * 2) > n) n = k;
    if (n && be->keep_begin) lists = nmz__add_sat(taken(be, nmz__mul_sat(n, 2)), taken(be, 1)); /* doubles, an int */
    if (be->graph_begin) { /* the graphs' indices (floats), when they record */
        lists = nmz__add_sat(lists, taken(be, (size_t)(o->batch_size > 0 ? o->batch_size : 1)));
        if (rs->evaluates || rs->validates)
            lists = nmz__add_sat(lists, taken(be, nmz__mul_sat((size_t)NMZ__EVAL_GRAPH, (size_t)chunk)));
    }
    return lists;
}

void nmz__train_parts(nmz_net *net, const nmz_train_opts *o, const nmz_dataset *ds, int64_t max_rows, int keep_best,
                      int passes, int device, const nmz__run_shape *rs, nmz_train_memory *m) {
    /* floats: the weights and a scalar (params_copy) */
    const size_t copy = nmz__add_sat((size_t)nmz_net_param_count(net), 1);
    size_t all;
    memset(m, 0, sizeof *m);
    m->device = device;
    all = nmz__train_memory(net, o->batch_size, o->seq_len, o->carry_state, ds, max_rows, passes, device, &m->tensors);
    m->workspace = all > m->tensors ? all - m->tensors : 0;
    if (device) { /* on a device the device's copies (and the weights it does not hold); the host's, of the state */
        const size_t w = not_on_device(net, NULL, 0, -1), wg = not_on_device(net, NULL, 1, -1),
                     wgo = not_on_device(net, NULL, 1, (int)o->optimizer);
        m->weights = w;
        m->gradients = wg - w;
        m->optimizer = wgo - wg;
        m->host = not_stored(net, 1, (int)o->optimizer);
    } else { /* on the host what is not stored yet */
        m->gradients = not_stored(net, 1, -1);
        m->optimizer = not_stored(net, 1, (int)o->optimizer) - m->gradients;
    }
    if (keep_best) { /* the best epoch's weights copied (more than one epoch): on the host, and on a device in its memory
                      * too (params_copy) */
        m->best = device ? taken(net->be, copy) : nmz__mul_sat(copy, sizeof(float));
        if (device) m->host = nmz__add_sat(m->host, nmz__mul_sat(copy, sizeof(float)));
    }
    m->lists = device ? run_lists(net, o, max_rows, rs) : 0;
    if (device) { /* what the device will take beyond the library's count: the most it took, or the floor set,
                   * less what it has taken now */
        nmz_device_info d;
        size_t want;
        memset(&d, 0, sizeof d);
        nmz_backend_info(&d);
        want = d.mem_uncounted_peak > uncounted_floor() ? d.mem_uncounted_peak : uncounted_floor();
        m->uncounted = want > d.mem_uncounted ? want - d.mem_uncounted : 0;
        m->free = d.mem_free;
        m->reserve = d.mem_reserve;
    }
    m->need = nmz__add_sat(nmz__add_sat(nmz__add_sat(m->weights, m->gradients), nmz__add_sat(m->optimizer, m->tensors)),
                           nmz__add_sat(nmz__add_sat(m->workspace, m->best), nmz__add_sat(m->lists, m->uncounted)));
}

size_t nmz__train_need(nmz_net *net, const nmz_train_opts *o, const nmz_dataset *ds, int64_t max_rows, int keep_best,
                       int passes, int device) {
    nmz_train_memory m;
    nmz__train_parts(net, o, ds, max_rows, keep_best, passes, device, NULL, &m);
    return m.need - m.uncounted; /* (what the library allocates: the tests compare it with its count) */
}

/* "the weights 1.2 MiB, the gradients 1.2 MiB, …": the parts that are not 0 */
static void parts_text(const nmz_train_memory *m, char *buf, size_t n) {
    const struct {
        const char *name;
        size_t v;
    } p[] = {{"the weights", m->weights},
             {"the gradients", m->gradients},
             {"the optimizer's state", m->optimizer},
             {"the activations, their gradients and the layers' buffers", m->tensors},
             {"the work space", m->workspace},
             {"the best epoch's copy", m->best},
             {"the results kept on the device", m->lists},
             {"the device's own beyond the library's count", m->uncounted}};
    size_t w = 0;
    int i;
    char a[48];
    buf[0] = '\0';
    for (i = 0; i < (int)(sizeof p / sizeof p[0]) && w < n; i++)
        if (p[i].v)
            w += (size_t)snprintf(buf + w, n - w, "%s%s %s", w ? ", " : "", p[i].name, size_text(p[i].v, a, sizeof a));
}

nmz_status nmz__train_parts_check(nmz_train_memory *m) {
    static const char what[] = "training (the gradients, the optimizer's state, and a batch's activations, their "
                               "gradients and the layers' buffers; a smaller batch needs less)";
    char parts[600], a[48], b[48], c[48], d[48];
    int device = 0;
    size_t room = nmz__memory_room(&device);
    nmz_status s;
    s = room_check_at(m->need, room, device, what, &m->available);
    if (s == NMZ_OK && device) {
        m->host_available = host_room();
        s = room_check_at(m->host, m->host_available, 0, what, &m->host_available);
        if (s != NMZ_OK) return s;
    }
    if (s != NMZ_OK) { /* the message, with the parts */
        parts_text(m, parts, sizeof parts);
        if (device)
            return nmz__fail(NMZ_ERR_NOMEM, "%s needs %s of the GPU's memory; %s is available (%s free, less %s kept "
                             "free): %s", what, size_text(m->need, a, sizeof a), size_text(m->available, b, sizeof b),
                             size_text(m->free, c, sizeof c), size_text(m->reserve, d, sizeof d), parts);
        return nmz__fail(NMZ_ERR_NOMEM, "%s needs %s of memory; %s is available: %s", what,
                         size_text(m->need, a, sizeof a), size_text(m->available, b, sizeof b), parts);
    }
    return NMZ_OK;
}
