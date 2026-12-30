/* backend.c — the backend registry, selection, and the device copies of
 * tensors.
 *
 * Selection is process-wide by default: nmz_backend_select picks the
 * backend every net computes on from then on (a net notices at its next
 * computation). A thread can also choose for itself with
 * nmz_backend_select_thread, which wins over the process-wide choice in
 * that thread only (a server's worker threads each run a job
 * on its own device). The CPU is the default, so a program that never
 * selects anything runs the reference loops. Device backends initialise
 * lazily, once, the first time they are selected or queried; until then
 * nothing of theirs runs, which is how a CUDA build works on a machine
 * without a GPU or driver. The registry and the process-wide selection are
 * guarded by one lock, so any thread may select, query or register.
 *
 * A tensor's `data` is host memory. When a device backend computes on a
 * tensor, the tensor gets a device copy (struct nmz_tensor_dev) and a note
 * of which copy is newer. Asking for a pointer in some memory moves data
 * only when that copy is out of date (nmz__acquire), and a write makes the
 * other copy stale. Host code that keeps calling the accessors never sees
 * stale data, whichever backend ran last. */
#include "internal.h"
#include "backends/cuda/reasons.h"

#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* the lock (nmz__lock / nmz__unlock) is the portability layer's, platform.c */

/* ------------------------------------------------------------- registry */

typedef struct slot {
    const nmz_backend *be;
    int state; /* 0 = not tried, 1 = usable, -1 = unavailable (why) */
    char *why; /* why it is unavailable, whole (malloc'd; NULL: none, or no memory for it) */
} slot;

/* the backends, any number (since 2.3.0; 8 before): the built-ins' slots are static, so they are always there;
 * a registered one's slot is malloc'd. Slots never move (the list holds their addresses). */
static slot g_builtin[3];
static slot *g_list0[4];
static slot **g_slots = g_list0;
static int g_n, g_cap = 4, g_builtins;
static const nmz_backend *g_current; /* NULL: the CPU */
/* the notes (nmz_device_info's note: kept texts, below; 2.3.0, whole: arrays of 256 bytes before) */
static const char *g_note = "default (the CPU unless another backend is selected)";
/* the calling thread's own choice (nmz_backend_select_thread) */
static NMZ_THREAD_LOCAL int t_selected;
static NMZ_THREAD_LOCAL const nmz_backend *t_current;
static NMZ_THREAD_LOCAL const char *t_note = "";
/* which CPU kernels "the CPU" means: process-wide, this thread's (-1: the process's), and a
 * count of reference-only sections (tracing, gradcheck) on this thread */
static int g_cpu_kernels = NMZ_CPU_REFERENCE;
static NMZ_THREAD_LOCAL int t_cpu_kernels = -1;
static NMZ_THREAD_LOCAL int t_reference_only;

/* ------------------------------------------------------------- kept texts
 * nmz_device_info's texts (2.3.0): each kept once, unchanged, to the end of the program, so that an info can be kept
 * and copied by value; the texts are few (the backends' names, the devices', the notes, the reasons). */
typedef struct kept_text {
    struct kept_text *next;
    char text[]; /* (a flexible member: the text's own length) */
} kept_text;
static kept_text *g_texts; /* nmz__lock */

/* s kept; "" for NULL, and when there is no memory for it ("(out of memory)"); the lock held */
static const char *keep_locked(const char *s) {
    kept_text *k;
    size_t n;
    if (!s || !*s) return "";
    for (k = g_texts; k; k = k->next)
        if (k->text == s || !strcmp(k->text, s)) return k->text;
    n = strlen(s);
    if (n > SIZE_MAX - sizeof *k - 1 || !(k = malloc(sizeof *k + n + 1))) return "(out of memory)";
    memcpy(k->text, s, n + 1);
    k->next = g_texts;
    g_texts = k;
    return k->text;
}

/* the same, without the lock held */
static const char *keep_text(const char *s) {
    const char *k;
    nmz__lock();
    k = keep_locked(s);
    nmz__unlock();
    return k;
}

/* an info's texts, before its backend fills them */
static void info_empty(nmz_device_info *out) {
    memset(out, 0, sizeof *out);
    out->backend = out->device = out->note = out->gpu_driver = out->cudnn = out->cudnn_reason = "";
}

/* an info's texts kept (they may be its backend's, which need last only until its info returns); the lock held */
static void info_keep(nmz_device_info *out) {
    out->backend = keep_locked(out->backend);
    out->device = keep_locked(out->device);
    out->note = keep_locked(out->note);
    out->gpu_driver = keep_locked(out->gpu_driver);
    out->cudnn = keep_locked(out->cudnn);
    out->cudnn_reason = keep_locked(out->cudnn_reason);
}

/* the table "the CPU" runs on this thread */
static const nmz_backend *cpu_table(void) {
    int k = t_cpu_kernels >= 0 ? t_cpu_kernels : g_cpu_kernels;
    return k == NMZ_CPU_FAST && !t_reference_only ? &nmz__cpu_fast_backend : &nmz__cpu_backend;
}

const char *nmz_cpu_kernels_name(nmz_cpu_kernels k) { return k == NMZ_CPU_FAST ? "fast" : "reference"; }

nmz_status nmz_cpu_kernels_parse(const char *s, nmz_cpu_kernels *out) {
    if (!s || !out) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    if (!strcmp(s, "fast")) *out = NMZ_CPU_FAST;
    else if (!strcmp(s, "reference")) *out = NMZ_CPU_REFERENCE;
    else return nmz__fail(NMZ_ERR_ARG, "cpu_kernels is fast or reference, not '%s'", s);
    return NMZ_OK;
}

nmz_status nmz_cpu_kernels_set(nmz_cpu_kernels k) {
    if (k != NMZ_CPU_FAST && k != NMZ_CPU_REFERENCE) return nmz__fail(NMZ_ERR_ARG, "unknown CPU kernels %d", (int)k);
    nmz__lock();
    g_cpu_kernels = k;
    nmz__unlock();
    return NMZ_OK;
}

nmz_status nmz_cpu_kernels_set_thread(int k) {
    if (k != -1 && k != NMZ_CPU_FAST && k != NMZ_CPU_REFERENCE) return nmz__fail(NMZ_ERR_ARG, "unknown CPU kernels %d", k);
    t_cpu_kernels = k;
    return NMZ_OK;
}

nmz_cpu_kernels nmz_cpu_kernels_get(void) {
    return t_reference_only ? NMZ_CPU_REFERENCE : (nmz_cpu_kernels)(t_cpu_kernels >= 0 ? t_cpu_kernels : g_cpu_kernels);
}

void nmz__reference_begin(void) { t_reference_only++; }
void nmz__reference_end(void) {
    if (t_reference_only > 0) t_reference_only--;
}

/* the GPU driver: process-wide and this thread's (-1: the process's); a device backend asks
 * nmz__gpu_driver() per call. Tracing and gradient checks do not change it: they check the GPU's own code */
static int g_gpu_driver = NMZ_GPU_NATIVE;
static NMZ_THREAD_LOCAL int t_gpu_driver = -1;
static char *g_cudnn_path; /* nmz_cudnn_path_set's (malloc'd, any length; NULL: none) */

const char *nmz_gpu_driver_name(nmz_gpu_driver d) { return d == NMZ_GPU_CUDNN ? "cudnn" : "native"; }

nmz_status nmz_gpu_driver_parse(const char *s, nmz_gpu_driver *out) {
    if (!s || !out) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    if (!strcmp(s, "native")) *out = NMZ_GPU_NATIVE;
    else if (!strcmp(s, "cudnn")) *out = NMZ_GPU_CUDNN;
    else return nmz__fail(NMZ_ERR_ARG, "gpu_driver is native or cudnn, not '%s'", s);
    return NMZ_OK;
}

nmz_status nmz_gpu_driver_set(nmz_gpu_driver d) {
    if (d != NMZ_GPU_NATIVE && d != NMZ_GPU_CUDNN) return nmz__fail(NMZ_ERR_ARG, "unknown GPU driver %d", (int)d);
    nmz__lock();
    g_gpu_driver = d;
    nmz__unlock();
    return NMZ_OK;
}

nmz_status nmz_gpu_driver_set_thread(int d) {
    if (d != -1 && d != NMZ_GPU_NATIVE && d != NMZ_GPU_CUDNN) return nmz__fail(NMZ_ERR_ARG, "unknown GPU driver %d", d);
    t_gpu_driver = d;
    return NMZ_OK;
}

nmz_gpu_driver nmz_gpu_driver_get(void) { return (nmz_gpu_driver)(t_gpu_driver >= 0 ? t_gpu_driver : g_gpu_driver); }

int nmz__gpu_driver(void) { return (int)nmz_gpu_driver_get(); }

/* graphs of a training step: -1 = not decided yet (NMZ_CUDA_GRAPHS, else on) */
static int g_graphs = -1;

nmz_status nmz_cuda_graphs_set(int on) {
    g_graphs = on ? 1 : 0;
    return NMZ_OK;
}

int nmz_cuda_graphs_get(void) {
    if (g_graphs < 0) {
        const char *e = getenv("NMZ_CUDA_GRAPHS");
        g_graphs = e && e[0] == '0' ? 0 : 1;
    }
    return g_graphs;
}

/* set once before cuDNN's first use (it is loaded once per process). Not under the registry's lock: the
 * device's info, which may load cuDNN, is asked for with that lock held */
nmz_status nmz_cudnn_path_set(const char *dir) {
    char *p = dir && *dir ? nmz__strdup(dir) : NULL;
    if (dir && *dir && !p) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    free(g_cudnn_path);
    g_cudnn_path = p;
    return NMZ_OK;
}

/* the directory to load cuDNN from: nmz_cudnn_path_set's, else NMZ_CUDNN_PATH, else "" (the system's search), into
 * buf (n bytes; NULL, 0: none): its whole length, which the CUDA module asks for first (any length) */
size_t nmz__cudnn_path(char *buf, size_t n) {
    char *e = g_cudnn_path ? NULL : nmz__env_dup("NMZ_CUDNN_PATH");
    const char *d = g_cudnn_path ? g_cudnn_path : e ? e : "";
    size_t k = strlen(d);
    if (buf && n) snprintf(buf, n, "%s", d);
    free(e);
    return k;
}

/* everything below that touches g_* runs with the lock held */
/* sl: the slot's storage (a built-in's), or NULL for a malloc'd one */
static nmz_status add_slot(const nmz_backend *be, slot *sl) {
    int i;
    for (i = 0; i < g_n; i++)
        if (g_slots[i]->be == be || strcmp(g_slots[i]->be->name, be->name) == 0) return NMZ_OK;
    if (g_n == g_cap) {
        slot **q = g_cap <= INT_MAX / 2 ? malloc((size_t)g_cap * 2 * sizeof *q) : NULL;
        if (!q) return nmz__fail(NMZ_ERR_NOMEM, "out of memory (a backend's place)");
        memcpy(q, g_slots, (size_t)g_n * sizeof *q);
        if (g_slots != g_list0) free(g_slots);
        g_slots = q;
        g_cap *= 2;
    }
    if (!sl && !(sl = calloc(1, sizeof *sl))) return nmz__fail(NMZ_ERR_NOMEM, "out of memory (a backend's place)");
    sl->be = be;
    sl->state = be->host_memory ? 1 : 0;
    sl->why = NULL;
    g_slots[g_n++] = sl;
    return NMZ_OK;
}

/* a slot's reason ("" when none was kept: no memory for it) */
static const char *why_of(const slot *sl) { return sl->why ? sl->why : sl->state < 0 ? "(the reason: out of memory)" : ""; }

/* "cuda" until its module is loaded: only its name and ABI; usable() swaps in the module's
 * table, or keeps the reason the module could not be had */
static const nmz_backend k_cuda_unloaded = {
    .abi = NMZ_BACKEND_ABI, .name = "cuda", .summary = "an NVIDIA GPU (the CUDA module, loaded when first used)"};

static void builtins(void) {
    if (g_builtins) return;
    g_builtins = 1;
    add_slot(&nmz__cpu_backend, &g_builtin[0]); /* (static slots in the first list: these cannot fail) */
    add_slot(&k_cuda_unloaded, &g_builtin[1]);
    add_slot(&nmz__cpu_generic_backend, &g_builtin[2]);
    /* the fast CPU table is not a slot: "cpu" names the device, nmz_cpu_kernels_set its kernels */
}

static slot *find(const char *name) {
    int i;
    builtins();
    for (i = 0; i < g_n; i++)
        if (strcmp(g_slots[i]->be->name, name) == 0) return g_slots[i];
    return NULL;
}

nmz_status nmz_backend_register(const nmz_backend *be) {
    nmz_status s = NMZ_OK;
    if (!be || !be->name || be->abi != NMZ_BACKEND_ABI)
        return nmz__fail(NMZ_ERR_ARG, "backend table is NULL or built for another ABI (expected %d)", NMZ_BACKEND_ABI);
    nmz__lock();
    if (find(be->name))
        s = nmz__fail(NMZ_ERR_ARG, "a backend named '%s' is already registered", be->name);
    else
        s = add_slot(be, NULL);
    nmz__unlock();
    return s;
}

int nmz_backend_count(void) {
    int n;
    nmz__lock();
    builtins();
    n = g_n;
    nmz__unlock();
    return n;
}

const char *nmz_backend_name(int i) {
    const char *name;
    nmz__lock();
    builtins();
    name = i >= 0 && i < g_n ? g_slots[i]->be->name : NULL;
    nmz__unlock();
    return name;
}

/* Initialise once; remember the answer (a missing driver will not appear
 * later in the same process). */
static int usable(slot *sl) {
    if (sl->state == 0 && sl->be == &k_cuda_unloaded) {
        char *why = NULL;
        const nmz_backend *be = nmz__cuda_module_load(&why);
        if (!be) {
            sl->state = -1;
            sl->why = why;
        } else {
            free(why);
            sl->be = be;
        }
    }
    if (sl->state == 0) { /* (the reason: the message init gives with nmz_backend_error, whole; NMZ_BACKEND_ABI 18:
                           * before, a buffer of 1,024 bytes it wrote into) */
        nmz_status s;
        (void)nmz__fail(NMZ_OK, "%s", ""); /* (no reason yet) */
        s = sl->be->init ? sl->be->init(sl->be) : NMZ_OK;
        sl->state = s == NMZ_OK ? 1 : -1;
        if (s != NMZ_OK) sl->why = nmz__strdup(nmz_last_error()[0] ? nmz_last_error() : "initialisation failed");
    }
    return sl->state == 1;
}

const nmz_backend *nmz_backend_current(void) {
    const nmz_backend *be;
    if (t_selected) be = t_current;
    else {
        nmz__lock();
        be = g_current;
        nmz__unlock();
    }
    if (be == &nmz__cpu_fast_backend && t_reference_only) be = NULL; /* tracing, gradcheck: the reference */
    return be ? be : cpu_table();
}

/* what `name` selects (NULL = the CPU; also on an error) and the note for it, kept (2.3.0: whole; cut to 256 bytes
 * before, a reason to 180); lock held */
static nmz_status resolve(const char *name, const nmz_backend **out, const char **note) {
    slot *sl;
    *out = NULL;
    if (strcmp(name, "auto") == 0) {
        char *t = NULL;
        sl = find("cuda");
        if (!sl) {
            *note = "auto: this library was built without CUDA, using the CPU";
            return NMZ_OK;
        }
        if (usable(sl)) {
            nmz_device_info di;
            info_empty(&di);
            sl->be->info(sl->be, &di);
            *out = sl->be;
            t = nmz__aprintf("auto: CUDA device found (%s)", di.device ? di.device : "");
        } else if (nmz__cuda_cpu_package(why_of(sl))) {
            /* NVIDIA's driver, but no module: the package to download (show device adds where it was looked for) */
            char *pkg = nmz__cuda_why_cpu_package(NMZ_VERSION_STRING);
            t = pkg ? nmz__aprintf("auto: %s", pkg) : NULL;
            free(pkg);
        } else if (nmz__cuda_no_gpu_here(why_of(sl))) {
            /* no module, no driver or no device: a machine without a GPU to use, where every training prints this
             * line; the slot's note (show device) says which and how to add it */
            *note = NMZ_CUDA_NOTE_NO_GPU;
            return NMZ_OK;
        } else { /* a GPU that cannot be used (too old, an old driver, ...): surprising, so in full */
            t = nmz__aprintf("auto: no usable CUDA device (%s), using the CPU", why_of(sl));
        }
        *note = t ? keep_locked(t) : "auto (out of memory for the note)";
        free(t);
        return NMZ_OK;
    }
    sl = find(name);
    if (!sl) {
        if (strcmp(name, "cuda") == 0)
            return nmz__fail(NMZ_ERR_UNSUPPORTED, "this library was built without CUDA support (configure it with "
                                                  "-DNMZ_CUDA=ON)");
        return nmz__fail(NMZ_ERR_ARG, "unknown backend '%s' (expected auto, cpu or cuda)", name);
    }
    if (!usable(sl)) return nmz__fail(NMZ_ERR_UNSUPPORTED, "the %s backend cannot be used: %s", name, why_of(sl));
    *out = sl->be == &nmz__cpu_backend ? NULL : sl->be;
    *note = "requested";
    return NMZ_OK;
}

nmz_status nmz_backend_select(const char *name) {
    const nmz_backend *be;
    const char *note = NULL;
    nmz_status s;
    if (!name) return nmz__fail(NMZ_ERR_ARG, "backend name is NULL");
    nmz__lock();
    s = resolve(name, &be, &note);
    if (s == NMZ_OK) {
        g_current = be;
        g_note = note;
    }
    nmz__unlock();
    return s;
}

nmz_status nmz_backend_select_thread(const char *name) {
    const nmz_backend *be;
    const char *note = NULL;
    nmz_status s;
    if (!name) { /* back to the process-wide selection */
        t_selected = 0;
        t_current = NULL;
        return NMZ_OK;
    }
    nmz__lock();
    s = resolve(name, &be, &note);
    nmz__unlock();
    if (s == NMZ_OK) {
        char *t = nmz__aprintf("%s (this thread)", note);
        t_selected = 1;
        t_current = be;
        t_note = t ? keep_text(t) : note;
        free(t);
    }
    return s;
}

nmz_status nmz_backend_memory_limit(size_t bytes) {
    const nmz_backend *be = nmz_backend_current();
    if (be->host_memory || !be->memory_limit) return NMZ_OK;
    return be->memory_limit(be, bytes);
}

nmz_status nmz_backend_memory_reserve(size_t bytes) {
    const nmz_backend *be = nmz_backend_current();
    if (be->host_memory || !be->memory_reserve) return NMZ_OK;
    return be->memory_reserve(be, bytes);
}

nmz_status nmz_backend_release_idle(const char *name, size_t *freed, size_t *held) {
    slot *sl;
    const nmz_backend *be = NULL;
    if (freed) *freed = 0;
    if (held) *held = 0;
    if (!name) return nmz__fail(NMZ_ERR_ARG, "name is NULL");
    nmz__lock();
    sl = find(name);
    if (sl && sl->state == 1) be = sl->be; /* never started: nothing to give back */
    nmz__unlock();
    if (!sl) return nmz__fail(NMZ_ERR_ARG, "no backend named '%s'", name);
    if (!be || be->host_memory || !be->trim) return NMZ_OK;
    return be->trim(be, freed, held);
}

void nmz_backend_thread_release(int give_back) {
    const nmz_backend *be = nmz_backend_current();
    if (!be->host_memory && be->thread_release) be->thread_release(be, give_back);
}

nmz_status nmz_backend_sync(void) {
    const nmz_backend *be = nmz_backend_current();
    return be->sync ? be->sync(be) : NMZ_OK;
}

/* lock held */
static void fill_info(slot *sl, nmz_device_info *out) {
    info_empty(out);
    out->backend = sl->be->name;
    if (sl->be->info) sl->be->info(sl->be, out);
    out->backend = sl->be->name; /* (the registry's name, whatever info said) */
}

nmz_status nmz_backend_info(nmz_device_info *out) {
    const nmz_backend *be = nmz_backend_current();
    slot *sl;
    if (!out) return nmz__fail(NMZ_ERR_ARG, "out is NULL");
    nmz__lock();
    sl = find(be->name);
    fill_info(sl, out);
    out->note = t_selected ? t_note : g_note;
    info_keep(out);
    nmz__unlock();
    return NMZ_OK;
}

nmz_status nmz_backend_query(const char *name, nmz_device_info *out) {
    const nmz_backend *cur = nmz_backend_current();
    nmz_status s = NMZ_OK;
    slot *sl;
    if (!name || !out) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    nmz__lock();
    sl = find(name);
    if (!sl) {
        info_empty(out);
        out->backend = name; /* (2.3.0: whole, as the note; cut to 16 and 256 bytes before) */
        out->note = strcmp(name, "cuda") == 0 ? "not built in (configure with -DNMZ_CUDA=ON)" : "unknown backend";
        s = nmz__fail(NMZ_ERR_UNSUPPORTED, "backend '%s': %s", name, out->note);
    } else if (!usable(sl)) {
        info_empty(out);
        out->backend = sl->be->name;
        out->note = why_of(sl);
        s = nmz__fail(NMZ_ERR_UNSUPPORTED, "the %s backend cannot be used: %s", name, why_of(sl));
    } else {
        fill_info(sl, out);
        out->note = cur == sl->be ? (t_selected ? t_note : g_note) : "available";
    }
    info_keep(out);
    nmz__unlock();
    return s;
}

/* --------------------------------------------------------- device copies */

static void download_now(nmz_tensor *t) {
    struct nmz_tensor_dev *d = t->dev;
    if (d->where == NMZ__DEVICE && t->size && d->ptr) {
        /* (on failure the message is set) */
        if (d->be->download(d->be, t->data, d->ptr, (size_t)t->size * sizeof(float)) != NMZ_OK) return;
        d->where = NMZ__BOTH;
    }
}

float *nmz__acquire(const nmz_backend *be, nmz_tensor *t, unsigned mode) {
    struct nmz_tensor_dev *d;
    if (!t) return NULL;
    d = t->dev;
    if (be->host_memory) {
        if (!d) return t->data;
        if (mode != NMZ_WRITE) download_now(t);
        if (mode != NMZ_READ) d->where = NMZ__HOST;
        return t->data;
    }
    if (d && d->be != be) { /* computed on another device before: via the host */
        nmz__tensor_to_host(t);
        d = NULL;
    }
    if (!d) {
        d = calloc(1, sizeof *d);
        if (!d) {
            nmz__fail(NMZ_ERR_NOMEM, "out of memory");
            return NULL;
        }
        d->be = be;
        d->where = NMZ__HOST;
        t->dev = d;
    }
    if (!d->ptr || (size_t)t->size > d->cap) {
        size_t n = t->size ? (size_t)t->size : 1;
        float *p;
        if (d->ptr) {
            if (!d->borrowed) nmz__dev_release(be, d->ptr, d->cap * sizeof(float));
            d->ptr = NULL;
            d->cap = 0;
        }
        p = nmz__dev_alloc(be, n * sizeof(float));
        if (!p) return NULL; /* the backend said why */
        d->ptr = p;
        d->cap = n;
        if (d->where == NMZ__BOTH) d->where = NMZ__HOST; /* the new memory holds nothing yet */
    }
    if (mode != NMZ_WRITE && d->where == NMZ__HOST && t->size) {
        if (be->upload(be, d->ptr, t->data, (size_t)t->size * sizeof(float)) != NMZ_OK) return NULL;
        d->where = NMZ__BOTH;
    }
    if (mode != NMZ_READ) d->where = NMZ__DEVICE;
    return d->ptr;
}

/* device memory per thread: what the tensors and the resident data allocated by this thread hold
 * now (as the device gives it: be->allocated), and at most since nmz_backend_thread_peak_reset; a server's job
 * reports its own peak while other jobs run. The backends' own per-thread workspaces (a cuBLAS or cuDNN scratch)
 * are not counted here. */
static NMZ_THREAD_LOCAL size_t tl_dev_used, tl_dev_peak;

static size_t dev_taken(const nmz_backend *be, size_t bytes) { return be->allocated ? be->allocated(be, bytes) : bytes; }

void *nmz__dev_alloc(const nmz_backend *be, size_t bytes) {
    void *p = be->alloc(be, bytes);
    if (p) {
        tl_dev_used += dev_taken(be, bytes);
        if (tl_dev_used > tl_dev_peak) tl_dev_peak = tl_dev_used;
    }
    return p;
}

void nmz__dev_release(const nmz_backend *be, void *p, size_t bytes) {
    be->release(be, p);
    bytes = dev_taken(be, bytes);
    tl_dev_used = tl_dev_used > bytes ? tl_dev_used - bytes : 0; /* (memory another thread allocated: not below 0) */
}

void nmz_backend_thread_peak_reset(void) { tl_dev_peak = tl_dev_used; }

size_t nmz_backend_thread_peak(void) { return tl_dev_peak; }

size_t nmz_backend_thread_used(void) { return tl_dev_used; }

float *nmz_tensor_ptr(const nmz_backend *be, nmz_tensor *t, unsigned mode) {
    if (!be || !t) return NULL;
    if (mode == NMZ_READ) return (float *)nmz__r(be, t);
    return mode == NMZ_WRITE ? nmz__w(be, t) : nmz__u(be, t);
}

void nmz__tensor_to_host(nmz_tensor *t) { nmz__tensor_drop_device(t, 1); }

nmz_status nmz__tensor_set(nmz_tensor *t, int64_t i, float v) {
    struct nmz_tensor_dev *d;
    if (!t || i < 0 || i >= t->size) return nmz__fail(NMZ_ERR_ARG, "tensor index out of range");
    d = t->dev;
    if (d && d->where == NMZ__BOTH && d->ptr) { /* both copies current: change one number in each */
        nmz_status s;
        t->data[i] = v;
        if ((s = d->be->upload(d->be, d->ptr + i, &t->data[i], sizeof(float))) != NMZ_OK) return s;
        return NMZ_OK;
    }
    nmz__hu(t)[i] = v;
    return NMZ_OK;
}

nmz_status nmz__zero_on(const nmz_backend *be, nmz_tensor *t) {
    float *p;
    if (!t) return NMZ_OK;
    if (be->host_memory && !t->dev) {
        nmz_tensor_zero(t);
        return NMZ_OK;
    }
    if (!t->size) return NMZ_OK;
    if (!(p = nmz__w(be, t))) return nmz__op_failed();
    return be->fill(be, (size_t)t->size, 0.0f, p);
}

void nmz__tensor_drop_device(nmz_tensor *t, int keep) {
    struct nmz_tensor_dev *d;
    if (!t || !(d = t->dev)) return;
    if (d->borrowed) { /* a workspace: dead contents, and not its memory */
        free(d);
        t->dev = NULL;
        return;
    }
    if (keep) download_now(t);
    if (d->ptr) nmz__dev_release(d->be, d->ptr, d->cap * sizeof(float));
    free(d);
    t->dev = NULL;
}

nmz_status nmz__transient(const nmz_ctx *ctx, nmz_tensor *t, int rank, const int64_t *shape, int ws_slot) {
    const nmz_backend *be = ctx->backend;
    struct nmz_tensor_dev *d = t->dev;
    float *p;
    nmz_status s;
    if (be->host_memory || !be->workspace || NMZ_TRACING(ctx) || ws_slot < 0 || ws_slot >= NMZ_WORKSPACE_SLOTS) {
        if (d && d->borrowed) nmz__tensor_drop_device(t, 0); /* back to memory of its own */
        return nmz_tensor_reshape(t, rank, shape);
    }
    if (d && !d->borrowed) nmz__tensor_drop_device(t, 0); /* its own device memory goes */
    if ((s = nmz_tensor_reshape(t, rank, shape)) != NMZ_OK) return s;
    if (!(p = be->workspace(be, ws_slot, t->size ? (size_t)t->size : 1))) return nmz__op_failed();
    if (!(d = t->dev)) {
        if (!(d = calloc(1, sizeof *d))) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        d->borrowed = 1;
        t->dev = d;
    }
    d->be = be;
    d->ptr = p;
    d->cap = t->size ? (size_t)t->size : 1;
    d->where = NMZ__DEVICE; /* the host copy is stale; the layer writes the device one first */
    return NMZ_OK;
}
