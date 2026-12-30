/* test_gpu_memory.c — what a training run needs on a GPU, worked out and checked before it starts (since 2.3.0;
 * nmz_net_train_check, the check nmz_net_train_parts makes first), without a GPU: a fake device registered
 * through the public API, the CPU's ops with its data in separate "device" memory, which reports its free
 * memory, its reserve and the memory it lost beyond the library's count as the CUDA backend does, and keeps
 * results in its memory (keep_begin, keep, keep_end) as the CUDA backend does.
 *
 *   - the parts add up to the need, which is never less than what the library allocates on the device and
 *     within 6% of it, for a run of one epoch measured as it trains and one of three epochs with the best
 *     epoch's copy, both with a validation set, with the results it keeps; with room to spare the data sets go
 *     there as well (not part of the need: they go only where they leave it free). (Not to the byte: the fake
 *     computes with the CPU's kernels, whose work space is the host's, which the plan puts on the device as a
 *     GPU's; and data left on the host keeps no results on the device. The GPU's test compares a real
 *     device's peak.);
 *   - the room is the free memory less the reserve;
 *   - a run that does not fit is refused before anything is allocated, saying what it needs, what is free and
 *     the parts; one that fits to the byte runs;
 *   - what the device takes beyond the library's count: the most it took (or the floor set, when larger), less
 *     what it has taken now;
 *   - on the CPU the same check, of the host's memory. */
#include "test.h"
#include "neuromz_backend.h"
#include "internal.h"

#include <stdlib.h>
#include <string.h>

/* ----------------------------------------------------------- the fake GPU */

static nmz_backend g_gpu;
static size_t g_used, g_peak;                         /* bytes the library holds on it */
static size_t g_free, g_reserve, g_unc, g_unc_peak;   /* what its info reports (free: less what it holds) */
static double *g_kept;                                /* keep's list, room for g_kept_cap, g_n_kept in it */
static size_t g_kept_cap, g_n_kept;
static int *g_kcount;

static void *gpu_alloc(const nmz_backend *be, size_t bytes) {
    size_t *p;
    (void)be;
    if (!bytes) bytes = 4;
    p = malloc(bytes + sizeof(size_t) * 2);
    if (!p) return NULL;
    p[0] = bytes;
    g_used += bytes;
    if (g_used > g_peak) g_peak = g_used;
    memset(p + 2, 0xff, bytes);
    return p + 2;
}

static void gpu_release(const nmz_backend *be, void *q) {
    size_t *p = (size_t *)q - 2;
    (void)be;
    g_used -= p[0];
    free(p);
}

static nmz_status gpu_move(const nmz_backend *be, void *dst, const void *src, size_t bytes) {
    (void)be;
    memcpy(dst, src, bytes);
    return NMZ_OK;
}

static void gpu_info(const nmz_backend *be, nmz_device_info *out) {
    (void)be;
    snprintf(out->device, sizeof out->device, "fake GPU");
    out->mem_total = (size_t)8 << 30;
    out->mem_free = g_free > g_used ? g_free - g_used : 0;
    out->mem_used = g_used;
    out->mem_peak = g_peak;
    out->mem_reserve = g_reserve;
    out->mem_uncounted = g_unc;
    out->mem_uncounted_peak = g_unc_peak;
}

/* the results kept in the device's memory, as the CUDA backend keeps them (a list that grows to the largest asked,
 * and its count); here a scalar reaches dst at once, and keep copies it */
static nmz_status gpu_keep_begin(const nmz_backend *be, size_t n) {
    if (n < 1) n = 1;
    if (n > g_kept_cap) {
        if (g_kept) gpu_release(be, g_kept);
        g_kept_cap = 0;
        if (!(g_kept = (double *)gpu_alloc(be, n * sizeof(double)))) return NMZ_ERR_NOMEM;
        g_kept_cap = n;
    }
    if (!g_kcount && !(g_kcount = (int *)gpu_alloc(be, sizeof(int)))) return NMZ_ERR_NOMEM;
    g_n_kept = 0;
    return NMZ_OK;
}

static nmz_status gpu_keep(const nmz_backend *be, double *dst) {
    (void)be;
    if (g_n_kept >= g_kept_cap) return nmz_backend_error(NMZ_ERR_STATE, "fake GPU: the kept list is full");
    g_kept[g_n_kept++] = *dst;
    return NMZ_OK;
}

static nmz_status gpu_keep_end(const nmz_backend *be, double *out, size_t n) {
    (void)be;
    if (n > g_n_kept) return nmz_backend_error(NMZ_ERR_STATE, "fake GPU: keep_end of %zu, %zu kept", n, g_n_kept);
    memcpy(out, g_kept, n * sizeof *out);
    return NMZ_OK;
}

static void kept_free(void) {
    if (g_kept) gpu_release(&g_gpu, g_kept);
    if (g_kcount) gpu_release(&g_gpu, g_kcount);
    g_kept = NULL;
    g_kcount = NULL;
    g_kept_cap = g_n_kept = 0;
}

static int use_gpu(void) {
    static int registered = 0;
    if (!registered) {
        if (nmz_backend_select("cpu-generic") != NMZ_OK) return 0;
        g_gpu = *nmz_backend_current();
        g_gpu.name = "fake-gpu";
        g_gpu.summary = "test";
        g_gpu.host_memory = 0;
        g_gpu.alloc = gpu_alloc;
        g_gpu.release = gpu_release;
        g_gpu.upload = gpu_move;
        g_gpu.download = gpu_move;
        g_gpu.info = gpu_info;
        g_gpu.keep_begin = gpu_keep_begin;
        g_gpu.keep = gpu_keep;
        g_gpu.keep_end = gpu_keep_end;
        if (nmz_backend_register(&g_gpu) != NMZ_OK) return 0;
        registered = 1;
    }
    return nmz_backend_select("fake-gpu") == NMZ_OK;
}

static void use_cpu(void) {
    kept_free();
    nmz_backend_select("cpu");
}

/* ------------------------------------------------------------- the data */

/* three classes of four inputs (class = the largest of x0 + x1, x2, x3), one-hot targets */
static nmz_dataset *class_data(int n, unsigned seed) {
    nmz_dataset *d = NULL;
    float *x = malloc((size_t)n * 4 * sizeof *x), *y = calloc((size_t)n * 3, sizeof *y);
    nmz_rng r;
    int i, k;
    if (!x || !y) {
        free(x);
        free(y);
        return NULL;
    }
    nmz_rng_seed(&r, seed, 1);
    for (i = 0; i < n; i++) {
        float s[3];
        int c = 0;
        for (k = 0; k < 4; k++) x[i * 4 + k] = (float)nmz_rng_uniform(&r);
        s[0] = x[i * 4] + x[i * 4 + 1];
        s[1] = x[i * 4 + 2];
        s[2] = x[i * 4 + 3];
        for (k = 1; k < 3; k++)
            if (s[k] > s[c]) c = k;
        y[i * 3 + c] = 1.0f;
    }
    if (nmz_dataset_create(&d, n, 4, 3, x, y) != NMZ_OK) d = NULL;
    free(x);
    free(y);
    return d;
}

static nmz_net *class_net(int hidden) {
    nmz_net *net = NULL;
    const int64_t in = 4;
    if (nmz_net_create(&net, 1, &in, 7) != NMZ_OK) return NULL;
    if (nmz_net_add_dense(net, hidden, NMZ_ACT_RELU, NMZ_INIT_HE) != NMZ_OK ||
        nmz_net_add_dense(net, 3, NMZ_ACT_SOFTMAX, NMZ_INIT_XAVIER) != NMZ_OK ||
        nmz_net_set_loss(net, NMZ_LOSS_CROSS_ENTROPY) != NMZ_OK || nmz_net_build(net) != NMZ_OK) {
        nmz_net_free(net);
        return NULL;
    }
    return net;
}

static nmz_train_opts class_opts(int epochs) {
    nmz_train_opts o = nmz_train_defaults();
    o.max_epochs = epochs;
    o.batch_size = 16;
    o.learning_rate = 0.05f;
    o.optimizer = NMZ_OPT_ADAM;
    o.patience = 0;
    o.target_loss = 0.0f;
    return o;
}

static size_t sum_parts(const nmz_train_memory *m) {
    return m->weights + m->gradients + m->optimizer + m->tensors + m->workspace + m->best + m->lists + m->uncounted;
}

/* ------------------------------------------------------------- the tests */

/* the parts add up; the need is never less than what the run allocates on the device (its peak beyond what it
 * held before) and within 6% of it, the results it keeps counted (one epoch measured as it trains: a count a
 * mini-batch; three epochs: the passes' chunks, and the best epoch's copy) */
static void test_need_is_what_it_allocates(void) {
    int epochs;
    for (epochs = 1; epochs <= 3; epochs += 2) {
        nmz_dataset *train = class_data(200, 3), *val = class_data(48, 4);
        nmz_net *net = class_net(64), *net2 = class_net(64);
        nmz_train_opts o = class_opts(epochs);
        nmz_train_memory m;
        nmz_train_result r;
        size_t before, data = (200 + 48) * ((4 + 3) * sizeof(float) + sizeof(int64_t)); /* inputs, targets, order */
        CHECK(train && val && net && net2);
        if (!train || !val || !net || !net2 || !use_gpu()) {
            CHECK_MSG(0, "the fake GPU");
            goto next;
        }
        g_free = (size_t)4 << 30;
        g_reserve = (size_t)64 << 20;
        g_unc = g_unc_peak = 0;
        CHECK_OK(nmz_net_train_check(net, (const nmz_dataset *const *)&train, 1, val, &o, &m));
        CHECK_MSG(m.device == 1 && m.need == sum_parts(&m), "%d epoch(s): device %d, need %zu, the parts %zu", epochs,
                  m.device, m.need, sum_parts(&m));
        CHECK_MSG(m.weights > 0 && m.gradients == m.weights && m.optimizer == 2 * m.weights && m.tensors > 0,
                  "weights %zu, gradients %zu, Adam's state %zu, tensors %zu", m.weights, m.gradients, m.optimizer,
                  m.tensors);
        CHECK_MSG(m.lists > 0 && m.uncounted == 0, "lists %zu, uncounted %zu", m.lists, m.uncounted);
        CHECK_MSG(m.copy_best == (epochs > 1) && (m.best > 0) == (epochs > 1) && m.measured == (epochs == 1),
                  "%d epoch(s): copy %d (%zu bytes), measured %d", epochs, m.copy_best, m.best, m.measured);
        CHECK_MSG(m.free == g_free - g_used && m.reserve == g_reserve && m.available == m.free - g_reserve,
                  "free %zu, reserve %zu, available %zu", m.free, m.reserve, m.available);
        kept_free();
        before = g_used;
        g_peak = g_used;
        g_free = g_used + m.need + g_reserve; /* to the byte: the data sets stay on the host */
        CHECK_OK(nmz_net_train_val(net, train, val, &o, &r));
        CHECK_MSG(g_peak - before <= m.need && m.need - (g_peak - before) <= m.need * 6 / 100,
                  "%d epoch(s), no room to spare: the run held %zu bytes more at most, the need is %zu", epochs,
                  g_peak - before, m.need);
        kept_free();
        g_free = (size_t)4 << 30;
        before = g_used;
        g_peak = g_used;
        CHECK_OK(nmz_net_train_val(net2, train, val, &o, &r));
        CHECK_MSG(g_peak - before <= m.need + data && m.need + data - (g_peak - before) <= m.need * 6 / 100,
                  "%d epoch(s), room to spare: the run held %zu bytes more at most, the need %zu and the data sets %zu",
                  epochs, g_peak - before, m.need, data);
    next:
        use_cpu();
        nmz_net_free(net);
        nmz_net_free(net2);
        nmz_dataset_free(train);
        nmz_dataset_free(val);
    }
}

/* refused before anything is allocated when the need is more than the free memory less the reserve, saying what
 * it needs, what is free and the parts; at the byte it fits, and runs */
static void test_refused_before_it_starts(void) {
    nmz_dataset *train = class_data(200, 3), *val = class_data(48, 4);
    nmz_net *net = class_net(64);
    nmz_train_opts o = class_opts(1);
    nmz_train_memory m, m2;
    nmz_train_result r;
    size_t before;
    const char *e;
    CHECK(train && val && net);
    if (!train || !val || !net || !use_gpu()) goto done;
    g_free = (size_t)4 << 30;
    g_reserve = (size_t)64 << 20;
    g_unc = g_unc_peak = 0;
    CHECK_OK(nmz_net_train_check(net, (const nmz_dataset *const *)&train, 1, val, &o, &m));
    g_free = g_used + m.need + g_reserve - 1;
    CHECK_STATUS(nmz_net_train_check(net, (const nmz_dataset *const *)&train, 1, val, &o, &m2), NMZ_ERR_NOMEM);
    e = nmz_last_error();
    CHECK_MSG(strstr(e, "of the GPU's memory; ") && strstr(e, "is available (") && strstr(e, "kept free") &&
                  strstr(e, "the gradients ") && strstr(e, "the optimizer's state "),
              "the message: %s", e);
    CHECK_MSG(m2.need == m.need && m2.available == m.need - 1, "need %zu, available %zu", m2.need, m2.available);
    before = g_used;
    CHECK_STATUS(nmz_net_train_val(net, train, val, &o, &r), NMZ_ERR_NOMEM); /* the run's own check: the same */
    CHECK_MSG(strstr(nmz_last_error(), "is available (") != NULL, "the run says: %s", nmz_last_error());
    CHECK_MSG(g_used == before, "nothing allocated: %zu bytes before, %zu after", before, g_used);
    g_free = g_used + m.need + g_reserve; /* to the byte */
    CHECK_OK(nmz_net_train_check(net, (const nmz_dataset *const *)&train, 1, val, &o, &m2));
    kept_free();
    CHECK_OK(nmz_net_train_val(net, train, val, &o, &r));
done:
    use_cpu();
    nmz_net_free(net);
    nmz_dataset_free(train);
    nmz_dataset_free(val);
}

/* what the device will take beyond the library's count: the most it took since it started, or the floor set
 * (nmz_backend_memory_uncounted) when larger, less what it has taken now */
static void test_uncounted(void) {
    nmz_dataset *train = class_data(200, 3);
    nmz_net *net = class_net(32);
    nmz_train_opts o = class_opts(1);
    nmz_train_memory m;
    const size_t MiB = (size_t)1 << 20;
    CHECK(train && net);
    if (!train || !net || !use_gpu()) goto done;
    g_free = (size_t)4 << 30;
    g_reserve = 0;
    g_unc_peak = 10 * MiB;
    g_unc = 4 * MiB;
    CHECK_OK(nmz_net_train_check(net, (const nmz_dataset *const *)&train, 1, NULL, &o, &m));
    CHECK_MSG(m.uncounted == 6 * MiB && m.need == sum_parts(&m), "the most taken less now: %zu", m.uncounted);
    nmz_backend_memory_uncounted(20 * MiB);
    CHECK_OK(nmz_net_train_check(net, (const nmz_dataset *const *)&train, 1, NULL, &o, &m));
    CHECK_MSG(m.uncounted == 16 * MiB, "the floor set, less now: %zu", m.uncounted);
    g_unc = 30 * MiB;
    CHECK_OK(nmz_net_train_check(net, (const nmz_dataset *const *)&train, 1, NULL, &o, &m));
    CHECK_MSG(m.uncounted == 0, "taken already: %zu", m.uncounted);
    nmz_backend_memory_uncounted(0);
    g_unc = g_unc_peak = 0;
done:
    use_cpu();
    nmz_net_free(net);
    nmz_dataset_free(train);
}

/* on the CPU the same check, of the host's memory: no device parts, refused under the library's limit */
static void test_host(void) {
    nmz_dataset *train = class_data(200, 3), *val = class_data(48, 4);
    nmz_net *net = class_net(4096);
    nmz_train_opts o = class_opts(2);
    nmz_train_memory m;
    nmz_train_result r;
    CHECK(train && val && net);
    if (!train || !val || !net) goto done;
    nmz_backend_select("cpu");
    CHECK_OK(nmz_net_train_check(net, (const nmz_dataset *const *)&train, 1, val, &o, &m));
    CHECK_MSG(m.device == 0 && m.weights == 0 && m.lists == 0 && m.uncounted == 0 && m.free == 0 && m.reserve == 0 &&
                  m.need == sum_parts(&m) && m.best > 0 && m.gradients > 0 && m.optimizer == 2 * m.gradients,
              "on the host: need %zu, gradients %zu, optimizer %zu, best %zu", m.need, m.gradients, m.optimizer,
              m.best);
    nmz_memory_limit(nmz_memory_used() + m.need - 1);
    CHECK_STATUS(nmz_net_train_check(net, (const nmz_dataset *const *)&train, 1, val, &o, &m), NMZ_ERR_NOMEM);
    CHECK_MSG(strstr(nmz_last_error(), "of memory; ") && strstr(nmz_last_error(), "the gradients "), "the message: %s",
              nmz_last_error());
    CHECK_STATUS(nmz_net_train_val(net, train, val, &o, &r), NMZ_ERR_NOMEM);
    nmz_memory_limit(0);
done:
    nmz_net_free(net);
    nmz_dataset_free(train);
    nmz_dataset_free(val);
}

/* a checkpoint inside a run of one epoch measured on the device (2.3.0): the counts kept there so far read into the
 * checkpoint, the run gone on from its file gives the loss, the accuracy and the file of the run without a stop */
typedef struct ckpt_ask {
    nmz_net *net;
    const char *path;
    int taken;
} ckpt_ask;

static int ckpt_batch(const nmz_batch_info *bi, void *user) {
    if (bi->batch == 5) nmz_train_checkpoint_request(((ckpt_ask *)user)->net);
    return 0;
}

static int ckpt_take(const nmz_checkpoint_info *ci, nmz_net *net, void *user) {
    ckpt_ask *a = (ckpt_ask *)user;
    (void)ci;
    a->taken += nmz_net_save(net, a->path) == NMZ_OK;
    return 1; /* stopped there */
}

static int same_bytes(const char *a, const char *b) {
    FILE *fa = fopen(a, "rb"), *fb = fopen(b, "rb");
    int same = fa && fb, ca, cb;
    while (same) {
        ca = fgetc(fa);
        cb = fgetc(fb);
        if (ca != cb) same = 0;
        if (ca == EOF || cb == EOF) break;
    }
    if (fa) fclose(fa);
    if (fb) fclose(fb);
    return same;
}

static void test_checkpoint_on_device(void) {
    nmz_dataset *train = class_data(200, 3);
    nmz_net *ref = class_net(32), *run = class_net(32), *back = NULL;
    nmz_train_opts o = class_opts(1);
    nmz_train_result rr, rs, rb;
    const char *pr = test_path("t_gck_ref.nmz"), *pc = test_path("t_gck_mid.nmz"), *pf = test_path("t_gck_end.nmz");
    ckpt_ask a;
    int e = 0;
    int64_t b = 0;
    CHECK(train && ref && run);
    if (!train || !ref || !run || !use_gpu()) goto done;
    g_free = (size_t)4 << 30;
    g_reserve = 0;
    g_unc = g_unc_peak = 0;
    CHECK_OK(nmz_net_train_val(ref, train, NULL, &o, &rr));
    CHECK_OK(nmz_net_save(ref, pr));
    CHECK(rr.measured_in_training == 1);
    a.net = run;
    a.path = pc;
    a.taken = 0;
    o.on_batch = ckpt_batch;
    o.on_checkpoint = ckpt_take;
    o.user = &a;
    CHECK_OK(nmz_net_train_val(run, train, NULL, &o, &rs));
    CHECK(a.taken == 1 && rs.stopped);
    CHECK_OK(nmz_net_load(&back, pc));
    CHECK(back && nmz_net_checkpoint_position(back, &e, &b) && e == 1 && b == 5);
    if (!back) goto done;
    o = class_opts(1);
    o.resume_epoch = e;
    o.resume_batch = b;
    CHECK_OK(nmz_net_train_val(back, train, NULL, &o, &rb));
    CHECK_OK(nmz_net_save(back, pf));
    CHECK_MSG(rb.loss == rr.loss && rb.accuracy == rr.accuracy && rb.measured_in_training,
              "on the device: loss %.17g against %.17g, accuracy %.17g against %.17g", rb.loss, rr.loss, rb.accuracy,
              rr.accuracy);
    CHECK_MSG(same_bytes(pr, pf), "on the device: the same file as the run without a stop");
done:
    use_cpu();
    remove(pr);
    remove(pc);
    remove(pf);
    nmz_net_free(ref);
    nmz_net_free(run);
    nmz_net_free(back);
    nmz_dataset_free(train);
}

const test_case gpu_memory_tests[] = {
    {"gpu_memory/need_is_what_it_allocates", test_need_is_what_it_allocates},
    {"gpu_memory/refused_before_it_starts", test_refused_before_it_starts},
    {"gpu_memory/uncounted", test_uncounted},
    {"gpu_memory/host", test_host},
    {"gpu_memory/checkpoint_on_device", test_checkpoint_on_device},
    {NULL, NULL}};
