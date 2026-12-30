/* test_limits.c — 2.3.0: no fixed limits. Each case goes past a cap the library used to have (kept small in
 * memory); a case that would need too much memory runs in a child process whose address space is limited and
 * expects NMZ_ERR_NOMEM. The core, the model grammar, the layers and training (test_limits_io.c: files, imports
 * and backends; test_limits_text.c: texts, tokenizers, generation and the explain views). */
#include "test.h"
#include "internal.h"

#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if !defined(_WIN32)
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

/* the address space this process uses now (bytes; 0: unknown) */
#if defined(__linux__)
static size_t address_space_now(void) {
    unsigned long pages = 0;
    FILE *f = fopen("/proc/self/statm", "r");
    if (!f) return 0;
    if (fscanf(f, "%lu", &pages) != 1) pages = 0;
    fclose(f);
    return (size_t)pages * (size_t)sysconf(_SC_PAGESIZE);
}
#endif

int test_limited(size_t extra, int (*fn)(void *), void *arg) {
#if defined(__linux__)
    pid_t pid;
    int status = 0;
    size_t now = address_space_now();
    if (TEST_SANITIZED || now == 0) return -1; /* AddressSanitizer reserves terabytes of address space */
    fflush(stdout);
    fflush(stderr);
    pid = fork();
    if (pid < 0) return -1;
    if (pid == 0) {
        struct rlimit r;
        r.rlim_cur = r.rlim_max = (rlim_t)(now + extra);
        if (setrlimit(RLIMIT_AS, &r) != 0) _exit(2);
        _exit(fn(arg) ? 0 : 1);
    }
    if (waitpid(pid, &status, 0) != pid) return -1;
    return WIFEXITED(status) && WEXITSTATUS(status) == 0;
#else
    (void)extra, (void)fn, (void)arg;
    return -1;
#endif
}

/* ------------------------------------------------------------ the error text */

/* a message longer than the old 512 bytes comes back whole, also as "WHAT: <the last error>" of itself */
static void test_long_error(void) {
    char *long_text = malloc(5001);
    const char *e;
    size_t i;
    if (!long_text) return;
    for (i = 0; i < 5000; i++) long_text[i] = (char)('a' + i % 26);
    long_text[5000] = 0;
    CHECK(nmz__fail(NMZ_ERR_ARG, "%s", long_text) == NMZ_ERR_ARG);
    e = nmz_last_error();
    CHECK(strlen(e) == 5000 && strcmp(e, long_text) == 0);
    nmz__fail(NMZ_ERR_IO, "outer: %s", nmz_last_error());
    e = nmz_last_error();
    CHECK(strlen(e) == 5007 && strncmp(e, "outer: ", 7) == 0 && strcmp(e + 7, long_text) == 0);
    free(long_text);
}


/* ------------------------------------------------------------ helpers */

/* a net of input shape in[0..rank) and the given layers, built (NULL: the error is set) */
static nmz_net *net_of(int rank, const int64_t *in, nmz_layer *const *layers, int n) {
    nmz_net *net = NULL;
    int i;
    if (nmz_net_create(&net, rank, in, 7) != NMZ_OK) {
        for (i = 0; i < n; i++) nmz_layer_free(layers[i]);
        return NULL;
    }
    for (i = 0; i < n; i++)
        if (nmz_net_add(net, layers[i]) != NMZ_OK) {
            for (i++; i < n; i++) nmz_layer_free(layers[i]);
            nmz_net_free(net);
            return NULL;
        }
    if (nmz_net_build(net) != NMZ_OK) {
        nmz_net_free(net);
        return NULL;
    }
    return net;
}

/* net_of under a memory limit of 64 MiB more than is held now: a layer whose weights are larger is refused by the
 * memory check (NMZ_ERR_NOMEM) before anything of that size is allocated */
static nmz_net *net_of_limited(int rank, const int64_t *in, nmz_layer *l) {
    nmz_net *net;
    nmz_memory_limit(nmz_memory_used() + ((size_t)64 << 20));
    net = net_of(rank, in, &l, 1);
    nmz_memory_limit(0);
    return net;
}

/* one forward pass of B samples of random values; 1 when it ran and the output is finite */
static int forward_ok(nmz_net *net, int B) {
    nmz_tensor x = NMZ_TENSOR_EMPTY;
    const nmz_tensor *y = NULL;
    int i, ok;
    int64_t shape[NMZ_MAX_RANK + 1];
    int64_t k;
    shape[0] = B;
    for (i = 0; i < net->in_rank; i++) shape[1 + i] = net->in_shape[i];
    if (nmz_tensor_init(&x, net->in_rank + 1, shape) != NMZ_OK) return 0;
    for (k = 0; k < x.size; k++) x.data[k] = (float)((k * 7 % 11) / 11.0 - 0.5);
    ok = nmz_net_forward(net, &x, &y) == NMZ_OK && y;
    for (k = 0; ok && k < y->size; k++) ok = y->data[k] == y->data[k];
    nmz_tensor_free(&x);
    return ok;
}

/* ------------------------------------------------------------ layers */

/* an embedding of 70,000 entries (2.2: 65,536 at most), dim 1 */
static void test_embedding_70000(void) {
    int64_t in = NMZ_ANY_LENGTH;
    nmz_layer *l = nmz_layer_embedding(70000, 1, NMZ_INIT_AUTO);
    nmz_net *net;
    nmz_tensor x = NMZ_TENSOR_EMPTY;
    const nmz_tensor *y = NULL;
    int64_t shape[2] = {1, 2};
    CHECK(l != NULL);
    if (!l) return;
    net = net_of(1, &in, &l, 1);
    CHECK(net != NULL);
    if (!net) return;
    CHECK_OK(nmz_tensor_init(&x, 2, shape));
    x.data[0] = 69999.0f; /* the last id */
    x.data[1] = 3.0f;
    CHECK_OK(nmz_net_forward(net, &x, &y));
    CHECK(y && y->size == 2 && y->data[0] == nmz_layer_param_value(nmz_net_layer(net, 0), 0)->data[69999]);
    CHECK(nmz_layer_embedding(NMZ_MAX_VOCAB + 1, 1, NMZ_INIT_AUTO) == NULL); /* ids are floats: 2^24 */
    nmz_tensor_free(&x);
    nmz_net_free(net);
}

/* 1,025 attention heads of head_dim 1 (2.2: 1,024 at most), and a block of them */
static void test_attention_1025_heads(void) {
    int64_t in[2] = {3, 4};
    nmz_layer *l = nmz_layer_attention(1025, 1);
    nmz_net *net;
    CHECK(l != NULL);
    if (!l) return;
    net = net_of(2, in, &l, 1);
    CHECK(net != NULL);
    if (net) {
        int heads = 0;
        int64_t hd = 0;
        nmz__attention_dims(nmz_net_layer(net, 0), &heads, &hd, NULL);
        CHECK(heads == 1025 && hd == 1);
        CHECK(forward_ok(net, 2));
        nmz_net_free(net);
    }
    l = nmz_layer_block(1025, 1, 8, NMZ_ACT_GELU, 0.0f);
    CHECK(l != NULL);
    if (l && (net = net_of(2, in, &l, 1)) != NULL) {
        CHECK(forward_ok(net, 1));
        nmz_net_free(net);
    }
    /* 3 x heads x head_dim past an int (2.2 refused it): set up; its 48 GiB of weights are refused by the memory
     * check, nothing of that size allocated */
    l = nmz_layer_attention(1 << 20, 1 << 10);
    CHECK(l != NULL);
    if (l) {
        CHECK(net_of_limited(2, in, l) == NULL);
        CHECK_MSG(strstr(nmz_last_error(), "memory") != NULL, "%s", nmz_last_error());
    }
    /* past int64_t: refused with a message, no overflow */
    l = nmz_layer_attention(INT_MAX, INT64_MAX / 2);
    CHECK(l != NULL);
    if (l) {
        CHECK(net_of_limited(2, in, l) == NULL);
        CHECK_MSG(strstr(nmz_last_error(), "too many to count") != NULL, "%s", nmz_last_error());
    }
}

/* 100,001 conv filters of 1x1 on a 1x1 image (2.2: 100,000 at most) */
static void test_conv_100001_filters(void) {
    int64_t in[3] = {1, 1, 1};
    nmz_layer *l = nmz_layer_conv2d(100001, 1, 1, 1, 0, NMZ_INIT_AUTO);
    nmz_net *net;
    CHECK(l != NULL);
    if (!l) return;
    net = net_of(3, in, &l, 1);
    CHECK(net != NULL);
    if (!net) return;
    CHECK(nmz_net_layer(net, nmz_net_layer_count(net) - 1)->out_shape[0] == 100001);
    CHECK(forward_ok(net, 1));
    nmz_net_free(net);
    /* a kernel of 1001 (2.2: 1000 at most) and padding past the old 1000 */
    l = nmz_layer_conv2d(1, 1001, 1, 1, 1001, NMZ_INIT_AUTO);
    CHECK(l != NULL);
    if (l && (net = net_of(3, in, &l, 1)) != NULL) {
        CHECK(nmz_net_layer(net, nmz_net_layer_count(net) - 1)->out_shape[1] == 1003 && nmz_net_layer(net, nmz_net_layer_count(net) - 1)->out_shape[2] == 2003);
        nmz_net_free(net);
    }
    /* padding past an int (2.2 refused it): an output map of 2^62 positions, whose columns no memory holds: refused
     * for memory, nothing of that size allocated */
    l = nmz_layer_conv2d(1, 1, 1, 1, INT_MAX / 2 + 1, NMZ_INIT_AUTO);
    CHECK(l != NULL);
    if (l) { /* built (its weights are one value; 2.3 before 5d: refused, its columns made at the build), its pass
              * refused */
        net = net_of_limited(3, in, l);
        CHECK(net != NULL);
        if (net) {
            CHECK(!forward_ok(net, 1));
            CHECK_MSG(strstr(nmz_last_error(), "too large") != NULL, "%s", nmz_last_error());
            nmz_net_free(net);
        }
    }
    /* padding past int64_t: a message, no overflow */
    l = nmz_layer_conv2d(1, 1, 1, 1, INT64_MAX / 2 + 1, NMZ_INIT_AUTO);
    CHECK(l != NULL);
    if (l) {
        CHECK(net_of_limited(3, in, l) == NULL);
        CHECK_MSG(strstr(nmz_last_error(), "too large") != NULL, "%s", nmz_last_error());
    }
}

/* lstm units past the old 100,000; its 4 gates (gru: 3) past an int, which 2.2 refused at creation, made (not set
 * up: no memory yet); past int64_t refused, when made or when set up, with no overflow */
static void test_recurrent_units(void) {
    const int64_t in[2] = {2, 3};
    nmz_layer *l = nmz_layer_lstm(100001, NMZ_INIT_AUTO, 1.0f);
    CHECK(l != NULL);
    nmz_layer_free(l);
    l = nmz_layer_lstm(INT_MAX / 4 + 1, NMZ_INIT_AUTO, 1.0f);
    CHECK(l != NULL);
    nmz_layer_free(l);
    l = nmz_layer_gru(INT_MAX / 3 + 1, NMZ_INIT_AUTO);
    CHECK(l != NULL);
    nmz_layer_free(l);
    l = nmz_layer_lstm(INT64_MAX / 4 + 1, NMZ_INIT_AUTO, 1.0f);
    if (l) CHECK(net_of_limited(2, in, l) == NULL);
    l = nmz_layer_gru(INT64_MAX / 3 + 1, NMZ_INIT_AUTO);
    if (l) CHECK(net_of_limited(2, in, l) == NULL);
    l = nmz_layer_posenc(NMZ_POS_SINUSOIDAL, 100001);
    CHECK(l != NULL);
    nmz_layer_free(l);
    l = nmz_layer_patches(4097);
    CHECK(l != NULL);
    nmz_layer_free(l);
}

/* res( ) of 70 parts (2.2: 64 at most), nested 9 deep (2.2: 8), through a file */
static void test_res_parts_depth(void) {
    int i;
    int64_t in = 3;
    nmz_layer *parts[70], *l, *back_l;
    nmz_net *net, *back = NULL;
    for (i = 0; i < 70; i++) parts[i] = nmz_layer_dense(3, NMZ_INIT_AUTO);
    l = nmz_layer_residual(70, parts);
    CHECK(l != NULL);
    if (!l) return;
    for (i = 0; i < 8; i++) { /* 9 deep */
        nmz_layer *one[1];
        one[0] = l;
        l = nmz_layer_residual(1, one);
        CHECK(l != NULL);
        if (!l) return;
    }
    net = net_of(1, &in, &l, 1);
    CHECK(net != NULL);
    if (!net) return;
    CHECK(forward_ok(net, 2));
    CHECK_OK(nmz_net_save(net, test_path("limits_res.nmz")));
    CHECK_OK(nmz_net_load(&back, test_path("limits_res.nmz")));
    if (back) {
        back_l = nmz_net_layer(back, 0);
        for (i = 0; i < 8 && back_l; i++) back_l = nmz_layer_residual_part(back_l, 0);
        CHECK(back_l && nmz_layer_residual_count(back_l) == 70);
        nmz_net_free(back);
    }
    remove(test_path("limits_res.nmz"));
    nmz_net_free(net);
    /* deeper than the C stack bound: refused when made, with a message */
    l = nmz_layer_dense(3, NMZ_INIT_AUTO);
    for (i = 0; i < 300 && l; i++) {
        nmz_layer *one[1];
        one[0] = l;
        l = nmz_layer_residual(1, one);
    }
    CHECK(l == NULL && strstr(nmz_last_error(), "deep") != NULL);
}

/* join( ) of 9 branches (2.2: 8 at most): 8 images and their text */
static void test_join_9_branches(void) {
    nmz_join_branch b[9];
    nmz_layer *ls[9][2], *j;
    nmz_net *net = NULL;
    nmz_tensor x = NMZ_TENSOR_EMPTY;
    const nmz_tensor *y = NULL;
    int64_t i;
    int64_t in = NMZ_ANY_LENGTH;
    int64_t xs[2] = {1, 8 * 4 + 3};
    for (i = 0; i < 9; i++) {
        memset(&b[i], 0, sizeof b[i]);
        if (i < 8) { /* an image 1x2x2: one square, to a width of 4 */
            b[i].rank = 3;
            b[i].shape[0] = 1;
            b[i].shape[1] = b[i].shape[2] = 2;
            ls[i][0] = nmz_layer_patches(2);
            ls[i][1] = nmz_layer_dense(4, NMZ_INIT_AUTO);
            b[i].n_layers = 2;
        } else { /* the text: ids 0..4 */
            b[i].rank = 1;
            b[i].shape[0] = NMZ_ANY_LENGTH;
            ls[i][0] = nmz_layer_embedding(5, 4, NMZ_INIT_AUTO);
            b[i].n_layers = 1;
        }
        b[i].layers = ls[i];
    }
    j = nmz_layer_join(9, b);
    CHECK_MSG(j != NULL, "%s", nmz_last_error());
    if (!j) return;
    net = net_of(1, &in, &j, 1);
    CHECK_MSG(net != NULL, "%s", nmz_last_error());
    if (!net) return;
    CHECK(nmz_layer_join_count(nmz_net_layer(net, 0)) == 9);
    CHECK_OK(nmz_tensor_init(&x, 2, xs));
    for (i = 0; i < xs[1]; i++) x.data[i] = i < 32 ? (float)(i % 5) / 5.0f : (float)(i % 5);
    CHECK_OK(nmz_net_forward(net, &x, &y));
    CHECK(y && y->rank == 3 && y->shape[1] == 8 + 3 && y->shape[2] == 4);
    nmz_tensor_free(&x);
    nmz_net_free(net);
}

/* a layer whose memory is too large for the address space: NMZ_ERR_NOMEM, not a crash */
static int conv_too_large(void *arg) {
    int64_t in[3] = {1, 1, 1};
    nmz_layer *l = nmz_layer_conv2d(200000000, 1, 1, 1, 0, NMZ_INIT_AUTO); /* 800 MB of weights */
    nmz_net *net = NULL;
    nmz_status s;
    (void)arg;
    if (!l || nmz_net_create(&net, 3, in, 1) != NMZ_OK) return 0;
    s = nmz_net_add(net, l); /* (the layer is set up as it is added) */
    if (s == NMZ_OK) s = nmz_net_build(net);
    return s == NMZ_ERR_NOMEM;
}

static void test_layer_nomem(void) {
    int r = test_limited((size_t)64 << 20, conv_too_large, NULL);
    if (r < 0) {
        printf("    (skipped: no address-space limit here)\n");
        return;
    }
    CHECK(r == 1);
}

/* ------------------------------------------------------------ the net */

/* a text model of 1,002 blocks in one line (2.2 kept 64 items: "x1002" and "out" were lost) */
static void test_text_line_1002_blocks(void) {
    static const uint32_t cps[3] = {'a', 'b', 'c'};
    nmz_vocab *v = NULL;
    nmz_net *net = NULL;
    int i, n;
    int64_t in = NMZ_ANY_LENGTH;
    char *line;
    CHECK_OK(nmz_vocab_build(&v, cps, 3));
    if (!v) return;
    CHECK_OK(nmz_net_create(&net, 1, &in, 1));
    if (!net) {
        nmz_vocab_free(v);
        return;
    }
    nmz_net_add(net, nmz_layer_embedding(v->size, 2, NMZ_INIT_AUTO));
    nmz_net_add(net, nmz_layer_posenc(NMZ_POS_LEARNED, 4));
    for (i = 0; i < 1002; i++) nmz_net_add(net, nmz_layer_block(1, 0, 4, NMZ_ACT_GELU, 0.0f));
    nmz_net_add(net, nmz_layer_layernorm());
    nmz_net_add_dense(net, v->size, NMZ_ACT_SOFTMAX, NMZ_INIT_AUTO);
    nmz_net_set_loss(net, NMZ_LOSS_CROSS_ENTROPY);
    CHECK_OK(nmz_net_build(net));
    CHECK_OK(nmz_net_set_vocab(net, v));
    n = nmz_net_text_line(net, NULL, 0);
    CHECK(n > 0);
    line = n > 0 ? malloc((size_t)n + 1) : NULL;
    if (line) {
        CHECK(nmz_net_text_line(net, line, (size_t)n + 1) == n && (int)strlen(line) == n);
        CHECK(strstr(line, "block 2 x1002") != NULL && strstr(line, "out 3") != NULL);
        if (!strstr(line, "x1002")) printf("    line: %s\n", line);
        free(line);
    }
    { /* the layer list: a summary names the 1,002nd block */
        char *d = nmz__layer_describe_dup(nmz_net_layer(net, 1003));
        CHECK(d && strstr(d, "block") != NULL);
        free(d);
    }
    nmz_net_free(net);
    nmz_vocab_free(v);
}

/* a describe text longer than the caller's buffer: the length it needs comes back, like snprintf */
static void test_describe_length(void) {
    nmz_layer *parts[70], *l;
    char small[8];
    int i, n;
    char *whole;
    for (i = 0; i < 70; i++) parts[i] = nmz_layer_dense(3, NMZ_INIT_AUTO);
    l = nmz_layer_residual(70, parts);
    CHECK(l != NULL);
    if (!l) return;
    n = nmz_layer_describe(l, small, sizeof small);
    whole = nmz__layer_describe_dup(l);
    CHECK(whole != NULL && n == (int)strlen(whole) && strlen(small) == sizeof small - 1);
    CHECK(whole && strncmp(whole, small, sizeof small - 1) == 0);
    free(whole);
    nmz_layer_free(l);
}

/* a dense net of 40 batchnorm layers: 80 running statistics (2.2's gradient check kept 64 and left the rest
 * changed); all of them come back as they were */
static void test_gradcheck_80_stats(void) {
    int i, same = 1;
    int64_t in = 2, xs[2] = {4, 2};
    nmz_net *net = NULL;
    nmz_tensor x = NMZ_TENSOR_EMPTY, t = NMZ_TENSOR_EMPTY;
    nmz_gradcheck_result res;
    float *before;
    const float *mean, *var;
    CHECK_OK(nmz_net_create(&net, 1, &in, 5));
    if (!net) return;
    for (i = 0; i < 40; i++) {
        nmz_net_add_dense(net, 2, NMZ_ACT_TANH, NMZ_INIT_XAVIER);
        nmz_net_add(net, nmz_layer_batchnorm(0.5f, 1e-3f));
    }
    nmz_net_add_dense(net, 2, NMZ_ACT_LINEAR, NMZ_INIT_XAVIER);
    CHECK_OK(nmz_net_build(net));
    CHECK_OK(nmz_tensor_init(&x, 2, xs));
    CHECK_OK(nmz_tensor_init(&t, 2, xs));
    for (i = 0; i < 8; i++) x.data[i] = (float)(i % 3) - 0.7f, t.data[i] = (float)(i % 2);
    before = malloc(40 * 4 * sizeof *before);
    if (!before) goto out;
    for (i = 0; i < 40; i++) {
        nmz_layer_batchnorm_stats(nmz_net_layer(net, 3 * i + 2), &mean, &var);
        memcpy(before + 4 * i, mean, 2 * sizeof *mean);
        memcpy(before + 4 * i + 2, var, 2 * sizeof *var);
    }
    CHECK_OK(nmz_net_gradcheck(net, &x, &t, 1e-3, 1, 1, &res)); /* (the values here: only the statistics) */
    for (i = 0; i < 40; i++) {
        nmz_layer_batchnorm_stats(nmz_net_layer(net, 3 * i + 2), &mean, &var);
        same &= !memcmp(before + 4 * i, mean, 2 * sizeof *mean) && !memcmp(before + 4 * i + 2, var, 2 * sizeof *var);
    }
    CHECK(same);
    free(before);
out:
    nmz_tensor_free(&x);
    nmz_tensor_free(&t);
    nmz_net_free(net);
}

/* the layers' buffers past 64 (2.2 kept 64): a res( ) of 80 parts, its memory counted and freed whole */
static void test_buffers_80(void) {
    int i, k;
    int64_t in = 3;
    size_t bytes[2] = {0, 0};
    for (k = 0; k < 2; k++) {
        int np = k ? 80 : 40;
        nmz_layer *parts[80], *l;
        nmz_net *net;
        for (i = 0; i < np; i++) parts[i] = nmz_layer_dense(3, NMZ_INIT_AUTO);
        l = nmz_layer_residual(np, parts);
        net = l ? net_of(1, &in, &l, 1) : NULL;
        CHECK(net != NULL);
        if (!net) return;
        CHECK(forward_ok(net, 1000));
        bytes[k] = nmz_net_host_bytes(net);
        nmz_net_free(net);
    }
    /* each part's activations ([1000, 3] floats) are counted: twice the parts, at least 40 parts more of them */
    CHECK(bytes[1] >= bytes[0] + (size_t)40 * 1000 * 3 * sizeof(float));
}

/* ------------------------------------------------------------ losses */

/* a spec of n heads "mse:0,mse:1,..." (malloc'd) */
static char *heads_spec(int n, const char *kind) {
    size_t room = (size_t)n * 24 + 1, w = 0;
    char *s = malloc(room);
    int i;
    if (!s) return NULL;
    s[0] = '\0';
    for (i = 0; i < n; i++) w += (size_t)snprintf(s + w, room - w, "%s%s:%d", i ? "," : "", kind, i);
    return s;
}

/* 70 loss heads (2.2: 64 at most): parsed, set, evaluated per head, through a file, the health of 300 rows
 * (2.2: 256 at most), and a refused change sets the long spec back whole (2.2 cut it at 255 characters) */
static void test_loss_70_heads(void) {
    char *spec = heads_spec(70, "mse"), *bce = heads_spec(70, "bce"), *got = NULL;
    nmz_loss kind;
    nmz_loss_head *h;
    int n = 0, i;
    int64_t in = 2;
    nmz_net *net = NULL, *back = NULL;
    nmz_dataset *ds = NULL;
    float *x, *y;
    double L, A, *hl;
    nmz_health hh;
    if (!spec || !bce) goto out;
    CHECK_OK(nmz_loss_spec_parse(spec, &kind, NULL, 0, &n));
    CHECK(n == 70);
    h = malloc(70 * sizeof *h);
    if (h) {
        CHECK_OK(nmz_loss_spec_parse(spec, &kind, h, 70, &n));
        CHECK(n == 70 && h[69].first == 69 && h[69].count == 1);
        free(h);
    }
    CHECK_OK(nmz_net_create(&net, 1, &in, 2));
    if (!net) goto out;
    nmz_net_add_dense(net, 70, NMZ_ACT_SIGMOID, NMZ_INIT_XAVIER);
    CHECK_OK(nmz_net_build(net));
    CHECK_OK(nmz_net_set_loss_spec(net, spec));
    CHECK(nmz_net_loss_head_count(net) == 70);
    n = nmz_net_loss_spec(net, NULL, 0);
    got = malloc((size_t)n + 1);
    if (got) {
        nmz_net_loss_spec(net, got, (size_t)n + 1);
        CHECK(n > 255 && strcmp(got, spec) == 0);
        free(got);
        got = NULL;
    }
    /* bce after a sigmoid is refused: the 70-head spec comes back whole */
    CHECK(nmz_net_set_train_setting(net, "loss", bce) != NMZ_OK);
    n = nmz_net_loss_spec(net, NULL, 0);
    got = malloc((size_t)n + 1);
    if (got) {
        nmz_net_loss_spec(net, got, (size_t)n + 1);
        CHECK(strcmp(got, spec) == 0);
    }
    x = calloc(300 * 2, sizeof *x);
    y = calloc(300 * 70, sizeof *y);
    if (x && y) {
        for (i = 0; i < 600; i++) x[i] = (float)(i % 7) / 7.0f;
        for (i = 0; i < 300 * 70; i++) y[i] = (float)(i % 5) / 5.0f;
        CHECK_OK(nmz_dataset_create(&ds, 300, 2, 70, x, y));
    }
    free(x);
    free(y);
    hl = malloc(2 * 70 * sizeof *hl);
    if (ds && hl) {
        double sum = 0;
        CHECK_OK(nmz_net_evaluate_batch(net, ds, 64, &L, &A, hl, hl + 70));
        for (i = 0; i < 70; i++) sum += hl[i];
        CHECK(sum > 0 && hl[69] > 0 && fabs(sum - L) < 1e-3 * (1 + fabs(L)));
        CHECK_OK(nmz_net_health(net, ds, 300, &hh));
        CHECK(hh.outputs == 70);
    }
    free(hl);
    CHECK_OK(nmz_net_save(net, test_path("limits_heads.nmz")));
    CHECK_OK(nmz_net_load(&back, test_path("limits_heads.nmz")));
    CHECK(back && nmz_net_loss_head_count(back) == 70);
    remove(test_path("limits_heads.nmz"));
out:
    nmz_dataset_free(ds);
    nmz_net_free(back);
    nmz_net_free(net);
    free(got);
    free(spec);
    free(bce);
}

/* ------------------------------------------------------------ training settings */

/* the integer options past their old caps, and lr steps of more than 1e6 epochs */
static void test_train_options(void) {
    static const char *const opts[][2] = {{"--seq-len", "200000"},   {"--accumulate", "2000000"},
                                          {"--warmup", "200000000"}, {"--patience", "200000"},
                                          {"--batch", "2000000000"}, {"--epochs", "2000000000"}};
    nmz_train_opts o = nmz_train_defaults();
    unsigned mask = 0;
    size_t k;
    for (k = 0; k < sizeof opts / sizeof opts[0]; k++) {
        char *argv[2];
        int at = 0;
        argv[0] = (char *)opts[k][0];
        argv[1] = (char *)opts[k][1];
        CHECK(nmz_train_option(2, argv, &at, &o, &mask) == 1);
    }
    CHECK(o.seq_len == 200000 && o.accumulate == 2000000 && o.warmup_steps == 200000000 && o.patience == 200000);
    CHECK(o.batch_size == 2000000000 && o.max_epochs == 2000000000);
    CHECK_OK(nmz_lr_steps_parse("0.1x2000000,0.01", &o));
    CHECK(o.n_lr_steps == 2 && o.lr_step_epochs[0] == 2000000);
    { /* past an int (2.2 refused it): taken; past int64_t: refused */
        char *argv[2] = {"--seq-len", "3000000000"};
        int at = 0;
        CHECK(nmz_train_option(2, argv, &at, &o, &mask) == 1 && o.seq_len == INT64_C(3000000000));
        argv[0] = "--batch";
        at = 0;
        CHECK(nmz_train_option(2, argv, &at, &o, &mask) == 1 && o.batch_size == INT64_C(3000000000));
        argv[0] = "--seq-len";
        argv[1] = "9223372036854775808";
        at = 0;
        CHECK(nmz_train_option(2, argv, &at, &o, &mask) < 0);
    }
    nmz_train_opts_free(&o); /* (the steps parsed into o) */
}

/* a schedule of 1,000 steps (2.3.0; at most 16 before): parsed, followed epoch by epoch (a copy of the options
 * reads the same lists), set from a program's arrays and copied, given back */
static void test_lr_steps_1000(void) {
    nmz_train_opts o = nmz_train_defaults(), copy;
    char *text = malloc(1000 * 24);
    float rates[1000];
    int epochs[1000], i;
    size_t w = 0;
    const float *kept;
    if (!text) return;
    for (i = 0; i < 1000; i++) {
        rates[i] = (float)(1e-4 * (i + 1));
        epochs[i] = i % 3 + 1;
        w += (size_t)sprintf(text + w, "%s%.6gx%d", i ? "," : "", 1e-4 * (i + 1), epochs[i]);
    }
    CHECK_OK(nmz_lr_steps_parse(text, &o));
    CHECK(o.schedule == NMZ_SCHED_STEPS && o.n_lr_steps == 1000 && o.learning_rate == rates[0]);
    copy = o;
    kept = o.lr_steps;
    {
        int e = 1, wrong = 0;
        for (i = 0; i < 1000; i++) { /* step i's epochs at its rate */
            int k;
            for (k = 0; k < epochs[i]; k++, e++) wrong += nmz_schedule_lr(&copy, e) != rates[i];
        }
        CHECK_MSG(wrong == 0, "%d epochs at another rate", wrong);
        CHECK(nmz_schedule_lr(&copy, e + 100) == rates[999]); /* past them: the last one's */
    }
    CHECK_OK(nmz_lr_steps_parse(text, &o)); /* the same steps again: a new list of o's, the old one given back */
    CHECK(o.n_lr_steps == 1000 && o.lr_steps_own != NULL);
    kept = o.lr_steps;
    CHECK_OK(nmz__train_opts_validate(&o)); /* (what training checks) */
    CHECK_OK(nmz_lr_steps_set(&o, 1000, rates, epochs)); /* the program's arrays, copied */
    CHECK(o.lr_steps != rates && o.lr_step_epochs[999] == epochs[999]);
    kept = o.lr_steps;
    rates[0] = 9.0f;
    CHECK(o.lr_steps[0] == (float)1e-4);
    CHECK_STATUS(nmz_lr_steps_set(&o, 0, rates, epochs), NMZ_ERR_ARG);
    epochs[5] = -1;
    CHECK_STATUS(nmz_lr_steps_set(&o, 1000, rates, epochs), NMZ_ERR_ARG);
    CHECK_MSG(strstr(nmz_last_error(), "step 6 ") != NULL, "%s", nmz_last_error());
    CHECK(o.n_lr_steps == 1000 && o.lr_steps == kept); /* (refused: as it was) */
    CHECK_STATUS(nmz_lr_steps_parse("0.1x2,,0.01", &o), NMZ_ERR_ARG);
    CHECK(o.n_lr_steps == 1000 && o.lr_steps == kept);
    nmz_train_opts_free(&o);
    CHECK(o.n_lr_steps == 0 && !o.lr_steps && !o.lr_step_epochs && !o.lr_steps_own);
    nmz_train_opts_free(&o); /* (twice: nothing left) */
    nmz_train_opts_free(NULL);
    free(text);
}

#if defined(__GLIBC__) && (__GLIBC__ > 2 || (__GLIBC__ == 2 && __GLIBC_MINOR__ >= 33))
#include <malloc.h>
static size_t heap_used(void) { return mallinfo2().uordblks; }
#else
static size_t heap_used(void) { return 0; }
#endif

/* who owns the steps' lists (2.3.0; round 5d: owned, given back, not kept to the end of the program): parsing and
 * freeing again and again holds nothing; a net's copy outlives the options; a net holds one list however many it is
 * given; an undo's copy (nmz_train_opts_copy) is its own, alive after the net; the sanitizers' leak check sees the
 * rest */
static void test_lr_steps_ownership(void) {
    nmz_train_opts o = nmz_train_defaults(), c;
    nmz_net *net = NULL;
    int64_t in[1] = {4};
    size_t before, after;
    int i;
    const float *net_rates;
    for (i = 0; i < 100; i++) { /* (warm: the allocator's own) */
        CHECK_OK(nmz_lr_steps_parse("0.1x2,0.05x3,0.01", &o));
        nmz_train_opts_free(&o);
    }
    before = heap_used();
    for (i = 0; i < 20000; i++) {
        if (nmz_lr_steps_parse("0.1x2,0.05x3,0.01", &o) != NMZ_OK) break;
        if (i % 2) nmz_train_opts_free(&o); /* (else the next parse gives the old list back) */
    }
    CHECK(i == 20000);
    nmz_train_opts_free(&o);
    after = heap_used();
    CHECK_MSG(after <= before + 4096, "the heap grew by %zu bytes over 20,000 parses", after - before);
    /* the net's own copy */
    CHECK_OK(nmz_net_create(&net, 1, in, 1));
    CHECK_OK(nmz_net_add_dense(net, 1, NMZ_ACT_LINEAR, NMZ_INIT_AUTO));
    CHECK_OK(nmz_net_build(net));
    CHECK_OK(nmz_lr_steps_parse("0.1x2,0.05x3,0.01", &o));
    CHECK_OK(nmz_net_set_train_config(net, &o));
    CHECK(nmz_net_train_config(net)->lr_steps != o.lr_steps && nmz__net_lr_lists(net) == 1);
    nmz_train_opts_free(&o);
    net_rates = nmz_net_train_config(net)->lr_steps;
    CHECK(nmz_net_train_config(net)->n_lr_steps == 3 && net_rates[1] == 0.05f &&
          nmz_schedule_lr(nmz_net_train_config(net), 4) == 0.05f); /* (alive after the options were freed) */
    c = *nmz_net_train_config(net); /* a copy of the net's: freeing it frees nothing of the net's */
    nmz_train_opts_free(&c);
    CHECK(nmz_net_train_config(net)->lr_steps == net_rates && net_rates[2] == 0.01f);
    { /* the undo (round 5d): a copy of its own, the net's steps changed 1,000 times to other lists, restored */
        nmz_train_opts saved, held = nmz_train_defaults();
        char text[64];
        CHECK_OK(nmz_train_opts_copy(&saved, nmz_net_train_config(net)));
        CHECK(saved.lr_steps != net_rates && saved.n_lr_steps == 3 && saved.lr_steps[1] == 0.05f);
        for (i = 0; i < 1000; i++) /* the same steps again and again: one list, the same */
            CHECK_OK(nmz_net_set_train_setting(net, "lr-steps", "0.1x2,0.05x3,0.01"));
        CHECK(nmz__net_lr_lists(net) == 1 && nmz_net_train_config(net)->lr_steps == net_rates);
        for (i = 0; i < 50; i++) { /* (warm) */
            snprintf(text, sizeof text, "0.%dx%d,0.01", i % 9 + 1, i + 1);
            CHECK_OK(nmz_net_set_train_setting(net, "lr-steps", text));
        }
        before = heap_used();
        for (i = 0; i < 1000; i++) { /* 1,000 different lists, 2 to 4 steps: one list at a time */
            snprintf(text, sizeof text, i % 3 ? "0.%dx%d,0.01" : "0.%dx%d,0.02x1,0.03x2,0.01", i % 9 + 1, i + 1);
            if (nmz_net_set_train_setting(net, "lr-steps", text) != NMZ_OK || nmz__net_lr_lists(net) != 1) break;
            if (i == 500) { /* (and through the options call) */
                CHECK_OK(nmz_lr_steps_parse("0.3x1,0.2x1,0.1", &held));
                CHECK_OK(nmz_net_set_train_config(net, &held));
                CHECK(nmz__net_lr_lists(net) == 1 && nmz_net_train_config(net)->lr_steps != held.lr_steps);
                nmz_train_opts_free(&held);
            }
        }
        CHECK_MSG(i == 1000, "list %d: %s", i, nmz_last_error());
        after = heap_used();
        CHECK_MSG(after <= before + 4096, "the heap grew by %zu bytes over 1,000 lists on one net", after - before);
        CHECK(nmz_net_train_config(net)->n_lr_steps == 4); /* (the last: 999, of 4 steps) */
        CHECK(saved.lr_steps[1] == 0.05f && saved.lr_step_epochs[1] == 3); /* (its own: still read) */
        CHECK_OK(nmz_net_set_train_config(net, &saved)); /* restored: the net's own copy of saved's */
        nmz_train_opts_free(&saved);
        CHECK(nmz__net_lr_lists(net) == 1 && nmz_net_train_config(net)->n_lr_steps == 3 &&
              nmz_net_train_config(net)->lr_steps[1] == 0.05f && nmz_schedule_lr(nmz_net_train_config(net), 6) == 0.01f);
    }
    { /* the server's op_set (round 5d): a copy by value of the net's configuration, other options parsed into it (its
       * lists still the net's own), stored back, freed: the net's list kept (not freed while it is copied), and the
       * free frees nothing of the net's; then the same with the owner field cleared (a content match) */
        const float *list = nmz_net_train_config(net)->lr_steps;
        char *argv[2] = {"--epochs", "7"};
        int at = 0, round;
        unsigned mask = 0;
        for (round = 0; round < 2; round++) {
            o = *nmz_net_train_config(net);
            if (round) o.lr_steps_own = NULL; /* (as a program's arrays: the same steps) */
            at = 0;
            CHECK(nmz_train_option(2, argv, &at, &o, &mask) == 1 && o.max_epochs == 7);
            CHECK_OK(nmz_net_set_train_config(net, &o));
            nmz_train_opts_free(&o);
            CHECK(nmz__net_lr_lists(net) == 1 && nmz_net_train_config(net)->lr_steps == list);
            CHECK(nmz_net_train_config(net)->max_epochs == 7 && nmz_net_train_config(net)->n_lr_steps == 3 &&
                  list[1] == 0.05f && nmz_schedule_lr(nmz_net_train_config(net), 6) == 0.01f);
        }
        o = *nmz_net_train_config(net); /* and with new steps parsed into the copy: the new list stored, the old freed */
        CHECK_OK(nmz_lr_steps_parse("0.4x1,0.04", &o));
        CHECK_OK(nmz_net_set_train_config(net, &o));
        nmz_train_opts_free(&o);
        CHECK(nmz__net_lr_lists(net) == 1 && nmz_net_train_config(net)->n_lr_steps == 2 &&
              nmz_net_train_config(net)->lr_steps[0] == 0.4f);
        CHECK_OK(nmz_net_set_train_setting(net, "lr-steps", "0.1x2,0.05x3,0.01")); /* (as before, for the next) */
    }
    { /* the copy does not depend on the net: the net freed, the copy still read, then freed */
        nmz_train_opts kept;
        CHECK_OK(nmz_train_opts_copy(&kept, nmz_net_train_config(net)));
        nmz_net_free(net);
        net = NULL;
        CHECK(kept.n_lr_steps == 3 && kept.lr_steps[2] == 0.01f && nmz_schedule_lr(&kept, 3) == 0.05f);
        CHECK_STATUS(nmz_train_opts_copy(&kept, &kept), NMZ_ERR_ARG); /* (refused: kept as it was) */
        CHECK_STATUS(nmz_train_opts_copy(NULL, &kept), NMZ_ERR_ARG);
        CHECK(kept.n_lr_steps == 3 && kept.lr_steps[0] == 0.1f);
        nmz_train_opts_free(&kept);
        o = nmz_train_defaults(); /* (no steps: a copy without lists) */
        CHECK_OK(nmz_train_opts_copy(&kept, &o));
        CHECK(kept.n_lr_steps == 0 && !kept.lr_steps && !kept.lr_steps_own);
        nmz_train_opts_free(&kept);
    }
    nmz_net_free(net); /* (frees its lists: the leak check) */
}

/* the whole length of the texts a caller's buffer gets (2.3.0): nmz_train_describe returns it (snprintf's way) and
 * nmz_net_train_setting_size gives the bytes for a setting; a long list of steps cut to a small buffer, whole in
 * one of that size. And the device info's texts: one copy each, however often the info is asked for */
static void test_train_texts_length(void) {
    nmz_train_opts o = nmz_train_defaults();
    nmz_net *net = NULL;
    int64_t in[1] = {4};
    char *text = malloc(1000 * 24), small[32], *whole;
    size_t w = 0, need, len;
    int i, k = nmz_train_setting_index("lr-steps");
    nmz_device_info a, b;
    if (!text) return;
    for (i = 0; i < 1000; i++) w += (size_t)sprintf(text + w, "%s%.6gx%d", i ? "," : "", 1e-4 * (i + 1), i % 3 + 1);
    CHECK_OK(nmz_lr_steps_parse(text, &o));
    need = nmz_train_describe(&o, NULL, 0); /* (measured) */
    CHECK(need > 1000 * 8);
    CHECK(nmz_train_describe(&o, small, sizeof small) == need && strlen(small) == sizeof small - 1);
    whole = malloc(need + 1);
    CHECK(whole != NULL);
    if (whole) {
        CHECK(nmz_train_describe(&o, whole, need + 1) == need && strlen(whole) == need);
        CHECK(!strncmp(whole, small, sizeof small - 1) && strstr(whole, ", max epochs ") != NULL);
        free(whole);
    }
    CHECK_OK(nmz_net_create(&net, 1, in, 1));
    CHECK_OK(nmz_net_add_dense(net, 1, NMZ_ACT_LINEAR, NMZ_INIT_AUTO));
    CHECK_OK(nmz_net_build(net));
    CHECK_OK(nmz_net_set_train_setting(net, "lr-steps", text));
    need = nmz_net_train_setting_size(net, k);
    CHECK(need == strlen(text) + 1); /* (the setting as it was written, NUL included) */
    whole = malloc(need);
    if (whole) {
        CHECK_OK(nmz_net_train_setting(net, k, whole, need));
        CHECK(!strcmp(whole, text));
        free(whole);
    }
    CHECK_OK(nmz_net_train_setting(net, k, small, sizeof small));
    CHECK(strlen(small) == sizeof small - 1 && !strncmp(small, text, sizeof small - 1));
    CHECK(nmz_net_train_setting_size(net, -1) == 0 && nmz_net_train_setting_size(NULL, k) == 0);
    len = nmz_net_train_setting_size(net, nmz_train_setting_index("epochs"));
    CHECK(len == strlen("1000") + 1);
    nmz_net_free(net);
    nmz_train_opts_free(&o);
    free(text);
    CHECK_OK(nmz_backend_info(&a));
    for (i = 0; i < 1000; i++) CHECK_OK(nmz_backend_info(&b));
    CHECK(a.device == b.device && a.note == b.note && a.backend == b.backend); /* (the same kept copy) */
}

/* ------------------------------------------------------------ the model grammar */

/* a data_path callback that names a path of 3,000 characters ("./" again and again, then the file: one that
 * fills 2.2's 1,024 bytes); it writes what fits, like snprintf */
static int long_data_path(const char *name, char *path, size_t n, char *err, size_t errn, void *user) {
    size_t i, w = 0;
    char *p = malloc(4000);
    (void)err, (void)errn, (void)user;
    if (!p) return 1;
    for (i = 0; i < 1500; i++) p[w++] = '.', p[w++] = '/';
    snprintf(p + w, 4000 - w, "%s", name);
    snprintf(path, n, "%s", p);
    free(p);
    return 0;
}

/* new's lines: whether one holds the text looked for */
typedef struct {
    const char *want;
    int seen;
} line_seek;
static void seek_line(const char *line, void *user) {
    line_seek *k = user;
    if (strstr(line, k->want)) k->seen = 1;
}

/* new's texts whole past their old buffers (2.3.0): the input as written in a width's message (64 bytes before,
 * with "the input "), a --vocab file's path in the vocabulary's line (200 bytes with its words), a percentage of
 * any length (64 bytes before) */
static void test_model_texts_whole(void) {
    nmz_model_env env;
    nmz_net *net = NULL;
    char input[120], want[500], path[400];
    size_t k;
    line_seek seek;
    memset(&env, 0, sizeof env);
    for (k = 0; k < 70; k++) input[k] = '0';
    snprintf(input + 70, sizeof input - 70, "1x8x8");
    { /* the input with 70 leading zeros: said as written */
        char *a[3] = {input, "4:pool:k=2", "3"};
        CHECK(nmz_model_new(3, a, &env, &net) == NMZ_ERR_ARG && !net);
        snprintf(want, sizeof want, "4:pool: the layer keeps the channels it receives, 1 (from the input %s); write 1:pool",
                 input);
        CHECK_MSG(strstr(nmz_last_error(), want) != NULL, "%s", nmz_last_error());
    }
    path[0] = '\0';
    for (k = 0; k < 150; k++) strcat(path, "./");
    strcat(path, "examples/names_en.txt"); /* (321 bytes) */
    {
        char *a[7] = {"text", "16", "8:embed", "16:lstm", "53:out", "--vocab", path};
        snprintf(want, sizeof want, "from %s: ", path); /* (whole: the old buffer cut it before its end) */
        seek.want = want;
        seek.seen = 0;
        env.print = seek_line;
        env.user = &seek;
        CHECK_OK(nmz_model_new(7, a, &env, &net));
        CHECK(seek.seen);
        nmz_net_free(net);
        net = NULL;
        memset(&env, 0, sizeof env);
    }
    { /* --temperature past 1000 (refused before 2.3.0), as generation takes it; past a float's range refused */
        char *b[9] = {"text", "16", "8:embed", "16:lstm", "53:out", "--vocab", "examples/names_en.txt", "--temperature", "5000"};
        CHECK_OK(nmz_model_new(9, b, &env, &net));
        CHECK(net && nmz_net_gen_temperature(net) == 5000.0f);
        nmz_net_free(net);
        net = NULL;
        b[8] = "1e300";
        CHECK(nmz_model_new(9, b, &env, &net) == NMZ_ERR_ARG && !net);
    }
    { /* --warmup as a percentage of 80 characters */
        char pc[90], *a[4] = {"4", "1", "--warmup", pc};
        memset(pc, 0, sizeof pc);
        pc[0] = '2';
        pc[1] = '5';
        pc[2] = '.';
        for (k = 3; k < 79; k++) pc[k] = '0';
        pc[79] = '%';
        CHECK_OK(nmz_model_new(4, a, &env, &net));
        CHECK(net && fabs(nmz_net_train_config(net)->warmup_fraction - 0.25f) < 1e-7);
        nmz_net_free(net);
        net = NULL;
    }
}

static void test_model_grammar(void) {
    nmz_model_env env;
    nmz_net *net = NULL;
    char *res_args[80];
    int i;
    memset(&env, 0, sizeof env);
    { /* an input of 1,100,000 values (2.2: 1e6) */
        char *a[2] = {"1100000", "1"};
        CHECK_OK(nmz_model_new(2, a, &env, &net));
        CHECK(net && net->in_shape[0] == 1100000);
        nmz_net_free(net);
        net = NULL;
    }
    { /* 1,025 heads written (2.2: 1024), head_dim 1 */
        char *a[5] = {"8x4", "4:proj", "4:heads=1025:head_dim=1", "4:last", "1"};
        CHECK_OK(nmz_model_new(5, a, &env, &net));
        nmz_net_free(net);
        net = NULL;
    }
    { /* res( ) of 70 layers in words (2.2: 64) */
        int n = 0;
        res_args[n++] = "4";
        res_args[n++] = "res(";
        for (i = 0; i < 70; i++) res_args[n++] = "4";
        res_args[n++] = ")";
        res_args[n++] = "1";
        CHECK_OK(nmz_model_new(n, res_args, &env, &net));
        CHECK(net && nmz_layer_residual_count(nmz_net_layer(net, 0)) >= 70);
        nmz_net_free(net);
        net = NULL;
    }
    { /* a word of 17 parts: 2.2 read 16 and passed over the 17th; now the 17th is read (and refused here) */
        char spec[200] = "4";
        char *a[3];
        for (i = 0; i < 15; i++) strcat(spec, ":relu");
        strcat(spec, ":bogus17");
        a[0] = "4";
        a[1] = spec;
        a[2] = "1";
        CHECK(nmz_model_new(3, a, &env, &net) != NMZ_OK);
        CHECK(strstr(nmz_last_error(), "bogus17") != NULL);
        if (!strstr(nmz_last_error(), "bogus17")) printf("    17 parts: %s\n", nmz_last_error());
        net = NULL;
    }
    { /* an error about a long word comes back whole (2.2 cut "in res( ... ): ..." at 600 bytes) */
        char *bad = malloc(1201), *a[5];
        if (bad) {
            memset(bad, 'q', 1200);
            bad[0] = '7';
            bad[1] = ':';
            bad[1200] = '\0';
            a[0] = "4";
            a[1] = "res(";
            a[2] = bad;
            a[3] = ")";
            a[4] = "1";
            CHECK(nmz_model_new(5, a, &env, &net) != NMZ_OK);
            CHECK(strstr(nmz_last_error(), bad) != NULL);
            free(bad);
        }
        net = NULL;
    }
    { /* --vocab NAME through a data_path that names a path of 3,000 characters */
        FILE *f = fopen(test_path("limits_vocab.txt"), "wb");
        char *a[7];
        if (f) {
            fputs("the cat sat on the mat\n", f);
            fclose(f);
        }
        env.data_path = long_data_path;
        a[0] = "text";
        a[1] = "16";
        a[2] = "8:embed";
        a[3] = "8:lstm";
        a[4] = "11:out"; /* (the characters of the text below) */
        a[5] = "--vocab";
        a[6] = (char *)test_path("limits_vocab.txt");
        /* (the test file's path is absolute when NMZ_TEST_DIR is: then the "./" prefix is relative to it) */
        if (a[6][0] != '/') {
            CHECK_OK(nmz_model_new(7, a, &env, &net));
            CHECK(net && nmz_net_vocab(net) && nmz_net_vocab(net)->size > 5);
            nmz_net_free(net);
            net = NULL;
        }
        env.data_path = NULL;
        remove(test_path("limits_vocab.txt"));
    }
}

/* ------------------------------------------------------------ importance */

/* a group name of 100 characters (2.2 kept 63) and 1,001 repeats (2.2: 1000 at most) */
static void test_importance(void) {
    float x[8] = {0, 1, 1, 0, 0.5f, 0.2f, 0.9f, 0.4f}, y[4] = {0, 1, 1, 0};
    nmz_dataset *ds = NULL;
    nmz_net *net = NULL;
    int *group_of = NULL, ng = 0, i;
    int64_t in = 2;
    char **names = NULL, spec[160], name[101];
    nmz_importance_opts o = nmz_importance_defaults();
    nmz_importance *imp = NULL;
    for (i = 0; i < 100; i++) name[i] = (char)('a' + i % 26);
    name[100] = '\0';
    snprintf(spec, sizeof spec, "%s=0;b=1", name);
    CHECK_OK(nmz_dataset_create(&ds, 4, 2, 1, x, y));
    if (!ds) return;
    CHECK_OK(nmz_importance_groups(ds, spec, &group_of, &names, &ng));
    CHECK(ng == 2 && names && strcmp(names[0], name) == 0);
    CHECK_OK(nmz_net_create(&net, 1, &in, 3));
    if (net) {
        nmz_net_add_dense(net, 1, NMZ_ACT_LINEAR, NMZ_INIT_XAVIER);
        CHECK_OK(nmz_net_build(net));
        o.repeats = 1001;
        CHECK_OK(nmz_net_importance(net, ds, group_of, names, ng, &o, &imp));
        CHECK(imp && imp->repeats == 1001 && imp->n_groups == 2 && strcmp(imp->names[0], name) == 0);
        nmz_importance_free(imp);
    }
    for (i = 0; i < ng; i++) free(names[i]);
    free(names);
    free(group_of);
    nmz_net_free(net);
    nmz_dataset_free(ds);
}

/* ------------------------------------------------------------ round 5c */

/* the fast CPU's LayerNorm backward at any width (2.3 before: the reference loops past 1,024 features): at 1,500
 * the gradients agree with the reference to float rounding; at 1,024 and below the fast path is as before */
static void test_layernorm_wide_fast(void) {
    const int64_t widths[2] = {1024, 1500};
    int w;
    for (w = 0; w < 2; w++) {
        const int64_t D = widths[w];
        const size_t rows = 3, n = rows * (size_t)D;
        float *x = malloc(n * sizeof *x), *dy = malloc(n * sizeof *dy), *g = malloc((size_t)D * sizeof *g),
              *b = calloc((size_t)D, sizeof *b), *y = malloc(n * sizeof *y), *xh = malloc(n * sizeof *xh),
              *mean = malloc(rows * sizeof *mean), *rstd = malloc(rows * sizeof *rstd), *dx[2], *dg[2], *db[2];
        const nmz_backend *be[2];
        double worst = 0.0;
        size_t i;
        int k;
        dx[0] = malloc(n * sizeof(float)), dx[1] = malloc(n * sizeof(float));
        dg[0] = calloc((size_t)D, sizeof(float)), dg[1] = calloc((size_t)D, sizeof(float));
        db[0] = calloc((size_t)D, sizeof(float)), db[1] = calloc((size_t)D, sizeof(float));
        if (!x || !dy || !g || !b || !y || !xh || !mean || !rstd || !dx[0] || !dx[1] || !dg[0] || !dg[1] || !db[0] ||
            !db[1])
            goto next;
        for (i = 0; i < n; i++) {
            x[i] = (float)((i * 37 % 101) / 50.0 - 1.0);
            dy[i] = (float)((i * 11 % 53) / 26.0 - 1.0);
        }
        for (i = 0; i < (size_t)D; i++) g[i] = (float)(0.5 + (i % 7) / 7.0);
        CHECK_OK(nmz_backend_select("cpu"));
        CHECK_OK(nmz_cpu_kernels_set_thread(NMZ_CPU_FAST));
        be[0] = nmz_backend_current();
        CHECK_OK(nmz_cpu_kernels_set_thread(NMZ_CPU_REFERENCE));
        be[1] = nmz_backend_current();
        CHECK_OK(nmz_cpu_kernels_set_thread(-1));
        CHECK(be[0] != be[1]);
        for (k = 0; k < 2; k++) {
            CHECK_OK(be[k]->layernorm_forward(be[k], rows, D, 1e-5f, x, g, b, y, xh, mean, rstd));
            CHECK_OK(be[k]->layernorm_backward(be[k], rows, D, dy, xh, rstd, g, dx[k], dg[k], db[k], NULL));
        }
        for (i = 0; i < n; i++) {
            double e = fabs((double)dx[0][i] - dx[1][i]);
            if (e > worst) worst = e;
        }
        for (i = 0; i < (size_t)D; i++) {
            double e = fabs((double)dg[0][i] - dg[1][i]) + fabs((double)db[0][i] - db[1][i]);
            if (e > worst) worst = e;
        }
        CHECK_MSG(worst < 1e-4, "width %" PRId64 ": the fast backward is %g from the reference", D, worst);
        if (D > 1024) { /* the fast loops themselves (not the reference's doubles): their sums in floats */
            float *ag = calloc(2 * (size_t)D, sizeof *ag), *dxf = malloc(n * sizeof *dxf);
            if (ag && dxf) {
                int same = 1;
                CHECK_OK(be[0]->layernorm_forward(be[0], rows, D, 1e-5f, x, g, b, y, xh, mean, rstd)); /* its own */
                nmz__fast_ops()->layernorm_backward(rows, D, dy, xh, rstd, g, dxf, ag, ag + D);
                for (i = 0; i < n && same; i++) same = dxf[i] == dx[0][i];
                for (i = 0; i < (size_t)D && same; i++) same = ag[i] == dg[0][i] && ag[D + i] == db[0][i];
                CHECK_MSG(same, "width %" PRId64 ": not the fast loops' numbers", D);
            }
            free(ag);
            free(dxf);
        }
    next:
        free(x), free(dy), free(g), free(b), free(y), free(xh), free(mean), free(rstd);
        for (k = 0; k < 2; k++) free(dx[k]), free(dg[k]), free(db[k]);
    }
}

/* one training step's forward and backward of conv net `net` (input [3, 64, 64], output [4, 64, 64]) on the CPU
 * with these kernels; the status of the first that fails */
static nmz_status conv_step(nmz_net *net, int kernels) {
    int64_t xs[4] = {2, 3, 64, 64}, ts[4] = {2, 4, 64, 64};
    nmz_tensor x = NMZ_TENSOR_EMPTY, t = NMZ_TENSOR_EMPTY;
    const nmz_tensor *y = NULL;
    nmz_status s;
    int64_t k;
    nmz_cpu_kernels_set_thread(kernels);
    if ((s = nmz_tensor_init(&x, 4, xs)) == NMZ_OK && (s = nmz_tensor_init(&t, 4, ts)) == NMZ_OK) {
        for (k = 0; k < x.size; k++) x.data[k] = (float)((k * 7 % 11) / 11.0 - 0.5);
        for (k = 0; k < t.size; k++) t.data[k] = (float)((k * 5 % 13) / 13.0 - 0.5);
        if ((s = nmz_net_forward_mode(net, &x, 1, &y)) == NMZ_OK) s = nmz_net_backward(net, &t, NULL);
    }
    nmz_tensor_free(&x);
    nmz_tensor_free(&t);
    nmz_cpu_kernels_set_thread(-1);
    return s;
}

/* conv2d's work buffers (the reference kernel's weight sums and a sample's columns and their gradient) are the
 * library's memory, and only the path that runs takes them: none when the net is built, none for the fast kernels'
 * columns (their own pool) or a device's, the sums alone for the naive loops, the sums, the columns and their
 * gradient for the reference im2col path (the net computes its input's gradient); refused past the memory limit
 * (2.3 before 5d: all three allocated and counted at the build, whatever the path) */
static void test_conv_work_path(void) {
    int64_t in[3] = {3, 64, 64};
    nmz_layer *l = nmz_layer_conv2d(4, 3, 3, 1, 1, NMZ_INIT_AUTO);
    nmz_net *net;
    const size_t cols = (size_t)3 * 3 * 3 * 64 * 64 * sizeof(float), sums = (size_t)(4 * 27) * sizeof(double);
    size_t before = nmz_memory_used(), fast, ref;
    CHECK(l != NULL);
    if (!l) return;
    net = net_of(3, in, &l, 1);
    CHECK(net != NULL);
    if (!net) return;
    /* built: the weights alone (every byte counted is a tensor of the net's) */
    CHECK_MSG(nmz_memory_used() - before == nmz_net_host_bytes(net), "%zu bytes counted, the net holds %zu",
              nmz_memory_used() - before, nmz_net_host_bytes(net));
    /* planned as the path takes them: the reference's im2col path its columns and their gradient beyond the naive
     * loops' (both the sums) */
    nmz_cpu_kernels_set_thread(NMZ_CPU_REFERENCE);
    ref = nmz_net_train_memory(net, 2, 0);
    CHECK_OK(nmz_layer_conv2d_set_algo(net->layers[0], NMZ_CONV_NAIVE));
    fast = nmz_net_train_memory(net, 2, 0);
    CHECK_OK(nmz_layer_conv2d_set_algo(net->layers[0], NMZ_CONV_IM2COL));
    nmz_cpu_kernels_set_thread(-1);
    CHECK_MSG(ref - fast == 2 * cols, "the im2col path planned %zu bytes more than the naive loops, not %zu", ref - fast,
              2 * cols);
    CHECK_OK(conv_step(net, NMZ_CPU_FAST));
    fast = nmz_net_host_bytes(net);
    CHECK_OK(conv_step(net, NMZ_CPU_REFERENCE));
    ref = nmz_net_host_bytes(net);
    CHECK_MSG(ref - fast == sums + 2 * cols, "the reference path took %zu bytes more, not %zu", ref - fast,
              sums + 2 * cols);
    CHECK_OK(conv_step(net, NMZ_CPU_FAST)); /* back on the fast kernels: given back */
    CHECK_MSG(nmz_net_host_bytes(net) == fast, "%zu bytes held, not %zu", nmz_net_host_bytes(net), fast);
    CHECK_OK(nmz_layer_conv2d_set_algo(net->layers[0], NMZ_CONV_NAIVE));
    CHECK_OK(conv_step(net, NMZ_CPU_FAST)); /* the naive loops: the sums */
    CHECK_MSG(nmz_net_host_bytes(net) - fast == sums, "the naive loops took %zu bytes more, not %zu",
              nmz_net_host_bytes(net) - fast, sums);
    CHECK_OK(conv_step(net, NMZ_CPU_REFERENCE)); /* the reference's tensors made, with the naive loops' sums */
    CHECK_OK(nmz_layer_conv2d_set_algo(net->layers[0], NMZ_CONV_IM2COL));
    /* the reference im2col path under a limit below its columns: refused for memory, saying what */
    nmz_memory_limit(nmz_memory_used() + (size_t)(2 * 3 + 2 * 4) * 64 * 64 * sizeof(float) + cols / 2); /* (the step's
                                                                                   * input and targets, then less) */
    CHECK_STATUS(conv_step(net, NMZ_CPU_REFERENCE), NMZ_ERR_NOMEM);
    nmz_memory_limit(0);
    CHECK_MSG(strstr(nmz_last_error(), "conv2d's work buffers") != NULL, "%s", nmz_last_error());
    nmz_net_free(net);
    nmz__fast_pool_release(); /* (the fast kernels' pool: the process's, not the net's) */
    CHECK_MSG(nmz_memory_used() == before, "%zu bytes counted, %zu before", nmz_memory_used(), before);
}

/* a max-pool's winners past 2^24 in one plane (4097 x 4097: an odd position there is no float) are exact positions:
 * the gradient goes to the winner, not to its neighbour (2.3 before: they were floats) */
static void pool_past_2p24(nmz_layer *l, int kernels) {
    const char *backend = nmz_cpu_kernels_name((nmz_cpu_kernels)kernels);
    int64_t in[3] = {1, 4097, 4097};
    const int64_t win = (int64_t)4095 * 4097 + 4094; /* 16,781,309: odd, past 2^24, in the last 2 x 2 window */
    nmz_net *net;
    nmz_tensor x = NMZ_TENSOR_EMPTY, y = NMZ_TENSOR_EMPTY, dy = NMZ_TENSOR_EMPTY, dx = NMZ_TENSOR_EMPTY;
    int64_t xs[4] = {1, 1, 4097, 4097}, ys[4] = {1, 1, 2048, 2048}, k;
    nmz_rng rng;
    nmz_ctx ctx;
    CHECK_OK(nmz_backend_select("cpu"));
    CHECK_OK(nmz_cpu_kernels_set_thread(kernels));
    if (!l) return;
    net = net_of(3, in, &l, 1);
    CHECK(net != NULL);
    if (!net) return;
    nmz_rng_seed(&rng, 1, 1);
    memset(&ctx, 0, sizeof ctx);
    ctx.training = 1;
    ctx.rng = &rng;
    ctx.backend = nmz_backend_current();
    if (nmz_tensor_init(&x, 4, xs) == NMZ_OK && nmz_tensor_init(&y, 4, ys) == NMZ_OK &&
        nmz_tensor_init(&dy, 4, ys) == NMZ_OK && nmz_tensor_init(&dx, 4, xs) == NMZ_OK) {
        nmz_layer *p = net->layers[0];
        x.data[win] = 1.0f; /* the rest 0: every other window's winner is its first value */
        for (k = 0; k < dy.size; k++) dy.data[k] = 1.0f;
        CHECK_OK(p->ops->forward(p, &x, &y, &ctx));
        CHECK(y.data[y.size - 1] == 1.0f);
        CHECK_OK(p->ops->backward(p, &x, &y, &dy, &dx, &ctx));
        CHECK_MSG(dx.data[win] == 1.0f && dx.data[win - 1] == 0.0f && dx.data[win + 1] == 0.0f,
                  "%s, %s: the winner's gradient %g, its neighbours' %g and %g", p->ops->type, backend,
                  (double)dx.data[win], (double)dx.data[win - 1], (double)dx.data[win + 1]);
        CHECK(dx.data[(int64_t)4094 * 4097 + 4092] == 1.0f); /* the window before it (all 0): its first value */
    }
    nmz_tensor_free(&x);
    nmz_tensor_free(&y);
    nmz_tensor_free(&dy);
    nmz_tensor_free(&dx);
    nmz_net_free(net);
    nmz_cpu_kernels_set_thread(-1);
}

static void test_pool_positions_2p24(void) {
    pool_past_2p24(nmz_layer_maxpool2d(2, 2), NMZ_CPU_FAST);      /* the fast 2 x 2 loops */
    pool_past_2p24(nmz_layer_maxpool2d(2, 2), NMZ_CPU_REFERENCE); /* the reference's */
    pool_past_2p24(nmz_layer_pool2d(NMZ_POOL_MAX, 2, 2, 2, 2), NMZ_CPU_REFERENCE);
}

/* a position counter carried past 2^24 (posenc's offset) is exact: the next position reads its own row of the table
 * (2.3 before: the offset was a float, 2^24 + 1 read row 2^24) */
static void test_posenc_offset_2p24(void) {
    const int64_t T1 = ((int64_t)1 << 24) + 1, L = T1 + 1;
    int64_t in[2] = {NMZ_ANY_LENGTH, 1}, s1[3] = {1, T1, 1}, s2[3] = {1, 1, 1};
    nmz_layer *l = nmz_layer_posenc(NMZ_POS_LEARNED, L);
    nmz_net *net;
    nmz_tensor x = NMZ_TENSOR_EMPTY, y = NMZ_TENSOR_EMPTY;
    nmz_rng rng;
    nmz_ctx ctx;
    CHECK(l != NULL);
    if (!l) return;
    net = net_of(2, in, &l, 1);
    CHECK(net != NULL);
    if (!net) return;
    nmz_rng_seed(&rng, 1, 1);
    memset(&ctx, 0, sizeof ctx);
    ctx.rng = &rng;
    ctx.carry = 1;
    ctx.backend = nmz_backend_current();
    if (nmz_tensor_init(&x, 3, s1) == NMZ_OK && nmz_tensor_init(&y, 3, s1) == NMZ_OK) {
        nmz_layer *p = net->layers[0];
        const float *P = nmz_layer_param_value(p, 0)->data;
        CHECK(P[T1] != P[T1 - 1]); /* (the rows differ: a wrong one shows) */
        CHECK_OK(p->ops->forward(p, &x, &y, &ctx)); /* positions 0 .. 2^24 */
        CHECK_OK(nmz_tensor_reshape(&x, 3, s2));
        CHECK_OK(nmz_tensor_reshape(&y, 3, s2));
        x.data[0] = 0.0f;
        CHECK_OK(p->ops->forward(p, &x, &y, &ctx)); /* position 2^24 + 1 */
        CHECK_MSG(y.data[0] == P[T1], "row %g read, not row %" PRId64, (double)y.data[0], T1);
    }
    nmz_tensor_free(&x);
    nmz_tensor_free(&y);
    nmz_net_free(net);
}

/* the backends' row gather takes its indices as integers: row 2^24 + 1 (2.3 before: float indices, exact only to
 * 2^24, so a data set of more rows stayed off the device) */
static void test_gather_rows_2p24(void) {
    const int64_t n = ((int64_t)1 << 24) + 2;
    float *src = malloc((size_t)n * sizeof *src), dst[2] = {0, 0};
    int64_t idx[2];
    const nmz_backend *be;
    int64_t i;
    if (!src) return;
    for (i = 0; i < n; i++) src[i] = (float)(i % 1000);
    idx[0] = n - 1; /* 2^24 + 1 */
    idx[1] = 3;
    CHECK_OK(nmz_backend_select("cpu-generic"));
    be = nmz_backend_current();
    CHECK_OK(be->gather_rows(be, 2, 1, idx, src, dst));
    CHECK(dst[0] == (float)((n - 1) % 1000) && dst[1] == 3.0f);
    nmz_backend_select("cpu");
    free(src);
}

/* a dense layer whose parameters have names past 16 bytes (a program's own layer can name them anything) */
static const char *const k_long_param[2] = {"a-weight-matrix-whose-name-is-past-sixteen-bytes",
                                            "a-bias-whose-name-is-past-sixteen-bytes-too"};
static nmz_layer_ops g_long_ops;
static nmz_param (*g_dense_param)(nmz_layer *l, int i);
static nmz_param long_param(nmz_layer *l, int i) {
    nmz_param p = g_dense_param(l, i);
    if (i >= 0 && i < 2) p.name = k_long_param[i];
    return p;
}

/* nmz_gradcheck_result's worst_param whole (2.3.0: an array of 16 bytes cut a longer name) */
static void test_gradcheck_long_name(void) {
    nmz_net *net = NULL;
    nmz_layer *l = nmz_layer_dense(16, NMZ_INIT_AUTO);
    nmz_tensor x = NMZ_TENSOR_EMPTY, t = NMZ_TENSOR_EMPTY;
    int64_t in[1] = {4}, bx[2] = {2, 4}, bt[2] = {2, 16};
    nmz_gradcheck_result res;
    int64_t i;
    CHECK(l != NULL);
    if (!l) return;
    g_long_ops = *l->ops;
    g_dense_param = l->ops->param;
    g_long_ops.param = long_param;
    l->ops = &g_long_ops;
    CHECK_OK(nmz_net_create(&net, 1, in, 1));
    CHECK_OK(nmz_net_add(net, l));
    CHECK_OK(nmz_net_set_loss(net, NMZ_LOSS_MSE));
    CHECK_OK(nmz_net_build(net));
    CHECK_OK(nmz_tensor_init(&x, 2, bx));
    CHECK_OK(nmz_tensor_init(&t, 2, bt));
    /* everything 0 (weights, input, targets): every difference is exactly 0, so the worst is the first value
     * compared, the layer's first weight */
    for (i = 0; i < 2; i++) {
        nmz_tensor *v = nmz_layer_param_value(nmz_net_layer(net, 0), (int)i);
        CHECK(v != NULL);
        if (v) memset(v->data, 0, (size_t)v->size * sizeof *v->data);
    }
    CHECK_OK(nmz_net_gradcheck(net, &x, &t, 1e-3, 0, 0, &res));
    CHECK(res.failures == 0 && res.worst_layer == 0 && res.worst_index == 0);
    CHECK(res.worst_param && !strcmp(res.worst_param, k_long_param[0]));
    nmz_tensor_free(&x);
    nmz_tensor_free(&t);
    nmz_net_free(net);
}

const test_case limits_tests[] = {
    {"limits/long_error", test_long_error},
    {"limits/embedding_70000", test_embedding_70000},
    {"limits/attention_1025_heads", test_attention_1025_heads},
    {"limits/conv_100001_filters", test_conv_100001_filters},
    {"limits/recurrent_units", test_recurrent_units},
    {"limits/res_parts_depth", test_res_parts_depth},
    {"limits/join_9_branches", test_join_9_branches},
    {"limits/layer_nomem", test_layer_nomem},
    {"limits/text_line_1002_blocks", test_text_line_1002_blocks},
    {"limits/describe_length", test_describe_length},
    {"limits/gradcheck_80_stats", test_gradcheck_80_stats},
    {"limits/buffers_80", test_buffers_80},
    {"limits/loss_70_heads", test_loss_70_heads},
    {"limits/train_options", test_train_options},
    {"limits/lr_steps_1000", test_lr_steps_1000},
    {"limits/lr_steps_ownership", test_lr_steps_ownership},
    {"limits/train_texts_length", test_train_texts_length},
    {"limits/gradcheck_long_name", test_gradcheck_long_name},
    {"limits/model_texts_whole", test_model_texts_whole},
    {"limits/model_grammar", test_model_grammar},
    {"limits/importance", test_importance},
    {"limits/layernorm_wide_fast", test_layernorm_wide_fast},
    {"limits/conv_work_path", test_conv_work_path},
    {"limits/pool_positions_2p24", test_pool_positions_2p24},
    {"limits/posenc_offset_2p24", test_posenc_offset_2p24},
    {"limits/gather_rows_2p24", test_gather_rows_2p24},
    {NULL, NULL}};
