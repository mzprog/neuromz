/* test_limits_io.c — 2.3.0: no fixed limits in the files, the imports and the backends (see test_limits.c). Each
 * case goes past a cap the library used to have, kept small in memory; a corrupt count that once met a cap now
 * ends at the end of the file, checked in a child process whose address space is limited. */
#include "test.h"
#include "internal.h"
#include "neuromz_backend.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* ------------------------------------------------------------ helpers */

static int write_bytes(const char *path, const void *p, size_t n) {
    FILE *f = fopen(path, "wb");
    int ok;
    if (!f) return 0;
    ok = fwrite(p, 1, n, f) == n;
    return (fclose(f) == 0) && ok;
}

static unsigned char *read_bytes(const char *path, size_t *n) {
    FILE *f = fopen(path, "rb");
    unsigned char *b = NULL;
    long k;
    *n = 0;
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) == 0 && (k = ftell(f)) > 0 && fseek(f, 0, SEEK_SET) == 0 && (b = malloc((size_t)k)) &&
        fread(b, 1, (size_t)k, f) == (size_t)k)
        *n = (size_t)k;
    fclose(f);
    if (!*n) {
        free(b);
        b = NULL;
    }
    return b;
}

static void put_be32(unsigned char *p, uint32_t v) {
    p[0] = (unsigned char)(v >> 24);
    p[1] = (unsigned char)(v >> 16);
    p[2] = (unsigned char)(v >> 8);
    p[3] = (unsigned char)v;
}

/* a text of n copies of c (malloc'd) */
static char *repeat(char c, size_t n) {
    char *s = malloc(n + 1);
    if (s) {
        memset(s, c, n);
        s[n] = 0;
    }
    return s;
}

/* ------------------------------------------------------------ tables (.nmzd, CSV) */

/* a CSV column of 10 050 classes (the tables kept 10 000), one of them a 5000-byte label (.nmzd's strings were
 * 4096 bytes at most): the CSV, then the .nmzd written from it and read back */
static void test_table_classes(void) {
    const int n = 10050;
    char *big = repeat('z', 5000);
    FILE *f = fopen(test_path("limits_io_classes.csv"), "wb");
    nmz_table *t = NULL, *u = NULL;
    int i, ok;
    CHECK(f != NULL && big != NULL);
    if (!f || !big) {
        if (f) fclose(f);
        free(big);
        return;
    }
    fputs("x,label\n", f); /* the labels: k<i>, but the eighth is the long one */
    for (i = 0; i < n; i++) {
        if (i == 7) fprintf(f, "%d,%s\n", i, big);
        else fprintf(f, "%d,k%d\n", i, i);
    }
    fclose(f);
    CHECK_OK(nmz_table_load(&t, test_path("limits_io_classes.csv"), NULL));
    if (t) {
        CHECK(nmz_table_col_classes(t, 1) == n);
        CHECK_OK(nmz_table_save_nmzd(t, 1, test_path("limits_io_classes.nmzd")));
        CHECK_OK(nmz_table_load(&u, test_path("limits_io_classes.nmzd"), NULL));
    }
    if (u) {
        CHECK(nmz_table_col_classes(u, 1) == n && nmz_table_rows(u) == n);
        for (i = 0, ok = 0; i < nmz_table_col_classes(u, 1); i++) {
            const char *c = nmz_table_class_name(u, 1, i);
            ok += c && strlen(c) == 5000 && !strcmp(c, big);
        }
        CHECK(ok == 1);
        CHECK(nmz_table_class_name(u, 1, n - 1) && !strcmp(nmz_table_class_name(u, 1, n - 1), "k10049"));
    }
    nmz_table_free(t);
    nmz_table_free(u);
    free(big);
}

/* 300 target columns, each with its own scaling mode (at most 256 before) */
static void test_target_modes(void) {
    enum { ROWS = 12, NT = 300, COLS = NT + 1 };
    float *v = malloc(sizeof(float) * ROWS * COLS);
    char *modes = malloc(NT * 5 + 8); /* (and ",none" below) */
    nmz_table *t = NULL;
    nmz_dataset *d = NULL;
    nmz_select sel = nmz_select_defaults();
    nmz_window_opts w = nmz_window_defaults();
    int c, ok = 1;
    int64_t r;
    CHECK(v && modes);
    if (!v || !modes) {
        free(v);
        free(modes);
        return;
    }
    for (r = 0; r < ROWS; r++)
        for (c = 0; c < COLS; c++) v[r * COLS + c] = (float)(r + 1) * (float)(c + 1);
    for (c = 0, modes[0] = 0; c < NT; c++) strcat(modes, c % 2 ? "none," : "same,");
    modes[strlen(modes) - 1] = 0;
    CHECK_OK(nmz_table_create(&t, ROWS, COLS, v, NULL));
    if (t) {
        sel.inputs = "0";
        sel.targets = "1-300";
        sel.header = 0;
        w.window = 3;
        w.scale = NMZ_WSCALE_MINMAX;
        w.target_modes = modes;
        CHECK_OK(nmz_table_windows(t, &sel, &w, &d));
    }
    if (d) { /* window k: rows k..k+2 of column 0 (k+1..k+3): min k+1, max k+3; target row k+2 */
        CHECK(d->n_samples == ROWS - 2 && d->n_outputs == NT);
        for (r = 0; r < d->n_samples; r++)
            for (c = 0; c < NT; c++) {
                double raw = (double)(r + 3) * (c + 2), want = c % 2 ? raw : (raw - (r + 1)) / 2.0;
                if (fabs(d->y[(size_t)r * NT + c] - want) > 1e-4 * (1 + fabs(want))) ok = 0;
            }
        CHECK(ok);
    }
    /* one too many modes: refused, saying how many */
    if (t) {
        strcat(modes, ",none");
        nmz_dataset_free(d);
        d = NULL;
        CHECK_STATUS(nmz_table_windows(t, &sel, &w, &d), NMZ_ERR_ARG);
        CHECK(strstr(nmz_last_error(), "301 target scaling modes for 300") != NULL);
    }
    nmz_dataset_free(d);
    nmz_table_free(t);
    free(v);
    free(modes);
}

/* ------------------------------------------------------------ model files (.nmz) */

/* 100 001 class names (at most 100 000 were read) and one of 5000 bytes (at most 4096 were saved) */
static void test_model_classes(void) {
    const int n = 100001;
    int i;
    int64_t in = 1;
    nmz_net *net = NULL, *back = NULL;
    char **names = calloc((size_t)n, sizeof *names), *big = repeat('q', 5000);
    CHECK(names && big);
    for (i = 0; names && big && i < n; i++) names[i] = i == 3 ? big : nmz__aprintf("class %d", i);
    if (names && big && nmz_net_create(&net, 1, &in, 1) == NMZ_OK) {
        nmz_net_add_dense(net, n, NMZ_ACT_SOFTMAX, NMZ_INIT_AUTO);
        nmz_net_set_loss(net, NMZ_LOSS_CROSS_ENTROPY);
        CHECK_OK(nmz_net_build(net));
        CHECK_OK(nmz_net_set_class_names(net, n, (const char *const *)names));
        CHECK_OK(nmz_net_save(net, test_path("limits_io_classes.nmz")));
        CHECK_OK(nmz_net_load(&back, test_path("limits_io_classes.nmz")));
        if (back) {
            CHECK(nmz_net_class_name(back, n - 1) && !strcmp(nmz_net_class_name(back, n - 1), "class 100000"));
            CHECK(nmz_net_class_name(back, 3) && !strcmp(nmz_net_class_name(back, 3), big));
        }
    }
    nmz_net_free(net);
    nmz_net_free(back);
    for (i = 0; names && i < n; i++)
        if (names[i] != big) free(names[i]);
    free(names);
    free(big);
}

/* a model file whose class count or a name's length was made huge: the reader stops at the end of the file
 * (a format error) without asking for the memory the count says */
typedef struct corrupt_case {
    const char *path;
    size_t at;     /* the u32 to change */
    uint32_t to;
} corrupt_case;

static int load_is_format_error(void *arg) {
    const corrupt_case *c = arg;
    nmz_net *net = NULL;
    size_t n;
    unsigned char *b = read_bytes(c->path, &n);
    char *copy;
    nmz_status s;
    if (!b || c->at + 4 > n) return 0;
    b[c->at] = (unsigned char)c->to;
    b[c->at + 1] = (unsigned char)(c->to >> 8);
    b[c->at + 2] = (unsigned char)(c->to >> 16);
    b[c->at + 3] = (unsigned char)(c->to >> 24);
    copy = nmz__aprintf("%s.bad", c->path);
    if (!copy || !write_bytes(copy, b, n)) return 0;
    s = nmz_net_load(&net, copy);
    nmz_net_free(net);
    free(b);
    remove(copy);
    free(copy);
    return s == NMZ_ERR_FORMAT;
}

static void test_model_corrupt_counts(void) {
    const char *names[2] = {"alpha", "beta"};
    const char *path = test_path("limits_io_two.nmz");
    int r;
    int64_t in = 1;
    nmz_net *net = NULL;
    unsigned char *b;
    size_t n, i, at = 0;
    corrupt_case c;
    if (nmz_net_create(&net, 1, &in, 1) != NMZ_OK) return;
    nmz_net_add_dense(net, 2, NMZ_ACT_SOFTMAX, NMZ_INIT_AUTO);
    nmz_net_set_loss(net, NMZ_LOSS_CROSS_ENTROPY);
    CHECK_OK(nmz_net_build(net));
    CHECK_OK(nmz_net_set_class_names(net, 2, names));
    CHECK_OK(nmz_net_save(net, path));
    nmz_net_free(net);
    b = read_bytes(path, &n);
    for (i = 4; b && i + 9 <= n; i++) /* u32 2, then u32 5 "alpha" */
        if (!memcmp(b + i, "\x05\x00\x00\x00" "alpha", 9) && !memcmp(b + i - 4, "\x02\x00\x00\x00", 4)) at = i - 4;
    free(b);
    CHECK(at > 0);
    if (!at) return;
    c.path = path;
    c.at = at; /* 2^31 - 1 classes */
    c.to = 0x7fffffffu;
    r = test_limited((size_t)64 << 20, load_is_format_error, &c);
    if (r >= 0) CHECK(r == 1);
    c.at = at + 4; /* a name of 4 GiB */
    c.to = 0xfffffff0u;
    r = test_limited((size_t)64 << 20, load_is_format_error, &c);
    if (r >= 0) CHECK(r == 1);
    if (r < 0) test_note("(the corrupt counts ran in this process: no address-space limit here)");
    if (r < 0) {
        c.at = at;
        c.to = 0x7fffffffu;
        CHECK(load_is_format_error(&c));
    }
}

/* ------------------------------------------------------------ images (PNG) */

/* 1 x 100 001 pixels (the reader took sides of 100 000, the writer 65 535), and 1100 x 1000 pixels, whose stream
 * takes two IDAT chunks of the writer's 1 MiB */
static void test_png_sizes(void) {
    static const int sizes[2][2] = {{1, 100001}, {1000, 1100}};
    int k;
    for (k = 0; k < 2; k++) {
        const int H = sizes[k][0], W = sizes[k][1];
        size_t npx = (size_t)H * W, i, n = 0, at = 8;
        float *px = malloc(npx * sizeof *px), *back = malloc(npx * sizeof *back);
        unsigned char *png = NULL;
        int idat = 0, ok = 1;
        CHECK(px && back);
        if (!px || !back) {
            free(px);
            free(back);
            return;
        }
        for (i = 0; i < npx; i++) px[i] = (float)((i * 7) % 256) / 255.0f;
        CHECK_OK(nmz_image_encode(px, 1, H, W, &png, &n));
        while (png && at + 12 <= n) { /* the chunks */
            uint32_t len = (uint32_t)png[at] << 24 | (uint32_t)png[at + 1] << 16 | (uint32_t)png[at + 2] << 8 | png[at + 3];
            idat += !memcmp(png + at + 4, "IDAT", 4);
            at += (size_t)len + 12;
        }
        CHECK(png && at == n);
        CHECK(idat == (k == 0 ? 1 : 2));
        CHECK_OK(nmz_image_decode(png, n, 1, H, W, 0, back));
        for (i = 0; i < npx; i++)
            if (fabs(back[i] - px[i]) > 0.5 / 255) ok = 0;
        CHECK(ok);
        free(png);
        free(px);
        free(back);
    }
}

/* a PNG that says it is 30 000 x 30 000 (once refused at 64 million pixels): what it would take is asked for, and
 * refused as memory, not as a size */
static int huge_png_is_nomem(void *arg) {
    unsigned char b[8 + 25 + 12 + 1 + 12];
    float out[1];
    size_t at = 8;
    nmz_status s;
    (void)arg;
    memcpy(b, "\x89PNG\r\n\x1a\n", 8);
    put_be32(b + at, 13);
    memcpy(b + at + 4, "IHDR", 4);
    put_be32(b + at + 8, 30000);
    put_be32(b + at + 12, 30000);
    b[at + 16] = 8;
    b[at + 17] = 0;
    b[at + 18] = b[at + 19] = b[at + 20] = 0;
    put_be32(b + at + 21, nmz__crc32(0, b + at + 4, 17));
    at += 25;
    put_be32(b + at, 1);
    memcpy(b + at + 4, "IDAT", 4);
    b[at + 8] = 0x78;
    put_be32(b + at + 9, nmz__crc32(0, b + at + 4, 5));
    at += 13;
    put_be32(b + at, 0);
    memcpy(b + at + 4, "IEND", 4);
    put_be32(b + at + 8, nmz__crc32(0, b + at + 4, 4));
    at += 12;
    s = nmz_image_decode(b, at, 1, 30000, 30000, 0, out); /* (out is never reached) */
    return s == NMZ_ERR_NOMEM;
}

static void test_png_huge(void) {
    int r = test_limited((size_t)256 << 20, huge_png_is_nomem, NULL);
    if (r < 0) test_note("(not run: no address-space limit here)");
    else CHECK(r == 1);
}

/* ------------------------------------------------------------ datasets (IDX, CIFAR-10) */

/* IDX images of 1 x 5000 pixels (sides were at most 4096) */
static void test_idx_wide(void) {
    unsigned char *img = malloc(16 + 5000), lab[9];
    nmz_dataset *d = NULL;
    int i;
    CHECK(img != NULL);
    if (!img) return;
    put_be32(img, 0x00000803u);
    put_be32(img + 4, 1);
    put_be32(img + 8, 1);
    put_be32(img + 12, 5000);
    for (i = 0; i < 5000; i++) img[16 + i] = (unsigned char)(i % 251);
    put_be32(lab, 0x00000801u);
    put_be32(lab + 4, 1);
    lab[8] = 3;
    CHECK(write_bytes(test_path("limits_io_wide.idx3"), img, 16 + 5000));
    CHECK(write_bytes(test_path("limits_io_wide.idx1"), lab, 9));
    CHECK_OK(nmz_dataset_load_idx(&d, test_path("limits_io_wide.idx3"), test_path("limits_io_wide.idx1"), 0));
    if (d) CHECK(d->n_samples == 1 && d->n_inputs == 5000 && d->x[4999] == (float)(4999 % 251));
    nmz_dataset_free(d);
    free(img);
}

/* 70 CIFAR-10 files of one image each (at most 64 files were read) */
static void test_cifar_files(void) {
    enum { N = 70 };
    char *paths[N];
    unsigned char rec[3073];
    nmz_dataset *d = NULL;
    int i, made = 1;
    for (i = 0; i < N; i++) {
        char name[48];
        snprintf(name, sizeof name, "limits_io_cifar_%d.bin", i);
        paths[i] = nmz__strdup(test_path(name));
        memset(rec, i, sizeof rec);
        rec[0] = (unsigned char)(i % 10);
        made &= paths[i] && write_bytes(paths[i], rec, sizeof rec);
    }
    CHECK(made);
    if (made) CHECK_OK(nmz_dataset_load_cifar10(&d, (const char *const *)paths, N, 0));
    if (d) CHECK(d->n_samples == N && d->x[(size_t)69 * 3072] == 69.0f && d->y[(size_t)69 * 10 + 9] == 1.0f);
    nmz_dataset_free(d);
    for (i = 0; i < N; i++) {
        if (paths[i]) remove(paths[i]);
        free(paths[i]);
    }
}

/* ------------------------------------------------------------ weights files (safetensors, imports) */

static const char k_st_header[] =
    "{\"deep\":{\"dtype\":\"F32\",\"shape\":[1,1,1,1,1,1,1,1,1],\"data_offsets\":[0,4]},"
    "\"flat\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[4,12]}}";

static int write_safetensors(const char *path) {
    size_t hn = sizeof k_st_header - 1, i;
    unsigned char *b = malloc(8 + hn + 12);
    float vals[3] = {1.5f, 2.0f, -3.0f};
    int ok;
    if (!b) return 0;
    for (i = 0; i < 8; i++) b[i] = (unsigned char)((uint64_t)hn >> (8 * i));
    memcpy(b + 8, k_st_header, hn);
    memcpy(b + 8 + hn, vals, 12); /* (a little-endian machine's floats, as the tests run) */
    ok = write_bytes(path, b, 8 + hn + 12);
    free(b);
    return ok;
}

/* a tensor of 9 dimensions (the header failed to parse past 8): the file opens, the 9-dimension tensor reads, and
 * only the public 8-dimension shape refuses it, saying so */
static void test_safetensors_rank9(void) {
    nmz_safetensors *st = NULL;
    int rank = 0, i;
    int64_t shape[8];
    const char *dt = NULL;
    float v[2] = {0, 0};
    CHECK(write_safetensors(test_path("limits_io_rank9.safetensors")));
    CHECK_OK(nmz_safetensors_open(&st, test_path("limits_io_rank9.safetensors")));
    if (!st) return;
    CHECK(nmz_safetensors_count(st) == 2);
    i = nmz_safetensors_find(st, "flat");
    CHECK_OK(nmz_safetensors_info(st, i, &rank, shape, &dt));
    CHECK(rank == 1 && shape[0] == 2 && dt && !strcmp(dt, "F32"));
    i = nmz_safetensors_find(st, "deep");
    CHECK_STATUS(nmz_safetensors_info(st, i, &rank, shape, &dt), NMZ_ERR_UNSUPPORTED);
    CHECK_OK(nmz_safetensors_read_f32(st, i, v, 1));
    CHECK(v[0] == 1.5f);
    nmz_safetensors_close(st);
}

/* an import's files under a folder whose path is past 1300 bytes (nmz_import_file held 1200) */
static void test_import_files_long_path(void) {
    char *dir = nmz__strdup(test_path("limits_io_deep")), *seg = repeat('d', 100), *file = NULL, rel[64];
    nmz_import_file *files = NULL;
    int n = 0, k, made;
    CHECK(dir && seg);
    made = dir && seg && test_mkdir(dir);
    for (k = 0; made && k < 13; k++) {
        char *next = nmz__aprintf("%s/%s%d", dir, seg, k);
        free(dir);
        dir = next;
        made = dir && test_mkdir(dir);
    }
    CHECK(made && strlen(dir) > 1300);
    if (made) {
        char *cfg = nmz__aprintf("%s/config.json", dir);
        int found = 0;
        file = nmz__aprintf("%s/model.safetensors", dir);
        CHECK(file && write_safetensors(file) && cfg && write_bytes(cfg, "{}", 2));
        CHECK_OK(nmz_import_files(dir, &files, &n, rel, sizeof rel));
        for (k = 0; files && k < n; k++)
            found += strlen(files[k].path) > 1300 && !strcmp(files[k].path, file) && !strcmp(files[k].rel, "model.safetensors");
        CHECK(found == 1);
        free(files);
        files = NULL;
        /* import_rel too small: refused, saying how much it needs */
        CHECK_STATUS(nmz_import_files(dir, &files, &n, rel, 1), NMZ_ERR_ARG);
        free(files);
        if (file) remove(file);
        if (cfg) remove(cfg);
        free(cfg);
    }
    free(file);
    free(dir);
    free(seg);
}

/* ------------------------------------------------------------ backends */

/* ten backends registered (the registry held 8 with its 3 built-ins) */
static int register_ten(void *arg) {
    static nmz_backend be[10];
    static char names[10][24];
    int i, base = nmz_backend_count();
    (void)arg;
    for (i = 0; i < 10; i++) {
        memset(&be[i], 0, sizeof be[i]);
        snprintf(names[i], sizeof names[i], "limits-io-%d", i);
        be[i].abi = NMZ_BACKEND_ABI;
        be[i].name = names[i];
        be[i].summary = "a test's table";
        be[i].host_memory = 1;
        if (nmz_backend_register(&be[i]) != NMZ_OK) return 0;
    }
    return nmz_backend_count() == base + 10 && nmz_backend_name(base + 9) &&
           !strcmp(nmz_backend_name(base + 9), "limits-io-9") && nmz_backend_register(&be[3]) == NMZ_ERR_ARG;
}

static void test_backends_ten(void) {
    int r = test_limited((size_t)256 << 20, register_ten, NULL); /* (in a child: the registry stays as it was) */
    if (r < 0) test_note("(not run: no child process here)");
    else CHECK(r == 1);
}

/* a table whose info gives texts of its own, longer than the old arrays (device 128 bytes, cudnn 32, cudnn_reason
 * 192), from a buffer it changes at every call */
static char g_info_text[3][700];
static void long_info(const nmz_backend *be, nmz_device_info *out) {
    static int calls;
    int k;
    (void)be;
    calls++;
    for (k = 0; k < 3; k++) {
        memset(g_info_text[k], 'a' + k + calls % 2, sizeof g_info_text[k] - 1); /* (another letter each call) */
        g_info_text[k][sizeof g_info_text[k] - 1] = '\0';
    }
    out->device = g_info_text[0];
    out->cudnn = g_info_text[1];
    out->cudnn_reason = g_info_text[2];
    out->cudnn_convs = (int64_t)1 << 40; /* (an int64_t: an unsigned long long before 2.3.0) */
}

/* an init that fails with a reason of 3,000 bytes (2.3 before: cut to the 1,024-byte buffer it was given) */
static nmz_status long_init(const nmz_backend *be) {
    char why[3001];
    (void)be;
    memset(why, 'r', 3000);
    why[3000] = '\0';
    memcpy(why + 2990, "the reason", 10);
    return nmz_backend_error(NMZ_ERR_UNSUPPORTED, "%s", why);
}

/* nmz_device_info's texts whole (2.3.0: arrays of 16 to 256 bytes that cut them before): a registered table of a
 * name past 16 bytes and its device's texts past theirs, kept by the library (unchanged when the table's own buffer
 * changes), and a reason past 1,024 bytes, also in the note (256 before) */
static int device_texts(void *arg) {
    static nmz_backend be[2];
    static const char long_name[] = "a-backend-whose-name-is-longer-than-sixteen-bytes";
    nmz_device_info a, b;
    int ok = 1;
    (void)arg;
    memset(be, 0, sizeof be);
    be[0].abi = be[1].abi = NMZ_BACKEND_ABI;
    be[0].name = long_name;
    be[0].summary = be[1].summary = "a test's table";
    be[0].host_memory = 1;
    be[0].info = long_info;
    be[1].name = "limits-io-noinit"; /* (a device's table: its init runs when it is first asked for) */
    be[1].init = long_init;
    if (nmz_backend_register(&be[0]) != NMZ_OK || nmz_backend_register(&be[1]) != NMZ_OK) return 0;
    if (nmz_backend_query(long_name, &a) != NMZ_OK) return 0;
    ok &= !strcmp(a.backend, long_name) && strlen(a.device) == 699 && strlen(a.cudnn) == 699 &&
          strlen(a.cudnn_reason) == 699 && a.cudnn_convs == (int64_t)1 << 40 && !strcmp(a.note, "available");
    ok &= nmz_backend_query(long_name, &b) == NMZ_OK && a.device[0] != b.device[0]; /* the second call's */
    ok &= a.device[0] == 'a' + 1 && strspn(a.device, "b") == 699; /* the first's, kept whole */
    ok &= nmz_backend_query("limits-io-noinit", &b) == NMZ_ERR_UNSUPPORTED && strlen(b.note) == 3000 &&
          !strcmp(b.note + 2990, "the reason") && strstr(nmz_last_error(), "the reason") != NULL;
    ok &= b.device && !b.device[0] && b.cudnn && !b.cudnn[0] && b.gpu_driver && !b.gpu_driver[0]; /* "", never NULL */
    ok &= nmz_backend_query("a-name-no-backend-has-of-more-than-sixteen-bytes", &b) == NMZ_ERR_UNSUPPORTED &&
          !strcmp(b.backend, "a-name-no-backend-has-of-more-than-sixteen-bytes") && !strcmp(b.note, "unknown backend");
    return ok;
}

static void test_device_texts_whole(void) {
    int r = test_limited((size_t)256 << 20, device_texts, NULL); /* (in a child: the registry stays as it was) */
    if (r < 0) test_note("(not run: no child process here)");
    else CHECK(r == 1);
}

/* the cuDNN directory at any length (2.3 before: 1,023 bytes, the CUDA module's buffer; a longer one was refused,
 * and a longer NMZ_CUDNN_PATH ignored): the module asks for its length and reads it whole */
static void test_cudnn_path_long(void) {
    char *dir = malloc(5001), *got = malloc(5001), small[8];
    size_t i;
    if (!dir || !got) {
        free(dir);
        free(got);
        return;
    }
    for (i = 0; i < 5000; i++) dir[i] = i % 100 == 0 ? '/' : (char)('a' + i % 26);
    dir[5000] = '\0';
    CHECK_OK(nmz_cudnn_path_set(dir));
    CHECK(nmz__cudnn_path(NULL, 0) == 5000);
    CHECK(nmz__cudnn_path(got, 5001) == 5000 && !strcmp(got, dir));
    CHECK(nmz__cudnn_path(small, sizeof small) == 5000 && strlen(small) == 7); /* cut to the buffer, the length whole */
    CHECK_OK(nmz_cudnn_path_set(NULL));
    CHECK(nmz__cudnn_path(got, 5001) == 0 || getenv("NMZ_CUDNN_PATH")); /* (none: the system's search) */
    free(dir);
    free(got);
}

const test_case limits_io_tests[] = {
    {"limits_io/table_classes", test_table_classes},
    {"limits_io/target_modes", test_target_modes},
    {"limits_io/model_classes", test_model_classes},
    {"limits_io/model_corrupt_counts", test_model_corrupt_counts},
    {"limits_io/png_sizes", test_png_sizes},
    {"limits_io/png_huge", test_png_huge},
    {"limits_io/idx_wide", test_idx_wide},
    {"limits_io/cifar_files", test_cifar_files},
    {"limits_io/safetensors_rank9", test_safetensors_rank9},
    {"limits_io/import_files_long_path", test_import_files_long_path},
    {"limits_io/backends_ten", test_backends_ten},
    {"limits_io/device_texts_whole", test_device_texts_whole},
    {"limits_io/cudnn_path_long", test_cudnn_path_long},
    {NULL, NULL}};
