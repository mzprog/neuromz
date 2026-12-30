/* test_formats64.c — 64-bit sizes (2.3.0): their arithmetic past 2^31 and 2^32 (nothing that large allocated), the
 * files written before (tests/data/pre5b, by the library at f562ff6) read and written again byte for byte, format 4
 * (.nmz) and version 3 (.nmzd) written only when a size needs them, and read back. */
#include "test.h"

#include <stdlib.h>
#include <string.h>

#include "golden_models.h"
#include "internal.h"

#define PRE5B "tests/data/pre5b/"

/* the .nmz files of tests/data/pre5b */
static const char *const k_models[] = {
    "fixture_v2_xor",       "fixture_v2_xor.structure",       "fixture_v3_2.0.0_text_transformer",
    "fixture_v3_2.0.0_text_transformer.structure",           "fixture_v3_iris",
    "fixture_v3_iris.structure",                              "fixture_v3_names_ar",
    "fixture_v3_names_ar.structure",                          "fixture_v3_names_en",
    "fixture_v3_names_en.structure",                          "mlp_heads",
    "mlp_heads.noopt",      "mlp_heads.structure",            "cnn_sgd",
    "cnn_sgd.structure",    "adamw_feature",                  "char_lstm",
    "char_lstm.structure",  "bpe_block",                      "diffusion",
    "checkpoint",           "checkpoint.resaved",             "series"};
/* its .nmzd files, with the header argument they were saved with */
static const struct {
    const char *name;
    int header;
} k_tables[] = {{"numbers", 1}, {"labels", -1}, {"f64", 1}, {"undecided", -2}};

static unsigned char *read_all(const char *path, size_t *n) {
    FILE *f = fopen(path, "rb");
    unsigned char *b = NULL;
    long len;
    *n = 0;
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) == 0 && (len = ftell(f)) > 0 && fseek(f, 0, SEEK_SET) == 0 &&
        (b = malloc((size_t)len)) != NULL) {
        if (fread(b, 1, (size_t)len, f) == (size_t)len)
            *n = (size_t)len;
        else {
            free(b);
            b = NULL;
        }
    }
    fclose(f);
    return b;
}

/* 1 when the two files hold the same bytes */
static int same_file(const char *a, const char *b) {
    size_t na, nb;
    unsigned char *x = read_all(a, &na), *y = read_all(b, &nb);
    int same = x && y && na == nb && memcmp(x, y, na) == 0;
    free(x);
    free(y);
    return same;
}

/* the u32 at byte 8 of a file: an .nmz's or an .nmzd's version */
static unsigned file_version(const char *path) {
    size_t n;
    unsigned char *b = read_all(path, &n);
    unsigned v = b && n >= 12 ? (unsigned)b[8] | (unsigned)b[9] << 8 | (unsigned)b[10] << 16 | (unsigned)b[11] << 24
                              : 0u;
    free(b);
    return v;
}

static const char *pre5b(const char *name, const char *ext) {
    static char buf[2][512];
    static int slot;
    char *b = buf[slot++ % 2];
    snprintf(b, sizeof buf[0], PRE5B "%s.%s", name, ext);
    return b;
}

static int is_structure(const char *name) { return strstr(name, ".structure") != NULL; }

/* the file a model saves after it is read from pre5b's name: the same, but for a checkpoint inside an epoch, which
 * a model read from a file does not keep (pre5b's library wrote checkpoint.resaved.nmz so) */
static const char *resaved(const char *name) {
    return pre5b(strcmp(name, "checkpoint") ? name : "checkpoint.resaved", "nmz");
}

/* ------------------------------------------------------------ sizes */

static void test_shape_size_past_32_bits(void) {
    int64_t n = 0;
    const int64_t s31[2] = {65536, 32768}, s32[2] = {65536, 65536}, s33[3] = {3, 65536, 65537};
    const int64_t big[4] = {(int64_t)1 << 20, (int64_t)1 << 20, 1024, 2}; /* 2^51 values */
    const int64_t past_bytes[1] = {(int64_t)1 << 62};                     /* 2^64 bytes as floats */
    const int64_t past_int64[3] = {(int64_t)1 << 31, (int64_t)1 << 31, 4};
    CHECK_OK(nmz__shape_size(2, s31, &n));
    CHECK(n == (int64_t)1 << 31);
    CHECK_OK(nmz__shape_size(2, s32, &n));
    CHECK(n == (int64_t)1 << 32);
    CHECK_OK(nmz__shape_size(3, s33, &n));
    CHECK(n == (int64_t)3 * 65536 * 65537);
    CHECK_OK(nmz__shape_size(4, big, &n));
    CHECK(n == (int64_t)1 << 51);
    if (sizeof(size_t) >= 8) {
        CHECK_STATUS(nmz__shape_size(1, past_bytes, &n), NMZ_ERR_SHAPE);
        CHECK_MSG(strstr(nmz_last_error(), "tensor too large") != NULL, "%s", nmz_last_error());
    }
    CHECK_STATUS(nmz__shape_size(3, past_int64, &n), NMZ_ERR_SHAPE);
    CHECK_MSG(strstr(nmz_last_error(), "2147483648 x 2147483648 x 4") != NULL, "%s", nmz_last_error());
    /* the checked products */
    CHECK(nmz__mul64((int64_t)1 << 31, (int64_t)1 << 31) == (int64_t)1 << 62);
    CHECK(nmz__mul64((int64_t)1 << 32, (int64_t)1 << 31) == -1);
    CHECK(nmz__mul64(INT64_MAX, 1) == INT64_MAX);
    CHECK(nmz__mul64(-1, 2) == -1);
    CHECK(nmz__add64(INT64_MAX - 1, 1) == INT64_MAX);
    CHECK(nmz__add64(INT64_MAX, 1) == -1);
    CHECK(nmz__mul_sat((size_t)1 << 40, (size_t)1 << 30) == SIZE_MAX || sizeof(size_t) < 8);
}

/* a tensor's shape, rows, columns, strides and byte size past 2^31 and 2^32 values, nothing allocated */
static void test_tensor_strides_past_32_bits(void) {
    nmz_tensor t = NMZ_TENSOR_EMPTY;
    const int64_t shape[3] = {3, 65536, 65537}; /* 12,885,098,496 values */
    int64_t row_stride, last;
    CHECK_OK(nmz__tensor_shape_only(&t, 3, shape));
    CHECK(t.size == (int64_t)3 * 65536 * 65537);
    CHECK(t.size > UINT32_MAX);
    CHECK(nmz_tensor_cols(&t) == 65537);
    CHECK(nmz_tensor_rows(&t) == (int64_t)3 * 65536);
    row_stride = t.shape[1] * t.shape[2]; /* elements from one [i] to the next */
    CHECK(row_stride == (int64_t)65536 * 65537);
    last = (t.shape[0] - 1) * row_stride + (t.shape[1] - 1) * t.shape[2] + (t.shape[2] - 1);
    CHECK(last == t.size - 1);
    CHECK((uint64_t)t.size * sizeof(float) == (uint64_t)12885098496ull * 4u);
    CHECK(t.data == NULL && t.capacity == 0);
    nmz_tensor_free(&t);
}

/* the memory a plan counts, for batches past 2^31 and 2^32 rows: no int product wraps */
static void test_memory_plans_past_32_bits(void) {
    nmz_net *net = NULL;
    const int64_t in = 4;
    const int64_t row_shape[1] = {4096};
    size_t m1, m2, m3;
    CHECK(nmz__plan_floats((int64_t)1 << 20, 1, row_shape, 1) == (size_t)1 << 32);
    CHECK(nmz__plan_floats((int64_t)1 << 31, 1, row_shape, 1) == (size_t)1 << 43);
    CHECK_OK(nmz_net_create(&net, 1, &in, 3));
    if (!net) return;
    CHECK_OK(nmz_net_add_dense(net, 16, NMZ_ACT_RELU, NMZ_INIT_AUTO));
    CHECK_OK(nmz_net_add_dense(net, 4, NMZ_ACT_LINEAR, NMZ_INIT_AUTO));
    CHECK_OK(nmz_net_build(net));
    m1 = nmz_net_train_memory(net, (int64_t)1 << 20, 0);
    m2 = nmz_net_train_memory(net, (int64_t)1 << 31, 0);
    m3 = nmz_net_train_memory(net, (int64_t)1 << 32, 0);
    CHECK(m1 > 0 && m2 > m1 && m3 > m2);
    /* (the weights' fixed part is small: the rest grows with the batch) */
    CHECK_MSG(m2 / 2048 > m1 * 99 / 100 && m2 / 2048 < m1 * 101 / 100, "%zu %zu", m1, m2);
    CHECK_MSG(m3 / 2 > m2 * 99 / 100 && m3 / 2 < m2 * 101 / 100, "%zu %zu", m2, m3);
    nmz_net_free(net);
}

/* a tensor past 2^31 values is refused by the memory check only (never by a fixed cap) */
static void test_big_tensor_memory_check_only(void) {
    nmz_tensor t = NMZ_TENSOR_EMPTY;
    const int64_t shape[2] = {65536, 32769}; /* 2,147,549,184 values: past the old 2^31 */
    nmz_memory_limit(nmz_memory_used() + ((size_t)64 << 20));
    CHECK_STATUS(nmz_tensor_init(&t, 2, shape), NMZ_ERR_NOMEM);
    CHECK_MSG(strstr(nmz_last_error(), "out of memory allocating 2147549184 floats (the library's memory limit)") !=
                  NULL,
              "%s", nmz_last_error());
    nmz_memory_limit(0);
    CHECK(t.data == NULL);
    nmz_tensor_free(&t);
}

/* ------------------------------------------------------------ files */

/* every pre5b model read and written again: the same bytes (and copied piece by piece: the same bytes) */
static void test_pre5b_models_reload(void) {
    size_t i;
    for (i = 0; i < sizeof k_models / sizeof k_models[0]; i++) {
        const char *src = pre5b(k_models[i], "nmz"), *out = test_path("f64_reload.nmz");
        nmz_net *net = NULL;
        CHECK_MSG(file_version(src) == 3u, "%s", src);
        CHECK_OK(nmz_net_load(&net, src));
        if (!net) continue;
        CHECK_OK(nmz_net_save_ex(net, out, is_structure(k_models[i]) ? NMZ_SAVE_STRUCTURE : 0));
        CHECK_MSG(same_file(resaved(k_models[i]), out), "%s: saved again, other bytes", k_models[i]);
        nmz_net_free(net);
        net = NULL;
        CHECK_OK(nmz_file_copy(src, out, 0));
        CHECK_MSG(same_file(src, out), "%s: copied, other bytes", k_models[i]);
        CHECK_OK(nmz_net_load_structure(&net, src));
        nmz_net_free(net);
        remove(out);
    }
}

/* the fixtures of tests/data (2.0.0 to 2.3.0-dev, formats 2 and 3) read and saved: pre5b's bytes */
static void test_fixtures_as_before(void) {
    static const char *const fx[] = {"v2_xor", "v3_2.0.0_text_transformer", "v3_iris", "v3_names_ar", "v3_names_en"};
    size_t i;
    for (i = 0; i < sizeof fx / sizeof fx[0]; i++) {
        char in[256], name[256];
        nmz_net *net = NULL;
        const char *out = test_path("f64_fixture.nmz");
        snprintf(in, sizeof in, "tests/data/%s.nmz", fx[i]);
        CHECK_OK(nmz_net_load(&net, in));
        if (!net) continue;
        snprintf(name, sizeof name, "fixture_%s", fx[i]);
        CHECK_OK(nmz_net_save(net, out));
        CHECK_MSG(same_file(pre5b(name, "nmz"), out), "%s", in);
        CHECK_OK(nmz_net_save_ex(net, out, NMZ_SAVE_STRUCTURE));
        snprintf(name, sizeof name, "fixture_%s.structure", fx[i]);
        CHECK_MSG(same_file(pre5b(name, "nmz"), out), "%s (structure)", in);
        nmz_net_free(net);
        remove(out);
    }
}

/* the same models and tables built again: the bytes pre5b's library wrote (format 3, .nmzd 1 and 2) */
static void test_fresh_files_as_before(void) {
    static char list[16384];
    const char *dir = test_path("");
    char *line, *next;
    int i;
    list[0] = '\0';
    for (i = 0; i < golden_model_count(); i++)
        CHECK_MSG(golden_model_write(i, dir, list, sizeof list) == NMZ_OK, "%s: %s", golden_model_name(i),
                  nmz_last_error());
    for (i = 0; i < golden_table_count(); i++)
        CHECK_MSG(golden_table_write(i, dir, list, sizeof list) == NMZ_OK, "%s: %s", golden_table_name(i),
                  nmz_last_error());
    for (line = list; *line; line = next) {
        char a[sizeof list + 512], b[sizeof list + 512]; /* (a line of the list, after a folder) */
        next = strchr(line, '\n');
        if (!next) break;
        *next++ = '\0';
        snprintf(a, sizeof a, "%s%s", dir, line);
        snprintf(b, sizeof b, PRE5B "%s", line);
        CHECK_MSG(same_file(a, b), "%s: other bytes than pre5b's", line);
        CHECK_MSG(file_version(a) == file_version(b), "%s", line);
        remove(a);
    }
}

/* pre5b's tables read and written again: the same bytes */
static void test_pre5b_tables_reload(void) {
    size_t i;
    for (i = 0; i < sizeof k_tables / sizeof k_tables[0]; i++) {
        const char *src = pre5b(k_tables[i].name, "nmzd"), *out = test_path("f64_reload.nmzd");
        nmz_table *t = NULL;
        CHECK_OK(nmz_table_load(&t, src, NULL));
        if (!t) continue;
        CHECK_OK(nmz_table_save_nmzd_f64(t, k_tables[i].header, "auto", out));
        CHECK_MSG(same_file(src, out), "%s", src);
        CHECK(file_version(out) == file_version(src) && file_version(out) <= 2u);
        nmz_table_free(t);
        remove(out);
    }
}

/* every pre5b model in format 4 (forced: the sizes would fit format 3), read back, copied, and written again in
 * format 3: the bytes it had (the optimizer's state, still in the format-4 file, read back for format 3) */
static void test_format4_round_trip(void) {
    size_t i;
    for (i = 0; i < sizeof k_models / sizeof k_models[0]; i++) {
        const char *src = pre5b(k_models[i], "nmz"), *wide = test_path("f64_wide.nmz"), *back = test_path("f64_back.nmz");
        const char *copy = test_path("f64_wide_copy.nmz");
        const unsigned flags = is_structure(k_models[i]) ? NMZ_SAVE_STRUCTURE : 0;
        nmz_net *net = NULL, *w = NULL;
        CHECK_OK(nmz_net_load(&net, src));
        if (!net) continue;
        nmz__test_wide_formats(1);
        CHECK_OK(nmz_net_save_ex(net, wide, flags));
        nmz__test_wide_formats(0);
        CHECK_MSG(file_version(wide) == 4u, "%s", k_models[i]);
        CHECK_OK(nmz_net_load(&w, wide));
        if (w) {
            CHECK(nmz_net_param_count(w) == nmz_net_param_count(net));
            CHECK_OK(nmz_net_save_ex(w, back, flags)); /* format 3 again */
            CHECK_MSG(same_file(resaved(k_models[i]), back), "%s: format 4 and back, other bytes", k_models[i]);
            CHECK(file_version(back) == 3u);
        }
        CHECK_OK(nmz_file_copy(wide, copy, 0)); /* a copy keeps the format */
        CHECK_MSG(same_file(wide, copy), "%s: format 4 copied, other bytes", k_models[i]);
        if (!flags) { /* its structure copied from format 4, saved in format 3: the structure saved from format 3 */
            nmz_net *s = NULL;
            const char *expect = test_path("f64_expect.nmz");
            CHECK_OK(nmz_file_copy(wide, copy, NMZ_SAVE_STRUCTURE));
            CHECK(file_version(copy) == 4u);
            CHECK_OK(nmz_net_save_ex(net, expect, NMZ_SAVE_STRUCTURE));
            CHECK_OK(nmz_net_load(&s, copy));
            if (s) {
                CHECK_OK(nmz_net_save_ex(s, back, NMZ_SAVE_STRUCTURE));
                CHECK_MSG(same_file(expect, back), "%s: structure from format 4, other bytes", k_models[i]);
            }
            nmz_net_free(s);
            remove(expect);
        }
        nmz_net_free(w);
        nmz_net_free(net);
        remove(wide);
        remove(back);
        remove(copy);
    }
}

/* trained after it is read from format 4: the optimizer's state read back from that file */
static void test_format4_training_state(void) {
    const char *wide = test_path("f64_state.nmz"), *a = test_path("f64_state_a.nmz"), *b = test_path("f64_state_b.nmz");
    nmz_net *n3 = NULL, *n4 = NULL;
    int64_t t3 = 0, t4 = 0;
    CHECK_OK(nmz_net_load(&n3, PRE5B "mlp_heads.nmz"));
    if (!n3) return;
    nmz__test_wide_formats(1);
    CHECK_OK(nmz_net_save(n3, wide));
    nmz__test_wide_formats(0);
    CHECK_OK(nmz_net_load(&n4, wide));
    if (n4) {
        nmz_dataset *ds = NULL;
        float x[8 * 4], y[8 * 4];
        int k;
        nmz_train_opts o;
        for (k = 0; k < 8 * 4; k++) {
            x[k] = (float)((k * 7) % 11) / 11.0f - 0.5f;
            y[k] = k % 4 >= 2 ? (float)(k % 2) : x[k] * 0.5f;
        }
        CHECK_OK(nmz_dataset_create(&ds, 8, 4, 4, x, y));
        o = *nmz_net_train_config(n3);
        o.max_epochs = 1;
        if (ds) {
            nmz_train_result r3, r4;
            CHECK_OK(nmz_net_train(n3, ds, &o, &r3));
            CHECK_OK(nmz_net_train(n4, ds, &o, &r4));
            CHECK(r3.loss == r4.loss);
            CHECK(nmz_net_optimizer_state(n3, &t3) == nmz_net_optimizer_state(n4, &t4));
            CHECK(t3 == t4 && t3 > 0);
            CHECK_OK(nmz_net_save(n3, a));
            CHECK_OK(nmz_net_save(n4, b));
            CHECK(same_file(a, b));
        }
        nmz_dataset_free(ds);
    }
    nmz_net_free(n3);
    nmz_net_free(n4);
    remove(wide);
    remove(a);
    remove(b);
}

/* a size past what format 3's readers take: format 4 without forcing, read back as it was */
static void test_format4_when_needed(void) {
    const char *p = test_path("f64_needed.nmz");
    nmz_net *net = NULL, *back = NULL;
    CHECK_OK(nmz_net_load(&net, PRE5B "char_lstm.nmz"));
    if (!net) return;
    CHECK_OK(nmz_net_set_gen_length(net, (int64_t)3000000000));
    CHECK_OK(nmz_net_save(net, p));
    CHECK(file_version(p) == 4u);
    CHECK_OK(nmz_net_load(&back, p));
    if (back) CHECK(nmz_net_gen_length(back) == (int64_t)3000000000);
    nmz_net_free(back);
    back = NULL;
    CHECK_OK(nmz_net_set_gen_length(net, 20)); /* fits again: format 3, its old bytes */
    CHECK_OK(nmz_net_save(net, p));
    CHECK(file_version(p) == 3u);
    CHECK(same_file(p, PRE5B "char_lstm.nmz"));
    nmz_net_train_config(net)->batch_size = (int64_t)1 << 32; /* the header's batch */
    CHECK_OK(nmz_net_save_ex(net, p, NMZ_SAVE_NO_OPTIMIZER));
    CHECK(file_version(p) == 4u);
    CHECK_OK(nmz_net_load(&back, p));
    if (back) CHECK(nmz_net_train_config(back)->batch_size == (int64_t)1 << 32);
    nmz_net_free(back);
    nmz_net_free(net);
    remove(p);
}

/* a schedule of steps (2.3.0: any number; 16 at most before): format 3 up to 16 steps, which its readers take, format
 * 4 past them (format 3's readers refuse it by its number), the steps read back whole; set back, the old bytes */
static void test_lr_steps_format(void) {
    const char *p = test_path("f64_steps.nmz");
    nmz_net *net = NULL, *back = NULL;
    nmz_train_opts was;
    char *text = malloc(1000 * 16);
    size_t w = 0;
    int k, counts[2] = {16, 1000};
    CHECK_OK(nmz_net_load(&net, PRE5B "char_lstm.nmz"));
    if (!net || !text) {
        nmz_net_free(net);
        free(text);
        return;
    }
    CHECK_OK(nmz_train_opts_copy(&was, nmz_net_train_config(net))); /* (the undo: a copy of its own, 2.3.0) */
    for (k = 0; k < 2; k++) {
        int i;
        w = 0;
        for (i = 0; i < counts[k]; i++) w += (size_t)sprintf(text + w, "%s%gx%d", i ? "," : "", 0.001 * (i + 1), i + 1);
        CHECK_OK(nmz_net_set_train_setting(net, "lr-steps", text));
        CHECK(nmz_net_train_config(net)->n_lr_steps == counts[k]);
        CHECK_OK(nmz_net_save(net, p));
        CHECK_MSG(file_version(p) == (k ? 4u : 3u), "%d steps: format %u", counts[k], file_version(p));
        CHECK_OK(nmz_net_load(&back, p));
        if (back) {
            const nmz_train_opts *o = nmz_net_train_config(back);
            int same = o->schedule == NMZ_SCHED_STEPS && o->n_lr_steps == counts[k];
            for (i = 0; same && i < counts[k]; i++)
                same = o->lr_steps[i] == (float)(0.001 * (i + 1)) && o->lr_step_epochs[i] == i + 1;
            CHECK_MSG(same, "%d steps: not read back as they were", counts[k]);
        }
        nmz_net_free(back);
        back = NULL;
    }
    CHECK_OK(nmz_net_set_train_config(net, &was));
    nmz_train_opts_free(&was);
    CHECK_OK(nmz_net_save(net, p));
    CHECK(file_version(p) == 3u && same_file(p, PRE5B "char_lstm.nmz"));
    nmz_net_free(net);
    free(text);
    remove(p);
}

/* a newer format refused by its number */
static void test_newer_format_refused(void) {
    const char *p = test_path("f64_v5.nmz");
    size_t n;
    unsigned char *b = read_all(PRE5B "series.nmz", &n);
    nmz_net *net = NULL;
    FILE *f;
    CHECK(b != NULL);
    if (!b) return;
    b[8] = 5;
    f = fopen(p, "wb");
    CHECK(f != NULL);
    if (f) {
        CHECK(fwrite(b, 1, n, f) == n);
        fclose(f);
        CHECK_STATUS(nmz_net_load(&net, p), NMZ_ERR_FORMAT);
        CHECK_MSG(strstr(nmz_last_error(), "unsupported format version 5 (this build reads versions 2 to 4)") != NULL,
                  "%s", nmz_last_error());
    }
    free(b);
    remove(p);
}

/* .nmzd version 3 (forced), read back and written again as before */
static void test_nmzd_v3_round_trip(void) {
    size_t i;
    for (i = 0; i < sizeof k_tables / sizeof k_tables[0]; i++) {
        const char *src = pre5b(k_tables[i].name, "nmzd"), *wide = test_path("f64_wide.nmzd");
        const char *back = test_path("f64_back.nmzd");
        nmz_table *t = NULL, *w = NULL;
        CHECK_OK(nmz_table_load(&t, src, NULL));
        if (!t) continue;
        nmz__test_wide_formats(1);
        CHECK_OK(nmz_table_save_nmzd_f64(t, k_tables[i].header, "auto", wide));
        nmz__test_wide_formats(0);
        CHECK_MSG(file_version(wide) == 3u, "%s", src);
        CHECK_OK(nmz_table_load(&w, wide, NULL));
        if (w) {
            CHECK(nmz_table_rows(w) == nmz_table_rows(t) && nmz_table_cols(w) == nmz_table_cols(t));
            CHECK_OK(nmz_table_save_nmzd_f64(w, k_tables[i].header, "auto", back));
            CHECK_MSG(same_file(src, back), "%s: version 3 and back, other bytes", src);
        }
        nmz_table_free(w);
        nmz_table_free(t);
        remove(wide);
        remove(back);
    }
}

const test_case formats64_tests[] = {
    {"formats64/lr_steps_format", test_lr_steps_format},
    {"formats64/shape_size_past_32_bits", test_shape_size_past_32_bits},
    {"formats64/tensor_strides_past_32_bits", test_tensor_strides_past_32_bits},
    {"formats64/memory_plans_past_32_bits", test_memory_plans_past_32_bits},
    {"formats64/big_tensor_memory_check_only", test_big_tensor_memory_check_only},
    {"formats64/pre5b_models_reload", test_pre5b_models_reload},
    {"formats64/fixtures_as_before", test_fixtures_as_before},
    {"formats64/fresh_files_as_before", test_fresh_files_as_before},
    {"formats64/pre5b_tables_reload", test_pre5b_tables_reload},
    {"formats64/format4_round_trip", test_format4_round_trip},
    {"formats64/format4_training_state", test_format4_training_state},
    {"formats64/format4_when_needed", test_format4_when_needed},
    {"formats64/newer_format_refused", test_newer_format_refused},
    {"formats64/nmzd_v3_round_trip", test_nmzd_v3_round_trip},
    {NULL, NULL}};
