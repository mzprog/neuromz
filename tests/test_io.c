/* test_io.c — portable model files: round-trip, byte layout, corruption. */
#include "test.h"

#include <stdlib.h>
#include <string.h>

static long file_size(const char *p) {
    FILE *f = fopen(p, "rb");
    long n;
    if (!f) return -1;
    fseek(f, 0, SEEK_END);
    n = ftell(f);
    fclose(f);
    return n;
}

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    unsigned char *b;
    *n = file_size(p);
    if (!f || *n <= 0) {
        if (f) fclose(f);
        return NULL;
    }
    b = malloc((size_t)*n);
    if (b && fread(b, 1, (size_t)*n, f) != (size_t)*n) {
        free(b);
        b = NULL;
    }
    fclose(f);
    return b;
}

static void spit(const char *p, const unsigned char *b, long n) {
    FILE *f = fopen(p, "wb");
    if (!f) return;
    fwrite(b, 1, (size_t)n, f);
    fclose(f);
}

static nmz_net *make_net(void) {
    nmz_net *net = NULL;
    int64_t in = 4;
    const char *names[3] = {"setosa", "versicolor", "virginica"};
    nmz_train_opts *o;
    if (nmz_net_create(&net, 1, &in, 1234) != NMZ_OK) return NULL;
    nmz_net_add_dense(net, 6, NMZ_ACT_LEAKY_RELU, NMZ_INIT_AUTO);
    nmz_net_add_dense(net, 5, NMZ_ACT_TANH, NMZ_INIT_XAVIER);
    nmz_net_add_dense(net, 3, NMZ_ACT_SOFTMAX, NMZ_INIT_AUTO);
    nmz_net_set_loss(net, NMZ_LOSS_CROSS_ENTROPY);
    nmz_net_set_class_names(net, 3, names);
    o = nmz_net_train_config(net);
    o->learning_rate = 0.025f;
    o->batch_size = 16;
    o->target_loss = 0.07;
    if (nmz_net_build(net) != NMZ_OK) {
        nmz_net_free(net);
        return NULL;
    }
    return net;
}

static void test_roundtrip(void) {
    nmz_net *a = make_net(), *b = NULL;
    const char *p = test_path("t_model.nmz");
    float x[4] = {5.1f, 3.5f, 1.4f, 0.2f}, ya[3], yb[3];
    int i, j, k;
    char sa[1024], sb[1024];
    CHECK(a != NULL);
    if (!a) return;
    CHECK_OK(nmz_net_save(a, p));
    CHECK_OK(nmz_net_load(&b, p));
    CHECK(b != NULL);
    if (b) {
        CHECK(nmz_net_layer_count(a) == nmz_net_layer_count(b));
        for (i = 0; i < nmz_net_layer_count(a); i++)
            for (j = 0; j < nmz_layer_param_count(nmz_net_layer(a, i)); j++) {
                nmz_tensor *ta = nmz_layer_param_value(nmz_net_layer(a, i), j);
                nmz_tensor *tb = nmz_layer_param_value(nmz_net_layer(b, i), j);
                CHECK(ta->size == tb->size && memcmp(ta->data, tb->data, ta->size * sizeof(float)) == 0);
            }
        CHECK_OK(nmz_net_predict(a, x, ya));
        CHECK_OK(nmz_net_predict(b, x, yb));
        for (k = 0; k < 3; k++) CHECK(ya[k] == yb[k]); /* bit-identical */
        CHECK(nmz_net_loss_kind(b) == NMZ_LOSS_CROSS_ENTROPY);
        CHECK(nmz_net_class_count(b) == 3 && strcmp(nmz_net_class_name(b, 2), "virginica") == 0);
        CHECK(nmz_net_train_config(b)->learning_rate == 0.025f && nmz_net_train_config(b)->batch_size == 16);
        CHECK(nmz_net_train_config(b)->target_loss == 0.07);
        nmz_net_summary(a, sa, sizeof sa);
        nmz_net_summary(b, sb, sizeof sb);
        CHECK_MSG(strcmp(sa, sb) == 0, "\n%s\nvs\n%s", sa, sb);
        CHECK(strstr(sa, "leaky_relu") && strstr(sa, "he init"));
        /* saving the loaded copy gives the same bytes */
        CHECK_OK(nmz_net_save(b, test_path("t_model2.nmz")));
        {
            long n1, n2;
            unsigned char *b1 = slurp(p, &n1), *b2 = slurp(test_path("t_model2.nmz"), &n2);
            CHECK(b1 && b2 && n1 == n2 && memcmp(b1, b2, (size_t)n1) == 0);
            free(b1);
            free(b2);
        }
        nmz_net_free(b);
    }
    nmz_net_free(a);
}

static void test_byte_layout(void) {
    nmz_net *a = make_net();
    const char *p = test_path("t_layout.nmz");
    long n;
    unsigned char *b;
    static const unsigned char magic[8] = {0x89, 'N', 'M', 'Z', '\r', '\n', 0x1a, '\n'};
    if (!a) return;
    CHECK_OK(nmz_net_save(a, p));
    b = slurp(p, &n);
    CHECK(b != NULL && n > 40);
    if (b) {
        CHECK(memcmp(b, magic, 8) == 0);
        CHECK(b[8] == 3 && b[9] == 0 && b[10] == 0 && b[11] == 0); /* version 3, little-endian */
        CHECK(b[16] == 1 && b[20] == 4);                            /* input rank 1, size 4    */
        free(b);
    }
    nmz_net_free(a);
}

static void test_corruption(void) {
    nmz_net *a = make_net(), *b = NULL;
    const char *p = test_path("t_corrupt.nmz"), *q = test_path("t_corrupt_bad.nmz");
    long n, i;
    unsigned char *buf;
    if (!a) return;
    CHECK_OK(nmz_net_save(a, p));
    buf = slurp(p, &n);
    if (!buf) {
        nmz_net_free(a);
        return;
    }
    /* flip one bit somewhere in the weights → checksum mismatch */
    buf[n - 124] ^= 0x10; /* inside the last dense W (tail: b, the softmax layer, sections, CRC) */
    spit(q, buf, n);
    CHECK_STATUS(nmz_net_load(&b, q), NMZ_ERR_FORMAT);
    CHECK_MSG(strstr(nmz_last_error(), "checksum") != NULL, "%s", nmz_last_error());
    buf[n - 124] ^= 0x10;
    /* every truncation is rejected cleanly (no crash, no leak) */
    for (i = 0; i < n; i += (i < 64 ? 1 : 7)) {
        spit(q, buf, i);
        CHECK_STATUS(nmz_net_load(&b, q), NMZ_ERR_FORMAT);
        CHECK(b == NULL);
    }
    /* trailing garbage */
    {
        unsigned char *longer = malloc((size_t)n + 1);
        if (longer) {
            memcpy(longer, buf, (size_t)n);
            longer[n] = 0;
            spit(q, longer, n + 1);
            CHECK_STATUS(nmz_net_load(&b, q), NMZ_ERR_FORMAT);
            free(longer);
        }
    }
    /* wrong magic / v1 file */
    spit(q, (const unsigned char *)"1.1\0\0\0\0\0\0\0\0\0\0\0\0\0", 16);
    CHECK_STATUS(nmz_net_load(&b, q), NMZ_ERR_FORMAT);
    CHECK(strstr(nmz_last_error(), "v1") != NULL);
    spit(q, (const unsigned char *)"hello world, not a model", 24);
    CHECK_STATUS(nmz_net_load(&b, q), NMZ_ERR_FORMAT);
    /* future version */
    buf[8] = 99;
    spit(q, buf, n);
    CHECK_STATUS(nmz_net_load(&b, q), NMZ_ERR_FORMAT);
    CHECK(strstr(nmz_last_error(), "version") != NULL);
    free(buf);
    /* a failed save into a missing directory reports IO and leaves nothing behind */
    CHECK_STATUS(nmz_net_save(a, "/nonexistent-dir/x.nmz"), NMZ_ERR_IO);
    nmz_net_free(a);
}

static void test_train_after_load(void) {
    /* loading keeps the PRNG state: train(load(save(net))) == train(net) */
    static const float X[8] = {0, 0, 0, 1, 1, 0, 1, 1}, Y[4] = {0, 1, 1, 0};
    nmz_dataset *ds = NULL;
    nmz_net *a = NULL, *b = NULL;
    nmz_train_result ra, rb;
    int64_t sizes[3] = {2, 3, 1};
    nmz_train_opts o;
    CHECK_OK(nmz_dataset_create(&ds, 4, 2, 1, X, Y));
    CHECK_OK(nmz_net_create_quick(&a, 3, sizes, 5, NULL));
    CHECK_OK(nmz_net_save(a, test_path("t_resume.nmz")));
    CHECK_OK(nmz_net_load(&b, test_path("t_resume.nmz")));
    o = *nmz_net_train_config(a);
    o.max_epochs = 30;
    o.batch_size = 1;
    CHECK_OK(nmz_net_train(a, ds, &o, &ra));
    CHECK_OK(nmz_net_train(b, ds, &o, &rb));
    CHECK(ra.loss == rb.loss);
    nmz_net_free(a);
    nmz_net_free(b);
    nmz_dataset_free(ds);
}

/* the training data path and item hashes travel with the
 * model; files without them (all earlier versions) load with none */
static void test_data_source(void) {
    nmz_net *net = make_net(), *back = NULL, *old = NULL;
    const char *items[4] = {"Mara", "Lina", "Mara", "\xd9\x86\xd9\x88\xd8\xb1"}; /* a duplicate; نور */
    CHECK(net != NULL);
    if (!net) return;
    CHECK(nmz_net_data_path(net) == NULL);
    CHECK(nmz_net_knows_item(net, "Mara") == -1);
    CHECK_OK(nmz_net_set_data_source(net, "/data/names.txt", items, 4));
    CHECK(nmz_net_item_count(net) == 3);
    CHECK(nmz_net_knows_item(net, "Mara") == 1);
    CHECK(nmz_net_knows_item(net, "\xd9\x86\xd9\x88\xd8\xb1") == 1);
    CHECK(nmz_net_knows_item(net, "Mar") == 0);
    CHECK(nmz_net_knows_item(net, "") == 0);
    CHECK_OK(nmz_net_save(net, test_path("t_src.nmz")));
    CHECK_OK(nmz_net_load(&back, test_path("t_src.nmz")));
    if (back) {
        CHECK(nmz_net_data_path(back) && !strcmp(nmz_net_data_path(back), "/data/names.txt"));
        CHECK(nmz_net_item_count(back) == 3);
        CHECK(nmz_net_knows_item(back, "Lina") == 1);
        CHECK(nmz_net_knows_item(back, "Lena") == 0);
    }
    /* path only (running text), then cleared */
    CHECK_OK(nmz_net_set_data_source(net, "book.txt", NULL, 0));
    CHECK(nmz_net_knows_item(net, "Mara") == -1);
    CHECK_OK(nmz_net_set_data_source(net, NULL, NULL, 0));
    CHECK(nmz_net_data_path(net) == NULL);
    CHECK_STATUS(nmz_net_set_data_source(net, NULL, NULL, -1), NMZ_ERR_ARG);
    /* an older format-3 file has no data_source section */
    CHECK_OK(nmz_net_load(&old, "tests/data/v3_iris.nmz"));
    if (old) CHECK(nmz_net_data_path(old) == NULL && nmz_net_knows_item(old, "x") == -1);
    nmz_net_free(net);
    nmz_net_free(back);
    nmz_net_free(old);
}

/* a model's structure without its parameters' values — names, shapes, classes, the training
 * settings and a text model's vocabulary come back; computing with it or saving it whole is refused; a
 * structure file saved again is the same bytes; an unknown header flag is still refused */
static void test_structure_only(void) {
    nmz_net *a = make_net(), *b = NULL, *t = NULL, *tb = NULL;
    const char *p = test_path("t_struct.nmz"), *full = test_path("t_struct_full.nmz"), *p2 = test_path("t_struct2.nmz");
    float x[4] = {5.1f, 3.5f, 1.4f, 0.2f}, y[3];
    const nmz_tensor *out = NULL;
    char sa[1024], sb[1024];
    int i, j;
    long n1, n2;
    unsigned char *b1, *b2;
    CHECK(a != NULL);
    if (!a) return;
    { /* one SGD step, so the full file has optimizer state and the structure says so (opt_state) */
        float tgt[3] = {1, 0, 0};
        nmz_dataset *ds = NULL;
        if (nmz_dataset_create(&ds, 1, 4, 3, x, tgt) == NMZ_OK) {
            nmz_net_train_config(a)->max_epochs = 1;
            CHECK_OK(nmz_net_train(a, ds, NULL, NULL));
            nmz_dataset_free(ds);
        }
    }
    CHECK(nmz_net_optimizer_state(a, NULL) >= 0);
    CHECK_OK(nmz_net_save(a, full));
    CHECK_OK(nmz_net_save_ex(a, p, NMZ_SAVE_STRUCTURE));
    CHECK(file_size(p) > 0 && file_size(p) < file_size(full) - (long)(4 * (4 * 6 + 6 + 6 * 5 + 5 + 5 * 3 + 3)) + 1);
    CHECK(!nmz_net_is_structure_only(a));
    CHECK_OK(nmz_net_load(&b, p));
    if (!b) {
        nmz_net_free(a);
        return;
    }
    CHECK(nmz_net_is_structure_only(b));
    CHECK(nmz_net_layer_count(a) == nmz_net_layer_count(b));
    for (i = 0; i < nmz_net_layer_count(a); i++)
        for (j = 0; j < nmz_layer_param_count(nmz_net_layer(a, i)); j++) {
            nmz_tensor *va = nmz_layer_param_value(nmz_net_layer(a, i), j), *vb = nmz_layer_param_value(nmz_net_layer(b, i), j);
            CHECK(va->rank == vb->rank && va->size == vb->size && !memcmp(va->shape, vb->shape, sizeof va->shape));
            CHECK(!strcmp(nmz_layer_param_name(nmz_net_layer(a, i), j), nmz_layer_param_name(nmz_net_layer(b, i), j)));
        }
    nmz_net_summary(a, sa, sizeof sa);
    nmz_net_summary(b, sb, sizeof sb);
    CHECK_MSG(strcmp(sa, sb) == 0, "\n%s\nvs\n%s", sa, sb);
    CHECK(nmz_net_class_count(b) == 3 && !strcmp(nmz_net_class_name(b, 1), "versicolor"));
    CHECK(nmz_net_train_config(b)->learning_rate == 0.025f);
    CHECK(nmz_net_optimizer_state(b, NULL) == nmz_net_optimizer_state(a, NULL)); /* what the full file keeps */
    CHECK(nmz_net_predict(b, x, y) == NMZ_ERR_STATE && strstr(nmz_last_error(), "structure"));
    CHECK(nmz_net_save(b, test_path("t_struct_bad.nmz")) == NMZ_ERR_STATE);
    CHECK_OK(nmz_net_save_ex(b, p2, NMZ_SAVE_STRUCTURE));
    b1 = slurp(p, &n1);
    b2 = slurp(p2, &n2);
    CHECK(b1 && b2 && n1 == n2 && !memcmp(b1, b2, (size_t)n1));
    if (b1 && n1 > 16) { /* the header's flags: an unknown one is refused, as before */
        b1[12] = 2;
        spit(test_path("t_struct_flag.nmz"), b1, n1);
        CHECK(nmz_net_load(&t, test_path("t_struct_flag.nmz")) == NMZ_ERR_FORMAT && !t);
    }
    free(b1);
    free(b2);
    nmz_net_free(b);
    nmz_net_free(a);
    /* a text model: the vocabulary travels, the forward pass is refused */
    {
        nmz_vocab *v = NULL;
        nmz_net *tm = NULL;
        const uint32_t chars[5] = {'a', 'b', 'c', 'd', 'e'};
        int64_t in = 1;
        nmz_tensor xs;
        CHECK_OK(nmz_vocab_build(&v, chars, 5));
        CHECK_OK(nmz_net_create(&tm, 1, &in, 7));
        if (tm && v) {
            nmz_net_add(tm, nmz_layer_embedding(v->size, 4, NMZ_INIT_AUTO));
            nmz_net_add(tm, nmz_layer_rnn(6, NMZ_INIT_AUTO));
            nmz_net_add_dense(tm, v->size, NMZ_ACT_SOFTMAX, NMZ_INIT_AUTO);
            nmz_net_set_loss(tm, NMZ_LOSS_CROSS_ENTROPY);
            CHECK_OK(nmz_net_set_vocab(tm, v)); /* copied */
            CHECK_OK(nmz_net_save_ex(tm, p, NMZ_SAVE_STRUCTURE));
            CHECK_OK(nmz_net_load(&tb, p));
            CHECK(tb && nmz_net_vocab(tb) && nmz_net_vocab(tb)->size == 5);
            memset(&xs, 0, sizeof xs);
            {
                int64_t shape[2] = {1, 3};
                CHECK_OK(nmz_tensor_init(&xs, 2, shape));
                CHECK(tb && nmz_net_forward(tb, &xs, &out) == NMZ_ERR_STATE);
                nmz_tensor_free(&xs);
            }
        }
        nmz_vocab_free(v);
        nmz_net_free(tb);
        nmz_net_free(tm);
    }
}

/* an empty or nan cell is a missing number (NaN), not a label; training refuses it and names it */
static void test_missing_cells(void) {
    const char *p = test_path("t_missing.csv");
    nmz_dataset *ds = NULL;
    nmz_csv_opts co = nmz_csv_defaults();
    nmz_net *net = NULL;
    nmz_train_result res;
    int64_t two = 2;
    FILE *f = fopen(p, "wb");
    if (!f) {
        CHECK(f != NULL);
        return;
    }
    fputs("a,b,y\n1,,3\n2,nan,4\n3,1,NaN\n4,2,6\n", f);
    fclose(f);
    CHECK_OK(nmz_dataset_load_csv(&ds, p, &co));
    if (!ds) return;
    CHECK(ds->n_samples == 4 && ds->n_inputs == 2 && ds->n_outputs == 1 && ds->n_classes == 0);
    CHECK(isnan(ds->x[1]) && isnan(ds->x[3]) && ds->x[5] == 1.0f && isnan(ds->y[2]) && ds->y[3] == 6.0f);
    CHECK_OK(nmz_net_create(&net, 1, &two, 1));
    if (net) {
        nmz_net_add_dense(net, 1, NMZ_ACT_LINEAR, NMZ_INIT_AUTO);
        nmz_net_set_loss(net, NMZ_LOSS_MSE);
        CHECK_STATUS(nmz_net_train(net, ds, NULL, &res), NMZ_ERR_FORMAT);
        CHECK_MSG(strstr(nmz_last_error(), "missing value") && strstr(nmz_last_error(), "sample 1, input 2"), "%s",
                  nmz_last_error());
        nmz_net_free(net);
    }
    nmz_dataset_free(ds);
}

uint32_t nmz__crc32(uint32_t crc, const void *data, size_t n); /* io/nmz.c (internal) */
uint32_t nmz__crc32_shift(uint32_t crc, uint64_t n);

static uint32_t crc_bytewise(uint32_t crc, const unsigned char *p, size_t n) {
    size_t i;
    int b;
    crc = ~crc;
    for (i = 0; i < n; i++) {
        crc ^= p[i];
        for (b = 0; b < 8; b++) crc = (crc & 1u) ? 0xEDB88320u ^ (crc >> 1) : crc >> 1;
    }
    return ~crc;
}

/* the file footer's CRC-32, eight bytes a step: what a byte at a time gives, for every start, length and split; and
 * a CRC moved past n bytes, crc(A ‖ B) = shift(crc(A), |B|) ^ crc(B), for every split, none and a long run */
static void test_crc32(void) {
    enum { N = 70001 };
    unsigned char *buf = malloc(N);
    unsigned x = 2463534242u;
    size_t i, start, len;
    int ok = 1;
    CHECK(nmz__crc32(0, "123456789", 9) == 0xCBF43926u); /* the standard check value */
    CHECK(nmz__crc32(0, "", 0) == 0);
    if (!buf) return;
    for (i = 0; i < N; i++) {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        buf[i] = (unsigned char)x;
    }
    for (start = 0; start < 8; start++)
        for (len = 0; len < 40; len++) ok &= nmz__crc32(0, buf + start, len) == crc_bytewise(0, buf + start, len);
    CHECK(ok);
    CHECK(nmz__crc32(0, buf, N) == crc_bytewise(0, buf, N));
    for (i = 1; i < 20; i++) /* in two calls, split anywhere */
        ok &= nmz__crc32(nmz__crc32(0, buf, i * 3001), buf + i * 3001, N - i * 3001) == crc_bytewise(0, buf, N);
    CHECK(ok);
    for (i = 0; i <= 20; i++) {
        size_t a = i * 3500;
        ok &= (nmz__crc32_shift(nmz__crc32(0, buf, a), N - a) ^ nmz__crc32(0, buf + a, N - a)) == nmz__crc32(0, buf, N);
    }
    CHECK(ok);
    CHECK(nmz__crc32_shift(0x12345678u, 0) == 0x12345678u);
    { /* past 3 MiB and 7 bytes of zeros */
        unsigned char *z = calloc(1u << 20, 1);
        uint32_t whole = nmz__crc32(0, buf, 100), zeros = 0;
        for (i = 0; z && i < 3; i++) {
            whole = nmz__crc32(whole, z, 1u << 20);
            zeros = nmz__crc32(zeros, z, 1u << 20);
        }
        whole = nmz__crc32(whole, z, 7);
        zeros = nmz__crc32(zeros, z, 7);
        CHECK(z && (nmz__crc32_shift(nmz__crc32(0, buf, 100), (3u << 20) + 7) ^ zeros) == whole);
        free(z);
    }
    free(buf);
}

/* tensors larger than one block of the writer and the reader (4096 numbers), of sizes that are not a multiple
 * of it, with Adam's state: save, load and save again give the same bytes and the same values, and training
 * goes on from the loaded copy exactly as from the original (the state was read back whole) */
static void test_large_tensors(void) {
    enum { IN = 70, ROWS = 64 };
    static float X[ROWS * IN], Y[ROWS];
    nmz_net *a = NULL, *b = NULL;
    nmz_dataset *ds = NULL;
    nmz_train_opts o;
    nmz_train_result r0, ra, rb;
    const char *p = test_path("t_large.nmz"), *q = test_path("t_large2.nmz");
    int i, j, same = 1;
    int64_t in = IN;
    unsigned x = 88172645u;
    for (i = 0; i < ROWS * IN; i++) {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        X[i] = (float)(x % 2001u) / 1000.0f - 1.0f;
    }
    for (i = 0; i < ROWS; i++) Y[i] = 0.5f * X[i * IN] - X[i * IN + 3];
    CHECK_OK(nmz_dataset_create(&ds, ROWS, IN, 1, X, Y));
    CHECK_OK(nmz_net_create(&a, 1, &in, 77));
    if (!a || !ds) goto done;
    nmz_net_add_dense(a, 70, NMZ_ACT_TANH, NMZ_INIT_AUTO); /* 4900 weights: a block and 804 */
    nmz_net_add_dense(a, 1, NMZ_ACT_LINEAR, NMZ_INIT_AUTO);
    nmz_net_set_loss(a, NMZ_LOSS_MSE);
    CHECK_OK(nmz_net_build(a));
    o = *nmz_net_train_config(a);
    o.optimizer = NMZ_OPT_ADAM;
    o.learning_rate = 0.01f;
    o.batch_size = 16;
    o.max_epochs = 3;
    o.target_loss = 0;
    CHECK_OK(nmz_net_train(a, ds, &o, &r0)); /* Adam's m and v are not zero now */
    CHECK_OK(nmz_net_save(a, p));
    CHECK_OK(nmz_net_load(&b, p));
    if (!b) goto done;
    CHECK_OK(nmz_net_save(b, q));
    {
        long n1, n2;
        unsigned char *b1 = slurp(p, &n1), *b2 = slurp(q, &n2);
        CHECK(b1 && b2 && n1 == n2 && n1 > 4 * 4900 * 3 && memcmp(b1, b2, (size_t)n1) == 0); /* weights, m and v */
        free(b1);
        free(b2);
    }
    for (i = 0; i < nmz_net_layer_count(a); i++)
        for (j = 0; j < nmz_layer_param_count(nmz_net_layer(a, i)); j++) {
            nmz_tensor *ta = nmz_layer_param_value(nmz_net_layer(a, i), j);
            nmz_tensor *tb = nmz_layer_param_value(nmz_net_layer(b, i), j);
            same &= ta->size == tb->size && memcmp(ta->data, tb->data, ta->size * sizeof(float)) == 0;
        }
    CHECK(same);
    o.max_epochs = 2;
    CHECK_OK(nmz_net_train(a, ds, &o, &ra));
    CHECK_OK(nmz_net_train(b, ds, &o, &rb));
    CHECK_MSG(ra.loss == rb.loss, "%.9g vs %.9g", ra.loss, rb.loss);
done:
    nmz_net_free(a);
    nmz_net_free(b);
    nmz_dataset_free(ds);
}

/* where pattern first is in b, or -1 */
static long find_bytes(const unsigned char *b, long n, const unsigned char *pattern, long k) {
    long i;
    for (i = 0; i + k <= n; i++)
        if (memcmp(b + i, pattern, (size_t)k) == 0) return i;
    return -1;
}

static const unsigned char k_optimizer_tag[13] = {9, 0, 0, 0, 'o', 'p', 't', 'i', 'm', 'i', 'z', 'e', 'r'};
static const unsigned char k_opt_crc_tag[15] = {7, 0, 0, 0, 'o', 'p', 't', '_', 'c', 'r', 'c', 4, 0, 0, 0};

/* r is o saved again by this version: o's bytes, with one more section counted and the "opt_crc" section (19 bytes)
 * after the optimizer's, and its own checksum (o: a file from before the section) */
static int resaved_with_opt_crc(const unsigned char *o, long n1, const unsigned char *r, long n2) {
    long i = 0, j;
    if (n2 != n1 + 19) return 0;
    while (i < n1 - 4 && o[i] == r[i]) i++; /* the section count */
    if (i >= n1 - 4 || r[i] != o[i] + 1) return 0;
    for (j = i + 1; j < n1 - 4 && o[j] == r[j]; j++) continue; /* the new section */
    return memcmp(r + j, k_opt_crc_tag, sizeof k_opt_crc_tag) == 0 &&
           memcmp(o + j, r + j + 19, (size_t)(n1 - 4 - j)) == 0;
}

/* the checked-in version-3 files that carry every section this version writes but "opt_crc" (they are from before
 * it): loading and saving them again gives their bytes and that section (the encoding of the numbers did not
 * change), and the saved file, read and saved again, gives its own bytes */
static void test_resave_same_bytes(void) {
    static const char *const files[] = {"tests/data/v3_names_ar.nmz", "tests/data/v3_names_en.nmz"};
    int k;
    for (k = 0; k < 2; k++) {
        nmz_net *net = NULL;
        long n1 = 0, n2 = 0;
        unsigned char *b1, *b2;
        CHECK_OK(nmz_net_load(&net, files[k]));
        if (!net) continue;
        CHECK_OK(nmz_net_save(net, test_path("t_resave.nmz")));
        nmz_net_free(net);
        net = NULL;
        b1 = slurp(files[k], &n1);
        b2 = slurp(test_path("t_resave.nmz"), &n2);
        CHECK_MSG(b1 && b2 && resaved_with_opt_crc(b1, n1, b2, n2), "%s: %ld and %ld bytes", files[k], n1, n2);
        free(b1);
        CHECK_OK(nmz_net_load(&net, test_path("t_resave.nmz")));
        CHECK_OK(net ? nmz_net_save(net, test_path("t_resave2.nmz")) : NMZ_ERR_STATE);
        b1 = slurp(test_path("t_resave2.nmz"), &n1);
        CHECK_MSG(b1 && b2 && n1 == n2 && memcmp(b1, b2, (size_t)n1) == 0, "%s saved twice: %ld and %ld bytes",
                  files[k], n2, n1);
        free(b1);
        free(b2);
        nmz_net_free(net);
    }
}

static void put_le32(unsigned char *b, uint32_t v) {
    b[0] = (unsigned char)v;
    b[1] = (unsigned char)(v >> 8);
    b[2] = (unsigned char)(v >> 16);
    b[3] = (unsigned char)(v >> 24);
}

/* The optimizer's state is read and checked when training needs it, not when the model is read: a byte of its values
 * changed, the model still reads, and resuming training or a save that copies the state refuses the file (nothing
 * trained); nmz_net_load_structure, which reads every byte, finds it. A byte of the state's head (the optimizer, its
 * step) or of its CRC is found when the model is read. A file from before the "opt_crc" section is checked whole when
 * it is read, as before, and saved again it gets the section: the file this version writes. */
static void test_optimizer_checked_when_read(void) {
    static const float X[8] = {0, 0, 0, 1, 1, 0, 1, 1}, Y[4] = {0, 1, 1, 0};
    const char *p = test_path("t_optcheck.nmz"), *q = test_path("t_optcheck_bad.nmz");
    const char *c = test_path("t_optcheck_copy.nmz");
    nmz_net *a = NULL, *b = NULL;
    nmz_dataset *ds = NULL;
    nmz_train_opts o;
    unsigned char *buf = NULL, *old = NULL;
    long n = 0, at, crc_at, values, len, n_old;
    int64_t in = 2;
    CHECK_OK(nmz_dataset_create(&ds, 4, 2, 1, X, Y));
    CHECK_OK(nmz_net_create(&a, 1, &in, 5));
    if (!a || !ds) goto done;
    nmz_net_add_dense(a, 8, NMZ_ACT_TANH, NMZ_INIT_AUTO);
    nmz_net_add_dense(a, 1, NMZ_ACT_LINEAR, NMZ_INIT_AUTO);
    nmz_net_set_loss(a, NMZ_LOSS_MSE);
    CHECK_OK(nmz_net_build(a));
    o = *nmz_net_train_config(a);
    o.optimizer = NMZ_OPT_ADAM;
    o.batch_size = 2;
    o.max_epochs = 2;
    o.target_loss = 0;
    o.val_fraction = 0;
    CHECK_OK(nmz_net_train(a, ds, &o, NULL));
    CHECK_OK(nmz_net_save(a, p));
    buf = slurp(p, &n);
    at = buf ? find_bytes(buf, n, k_optimizer_tag, sizeof k_optimizer_tag) : -1;
    CHECK(at > 4);
    if (at <= 4) goto done;
    len = (long)buf[at + 13] | (long)buf[at + 14] << 8 | (long)buf[at + 15] << 16;
    crc_at = at + 17 + len; /* the "opt_crc" section right after */
    values = at + 17 + 16 + 4 + 1;
    CHECK(crc_at + 19 < n && memcmp(buf + crc_at, k_opt_crc_tag, sizeof k_opt_crc_tag) == 0);
    /* a value changed: read, and refused when training or a copy needs the state */
    buf[values] ^= 0x10;
    spit(q, buf, n);
    CHECK_OK(nmz_net_load(&b, q));
    CHECK(b && nmz_net_train(b, ds, &o, NULL) == NMZ_ERR_STATE &&
          strstr(nmz_last_error(), "do not match their checksum") && nmz_net_step(b) == nmz_net_step(a));
    CHECK(b && nmz_net_save(b, c) == NMZ_ERR_STATE && strstr(nmz_last_error(), "do not match their checksum"));
    nmz_net_free(b);
    b = NULL;
    CHECK_STATUS(nmz_net_load_structure(&b, q), NMZ_ERR_FORMAT);
    CHECK(b == NULL && strstr(nmz_last_error(), "checksum"));
    buf[values] ^= 0x10;
    /* the head or the CRC changed: refused when read */
    buf[at + 17 + 4] ^= 0x01; /* the step */
    spit(q, buf, n);
    CHECK_STATUS(nmz_net_load(&b, q), NMZ_ERR_FORMAT);
    CHECK(b == NULL && strstr(nmz_last_error(), "checksum"));
    buf[at + 17 + 4] ^= 0x01;
    buf[crc_at + 15] ^= 0x01;
    spit(q, buf, n);
    CHECK_STATUS(nmz_net_load(&b, q), NMZ_ERR_FORMAT);
    CHECK(b == NULL && strstr(nmz_last_error(), "checksum"));
    CHECK_STATUS(nmz_net_load_structure(&b, q), NMZ_ERR_FORMAT);
    buf[crc_at + 15] ^= 0x01;
    /* from before the section (the optimizer's is the first: the count before it): checked whole when read */
    n_old = n - 19;
    old = malloc((size_t)n);
    if (!old) goto done;
    memcpy(old, buf, (size_t)crc_at);
    memcpy(old + crc_at, buf + crc_at + 19, (size_t)(n - crc_at - 19));
    old[at - 4]--;
    put_le32(old + n_old - 4, nmz__crc32(0, old, (size_t)(n_old - 4)));
    spit(q, old, n_old);
    CHECK_OK(nmz_net_load(&b, q));
    CHECK_OK(b ? nmz_net_save(b, c) : NMZ_ERR_STATE);
    nmz_net_free(b);
    b = NULL;
    {
        long nc = 0;
        unsigned char *bc = slurp(c, &nc);
        CHECK(bc && nc == n && memcmp(bc, buf, (size_t)n) == 0);
        free(bc);
    }
    CHECK_OK(nmz_net_load(&b, q));
    CHECK(b && nmz_net_train(b, ds, &o, NULL) == NMZ_OK && nmz_net_step(b) > nmz_net_step(a));
    nmz_net_free(b);
    b = NULL;
    old[values] ^= 0x10;
    spit(q, old, n_old);
    CHECK_STATUS(nmz_net_load(&b, q), NMZ_ERR_FORMAT);
    CHECK(b == NULL && strstr(nmz_last_error(), "checksum"));
done:
    free(buf);
    free(old);
    nmz_net_free(a);
    nmz_net_free(b);
    nmz_dataset_free(ds);
}

const test_case io_tests[] = {
    {"io/crc32", test_crc32},
    {"io/large_tensors_with_adam", test_large_tensors},
    {"io/resave_same_bytes", test_resave_same_bytes},
    {"io/optimizer_state_checked_when_read", test_optimizer_checked_when_read},
    {"io/data_source_roundtrip", test_data_source},
    {"io/missing_cells_are_nan", test_missing_cells},
    {"io/save_load_roundtrip", test_roundtrip},
    {"io/little_endian_layout", test_byte_layout},
    {"io/corrupt_truncated_foreign", test_corruption},
    {"io/resume_is_deterministic", test_train_after_load},
    {"io/structure_only", test_structure_only},
    {NULL, NULL}};
