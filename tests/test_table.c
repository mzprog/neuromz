/* test_table.c — tables: CSV and .nmzd, column choices, windows. */
#include "test.h"

#include <math.h>

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

uint32_t nmz__crc32(uint32_t crc, const void *data, size_t n); /* io/nmz.c (internal) */

static void write_file(const char *path, const char *text) {
    FILE *f = fopen(path, "wb");
    CHECK(f != NULL);
    if (!f) return;
    fputs(text, f);
    fclose(f);
}

static unsigned char *slurp(const char *path, size_t *n) {
    FILE *f = fopen(path, "rb");
    unsigned char *b;
    long len;
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    len = ftell(f);
    rewind(f);
    b = malloc((size_t)len + 1);
    if (b && fread(b, 1, (size_t)len, f) != (size_t)len) {
        free(b);
        b = NULL;
    }
    fclose(f);
    *n = (size_t)len;
    return b;
}

/* two datasets hold the same samples, bit for bit */
static int same_dataset(const nmz_dataset *a, const nmz_dataset *b) {
    int k;
    if (a->n_samples != b->n_samples || a->n_inputs != b->n_inputs || a->n_outputs != b->n_outputs ||
        a->n_classes != b->n_classes)
        return 0;
    if (memcmp(a->x, b->x, (size_t)a->n_samples * a->n_inputs * sizeof(float))) return 0;
    if (memcmp(a->y, b->y, (size_t)a->n_samples * a->n_outputs * sizeof(float))) return 0;
    for (k = 0; k < a->n_classes; k++)
        if (strcmp(a->class_names[k], b->class_names[k])) return 0;
    return 1;
}

/* the table's dataset equals nmz_dataset_load_csv's, or both fail with the same message */
static void check_like_csv(const char *path, int n_inputs, int header) {
    nmz_csv_opts co = nmz_csv_defaults();
    nmz_select sel = nmz_select_defaults();
    nmz_dataset *a = NULL, *b = NULL;
    nmz_table *t = NULL;
    nmz_status sa, sb;
    char ea[600];
    co.n_inputs = n_inputs;
    co.header = header;
    sa = nmz_dataset_load_csv(&a, path, &co);
    snprintf(ea, sizeof ea, "%s", nmz_last_error());
    sel.n_inputs = n_inputs;
    sel.header = header;
    sb = nmz_table_load(&t, path, NULL);
    if (sb == NMZ_OK) sb = nmz_table_dataset(t, &sel, &b);
    CHECK_MSG(sa == sb, "%s (inputs %d, header %d): the loader says %s (%s), the table %s (%s)", path, n_inputs, header,
              nmz_status_str(sa), ea, nmz_status_str(sb), nmz_last_error());
    if (sa == NMZ_OK && sb == NMZ_OK) CHECK_MSG(same_dataset(a, b), "%s (inputs %d, header %d): different data", path, n_inputs, header);
    if (sa != NMZ_OK && sb != NMZ_OK) CHECK_MSG(!strcmp(ea, nmz_last_error()), "%s: '%s' vs '%s'", path, ea, nmz_last_error());
    /* and through the server's cache: the undecided form written and read back */
    if (t && sa == NMZ_OK) {
        nmz_table *u = NULL;
        nmz_dataset *c = NULL;
        CHECK_OK(nmz_table_save_nmzd(t, -2, test_path("t_cache.nmzd")));
        CHECK_OK(nmz_table_load(&u, test_path("t_cache.nmzd"), NULL));
        sel.name = path;
        if (u) CHECK_OK(nmz_table_dataset(u, &sel, &c));
        if (c) CHECK_MSG(same_dataset(a, c), "%s: different data after the cache", path);
        nmz_dataset_free(c);
        nmz_table_free(u);
    }
    nmz_dataset_free(a);
    nmz_dataset_free(b);
    nmz_table_free(t);
}

static void test_table_like_csv(void) {
    static const char *const files[] = {"examples/xor.csv", "examples/xor_and.csv", "examples/iris.csv",
                                        "examples/iris_train.csv"};
    static const int inputs[] = {2, 2, 4, 4};
    static const char *const texts[] = {
        "a,b,y\n1,2,3\n4,5,6\n",               /* a header */
        "1,2,3\n4,5,6\n",                      /* none */
        "x,y,label\n1,2,cat\n3,4,dog\n5,6,cat\n", /* a header and labels */
        "1,2,cat\n3,4,dog\n5,6,cat\n",         /* labels, no header: the first row is data */
        "1,2,dog\n3,4,cat\n5,6,dog\n7,8,bird\n", /* the first row's class first */
        "  1 , \"2\" ,3\r\n# a comment\n\n4,5,6\n", /* spaces, quotes, CR, comments */
        "1,2,3\n4,5\n",                        /* a short row */
        "1,x,3\n4,5,6\n",                      /* a header by the rule: x is no number */
        "1,2,3\n4,x,6\n",                      /* no number in an input */
        "a,b,y\n",                             /* only a header */
        "1,2,cat\n3,4,cat\n",                  /* one class */
        "1,2,\n3,4,cat\n",                     /* an empty label */
        "1,2,y\n3,4,z\n",                      /* labels */
        "1,2,3,4\n5,6,7,8\n",                  /* two targets */
        "1,2,3,a\n5,6,7,8\n",                  /* a label among two targets (one target: see below) */
        ".5,-.25,+1e-3\n1e3,-2E2,0x10\n",      /* number forms */
        "1,nan,3\n4,5,6\n",                    /* nan is no number */
    };
    char path[64];
    int i, n_in, h;
    for (i = 0; i < 4; i++)
        for (h = -1; h <= 1; h++) check_like_csv(files[i], inputs[i], h);
    for (i = 0; i < (int)(sizeof texts / sizeof texts[0]); i++) {
        snprintf(path, sizeof path, "t_like_%d.csv", i);
        write_file(test_path(path), texts[i]);
        for (n_in = 0; n_in <= 3; n_in++)
            for (h = -1; h <= 1; h++) {
                /* The one difference: a first-row label above a column of numbers that is the
                 * only target. The loader makes every field a class ("a", "8"); a table
                 * refuses it ("target column 4: 'a' is not a number"), as it keeps no texts. */
                if (i == 14 && (n_in == 0 || n_in == 3) && h != 1) {
                    nmz_table *t = NULL;
                    nmz_dataset *d = NULL;
                    nmz_select sel = nmz_select_defaults();
                    sel.n_inputs = n_in;
                    sel.header = h;
                    CHECK_OK(nmz_table_load(&t, test_path(path), NULL));
                    if (t) CHECK_STATUS(nmz_table_dataset(t, &sel, &d), NMZ_ERR_FORMAT);
                    nmz_table_free(t);
                    continue;
                }
                check_like_csv(test_path(path), n_in, h);
            }
    }
}

static void test_table_nmzd(void) {
    nmz_table *t = NULL, *u = NULL;
    nmz_select sel = nmz_select_defaults();
    nmz_dataset *a = NULL, *b = NULL;
    write_file(test_path("t_named.csv"), "time,open,close,d1,dir\n1,1.5,1.25,0.5,up\n2,1.25,1.75,-0.25,down\n3,1.75,1.5,0.125,up\n");
    CHECK_OK(nmz_table_load(&t, test_path("t_named.csv"), NULL));
    if (!t) return;
    CHECK(nmz_table_rows(t) == 4 && nmz_table_cols(t) == 5 && !nmz_table_header_known(t));
    CHECK_OK(nmz_table_save_nmzd(t, -1, test_path("t_named.nmzd"))); /* the header decided: names */
    CHECK_OK(nmz_table_load(&u, test_path("t_named.nmzd"), NULL));
    if (u) {
        CHECK(nmz_table_rows(u) == 3 && nmz_table_header_known(u));
        CHECK(!strcmp(nmz_table_col_name(u, 1), "open") && nmz_table_col_classes(u, 4) == 2);
        CHECK(!strcmp(nmz_table_class_name(u, 4, 0), "up") && !strcmp(nmz_table_class_name(u, 4, 1), "down"));
    }
    sel.inputs = "open..close";
    sel.targets = "d1";
    CHECK_OK(nmz_table_dataset(t, &sel, &a));
    if (u) CHECK_OK(nmz_table_dataset(u, &sel, &b));
    if (a && b) {
        CHECK(same_dataset(a, b));
        CHECK(a->n_samples == 3 && a->n_inputs == 2 && a->n_outputs == 1);
        CHECK(a->x[0] == 1.5f && a->x[1] == 1.25f && a->y[2] == 0.125f);
    }
    nmz_dataset_free(a);
    nmz_dataset_free(b);
    a = b = NULL;
    /* labels as the target: one-hot, the class names kept */
    sel.inputs = "1,2";
    sel.targets = "dir";
    CHECK_OK(nmz_table_dataset(u, &sel, &a));
    if (a) CHECK(a->n_outputs == 2 && a->n_classes == 2 && a->y[0] == 1.0f && a->y[3] == 1.0f);
    nmz_dataset_free(a);
    a = NULL;
    /* labels as an input: refused, by name */
    sel.inputs = "open,dir";
    sel.targets = "d1";
    CHECK_STATUS(nmz_table_dataset(u, &sel, &a), NMZ_ERR_FORMAT);
    CHECK(strstr(nmz_last_error(), "holds class labels") != NULL);
    /* errors in specs */
    sel.inputs = "nope";
    CHECK_STATUS(nmz_table_dataset(u, &sel, &a), NMZ_ERR_ARG);
    CHECK(strstr(nmz_last_error(), "no column named 'nope'") != NULL);
    sel.inputs = "0-9";
    CHECK_STATUS(nmz_table_dataset(u, &sel, &a), NMZ_ERR_ARG);
    sel.inputs = "3-1";
    CHECK_STATUS(nmz_table_dataset(u, &sel, &a), NMZ_ERR_ARG);
    sel.inputs = "1,1";
    CHECK_STATUS(nmz_table_dataset(u, &sel, &a), NMZ_ERR_ARG);
    sel.inputs = "1-2";
    sel.targets = "2";
    CHECK_STATUS(nmz_table_dataset(u, &sel, &a), NMZ_ERR_ARG);
    /* targets default to the other columns */
    sel.inputs = "1-2";
    sel.targets = NULL;
    sel.header = 1;
    CHECK_STATUS(nmz_table_dataset(u, &sel, &a), NMZ_ERR_FORMAT); /* time, d1, dir: dir holds labels */
    nmz_table_free(t);
    nmz_table_free(u);
}

static void test_table_corrupt(void) {
    unsigned char *b, *c;
    size_t n = 0, i;
    nmz_table *t = NULL;
    write_file(test_path("t_small.csv"), "a,b,lab\n1,2,x\n3,4,y\n5,6,x\n");
    CHECK_OK(nmz_table_load(&t, test_path("t_small.csv"), NULL));
    if (!t) return;
    CHECK_OK(nmz_table_save_nmzd(t, -2, test_path("t_small.nmzd")));
    nmz_table_free(t);
    b = slurp(test_path("t_small.nmzd"), &n);
    CHECK(b != NULL && n > 40);
    if (!b) return;
    c = malloc(n);
    if (!c) {
        free(b);
        return;
    }
    for (i = 0; i < n; i++) { /* every byte flipped, with the CRC fixed so the parser itself is tested */
        nmz_table *u = NULL;
        uint32_t crc;
        nmz_status s;
        memcpy(c, b, n);
        c[i] ^= 0xA5;
        if (i < n - 4) {
            crc = nmz__crc32(0, c, n - 4);
            c[n - 4] = (unsigned char)crc;
            c[n - 3] = (unsigned char)(crc >> 8);
            c[n - 2] = (unsigned char)(crc >> 16);
            c[n - 1] = (unsigned char)(crc >> 24);
        }
        s = nmz_table_load_nmzd_mem(&u, c, n);
        if (s == NMZ_OK) { /* a value or a name changed: still a table, and usable */
            nmz_dataset *d = NULL;
            nmz_select sel = nmz_select_defaults();
            sel.n_inputs = 2;
            nmz_table_dataset(u, &sel, &d);
            nmz_dataset_free(d);
        }
        nmz_table_free(u);
    }
    for (i = 0; i < n; i++) { /* every truncation */
        nmz_table *u = NULL;
        CHECK(nmz_table_load_nmzd_mem(&u, b, i) != NMZ_OK);
        nmz_table_free(u);
    }
    free(c);
    free(b);
}

static void test_table_windows(void) {
    /* two symbols, 6 and 4 rows: sym, open, close, target */
    nmz_table *t = NULL;
    nmz_select sel = nmz_select_defaults();
    nmz_window_opts w = nmz_window_defaults();
    nmz_dataset *d = NULL;
    write_file(test_path("t_series.csv"), "sym,open,close,t\n"
                                          "A,1,2,10\nA,2,3,11\nA,3,4,12\nA,4,5,13\nA,5,6,14\nA,6,7,15\n"
                                          "B,10,20,1\nB,20,30,2\nB,30,40,3\nB,40,50,4\n");
    CHECK_OK(nmz_table_load(&t, test_path("t_series.csv"), NULL));
    if (!t) return;
    sel.inputs = "open,close";
    sel.targets = "t";
    w.window = 3;
    w.series = "sym";
    CHECK_OK(nmz_table_windows(t, &sel, &w, &d)); /* A: starts 0..3, B: starts 6..7 */
    if (d) {
        CHECK(d->n_samples == 6 && d->n_inputs == 6 && d->sample_rank == 2 && d->sample_shape[0] == 3 &&
              d->sample_shape[1] == 2);
        CHECK(d->x[0] == 1.0f && d->x[1] == 2.0f && d->x[5] == 4.0f && d->y[0] == 12.0f);
        CHECK(d->x[4 * 6] == 10.0f && d->y[4] == 3.0f && d->y[5] == 4.0f);
    }
    nmz_dataset_free(d);
    d = NULL;
    w.stride = 2;
    w.horizon = 1;
    CHECK_OK(nmz_table_windows(t, &sel, &w, &d)); /* A: starts 0, 2 (targets rows 3, 5); B: start 6 (row 9) */
    if (d) CHECK(d->n_samples == 3 && d->y[0] == 13.0f && d->y[1] == 15.0f && d->y[2] == 4.0f);
    nmz_dataset_free(d);
    d = NULL;
    w.stride = 1;
    w.horizon = 0;
    w.scale = NMZ_WSCALE_MINMAX;
    w.scale_targets = 2; /* the scale only */
    CHECK_OK(nmz_table_windows(t, &sel, &w, &d));
    if (d) { /* window 0: open 1..3, close 2..4: min 1, max 4 */
        CHECK_NEAR(d->x[0], 0.0, 1e-7);
        CHECK_NEAR(d->x[5], 1.0, 1e-7);
        CHECK_NEAR(d->x[1], 1.0 / 3.0, 1e-7);
        CHECK_NEAR(d->y[0], 12.0 / 3.0, 1e-6);
    }
    nmz_dataset_free(d);
    d = NULL;
    w.scale = NMZ_WSCALE_LAST;
    w.scale_ref = "close";
    w.scale_targets = 0;
    CHECK_OK(nmz_table_windows(t, &sel, &w, &d));
    if (d) { /* window 0: the last close is 4 */
        CHECK_NEAR(d->x[0], 1.0 / 4.0 - 1.0, 1e-7);
        CHECK_NEAR(d->x[5], 0.0, 1e-7);
        CHECK(d->y[0] == 12.0f);
    }
    nmz_dataset_free(d);
    d = NULL;
    w.scale = NMZ_WSCALE_ZSCORE;
    w.scale_ref = NULL;
    w.scale_columns = "close";
    CHECK_OK(nmz_table_windows(t, &sel, &w, &d));
    if (d) { /* window 0: close 2, 3, 4 (mean 3, sd sqrt(2/3)); open unscaled */
        CHECK_NEAR(d->x[1], -1.0 / sqrt(2.0 / 3.0), 1e-6);
        CHECK(d->x[0] == 1.0f);
    }
    nmz_dataset_free(d);
    d = NULL;
    w = nmz_window_defaults();
    w.window = 7;
    w.series = "sym";
    CHECK_STATUS(nmz_table_windows(t, &sel, &w, &d), NMZ_ERR_FORMAT); /* no series is that long */
    w.window = 2;
    nmz_memory_limit(16); /* the windows do not fit: refused before they are made, saying what they need */
    CHECK_STATUS(nmz_table_windows(t, &sel, &w, &d), NMZ_ERR_NOMEM);
    CHECK(strstr(nmz_last_error(), "windows of 2 x") && strstr(nmz_last_error(), "of memory; 0.0 MiB is available"));
    nmz_memory_limit(0);
    nmz_table_free(t);
}


/* a minmax range, a scale-only column, a mode per target, the
 * rows that end a window (the references computed by hand) */
static void test_table_windows_study(void) {
    nmz_table *t = NULL;
    nmz_select sel = nmz_select_defaults();
    nmz_window_opts w = nmz_window_defaults();
    nmz_dataset *d = NULL;
    static const float want_x[3][8] = {{0.0f, -1.0f, -0.5f, 0.5f, 1.0f, -0.5f, 0.5f, 1.0f},
                                       {1.0f, -1.0f, 0.5f, 1.5f, 0.5f, -0.5f, 0.0f, 0.75f},
                                       {0.0f, -1.0f, -0.5f, 0.75f, 1.0f, -0.5f, 0.5f, 1.25f}};
    static const float want_y[3][2] = {{-0.5f, -1.0f}, {0.5f, -1.0f}, {-0.25f, 1.0f}};
    int k, j;
    write_file(test_path("t_study.csv"), "high,low,close,atr,d1,dir,end\n"
                                         "10,8,9,1.0,0.5,1,0\n12,9,11,2.0,-1.0,-1,1\n14,10,13,3.0,2.0,1,0\n"
                                         "13,11,12,1.5,1.0,-1,1\n15,12,14,2.5,-0.5,1,1\n");
    CHECK_OK(nmz_table_load(&t, test_path("t_study.csv"), NULL));
    if (!t) return;
    sel.inputs = "high,low,close,atr";
    sel.targets = "d1,dir";
    w.window = 2;
    w.scale = NMZ_WSCALE_MINMAX;
    w.has_range = 1;
    w.range_lo = -1.0;
    w.range_hi = 1.0;
    w.scale_columns = "high..close";
    w.scale_only = "atr";
    w.target_modes = "diff,none";
    w.rows = "end";
    CHECK_OK(nmz_table_windows(t, &sel, &w, &d)); /* windows end at rows 1, 3 and 4 */
    if (d) {
        CHECK(d->n_samples == 3 && d->n_inputs == 8 && d->n_outputs == 2);
        for (k = 0; k < 3 && d->n_samples == 3; k++) {
            for (j = 0; j < 8; j++) CHECK_NEAR(d->x[k * 8 + j], want_x[k][j], 1e-6);
            for (j = 0; j < 2; j++) CHECK_NEAR(d->y[k * 2 + j], want_y[k][j], 1e-6);
        }
    }
    nmz_dataset_free(d);
    d = NULL;
    /* one mode for every target; same = shifted and scaled like the prices */
    w.target_modes = "same";
    w.rows = NULL;
    CHECK_OK(nmz_table_windows(t, &sel, &w, &d)); /* window 0 (rows 0-1): d1 -1 -> -1 + (-1 - 8) / 2 */
    if (d) CHECK(d->n_samples == 4 && fabs(d->y[0] - (-5.5f)) < 1e-6 && fabs(d->y[1] - (-1.0f + (-1.0f - 8.0f) * 0.5f)) < 1e-6);
    nmz_dataset_free(d);
    d = NULL;
    /* the errors */
    w.target_modes = "diff,none,same";
    CHECK_STATUS(nmz_table_windows(t, &sel, &w, &d), NMZ_ERR_ARG); /* 3 modes, 2 targets */
    w.target_modes = "diff,sideways";
    CHECK_STATUS(nmz_table_windows(t, &sel, &w, &d), NMZ_ERR_ARG);
    w.target_modes = NULL;
    w.scale_only = "close";
    CHECK_STATUS(nmz_table_windows(t, &sel, &w, &d), NMZ_ERR_ARG); /* a scale column too */
    w.scale_only = "d1";
    CHECK_STATUS(nmz_table_windows(t, &sel, &w, &d), NMZ_ERR_ARG); /* not an input */
    w.scale_only = NULL;
    w.scale = NMZ_WSCALE_ZSCORE;
    CHECK_STATUS(nmz_table_windows(t, &sel, &w, &d), NMZ_ERR_ARG); /* a range is minmax's */
    w.scale = NMZ_WSCALE_MINMAX;
    w.range_lo = 1.0;
    CHECK_STATUS(nmz_table_windows(t, &sel, &w, &d), NMZ_ERR_ARG); /* LO < HI */
    w.has_range = 0;
    w.rows = "end";
    w.stride = 2;
    CHECK_STATUS(nmz_table_windows(t, &sel, &w, &d), NMZ_ERR_ARG); /* the column decides, stride 1 */
    /* a [0, 1] range is plain minmax, bit for bit */
    {
        nmz_dataset *a = NULL, *b = NULL;
        w = nmz_window_defaults();
        w.window = 2;
        w.scale = NMZ_WSCALE_MINMAX;
        w.scale_targets = 1;
        CHECK_OK(nmz_table_windows(t, &sel, &w, &a));
        w.has_range = 1;
        w.range_lo = 0.0;
        w.range_hi = 1.0;
        CHECK_OK(nmz_table_windows(t, &sel, &w, &b));
        if (a && b)
            CHECK(!memcmp(a->x, b->x, (size_t)a->n_samples * a->n_inputs * sizeof(float)) &&
                  !memcmp(a->y, b->y, (size_t)a->n_samples * a->n_outputs * sizeof(float)));
        nmz_dataset_free(a);
        nmz_dataset_free(b);
    }
    nmz_table_free(t);
}

/* the u32 version of a .nmzd file in memory */
static uint32_t nmzd_version(const unsigned char *b) {
    return (uint32_t)b[8] | (uint32_t)b[9] << 8 | (uint32_t)b[10] << 16 | (uint32_t)b[11] << 24;
}

/* every byte of a file flipped (CRC fixed) and every truncation: refused or a usable table, never a crash */
static void fuzz_nmzd(const char *path) {
    unsigned char *b, *c;
    size_t n = 0, i;
    b = slurp(path, &n);
    CHECK(b != NULL && n > 40);
    if (!b) return;
    c = malloc(n);
    if (!c) {
        free(b);
        return;
    }
    for (i = 0; i < n; i++) {
        nmz_table *u = NULL;
        uint32_t crc;
        memcpy(c, b, n);
        c[i] ^= 0xA5;
        if (i < n - 4) {
            crc = nmz__crc32(0, c, n - 4);
            c[n - 4] = (unsigned char)crc;
            c[n - 3] = (unsigned char)(crc >> 8);
            c[n - 2] = (unsigned char)(crc >> 16);
            c[n - 1] = (unsigned char)(crc >> 24);
        }
        if (nmz_table_load_nmzd_mem(&u, c, n) == NMZ_OK) {
            nmz_dataset *d = NULL;
            nmz_select sel = nmz_select_defaults();
            sel.n_inputs = 2;
            nmz_table_dataset(u, &sel, &d);
            nmz_dataset_free(d);
        }
        nmz_table_free(u);
    }
    for (i = 0; i < n; i++) {
        nmz_table *u = NULL;
        CHECK(nmz_table_load_nmzd_mem(&u, b, i) != NMZ_OK);
        nmz_table_free(u);
    }
    free(c);
    free(b);
}

static int same_windows(const nmz_dataset *a, const nmz_dataset *b) {
    return a && b && a->n_samples == b->n_samples && a->n_inputs == b->n_inputs && a->n_outputs == b->n_outputs &&
           !memcmp(a->x, b->x, (size_t)a->n_samples * a->n_inputs * sizeof(float)) &&
           !memcmp(a->y, b->y, (size_t)a->n_samples * a->n_outputs * sizeof(float));
}

/* float64 columns: kept from a CSV where float32 is not exact, written as .nmzd version 2,
 * read back exactly; windows scaled from them in double equal the CSV's */
static void test_table_f64(void) {
    static const char *csv = "time,open,high,low,close,vol,dir,next\n"
                             "1,2650.123,2651.987,2649.501,2651.004,120,up,2651.311\n"
                             "2,2651.004,2652.250,2650.875,2651.311,98,up,2650.777\n"
                             "3,2651.311,2651.500,2650.102,2650.777,143,down,2652.019\n"
                             "4,2650.777,2652.333,2650.700,2652.019,77,up,2651.468\n"
                             "5,2652.019,2652.020,2651.111,2651.468,210,down,2651.999\n"
                             "6,2651.468,2652.444,2651.400,2651.999,64,up,2652.5\n";
    nmz_table *t = NULL, *u = NULL, *v32 = NULL, *u2 = NULL, *cache = NULL;
    nmz_select sel = nmz_select_defaults();
    nmz_window_opts w = nmz_window_defaults();
    nmz_dataset *a = NULL, *b = NULL, *c = NULL;
    unsigned char *f1 = NULL, *f2 = NULL;
    size_t n1 = 0, n2 = 0;
    int differs = 0;
    int64_t k;
    write_file(test_path("t_gold.csv"), csv);
    CHECK_OK(nmz_table_load(&t, test_path("t_gold.csv"), NULL));
    if (!t) return;
    /* the prices are kept in double; time, the volume (whole numbers) and the labels are not */
    CHECK(nmz_table_col_f64(t, 1) && nmz_table_col_f64(t, 2) && nmz_table_col_f64(t, 3) && nmz_table_col_f64(t, 4));
    CHECK(nmz_table_col_f64(t, 7) && !nmz_table_col_f64(t, 0) && !nmz_table_col_f64(t, 5) && !nmz_table_col_f64(t, 6));
    /* "auto": version 2, the float64 columns as the table holds them; read back the same */
    CHECK_OK(nmz_table_save_nmzd_f64(t, -1, "auto", test_path("t_gold64.nmzd")));
    CHECK_OK(nmz_table_load(&u, test_path("t_gold64.nmzd"), NULL));
    f1 = slurp(test_path("t_gold64.nmzd"), &n1);
    CHECK(f1 && nmzd_version(f1) == 2);
    if (u)
        for (k = 0; k < 8; k++) CHECK(nmz_table_col_f64(u, k) == nmz_table_col_f64(t, k));
    /* a round trip writes the same bytes */
    if (u) CHECK_OK(nmz_table_save_nmzd_f64(u, -1, "auto", test_path("t_gold64b.nmzd")));
    f2 = slurp(test_path("t_gold64b.nmzd"), &n2);
    CHECK(f1 && f2 && n1 == n2 && !memcmp(f1, f2, n1));
    free(f2);
    f2 = NULL;
    /* without float64 columns: version 1, as before (older readers keep reading it) */
    CHECK_OK(nmz_table_save_nmzd(t, -1, test_path("t_gold32.nmzd")));
    CHECK_OK(nmz_table_load(&v32, test_path("t_gold32.nmzd"), NULL));
    f2 = slurp(test_path("t_gold32.nmzd"), &n2);
    CHECK(f2 && nmzd_version(f2) == 1 && n2 < n1);
    if (v32) CHECK(!nmz_table_col_f64(v32, 1));
    free(f2);
    f2 = NULL;
    /* plain datasets: (float) of the double, the same float32 as the CSV always gave */
    sel.inputs = "open..vol";
    sel.targets = "next";
    CHECK_OK(nmz_table_dataset(t, &sel, &a));
    if (u) CHECK_OK(nmz_table_dataset(u, &sel, &b));
    if (v32) CHECK_OK(nmz_table_dataset(v32, &sel, &c));
    CHECK(a && b && c && same_dataset(a, b) && same_dataset(a, c));
    if (a) CHECK(a->x[0] == (float)2650.123 && a->y[0] == (float)2651.311);
    nmz_dataset_free(a);
    nmz_dataset_free(b);
    nmz_dataset_free(c);
    a = b = c = NULL;
    /* windows scaled in double: the float64 bars give exactly the CSV's windows; float32 bars do not */
    sel.inputs = "open..close";
    sel.targets = "next";
    w.window = 3;
    w.scale = NMZ_WSCALE_MINMAX;
    w.target_modes = "same";
    CHECK_OK(nmz_table_windows(t, &sel, &w, &a));
    if (u) CHECK_OK(nmz_table_windows(u, &sel, &w, &b));
    if (v32) CHECK_OK(nmz_table_windows(v32, &sel, &w, &c));
    CHECK(same_windows(a, b));
    if (a && c) {
        for (k = 0; k < a->n_samples * a->n_inputs; k++) differs |= a->x[k] != c->x[k];
        CHECK(differs); /* float32 prices lose digits before the scaling */
    }
    if (a) { /* window 0, by hand in double: min 2649.501, max 2652.250; open of row 1 = 2650.123 */
        const double lo = 2649.501, hi = 2652.250;
        CHECK(a->x[0] == (float)((2650.123 - lo) * (1.0 / (hi - lo))));
        CHECK(a->y[0] == (float)((2652.019 - lo) * (1.0 / (hi - lo))));
    }
    nmz_dataset_free(a);
    nmz_dataset_free(b);
    nmz_dataset_free(c);
    a = b = c = NULL;
    /* the server's cache form (the first row undecided) keeps them too */
    CHECK_OK(nmz_table_save_nmzd_f64(t, -2, "auto", test_path("t_gold_cache.nmzd")));
    CHECK_OK(nmz_table_load(&cache, test_path("t_gold_cache.nmzd"), NULL));
    CHECK_OK(nmz_table_windows(t, &sel, &w, &a));
    if (cache) CHECK_OK(nmz_table_windows(cache, &sel, &w, &b));
    CHECK(same_windows(a, b));
    nmz_dataset_free(a);
    nmz_dataset_free(b);
    a = b = NULL;
    /* chosen columns: only those; labels cannot be float64 */
    CHECK_OK(nmz_table_save_nmzd_f64(t, -1, "open,close", test_path("t_gold_oc.nmzd")));
    CHECK_OK(nmz_table_load(&u2, test_path("t_gold_oc.nmzd"), NULL));
    if (u2) CHECK(nmz_table_col_f64(u2, 1) && nmz_table_col_f64(u2, 4) && !nmz_table_col_f64(u2, 2));
    CHECK_STATUS(nmz_table_save_nmzd_f64(t, -1, "dir", test_path("t_gold_bad.nmzd")), NMZ_ERR_ARG);
    CHECK(strstr(nmz_last_error(), "class labels") != NULL);
    /* a later version is refused by name */
    if (f1) {
        unsigned char *g = malloc(n1);
        nmz_table *x = NULL;
        uint32_t crc;
        if (g) {
            memcpy(g, f1, n1);
            g[8] = 3;
            crc = nmz__crc32(0, g, n1 - 4);
            g[n1 - 4] = (unsigned char)crc;
            g[n1 - 3] = (unsigned char)(crc >> 8);
            g[n1 - 2] = (unsigned char)(crc >> 16);
            g[n1 - 1] = (unsigned char)(crc >> 24);
            CHECK_STATUS(nmz_table_load_nmzd_mem(&x, g, n1), NMZ_ERR_FORMAT);
            CHECK(strstr(nmz_last_error(), "version 3") != NULL);
            nmz_table_free(x);
            free(g);
        }
    }
    /* a float64 value outside float32's range is refused (as in a CSV) */
    if (f1) {
        unsigned char *g = malloc(n1);
        nmz_table *x = NULL;
        uint32_t crc;
        size_t at = n1 - 4 - 8; /* the last value of the last row: next, a float64 */
        if (g) {
            memcpy(g, f1, n1);
            memset(g + at, 0, 8);
            g[at + 7] = 0x7f; /* 2^1024: +inf */
            g[at + 6] = 0xf0;
            crc = nmz__crc32(0, g, n1 - 4);
            g[n1 - 4] = (unsigned char)crc;
            g[n1 - 3] = (unsigned char)(crc >> 8);
            g[n1 - 2] = (unsigned char)(crc >> 16);
            g[n1 - 1] = (unsigned char)(crc >> 24);
            CHECK_STATUS(nmz_table_load_nmzd_mem(&x, g, n1), NMZ_ERR_FORMAT);
            CHECK(strstr(nmz_last_error(), "outside float32") != NULL);
            nmz_table_free(x);
            free(g);
        }
    }
    fuzz_nmzd(test_path("t_gold64.nmzd"));
    fuzz_nmzd(test_path("t_gold_cache.nmzd"));
    free(f1);
    nmz_table_free(t);
    nmz_table_free(u);
    nmz_table_free(u2);
    nmz_table_free(v32);
    nmz_table_free(cache);
}

/* lazy windows equal the windows made at once, bit for bit: the inputs and targets, every
 * scaling (minmax with a range, zscore, last, scale-only columns, target modes), a float64 column, a series
 * column and a column of window ends; then training (shuffled, with validation and a fitted
 * normalization), evaluation, batch prediction and permutation importance give the same numbers */
static nmz_net *lazy_net(int window, int ni, int seed) {
    nmz_net *n = NULL;
    int64_t shape[2] = {window, ni};
    nmz_train_opts *o;
    if (nmz_net_create(&n, 2, shape, (uint64_t)seed) != NMZ_OK) return NULL;
    nmz_net_add(n, nmz_layer_flatten());
    nmz_net_add_dense(n, 6, NMZ_ACT_TANH, NMZ_INIT_AUTO);
    nmz_net_add_dense(n, 1, NMZ_ACT_LINEAR, NMZ_INIT_AUTO);
    nmz_net_set_loss(n, NMZ_LOSS_MSE);
    nmz_net_set_normalization(n, NMZ_NORM_ZSCORE);
    o = nmz_net_train_config(n);
    o->max_epochs = 3;
    o->batch_size = 7;
    o->learning_rate = 0.01f;
    o->shuffle = 1;
    o->val_fraction = 0.2f;
    o->target_loss = 0.0;
    return n;
}

static void test_table_lazy_windows(void) {
    char *csv = malloc(200000);
    size_t at = 0;
    int r, c, cfg;
    nmz_table *t = NULL;
    if (!csv) return;
    at += (size_t)snprintf(csv + at, 200000 - at, "sym,price,f1,f2,atr,end,y,yd\n");
    for (r = 0; r < 400; r++) { /* two series; price needs float64 (2650.123...) */
        double p = 2650.0 + 0.123 * r + ((r * 37) % 11) * 0.5;
        at += (size_t)snprintf(csv + at, 200000 - at, "%s,%.3f,%g,%g,%g,%d,%g,%g\n", r < 230 ? "A" : "B", p, (double)((r * 13) % 17) - 8.0,
                              sin(r * 0.1), 0.5 + (r % 5) * 0.25, r % 3 != 1, cos(r * 0.07) * 3.0 + p * 0.001,
                              (double)((r * 7) % 9) - 4.0);
    }
    write_file(test_path("t_lazy.csv"), csv);
    free(csv);
    CHECK_OK(nmz_table_load(&t, test_path("t_lazy.csv"), NULL));
    if (!t) return;
    CHECK(nmz_table_col_f64(t, 1)); /* price: float64 */
    for (cfg = 0; cfg < 5; cfg++) {
        nmz_select sel = nmz_select_defaults();
        nmz_window_opts w = nmz_window_defaults();
        nmz_dataset *a = NULL, *b = NULL;
        nmz_net *na = NULL, *nb = NULL;
        float *xa, *xb;
        sel.inputs = "price,f1,f2,atr";
        sel.targets = cfg == 4 ? "y,yd" : "y";
        w.window = 12;
        w.series = "sym";
        w.stride = cfg == 2 ? 3 : 1;
        if (cfg == 0) { w.scale = NMZ_WSCALE_MINMAX; w.has_range = 1; w.range_lo = -1.0; w.range_hi = 1.0; w.scale_columns = "price"; w.scale_only = "atr"; w.target_modes = "same"; }
        if (cfg == 1) { w.scale = NMZ_WSCALE_ZSCORE; w.scale_columns = "price,f1"; w.scale_targets = 1; w.rows = "end"; }
        if (cfg == 2) { w.scale = NMZ_WSCALE_LAST; w.scale_ref = "price"; w.scale_columns = "price"; w.scale_targets = 2; w.horizon = 2; }
        if (cfg == 4) { w.scale = NMZ_WSCALE_MINMAX; w.scale_columns = "price"; w.target_modes = "same,diff"; }
        CHECK_OK(nmz_table_windows(t, &sel, &w, &a));
        w.lazy = 1;
        CHECK_OK(nmz_table_windows(t, &sel, &w, &b));
        if (!a || !b) {
            nmz_dataset_free(a);
            nmz_dataset_free(b);
            continue;
        }
        CHECK(!nmz_dataset_is_lazy(a) && nmz_dataset_is_lazy(b) && !b->x && a->n_samples == b->n_samples);
        CHECK(nmz_dataset_bytes(b) < nmz_dataset_bytes(a));
        xa = malloc((size_t)a->n_samples * a->n_inputs * sizeof(float));
        xb = malloc((size_t)a->n_samples * a->n_inputs * sizeof(float));
        CHECK_OK(nmz_dataset_inputs(a, NULL, 0, a->n_samples, xa));
        CHECK_OK(nmz_dataset_inputs(b, NULL, 0, b->n_samples, xb));
        CHECK_MSG(xa && xb && !memcmp(xa, xb, (size_t)a->n_samples * a->n_inputs * sizeof(float)) &&
                      !memcmp(a->y, b->y, (size_t)a->n_samples * a->n_outputs * sizeof(float)),
                  "configuration %d: the lazy windows differ", cfg);
        if (cfg != 4) {
            float *pa = malloc((size_t)a->n_samples * sizeof(float)), *pb = malloc((size_t)a->n_samples * sizeof(float));
            double la = 0, lb = 0;
            nmz_train_result ra, rb;
            na = lazy_net(12, 4, 9);
            nb = lazy_net(12, 4, 9);
            if (na && nb && pa && pb) {
                int i, j;
                CHECK_OK(nmz_net_fit_normalization(na, a));
                CHECK_OK(nmz_net_fit_normalization(nb, b));
                CHECK_OK(nmz_net_train(na, a, NULL, &ra));
                CHECK_OK(nmz_net_train(nb, b, NULL, &rb));
                CHECK(ra.loss == rb.loss && ra.val_loss == rb.val_loss && ra.epochs == rb.epochs);
                for (i = 0; i < nmz_net_layer_count(na); i++)
                    for (j = 0; j < nmz_layer_param_count(nmz_net_layer(na, i)); j++) {
                        const nmz_tensor *ta = nmz_layer_param_value(nmz_net_layer(na, i), j),
                                         *tb = nmz_layer_param_value(nmz_net_layer(nb, i), j);
                        CHECK_MSG(!memcmp(ta->data, tb->data, ta->size * sizeof(float)), "configuration %d: weights differ", cfg);
                    }
                CHECK_OK(nmz_net_evaluate(na, a, &la, NULL));
                CHECK_OK(nmz_net_evaluate(nb, b, &lb, NULL));
                CHECK(la == lb);
                CHECK_OK(nmz_net_predict_batch(na, xa, a->n_samples, pa));
                CHECK_OK(nmz_net_predict_batch(nb, xb, b->n_samples, pb));
                CHECK(!memcmp(pa, pb, (size_t)a->n_samples * sizeof(float)));
                { /* importance: every feature a group, two repeats */
                    nmz_importance *ia = NULL, *ib = NULL;
                    nmz_importance_opts io = nmz_importance_defaults();
                    int *grp = malloc((size_t)a->n_inputs * sizeof(int));
                    int64_t e;
                    io.repeats = 2;
                    for (e = 0; grp && e < a->n_inputs; e++) grp[e] = e % 4;
                    if (grp) {
                        CHECK_OK(nmz_net_importance(na, a, grp, NULL, 4, &io, &ia));
                        CHECK_OK(nmz_net_importance(nb, b, grp, NULL, 4, &io, &ib));
                        CHECK(ia && ib && ia->base_loss == ib->base_loss && (ia->scale_ratio == ib->scale_ratio || (isnan(ia->scale_ratio) && isnan(ib->scale_ratio))));
                        for (e = 0; ia && ib && e < 4; e++)
                            CHECK_MSG(ia->delta[e] == ib->delta[e],
                                      "configuration %d: importance of group %" PRId64 " differs", cfg, e);
                    }
                    nmz_importance_free(ia);
                    nmz_importance_free(ib);
                    free(grp);
                }
            }
            free(pa);
            free(pb);
        }
        nmz_net_free(na);
        nmz_net_free(nb);
        free(xa);
        free(xb);
        nmz_dataset_free(a);
        nmz_dataset_free(b);
        (void)c;
    }
    { /* the limit is on the series now: a lazy set far beyond the windows' bytes is fine */
        nmz_select sel = nmz_select_defaults();
        nmz_window_opts w = nmz_window_defaults();
        nmz_dataset *d = NULL;
        sel.inputs = "price,f1,f2,atr";
        sel.targets = "y";
        w.window = 300;
        nmz_memory_limit(100000); /* the windows: 101 x 300 x 4 x 4 = 485 KB; the series: 400 x 4 columns */
        CHECK_STATUS(nmz_table_windows(t, &sel, &w, &d), NMZ_ERR_NOMEM);
        w.lazy = 1;
        CHECK_OK(nmz_table_windows(t, &sel, &w, &d));
        nmz_memory_limit(0);
        nmz_dataset_free(d);
    }
    nmz_table_free(t);
}

/* class labels numbered by where they first appear in a file: matched by name to the model's classes */
static void test_table_class_order(void) {
    char *args[] = {"2", "3:softmax", "--seed", "1"};
    nmz_model_env env;
    nmz_net *net = NULL;
    nmz_dataset *a = NULL, *b = NULL, *c = NULL;
    nmz_csv_opts co = nmz_csv_defaults();
    nmz_train_opts o = nmz_train_defaults();
    write_file(test_path("t_cls_a.csv"), "x,y,label\n1,0,bee\n0,1,ant\n1,1,cat\n0,0,bee\n");
    write_file(test_path("t_cls_b.csv"), "x,y,label\n1,1,cat\n1,0,bee\n1,1,cat\n");
    write_file(test_path("t_cls_c.csv"), "x,y,label\n1,1,cat\n0,0,elk\n");
    memset(&env, 0, sizeof env);
    co.n_inputs = 2;
    CHECK_OK(nmz_model_new(4, args, &env, &net));
    CHECK_OK(nmz_dataset_load_csv(&a, test_path("t_cls_a.csv"), &co));
    CHECK_OK(nmz_dataset_load_csv(&b, test_path("t_cls_b.csv"), &co));
    CHECK_OK(nmz_dataset_load_csv(&c, test_path("t_cls_c.csv"), &co));
    if (!net || !a || !b || !c) goto out;
    CHECK(!strcmp(b->class_names[0], "cat") && b->n_outputs == 2); /* the file's own order, its own classes */
    /* a model without classes: by position (not training), as before */
    CHECK_OK(nmz_dataset_match_classes(b, net, 0));
    CHECK(nmz_net_class_count(net) == 0 && b->n_outputs == 2);
    /* training data: a new model takes the labels, in the file's order */
    CHECK_OK(nmz_dataset_match_classes(a, net, 1));
    CHECK(nmz_net_class_count(net) == 3 && !strcmp(nmz_net_class_name(net, 0), "bee") &&
          !strcmp(nmz_net_class_name(net, 2), "cat"));
    /* another order and fewer classes: the model's order, a column for each of its classes */
    CHECK(b->y[0] == 1.0f && b->y[3] == 1.0f); /* cat, then bee, in the file's own columns */
    CHECK_OK(nmz_dataset_match_classes(b, net, 0));
    CHECK(b->n_outputs == 3 && b->n_classes == 3 && !strcmp(b->class_names[0], "bee"));
    CHECK(b->y[0] == 0.0f && b->y[2] == 1.0f && b->y[3] == 1.0f && b->y[5] == 0.0f);
    /* a label the model does not know: an error naming it, also for training data when the outputs are full */
    CHECK_STATUS(nmz_dataset_match_classes(c, net, 0), NMZ_ERR_ARG);
    CHECK(strstr(nmz_last_error(), "'elk'") != NULL);
    CHECK_STATUS(nmz_dataset_match_classes(c, net, 1), NMZ_ERR_ARG);
    CHECK(nmz_net_class_count(net) == 3);
    /* training refuses data whose classes are not in the model's order */
    nmz_dataset_free(b);
    b = NULL;
    CHECK_OK(nmz_dataset_load_csv(&b, test_path("t_cls_b.csv"), &co));
    o.max_epochs = 1;
    o.val_fraction = 0.0f;
    CHECK_OK(nmz_net_train(net, a, &o, NULL));
    if (b) {
        nmz_dataset *v[1];
        v[0] = b;
        CHECK(nmz_net_train_parts(net, (const nmz_dataset *const *)v, 1, NULL, &o, NULL, NULL) != NMZ_OK);
        CHECK(strstr(nmz_last_error(), "nmz_dataset_match_classes") != NULL);
    }
out:
    nmz_dataset_free(a);
    nmz_dataset_free(b);
    nmz_dataset_free(c);
    nmz_net_free(net);
}

const test_case table_tests[] = {
    {"table_class_order", test_table_class_order},
    {"table_like_csv", test_table_like_csv},
    {"table_nmzd", test_table_nmzd},
    {"table_corrupt", test_table_corrupt},
    {"table_windows", test_table_windows},
    {"table_windows_study", test_table_windows_study},
    {"table_f64", test_table_f64},
    {"table_lazy_windows", test_table_lazy_windows},
    {NULL, NULL},
};
