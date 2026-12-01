/* bench_windows.c — lazy windows against windows made at once (DESIGN decision 223): a synthetic series of
 * ROWS bars x FEATURES features (a random walk per feature, a next-bar target), WINDOW-bar windows at stride 1,
 * one epoch of a small net (flatten, dense 16 tanh, dense 1; MSE, Adam, batch 64). Prints the windows' memory
 * (the dataset's bytes), the process's resident memory after the dataset is made and at most, and the epoch.
 *
 *   bench_windows ROWS FEATURES WINDOW lazy|materialized [EPOCHS]
 *
 * The table is built in memory as a .nmzd (no file); it is freed once the windows exist, as the program and
 * the server do. Resident memory is read from /proc/self/status (Linux; elsewhere 0). */
#include "neuromz.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static uint32_t crc_table[256];

static void crc_init(void) {
    uint32_t i, k, c;
    for (i = 0; i < 256; i++) {
        c = i;
        for (k = 0; k < 8; k++) c = c & 1 ? 0xEDB88320u ^ (c >> 1) : c >> 1;
        crc_table[i] = c;
    }
}

static uint32_t crc32_of(const unsigned char *p, size_t n) {
    uint32_t c = 0xFFFFFFFFu;
    size_t i;
    for (i = 0; i < n; i++) c = crc_table[(c ^ p[i]) & 0xFF] ^ (c >> 8);
    return c ^ 0xFFFFFFFFu;
}

static unsigned char *put32(unsigned char *p, uint32_t v) {
    p[0] = (unsigned char)v;
    p[1] = (unsigned char)(v >> 8);
    p[2] = (unsigned char)(v >> 16);
    p[3] = (unsigned char)(v >> 24);
    return p + 4;
}

/* VmRSS or VmHWM, MiB */
static double proc_mib(const char *key) {
    FILE *f = fopen("/proc/self/status", "r");
    char line[256];
    double kb = 0;
    size_t kl = strlen(key);
    if (!f) return 0;
    while (fgets(line, sizeof line, f))
        if (!strncmp(line, key, kl)) kb = atof(line + kl + 1);
    fclose(f);
    return kb / 1024.0;
}

static double now(void) {
    struct timespec ts;
    timespec_get(&ts, TIME_UTC);
    return (double)ts.tv_sec + ts.tv_nsec * 1e-9;
}

int main(int argc, char **argv) {
    long rows, feats, window, epochs = 1, r, c;
    int lazy, cols;
    size_t n;
    unsigned char *buf, *p;
    nmz_table *t = NULL;
    nmz_select sel = nmz_select_defaults();
    nmz_window_opts w = nmz_window_defaults();
    nmz_dataset *ds = NULL;
    nmz_net *net = NULL;
    nmz_train_opts *o;
    nmz_train_result res;
    char spec[64];
    double t0, t_made, t_epoch, *walk;
    int shape[2];
    if (argc < 5) {
        fprintf(stderr, "usage: bench_windows ROWS FEATURES WINDOW lazy|materialized [EPOCHS]\n");
        return 2;
    }
    rows = atol(argv[1]);
    feats = atol(argv[2]);
    window = atol(argv[3]);
    lazy = !strcmp(argv[4], "lazy");
    if (argc > 5) epochs = atol(argv[5]);
    if (rows < window + 2 || feats < 1 || feats > 10000 || window < 1) return 2;
    cols = (int)feats + 1;
    crc_init();
    /* .nmzd version 1, float32: magic, version, flags, rows, cols, dtype, names, no classes, no sections */
    n = 8 + 4 + 4 + 8 + 4 + 4 + (size_t)cols * (4 + 8 + 4) + 4 + (size_t)rows * cols * 4 + 4;
    if (!(buf = malloc(n)) || !(walk = calloc((size_t)feats, sizeof *walk))) return 1;
    memcpy(buf, "\x89NMZD\r\n\x1a", 8);
    p = put32(buf + 8, 1);
    p = put32(p, 0);
    p = put32(p, (uint32_t)rows);
    p = put32(p, 0);
    p = put32(p, (uint32_t)cols);
    p = put32(p, 1);
    for (c = 0; c < cols; c++) {
        char nm[9];
        snprintf(nm, sizeof nm, c < feats ? "f%07ld" : "target00", c);
        p = put32(p, 8);
        memcpy(p, nm, 8);
        p += 8;
        p = put32(p, 0);
    }
    p = put32(p, 0);
    srand(7);
    for (r = 0; r < rows; r++)
        for (c = 0; c < cols; c++) {
            float v;
            uint32_t u;
            if (c < feats) {
                walk[c] += (double)rand() / RAND_MAX - 0.5;
                v = (float)walk[c];
            } else {
                v = (float)(walk[0] + (double)rand() / RAND_MAX - 0.5); /* the next bar's first feature */
            }
            memcpy(&u, &v, 4);
            p = put32(p, u);
        }
    p = put32(p, crc32_of(buf, (size_t)(p - buf)));
    if (nmz_table_load_nmzd_mem(&t, buf, (size_t)(p - buf)) != NMZ_OK) {
        fprintf(stderr, "table: %s\n", nmz_last_error());
        return 1;
    }
    free(buf);
    free(walk);
    snprintf(spec, sizeof spec, "0-%ld", feats - 1);
    sel.inputs = spec;
    sel.targets = "target00";
    w.window = (int)window;
    w.scale = NMZ_WSCALE_ZSCORE;
    w.scale_columns = "f0000000";
    w.lazy = lazy;
    t0 = now();
    if (nmz_table_windows(t, &sel, &w, &ds) != NMZ_OK) {
        fprintf(stderr, "windows: %s\n", nmz_last_error());
        return 1;
    }
    t_made = now() - t0;
    nmz_table_free(t);
    shape[0] = (int)window;
    shape[1] = (int)feats;
    nmz_net_create(&net, 2, shape, 3);
    nmz_net_add(net, nmz_layer_flatten());
    nmz_net_add_dense(net, 16, NMZ_ACT_TANH, NMZ_INIT_AUTO);
    nmz_net_add_dense(net, 1, NMZ_ACT_LINEAR, NMZ_INIT_AUTO);
    nmz_net_set_loss(net, NMZ_LOSS_MSE);
    o = nmz_net_train_config(net);
    o->optimizer = NMZ_OPT_ADAM;
    o->learning_rate = 0.001f;
    o->batch_size = 64;
    o->max_epochs = (int)epochs;
    o->target_loss = 0.0;
    o->shuffle = 1;
    printf("%s: %d windows of %ld x %ld from %ld bars; dataset %.1f MiB, made in %.2f s; resident %.0f MiB after\n",
           lazy ? "lazy" : "materialized", ds->n_samples, window, feats, rows, nmz_dataset_bytes(ds) / 1048576.0, t_made,
           proc_mib("VmRSS:"));
    fflush(stdout);
    t0 = now();
    if (nmz_net_train(net, ds, NULL, &res) != NMZ_OK) {
        fprintf(stderr, "train: %s\n", nmz_last_error());
        return 1;
    }
    t_epoch = (now() - t0) / (double)res.epochs;
    printf("  %d epoch(s): %.1f s each (%.0f windows/s), loss %.6g; resident at most %.0f MiB\n", res.epochs, t_epoch,
           ds->n_samples / t_epoch, res.loss, proc_mib("VmHWM:"));
    nmz_net_free(net);
    nmz_dataset_free(ds);
    return 0;
}
