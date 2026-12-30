/* test_diffusion.c — 2.2.0: text to image. unpatch (shapes, gradient, the round trip with patches), an image
 * output's mse, the timestep's embedding, the noise schedule, `new ... --diffusion` and its errors, the data's rows
 * (x_t, t and ε), training, the file, and DDIM sampling (determinism, guidance 1 = the text's pass alone). */
#include "test.h"
#include "internal.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void quiet(const char *text, void *user) {
    (void)user;
    (void)text;
}

static void keep(const char *text, void *user) {
    char *all = user;
    size_t n = strlen(all);
    snprintf(all + n, 16384 - n, "%s\n", text);
}

/* the args (split at spaces) through nmz_model_new; its explanation in all (16384 bytes) when given */
static nmz_net *model(const char *args, char *all) {
    char buf[600], *argv[48], *p;
    int argc = 0;
    nmz_model_env env;
    nmz_net *net = NULL;
    snprintf(buf, sizeof buf, "%s", args);
    for (p = strtok(buf, " "); p && argc < 48; p = strtok(NULL, " ")) argv[argc++] = p;
    memset(&env, 0, sizeof env);
    env.print = all ? keep : quiet;
    env.user = all;
    if (all) all[0] = '\0';
    if (nmz_model_new(argc, argv, &env, &net) != NMZ_OK) return NULL;
    return net;
}

#define TINY "join( text 12 8:embed + image 1x4x4 8:patch:k=2 ) 8:attn=full 1:unpatch:k=2 1:out --diffusion --seed 1"

/* ---------------------------------------------------------------- unpatch */

/* [6, 8] → dense 8 on every position → unpatch k=2 of a 2x4x4 image from position `at` */
static nmz_net *unpatch_net(int at) {
    int64_t shape[2] = {6, 8};
    nmz_net *net = NULL;
    CHECK_OK(nmz_net_create(&net, 2, shape, 7));
    if (!net) return NULL;
    CHECK_OK(nmz_net_add(net, nmz_layer_dense(8, NMZ_INIT_AUTO)));
    CHECK_OK(nmz_net_add(net, nmz_layer_unpatch(2, 2, 4, 4, at)));
    CHECK_OK(nmz_net_set_loss(net, NMZ_LOSS_MSE)); /* (an image output's: the mean over its values) */
    CHECK_OK(nmz_net_build(net));
    return net;
}

static void test_unpatch_shapes(void) {
    nmz_net *net = unpatch_net(1);
    const nmz_layer *u;
    char d[128];
    int64_t c = 0, h = 0, w = 0;
    if (!net) return;
    u = nmz_net_layer(net, 1);
    CHECK(u->out_rank == 3 && u->out_shape[0] == 2 && u->out_shape[1] == 4 && u->out_shape[2] == 4);
    CHECK(nmz_net_image_output(net, &c, &h, &w) && c == 2 && h == 4 && w == 4);
    CHECK(nmz_net_loss_kind(net) == NMZ_LOSS_IMAGE_MSE);
    nmz_layer_describe(u, d, sizeof d);
    CHECK_MSG(!strcmp(d, "unpatch 4 squares of 2x2->2x4x4"), "%s", d);
    nmz_net_free(net);
    /* refused: no square side, an image that k does not cut, a sequence that does not hold the squares */
    CHECK(nmz_layer_unpatch(0, 2, 4, 4, 0) == NULL);
    CHECK(nmz_layer_unpatch(3, 2, 4, 4, 0) == NULL && strstr(nmz_last_error(), "not a multiple of 3"));
    {
        nmz_layer *big = nmz_layer_unpatch(4096, 4096, 65536, 65536, 0); /* 2^44 values: past an int (2.2 refused it) */
        CHECK(big != NULL);
        nmz_layer_free(big);
    }
    CHECK(nmz_layer_unpatch(1, INT64_C(1) << 22, INT64_C(1) << 21, INT64_C(1) << 21, 0) == NULL &&
          strstr(nmz_last_error(), "more values than a 64-bit count holds")); /* 2^64 values */
    {
        int64_t shape[2] = {3, 8};
        net = NULL;
        CHECK_OK(nmz_net_create(&net, 2, shape, 7));
        if (net) {
            CHECK(nmz_net_add(net, nmz_layer_unpatch(2, 2, 4, 4, 0)) != NMZ_OK);
            CHECK_MSG(strstr(nmz_last_error(), "3 positions") != NULL, "%s", nmz_last_error());
            nmz_net_free(net);
        }
    }
}

/* the squares come from the positions at .. at+3 (at < 0: from the end); the others get no gradient */
static void test_unpatch_gradcheck(void) {
    static const int ats[] = {1, -5, 2};
    size_t a;
    for (a = 0; a < sizeof ats / sizeof ats[0]; a++) {
        nmz_net *net = unpatch_net(ats[a]);
        nmz_tensor x = NMZ_TENSOR_EMPTY, t = NMZ_TENSOR_EMPTY;
        nmz_gradcheck_result res;
        nmz_rng r;
        int64_t xs[3] = {2, 6, 8}, ts[4] = {2, 2, 4, 4};
        int64_t k;
        if (!net) return;
        nmz_rng_seed(&r, 3, (uint64_t)a);
        CHECK_OK(nmz_tensor_init(&x, 3, xs));
        CHECK_OK(nmz_tensor_init(&t, 4, ts));
        for (k = 0; k < x.size; k++) x.data[k] = (float)(nmz_rng_uniform(&r) - 0.5);
        for (k = 0; k < t.size; k++) t.data[k] = (float)(nmz_rng_uniform(&r) - 0.5);
        memset(&res, 0, sizeof res);
        CHECK_OK(nmz_net_gradcheck_mode(net, &x, &t, 1e-3, 0, 0, 0, &res));
        CHECK_MSG(res.failures == 0 && res.checked > 0, "at %d: %zu/%zu mismatches; worst %s[%zu]: %.6g vs %.6g", ats[a],
                  res.failures, res.checked, res.worst_param, res.worst_index, res.worst_analytic, res.worst_numeric);
        { /* the input's gradient: the positions outside the squares get none */
            const nmz_tensor *y;
            nmz_tensor dx = NMZ_TENSOR_EMPTY;
            const nmz_layer *u = nmz_net_layer(net, 1);
            int first = ats[a] >= 0 ? ats[a] : 6 + ats[a], b, p, f, zero = 1, some = 0;
            CHECK_OK(nmz_net_forward(net, &x, &y));
            CHECK_OK(nmz_tensor_init(&dx, 3, xs));
            CHECK_OK(u->ops->backward((nmz_layer *)u, &x, y, y, &dx, &(nmz_ctx){.backend = &nmz__cpu_backend}));
            for (b = 0; b < 2; b++)
                for (p = 0; p < 6; p++)
                    for (f = 0; f < 8; f++) {
                        float g = dx.data[((size_t)b * 6 + p) * 8 + f];
                        if (p < first || p >= first + 4) zero &= g == 0.0f;
                        else some |= g != 0.0f;
                    }
            CHECK_MSG(zero && some, "at %d: the gradient outside the squares %s, inside %s", ats[a], zero ? "0" : "not 0",
                      some ? "not 0" : "0");
            nmz_tensor_free(&dx);
        }
        nmz_tensor_free(&x);
        nmz_tensor_free(&t);
        nmz_net_free(net);
    }
}

/* patches, then unpatch of the same k: the image itself */
static void test_patch_unpatch(void) {
    int i, bad = 0;
    int64_t shape[3] = {3, 6, 4};
    nmz_net *net = NULL;
    float x[72], y[72];
    CHECK_OK(nmz_net_create(&net, 3, shape, 1));
    if (!net) return;
    CHECK_OK(nmz_net_add(net, nmz_layer_patches(2)));
    CHECK_OK(nmz_net_add(net, nmz_layer_unpatch(2, 3, 6, 4, 0)));
    CHECK_OK(nmz_net_build(net));
    for (i = 0; i < 72; i++) x[i] = (float)i * 0.25f - 3.0f;
    CHECK_OK(nmz_net_predict(net, x, y));
    for (i = 0; i < 72; i++) bad += x[i] != y[i];
    CHECK_MSG(bad == 0, "%d values differ", bad);
    nmz_net_free(net);
}

/* -------------------------------------------------------- mse, t, schedule */

static void test_image_mse(void) {
    nmz_net *net = unpatch_net(0);
    nmz_tensor x = NMZ_TENSOR_EMPTY, t = NMZ_TENSOR_EMPTY;
    const nmz_tensor *y;
    int64_t xs[3] = {1, 6, 8}, ts[4] = {1, 2, 4, 4};
    double L, want = 0.0;
    char spec[32];
    int64_t k;
    if (!net) return;
    CHECK_OK(nmz_tensor_init(&x, 3, xs));
    CHECK_OK(nmz_tensor_init(&t, 4, ts));
    for (k = 0; k < x.size; k++) x.data[k] = (float)sin((double)k);
    for (k = 0; k < t.size; k++) t.data[k] = (float)cos((double)k) * 0.5f;
    CHECK_OK(nmz_net_forward(net, &x, &y));
    for (k = 0; k < t.size; k++) want += ((double)y->data[k] - t.data[k]) * ((double)y->data[k] - t.data[k]);
    want /= (double)t.size; /* the mean over every value */
    CHECK_OK(nmz_net_compute_loss(net, &t, &L));
    CHECK_NEAR(L, want, 1e-6);
    CHECK(nmz_net_loss_spec(net, spec, sizeof spec) > 0 && !strcmp(spec, "mse"));
    CHECK(!strcmp(nmz_loss_name(nmz_net_loss_kind(net)), "mse"));
    nmz_tensor_free(&x);
    nmz_tensor_free(&t);
    nmz_net_free(net);
}

static void test_timestep_embedding(void) {
    float e[NMZ_TIMESTEP_FEATURES];
    int i, ok = 1;
    nmz_timestep_embedding(0, NMZ_TIMESTEP_FEATURES, e);
    for (i = 0; i < 128; i++) ok &= e[i] == 1.0f && e[128 + i] == 0.0f;
    CHECK_MSG(ok, "t = 0: cos 1, sin 0");
    nmz_timestep_embedding(500, NMZ_TIMESTEP_FEATURES, e);
    CHECK_NEAR(e[0], cos(500.0), 1e-6);
    CHECK_NEAR(e[128], sin(500.0), 1e-6);
    CHECK_NEAR(e[1], cos(500.0 * pow(10000.0, -1.0 / 128)), 1e-6);
    CHECK_NEAR(e[128 + 127], sin(500.0 * pow(10000.0, -127.0 / 128)), 1e-6);
}

static double f_cos(double s) {
    double c = cos((s + 0.008) / 1.008 * 1.5707963267948966);
    return c * c;
}

static void test_noise_schedule(void) {
    nmz_diffusion d = nmz_diffusion_defaults();
    int t, down = 1;
    CHECK(d.timesteps == 1000 && d.schedule == NMZ_NOISE_COSINE && d.predicts == 0 && fabs(d.text_drop - 0.1) < 1e-7);
    /* below the cap, ᾱ_t is the ratio itself: ᾱ(t+1)/ᾱ(0) */
    CHECK_NEAR(nmz_diffusion_alpha_bar(&d, 0), f_cos(0.001) / f_cos(0.0), 1e-12);
    CHECK_NEAR(nmz_diffusion_alpha_bar(&d, 499), f_cos(0.5) / f_cos(0.0), 1e-9);
    CHECK_NEAR(nmz_diffusion_alpha_bar(&d, 899), f_cos(0.9) / f_cos(0.0), 1e-9);
    for (t = 1; t < 1000; t++) down &= nmz_diffusion_alpha_bar(&d, t) < nmz_diffusion_alpha_bar(&d, t - 1);
    CHECK(down);
    CHECK(nmz_diffusion_alpha_bar(&d, 999) < 1e-6 && nmz_diffusion_alpha_bar(&d, 999) > 0.0);
    CHECK(isnan(nmz_diffusion_alpha_bar(&d, 1000)) && isnan(nmz_diffusion_alpha_bar(&d, -1)));
}

/* ---------------------------------------------------------------- the model */

static void test_diffusion_model(void) {
    static char all[16384];
    nmz_net *net = model(TINY, all), *back = NULL;
    nmz_diffusion d;
    char line[256];
    const nmz_layer *j;
    if (!net) {
        CHECK_MSG(0, "%s", nmz_last_error());
        return;
    }
    CHECK(nmz_net_diffusion(net, &d) && d.timesteps == 1000 && d.schedule == NMZ_NOISE_COSINE);
    j = nmz_net_layer(net, 0);
    CHECK(nmz_layer_join_count(j) == 3);
    CHECK(nmz_layer_join_branch(j, 2)->rank == 2 && nmz_layer_join_branch(j, 2)->shape[1] == NMZ_TIMESTEP_FEATURES);
    CHECK(nmz_net_loss_kind(net) == NMZ_LOSS_IMAGE_MSE && nmz_net_image_output(net, NULL, NULL, NULL));
    CHECK(nmz_net_text_line(net, line, sizeof line) > 0);
    CHECK_MSG(!strcmp(line, "join( text 12 + image 1x4x4 + timestep ) 8 -> block 8 attn=full -> unpatch 1x4x4"), "%s", line);
    CHECK_MSG(strstr(all, "diffusion") && strstr(all, "unpatch Tx4->1x4x4") && strstr(all, "loss"), "%s", all);
    CHECK(nmz_net_generate_check(net) != NMZ_OK && strstr(nmz_last_error(), "writes an image"));
    /* the file keeps it */
    CHECK_OK(nmz_net_save(net, test_path("diff.nmz")));
    CHECK_OK(nmz_net_load(&back, test_path("diff.nmz")));
    if (back) {
        CHECK(nmz_net_diffusion(back, &d) && d.timesteps == 1000 && fabs(d.text_drop - 0.1) < 1e-7);
        CHECK(nmz_net_loss_kind(back) == NMZ_LOSS_IMAGE_MSE);
        nmz_net_free(back);
    }
    remove(test_path("diff.nmz"));
    nmz_net_free(net);
    /* the image first works the same (its squares counted from the start) */
    net = model("join( image 1x4x4 8:patch:k=2 + text 12 8:embed ) 8:attn=full 1:unpatch:k=2 1:out --diffusion", NULL);
    CHECK_MSG(net && nmz_net_diffusion(net, NULL), "%s", nmz_last_error());
    nmz_net_free(net);
    /* --loss l1 is an image output's other loss */
    net = model("join( text 12 8:embed + image 1x4x4 8:patch:k=2 ) 8:attn=full 1:unpatch:k=2 1:out --diffusion --loss l1", NULL);
    CHECK_MSG(net && nmz_net_loss_kind(net) == NMZ_LOSS_L1, "%s", nmz_last_error());
    nmz_net_free(net);
    /* and mse is the other image outputs' too (l1 their default) */
    net = model("1x4x4 res( 4:conv:k=3 1:conv:k=3 ) 1:out --loss mse", NULL);
    CHECK_MSG(net && nmz_net_loss_kind(net) == NMZ_LOSS_IMAGE_MSE && !nmz_net_diffusion(net, NULL), "%s", nmz_last_error());
    nmz_net_free(net);
    net = model("1x4x4 res( 4:conv:k=3 1:conv:k=3 ) 1:out", NULL);
    CHECK(net && nmz_net_loss_kind(net) == NMZ_LOSS_L1);
    nmz_net_free(net);
}

static void test_diffusion_errors(void) {
    static const char *const bad[][2] = {
        {"text 12 8:embed 8 1:unpatch:k=2 1:out", "join( text"},
        {"join( text 12 8:embed + image 1x4x4 8:patch:k=2 ) 8:attn=full 1:unpatch:k=4 1:out --diffusion", "4 squares of 2x2"},
        {"join( text 12 8:embed + image 1x4x4 8:patch:k=2 ) 8:attn=full 3:unpatch:k=2 3:out --diffusion", "write 1:unpatch:k=2 1:out"},
        {"join( text 12 8:embed + image 1x4x4 8:patch:k=2 ) 8:attn=full 1:unpatch:k=2 1:out", "add --diffusion"},
        {"join( text 12 8:embed + image 1x4x4 8:patch:k=2 ) 8 1:unpatch:k=2 1:out --diffusion", "write D:attn=full"},
        {"join( text 12 8:embed + image 1x4x4 8:patch:k=2 ) 8:attn=full 8:attn=prefix 1:unpatch:k=2 1:out --diffusion",
         "write D:attn=full"},
        {"join( text 12 8:embed + image 1x4x4 8:patch:k=2 ) 8:lstm 1:unpatch:k=2 1:out --diffusion", "read together"},
        {"join( text 12 8:embed + image 1x4x4 8:patch:k=2 ) 8:attn=full 1:unpatch:k=2 2:out --diffusion", "C:out as in C:unpatch"},
        {"join( text 12 8:embed + image 1x4x4 8:patch:k=2 ) 8:attn=full 1:unpatch:k=2 --diffusion", "followed by the image"},
        {"join( text 12 8:embed + image 1x4x4 8:patch:k=2 ) 8:attn=full 1:unpatch:k=2 8 1:out --diffusion", "after unpatch"},
        {"join( text 12 8:embed + image 1x4x4 8:patch:k=2 ) 8:attn=full 1:unpatch 1:out --diffusion", "C:unpatch:k=K"},
        {"join( image 1x4x4 8:patch:k=2 + text 12 8:embed ) 8:attn=prefix 96:out --diffusion", "--diffusion"},
        {"1x4x4 res( 4:conv:k=3 1:conv:k=3 ) 1:out --diffusion", "--diffusion"},
        {"join( text 12 8:embed + image 1x4x4 8:patch:k=2 ) 8:attn=full 1:unpatch:k=2 1:out --diffusion --loss huber", "l1 or mse"},
    };
    size_t i;
    for (i = 0; i < sizeof bad / sizeof bad[0]; i++) {
        nmz_net *net = model(bad[i][0], NULL);
        CHECK_MSG(net == NULL && strstr(nmz_last_error(), bad[i][1]) != NULL, "%s: %s", bad[i][0], nmz_last_error());
        nmz_net_free(net);
    }
}

/* ------------------------------------------------------- the data's rows */

/* 8 images of 1x4x4, the left or the right half lit, captioned so; their CSV */
static void write_shapes(const char *csv) {
    FILE *f = fopen(csv, "w");
    int k, i;
    if (!f) return;
    fprintf(f, "image,text\n");
    for (k = 0; k < 8; k++) {
        float px[16];
        char name[32];
        for (i = 0; i < 16; i++) px[i] = (k % 2 ? i % 4 >= 2 : i % 4 < 2) ? 0.9f : 0.1f;
        snprintf(name, sizeof name, "d%d.png", k);
        CHECK_OK(nmz_image_save(test_path(name), px, 1, 4, 4));
        fprintf(f, "%s,%s\n", name, k % 2 ? "right" : "left");
    }
    fclose(f);
}

static void remove_shapes(const char *csv) {
    int k;
    for (k = 0; k < 8; k++) {
        char name[32];
        snprintf(name, sizeof name, "d%d.png", k);
        remove(test_path(name));
    }
    remove(csv);
}

static void test_diffusion_rows(void) {
    char csv[512];
    nmz_net *net = model(TINY, NULL);
    nmz_dataset *ds = NULL;
    nmz__diff_layout ly;
    if (!net) return;
    snprintf(csv, sizeof csv, "%s", test_path("diff.csv"));
    write_shapes(csv);
    CHECK_OK(nmz_dataset_load_diffusion(&ds, csv, net, NULL, 9));
    CHECK_OK(nmz__diffusion_layout(net, &ly));
    if (ds) {
        float *x = malloc(sizeof(float) * (size_t)ds->n_inputs * 8), *y = malloc(sizeof(float) * 128),
              *x2 = malloc(sizeof(float) * (size_t)ds->n_inputs * 8), *y2 = malloc(sizeof(float) * 128);
        nmz_diffusion d;
        int r, k, ok = 1, ends = 1, same, dropped = 0;
        CHECK(ds->n_samples == 8 && ds->n_inputs == 12 + 16 + NMZ_TIMESTEP_FEATURES && ds->n_outputs == 16);
        CHECK(ds->time_steps == 12 + 4 + 1); /* the join's positions */
        CHECK(ly.text_at == 0 && ly.text_len == 12 && ly.img_at == 12 && ly.t_at == 28);
        /* stored: the text padded with its end ("left": end l e f t end, then ends), the image */
        CHECK(ds->x[0] == (float)ly.end && ds->x[5] == (float)ly.end && ds->x[11] == (float)ly.end);
        for (k = 6; k < 12; k++) ends &= ds->x[k] == (float)ly.end;
        CHECK(ends && ds->x[1] != (float)ly.end);
        /* an evaluation's read: x_t = √ᾱ(2·x0 − 1) + √(1 − ᾱ)·ε for the t its embedding names; the same each time */
        memcpy(x, ds->x, sizeof(float) * (size_t)ds->n_inputs * 8);
        memcpy(y, ds->y, sizeof(float) * 128);
        CHECK_OK(nmz__diffusion_rows(ds, NULL, 0, 8, x, y, 0));
        CHECK(nmz_net_diffusion(net, &d));
        for (r = 0; r < 8; r++) {
            const float *xr = x + (size_t)r * ds->n_inputs, *er = y + (size_t)r * 16, *x0 = ds->y + (size_t)r * 16;
            float e[NMZ_TIMESTEP_FEATURES];
            int t, found = -1;
            for (t = 0; t < 1000 && found < 0; t++) {
                nmz_timestep_embedding(t, NMZ_TIMESTEP_FEATURES, e);
                if (!memcmp(e, xr + ly.t_at, sizeof e)) found = t;
            }
            ok &= found >= 0;
            if (found < 0) continue;
            for (k = 0; k < 16; k++) {
                double ab = nmz_diffusion_alpha_bar(&d, found);
                ok &= fabs(xr[ly.img_at + k] - (sqrt(ab) * (2.0 * x0[k] - 1.0) + sqrt(1.0 - ab) * er[k])) < 1e-5;
            }
            ok &= !memcmp(xr, ds->x + (size_t)r * ds->n_inputs, 12 * sizeof(float)); /* the text kept */
        }
        CHECK_MSG(ok, "x_t, t and eps do not agree");
        memcpy(x2, ds->x, sizeof(float) * (size_t)ds->n_inputs * 8);
        memcpy(y2, ds->y, sizeof(float) * 128);
        CHECK_OK(nmz__diffusion_rows(ds, NULL, 0, 8, x2, y2, 0));
        CHECK(!memcmp(x, x2, sizeof(float) * (size_t)ds->n_inputs * 8) && !memcmp(y, y2, sizeof(float) * 128));
        /* training draws anew, and drops the text of some rows (all of them read as ends) */
        for (r = 0, same = 0; r < 25; r++) {
            memcpy(x2, ds->x, sizeof(float) * (size_t)ds->n_inputs * 8);
            memcpy(y2, ds->y, sizeof(float) * 128);
            CHECK_OK(nmz__diffusion_rows(ds, NULL, 0, 8, x2, y2, 1));
            same += !memcmp(y, y2, sizeof(float) * 128);
            for (k = 0; k < 8; k++) {
                const float *xr = x2 + (size_t)k * ds->n_inputs;
                int i, all_end = 1;
                for (i = 0; i < 12; i++) all_end &= xr[i] == (float)ly.end;
                dropped += all_end;
            }
        }
        CHECK(same == 0);
        CHECK_MSG(dropped > 4 && dropped < 50, "%d of 200 rows dropped their text (10%% expected)", dropped);
        free(x);
        free(y);
        free(x2);
        free(y2);
    }
    { /* a text longer than the model's: refused with its row */
        FILE *f = fopen(csv, "w");
        nmz_dataset *bad = NULL;
        if (f) {
            fprintf(f, "image,text\nd0.png,a text far too long\n");
            fclose(f);
        }
        CHECK(nmz_dataset_load_diffusion(&bad, csv, net, NULL, 1) != NMZ_OK);
        CHECK_MSG(strstr(nmz_last_error(), "row 1") && strstr(nmz_last_error(), "text length of 12"), "%s", nmz_last_error());
        nmz_dataset_free(bad);
    }
    nmz_dataset_free(ds);
    remove_shapes(csv);
    nmz_net_free(net);
}

/* ---------------------------------------------------- training, sampling */

static void test_diffusion_trains(void) {
    char csv[512];
    nmz_net *net = model("join( text 12 16:embed + image 1x4x4 16:patch:k=2 ) 16:attn=full 16:attn=full 1:unpatch:k=2 "
                         "1:out --diffusion --seed 2",
                         NULL);
    nmz_dataset *ds = NULL;
    nmz_train_opts to;
    nmz_train_result res;
    double l0 = NAN, l1 = NAN, again = NAN;
    if (!net) return;
    snprintf(csv, sizeof csv, "%s", test_path("difft.csv"));
    write_shapes(csv);
    CHECK_OK(nmz_dataset_load_diffusion(&ds, csv, net, NULL, 4));
    if (ds) {
        CHECK_OK(nmz_net_evaluate(net, ds, &l0, NULL));
        to = *nmz_net_train_config(net);
        to.max_epochs = 150;
        to.batch_size = 8;
        to.val_fraction = 0.0f;
        to.patience = 0;
        to.learning_rate = 0.003f;
        CHECK_OK(nmz_net_train_val(net, ds, NULL, &to, &res));
        CHECK_OK(nmz_net_evaluate(net, ds, &l1, NULL));
        CHECK_OK(nmz_net_evaluate(net, ds, &again, NULL));
        CHECK_MSG(l1 < 0.8 * l0 && isfinite(l1), "the noise's mse %g -> %g", l0, l1);
        CHECK(l1 == again); /* evaluation's draws are fixed */
        test_note("the noise's mse %.4f -> %.4f", l0, l1);
    }
    nmz_dataset_free(ds);
    remove_shapes(csv);
    nmz_net_free(net);
}

/* the 8 rows of ds as a training (train 1) or an evaluation read makes them, into x and y */
static void read_rows(const nmz_dataset *ds, float *x, float *y, int train) {
    memcpy(x, ds->x, sizeof(float) * (size_t)ds->n_inputs * 8);
    memcpy(y, ds->y, sizeof(float) * (size_t)ds->n_outputs * 8);
    CHECK_OK(nmz__diffusion_rows(ds, NULL, 0, 8, x, y, train));
}

/* training on several files (parts of a run): each part draws its own noise (a diffusion model's t and ε, --noise's),
 * reproducibly; part 0's draws are a run of one file's, and evaluation's are not changed */
static void test_parts_draw_apart(void) {
    char csv[512];
    nmz_net *net = model(TINY, NULL);
    nmz_dataset *a = NULL, *b = NULL, *c = NULL, *na = NULL, *nb = NULL;
    size_t xs, ys;
    float *xa, *ya, *xb, *yb;
    if (!net) return;
    snprintf(csv, sizeof csv, "%s", test_path("diffp.csv"));
    write_shapes(csv);
    CHECK_OK(nmz_dataset_load_diffusion(&a, csv, net, NULL, 9));
    CHECK_OK(nmz_dataset_load_diffusion(&b, csv, net, NULL, 9));
    CHECK_OK(nmz_dataset_load_diffusion(&c, csv, net, NULL, 9));
    if (!a || !b || !c) goto out;
    xs = (size_t)a->n_inputs * 8;
    ys = (size_t)a->n_outputs * 8;
    xa = malloc(xs * sizeof *xa), ya = malloc(ys * sizeof *ya), xb = malloc(xs * sizeof *xb), yb = malloc(ys * sizeof *yb);
    read_rows(a, xa, ya, 1); /* a run of one file: part 0 */
    nmz__dataset_set_part(b, 0);
    read_rows(b, xb, yb, 1);
    CHECK(!memcmp(xa, xb, xs * sizeof *xa) && !memcmp(ya, yb, ys * sizeof *ya));
    nmz__dataset_set_part(c, 1); /* the second file of a run: its first read, draws of its own */
    read_rows(c, xb, yb, 1);
    CHECK(memcmp(ya, yb, ys * sizeof *ya) != 0);
    nmz_dataset_free(b); /* reproducible: the same file again, as the second part */
    b = NULL;
    CHECK_OK(nmz_dataset_load_diffusion(&b, csv, net, NULL, 9));
    if (!b) goto out;
    nmz__dataset_set_part(b, 1);
    read_rows(b, xa, ya, 1);
    CHECK(!memcmp(xa, xb, xs * sizeof *xa) && !memcmp(ya, yb, ys * sizeof *ya));
    read_rows(a, xa, ya, 0); /* evaluation: the same in every part */
    read_rows(b, xb, yb, 0);
    CHECK(!memcmp(xa, xb, xs * sizeof *xa) && !memcmp(ya, yb, ys * sizeof *ya));
    { /* nmz_net_train_parts gives each part its stream: two copies of one file draw apart */
        nmz_train_opts to = *nmz_net_train_config(net);
        nmz_train_result res;
        const nmz_dataset *parts[2];
        nmz_dataset *p0 = NULL, *p1 = NULL;
        CHECK_OK(nmz_dataset_load_diffusion(&p0, csv, net, NULL, 9));
        CHECK_OK(nmz_dataset_load_diffusion(&p1, csv, net, NULL, 9));
        if (p0 && p1) {
            parts[0] = p0;
            parts[1] = p1;
            to.max_epochs = 1;
            to.batch_size = 8;
            to.val_fraction = 0.0f;
            CHECK_OK(nmz_net_train_parts(net, parts, 2, NULL, &to, NULL, &res));
            memcpy(xa, p0->x, xs * sizeof *xa), memcpy(ya, p0->y, ys * sizeof *ya);
            memcpy(xb, p1->x, xs * sizeof *xb), memcpy(yb, p1->y, ys * sizeof *yb);
            CHECK_OK(nmz__diffusion_rows(p0, NULL, 0, 8, xa, ya, 1)); /* both read as many rows: the same count */
            CHECK_OK(nmz__diffusion_rows(p1, NULL, 0, 8, xb, yb, 1));
            CHECK_MSG(memcmp(ya, yb, ys * sizeof *ya) != 0, "two files of a run drew the same noise");
        }
        nmz_dataset_free(p0);
        nmz_dataset_free(p1);
    }
    { /* --noise: the same rule */
        float row[16], r0[16], r1[16], t1 = 0.0f;
        int k;
        for (k = 0; k < 16; k++) row[k] = 0.5f;
        CHECK_OK(nmz_dataset_create(&na, 1, 16, 1, row, &t1));
        CHECK_OK(nmz_dataset_create(&nb, 1, 16, 1, row, &t1));
        if (na && nb) {
            CHECK_OK(nmz_dataset_set_noise(na, 25, 3));
            CHECK_OK(nmz_dataset_set_noise(nb, 25, 3));
            nmz__dataset_set_part(nb, 0);
            CHECK_OK(nmz__dataset_rows(na, NULL, 0, 1, r0));
            CHECK_OK(nmz__dataset_rows(nb, NULL, 0, 1, r1));
            CHECK(!memcmp(r0, r1, sizeof r0)); /* part 0: one file's */
            nmz__dataset_set_part(nb, 1);
            CHECK_OK(nmz__dataset_rows(na, NULL, 0, 1, r0));
            CHECK_OK(nmz__dataset_rows(nb, NULL, 0, 1, r1));
            CHECK(memcmp(r0, r1, sizeof r0) != 0);
        }
    }
    free(xa);
    free(ya);
    free(xb);
    free(yb);
out:
    nmz_dataset_free(a);
    nmz_dataset_free(b);
    nmz_dataset_free(c);
    nmz_dataset_free(na);
    nmz_dataset_free(nb);
    remove_shapes(csv);
    nmz_net_free(net);
}

static void test_ddim(void) {
    nmz_net *net = model(TINY, NULL);
    nmz_diffuse_opts o = nmz_diffuse_defaults();
    float a[32], b[32], c[16], g1[16], g3[16];
    int k, in_range = 1;
    double most = 0.0;
    if (!net) return;
    CHECK(o.steps == 50 && o.guidance == 3.0);
    o.seed = 5;
    o.steps = 10;
    CHECK_OK(nmz_net_diffuse(net, "left", 2, &o, a));
    CHECK_OK(nmz_net_diffuse(net, "left", 2, &o, b));
    CHECK(!memcmp(a, b, sizeof a)); /* the same seed: the same images */
    for (k = 0; k < 32; k++) in_range &= a[k] >= 0.0f && a[k] <= 1.0f;
    CHECK(in_range);
    CHECK(memcmp(a, a + 16, sizeof c) != 0); /* image 2 has its own noise */
    CHECK_OK(nmz_net_diffuse(net, "left", 1, &o, c));
    CHECK(!memcmp(a, c, sizeof c)); /* image 1 of 2 is the one image */
    { /* 18 images: two passes (16, then 2); the first two are those of a count of 2 */
        float many[18 * 16];
        CHECK_OK(nmz_net_diffuse(net, "left", 18, &o, many));
        CHECK(!memcmp(many, a, sizeof a));
        CHECK(memcmp(many + 16 * 16, many, 16 * sizeof *many) != 0);
    }
    o.seed = 6;
    CHECK_OK(nmz_net_diffuse(net, "left", 1, &o, c));
    CHECK(memcmp(a, c, sizeof c) != 0);
    /* guidance 1 is the text's pass alone: with the empty text the two passes agree, so any guidance gives it */
    o.guidance = 1.0;
    CHECK_OK(nmz_net_diffuse(net, "", 1, &o, g1));
    o.guidance = 3.0;
    CHECK_OK(nmz_net_diffuse(net, "", 1, &o, g3));
    for (k = 0; k < 16; k++)
        if (fabs((double)g1[k] - g3[k]) > most) most = fabs((double)g1[k] - g3[k]);
    CHECK_MSG(most < 1e-4, "the empty text: guidance 1 and 3 differ by %g", most);
    /* errors */
    CHECK(nmz_net_diffuse(net, "a text far too long", 1, &o, c) != NMZ_OK && strstr(nmz_last_error(), "text length of 12"));
    o.steps = 0;
    CHECK(nmz_net_diffuse(net, "left", 1, &o, c) != NMZ_OK && strstr(nmz_last_error(), "steps"));
    o.steps = 10;
    o.guidance = -1;
    CHECK(nmz_net_diffuse(net, "left", 1, &o, c) != NMZ_OK && strstr(nmz_last_error(), "guidance"));
    o.guidance = INFINITY;
    CHECK(nmz_net_diffuse(net, "left", 1, &o, c) != NMZ_OK && strstr(nmz_last_error(), "guidance"));
    o.guidance = 250.0; /* past 2.2's 100 (2.3.0): taken */
    CHECK_OK(nmz_net_diffuse(net, "left", 1, &o, c));
    nmz_net_free(net);
}

const test_case diffusion_tests[] = {
    {"diffusion/unpatch_shapes", test_unpatch_shapes},
    {"diffusion/unpatch_gradcheck", test_unpatch_gradcheck},
    {"diffusion/patch_unpatch", test_patch_unpatch},
    {"diffusion/image_mse", test_image_mse},
    {"diffusion/timestep_embedding", test_timestep_embedding},
    {"diffusion/noise_schedule", test_noise_schedule},
    {"diffusion/model", test_diffusion_model},
    {"diffusion/errors", test_diffusion_errors},
    {"diffusion/rows", test_diffusion_rows},
    {"diffusion/trains", test_diffusion_trains},
    {"diffusion/ddim", test_ddim},
    {"diffusion/parts_draw_apart", test_parts_draw_apart},
    {NULL, NULL}};
