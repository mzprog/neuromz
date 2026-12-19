/* test_join.c — 2.2.0: images and their text. PNG reading, join( image ... + text ... ) (its grammar, gradients,
 * file, prefix), the image,text CSV and generation after an image. */
#include "test.h"
#include "internal.h"

#include <stdlib.h>
#include <string.h>

/* ------------------------------------------------------------------- PNG */

/* the fixtures (tests/data/png, 16 wide x 12 high): rgb, palette, rgba and adam7 hold
 * (16x, 20y, 7xy mod 256); grey16 holds 4096x + 16y (16 bits) */
static float rgb_at(int c, int y, int x) {
    int v = c == 0 ? x * 16 : c == 1 ? y * 20 : (x * y * 7) % 256;
    return (float)v / 255.0f;
}

static void test_png_formats(void) {
    static const char *const files[] = {"rgb", "palette", "rgba", "adam7"};
    float px[3 * 12 * 16], g[12 * 16];
    char path[256];
    int f, c, y, x, bad;
    for (f = 0; f < 4; f++) {
        snprintf(path, sizeof path, "tests/data/png/%s.png", files[f]);
        CHECK_OK(nmz_image_load(path, 3, 12, 16, 0, px));
        for (bad = 0, c = 0; c < 3; c++)
            for (y = 0; y < 12; y++)
                for (x = 0; x < 16; x++) bad += fabsf(px[(c * 12 + y) * 16 + x] - rgb_at(c, y, x)) > 1e-6f;
        CHECK_MSG(bad == 0, "%s: %d values differ", files[f], bad);
    }
    /* RGB to grey: luminance */
    CHECK_OK(nmz_image_load("tests/data/png/rgb.png", 1, 12, 16, 0, g));
    CHECK_NEAR(g[5 * 16 + 3], 0.299f * rgb_at(0, 5, 3) + 0.587f * rgb_at(1, 5, 3) + 0.114f * rgb_at(2, 5, 3), 1e-5);
    /* 16-bit grey, and grey to RGB: the same value in every channel */
    CHECK_OK(nmz_image_load("tests/data/png/grey16.png", 3, 12, 16, 0, px));
    for (bad = 0, c = 0; c < 3; c++)
        for (y = 0; y < 12; y++)
            for (x = 0; x < 16; x++)
                bad += fabsf(px[(c * 12 + y) * 16 + x] - (float)((x * 4096 + y * 16) & 0xffff) / 65535.0f) > 1e-6f;
    CHECK_MSG(bad == 0, "grey16: %d values differ", bad);
}

static void test_png_errors(void) {
    float px[3 * 16 * 16];
    unsigned char junk[64] = "not a png";
    CHECK(nmz_image_load("tests/data/png/rgb.png", 3, 16, 16, 0, px) != NMZ_OK);
    CHECK_MSG(strstr(nmz_last_error(), "16x12") != NULL && strstr(nmz_last_error(), "16x16") != NULL, "%s",
              nmz_last_error());
    CHECK(nmz_image_load("tests/data/png/none.png", 3, 12, 16, 0, px) != NMZ_OK);
    CHECK(strstr(nmz_last_error(), "none.png") != NULL);
    CHECK(nmz_image_decode(junk, sizeof junk, 3, 12, 16, 0, px) != NMZ_OK);
    CHECK(nmz_image_load("tests/data/png/rgb.png", 2, 12, 16, 0, px) != NMZ_OK);
    { /* a truncated file and a damaged checksum are refused */
        FILE *f = fopen("tests/data/png/rgb.png", "rb");
        unsigned char buf[512];
        size_t n = f ? fread(buf, 1, sizeof buf, f) : 0;
        if (f) fclose(f);
        CHECK(n > 100);
        CHECK(nmz_image_decode(buf, n - 20, 3, 12, 16, 0, px) != NMZ_OK);
        buf[40] ^= 1;
        CHECK(nmz_image_decode(buf, n, 3, 12, 16, 0, px) != NMZ_OK);
    }
}

/* --resize: an image of another size fitted (aspect kept, centred, the rest its edge colour); without it refused */
static void test_png_resize(void) {
    static float px[3 * 12 * 16], big[3 * 24 * 32], small[3 * 6 * 8], sq[3 * 16 * 16], same[3 * 12 * 16];
    double m = 0, mb = 0, ms = 0, edge[3] = {0, 0, 0};
    int c, y, x, bad = 0;
    CHECK_OK(nmz_image_load("tests/data/png/rgb.png", 3, 12, 16, 0, px));
    CHECK(nmz_image_load("tests/data/png/rgb.png", 3, 24, 32, 0, big) != NMZ_OK); /* larger: refused */
    CHECK(strstr(nmz_last_error(), "--resize") != NULL);
    CHECK_OK(nmz_image_load("tests/data/png/rgb.png", 3, 24, 32, 1, big));      /* ... or fitted */
    CHECK_OK(nmz_image_load("tests/data/png/rgb.png", 3, 6, 8, 1, small));      /* smaller */
    CHECK_OK(nmz_image_load("tests/data/png/rgb.png", 3, 12, 16, 1, same));     /* the same size: itself */
    for (c = 0; c < 3 * 12 * 16; c++) bad += same[c] != px[c];
    CHECK_MSG(bad == 0, "%d values changed", bad);
    for (c = 0; c < 3 * 12 * 16; c++) m += px[c] / (3 * 12 * 16);
    for (c = 0; c < 3 * 24 * 32; c++) mb += big[c] / (3 * 24 * 32);
    for (c = 0; c < 3 * 6 * 8; c++) ms += small[c] / (3 * 6 * 8);
    CHECK_MSG(fabs(mb - m) < 0.01 && fabs(ms - m) < 0.01, "means %g %g %g", m, mb, ms); /* the same picture */
    CHECK_NEAR(small[(1 * 6 + 2) * 8 + 3], (px[(1 * 12 + 4) * 16 + 6] + px[(1 * 12 + 4) * 16 + 7] +
                                            px[(1 * 12 + 5) * 16 + 6] + px[(1 * 12 + 5) * 16 + 7]) / 4, 0.03);
    /* another aspect ratio: 16x12 in 16x16, rows 2..13 the image, two rows above and below its edge colour */
    CHECK_OK(nmz_image_load("tests/data/png/rgb.png", 3, 16, 16, 1, sq));
    for (c = 0; c < 3; c++) {
        for (x = 0; x < 16; x++) edge[c] += px[(c * 12) * 16 + x] + px[(c * 12 + 11) * 16 + x];
        for (y = 0; y < 12; y++) edge[c] += px[(c * 12 + y) * 16] + px[(c * 12 + y) * 16 + 15];
        edge[c] /= 56;
    }
    for (bad = 0, c = 0; c < 3; c++)
        for (y = 0; y < 16; y++)
            for (x = 0; x < 16; x++) {
                float want = y < 2 || y >= 14 ? (float)edge[c] : px[(c * 12 + y - 2) * 16 + x];
                bad += fabsf(sq[(c * 16 + y) * 16 + x] - want) > 1e-5f;
            }
    CHECK_MSG(bad == 0, "%d values differ", bad);
}

/* ------------------------------------------------------------------ join */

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
static nmz_net *join_model(const char *args, char *all) {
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

#define SMALL "join( image 1x4x4 8:patch:k=2 + text 6 8:embed ) 8:attn=prefix 96:out --seed 3"

static void test_join_grammar(void) {
    static char all[16384];
    char line[256];
    int c = 0, h = 0, w = 0, p = 0;
    nmz_net *net = join_model(SMALL, all);
    CHECK_MSG(net != NULL, "%s", nmz_last_error());
    if (!net) return;
    CHECK(nmz_net_image_input(net, &c, &h, &w, &p) && c == 1 && h == 4 && w == 4 && p == 4);
    CHECK(strstr(all, "branch 1") && strstr(all, "branch 2") && strstr(all, "patches 1x4x4->4x4"));
    CHECK_MSG(strstr(all, "the 4 squares (the prefix) see one another") != NULL, "%s", all);
    CHECK(nmz_net_text_line(net, line, sizeof line) > 0);
    CHECK_MSG(!strcmp(line, "join( image 1x4x4 + text 6 ) 8 -> block 8 attn=prefix -> out 96"), "%s", line);
    CHECK(nmz_net_context_length(net) == 6);
    nmz_net_free(net);
    /* "join(" and ")" may touch their neighbours */
    net = join_model("join(image 1x4x4 8:patch:k=2 + text 6 8:embed) 8:attn=prefix 96:out", NULL);
    CHECK_MSG(net != NULL, "%s", nmz_last_error());
    nmz_net_free(net);
    { /* the join in one argument (quoted in a shell); a layer's own parentheses are not its end */
        char *argv[] = {"join( image 1x4x4 8:res(8:relu,8) 8:patch:k=2 + text 6 8:embed )", "8:attn=prefix", "96:out"};
        nmz_model_env env;
        memset(&env, 0, sizeof env);
        env.print = quiet;
        net = NULL;
        CHECK(nmz_model_new(3, argv, &env, &net) != NMZ_OK); /* (res before patch: refused, but as a layer) */
        CHECK_MSG(!strstr(nmz_last_error(), "not closed"), "%s", nmz_last_error());
        argv[0] = "join( image 1x4x4 8:patch:k=2 + text 6 8:embed )";
        CHECK_MSG(nmz_model_new(3, argv, &env, &net) == NMZ_OK, "%s", nmz_last_error());
        nmz_net_free(net);
    }
}

static void test_join_errors(void) {
    static const char *const bad[][2] = {
        {"join( image 1x4x4 16:patch:k=2 + text 6 8:embed ) 8:attn=prefix 96:out", "image 16, text 8"},
        {"join( image 1x4x4 8:patch:k=2 + text 6 8:embed 8:attn=prefix ) 96:out", "after the join"},
        {"join( text 6 8:embed + image 1x4x4 8:patch:k=2 ) 8:attn=prefix 96:out", "an image, then its text"},
        {"join( image 1x4x4 8:patch:k=2 ) 8:attn=prefix 96:out", "an image, then its text"},
        {"join( image 1x4x4 8:patch:k=2 + text 6 8:embed 8:attn=prefix 96:out", "not closed"},
        {"join( image 4x4 8:patch:k=2 + text 6 8:embed ) 8:attn=prefix 96:out", "CxHxW"},
        {"join( image 1x4x4 8:patch:k=2 + text 6 8:embed ) 8:attn=prefix 96:out --normalize zscore", "--normalize"},
        {"join( image 1x4x4 8:patch:k=2 + text 6 8:embed ) 8:attn=prefix 96:out --carry", "--carry"},
    };
    size_t i;
    for (i = 0; i < sizeof bad / sizeof bad[0]; i++) {
        nmz_net *net = join_model(bad[i][0], NULL);
        CHECK_MSG(net == NULL && strstr(nmz_last_error(), bad[i][1]) != NULL, "%s: %s", bad[i][0], nmz_last_error());
        nmz_net_free(net);
    }
}

/* x: B rows of the image's 16 values, then T ids; t: one-hot next ids on the text's positions */
static void join_batch(nmz_tensor *x, nmz_tensor *t, int B, int T, nmz_rng *r) {
    int xs[2], ts[3], b, k;
    xs[0] = B;
    xs[1] = 16 + T;
    ts[0] = B;
    ts[1] = 4 + T;
    ts[2] = 96;
    CHECK_OK(nmz_tensor_init(x, 2, xs));
    CHECK_OK(nmz_tensor_init(t, 3, ts));
    for (b = 0; b < B; b++) {
        for (k = 0; k < 16; k++) x->data[b * (16 + T) + k] = (float)nmz_rng_uniform(r);
        for (k = 0; k < T; k++) x->data[b * (16 + T) + 16 + k] = (float)(nmz_rng_below(r, 96));
        for (k = 0; k < T; k++) t->data[((size_t)b * (4 + T) + 4 + k) * 96 + nmz_rng_below(r, 96)] = 1.0f;
    }
}

static void test_join_gradcheck(void) {
    nmz_net *net = join_model(SMALL, NULL);
    nmz_tensor x = NMZ_TENSOR_EMPTY, t = NMZ_TENSOR_EMPTY;
    nmz_gradcheck_result res;
    nmz_rng r;
    int i, j;
    CHECK(net != NULL);
    if (!net) return;
    nmz_rng_seed(&r, 11, 3);
    CHECK_OK(nmz_net_build(net));
    for (i = 0; i < nmz_net_layer_count(net); i++) /* every value away from 0 */
        for (j = 0; j < nmz_layer_param_count(nmz_net_layer(net, i)); j++) {
            nmz_tensor *v = nmz_layer_param_value(nmz_net_layer(net, i), j);
            size_t k;
            for (k = 0; k < v->size; k++) v->data[k] += (float)(nmz_rng_uniform(&r) - 0.5) * 0.2f;
        }
    join_batch(&x, &t, 2, 5, &r);
    memset(&res, 0, sizeof res);
    CHECK_OK(nmz_net_gradcheck_mode(net, &x, &t, 1e-3, 0, 0, 0, &res));
    CHECK_MSG(res.failures == 0 && res.checked > 0, "%zu/%zu mismatches; worst %s[%zu]: %.6g vs %.6g", res.failures,
              res.checked, res.worst_param, res.worst_index, res.worst_analytic, res.worst_numeric);
    for (i = 0, j = 0; i < nmz_layer_param_count(nmz_net_layer(net, 0)); i++)
        j += !strncmp(nmz_layer_param_name(nmz_net_layer(net, 0), i), "b0.", 3); /* the image's own */
    CHECK(j == 3); /* its squares' dense W, b and positions */
    nmz_tensor_free(&x);
    nmz_tensor_free(&t);
    nmz_net_free(net);
}

static void test_join_file(void) {
    nmz_net *net = join_model(SMALL, NULL), *back = NULL;
    nmz_tensor x = NMZ_TENSOR_EMPTY, t = NMZ_TENSOR_EMPTY;
    const nmz_tensor *y;
    float *y1;
    nmz_rng r;
    size_t i;
    int same = 1, c = 0, h = 0, w = 0, p = 0;
    CHECK(net != NULL);
    if (!net) return;
    nmz_rng_seed(&r, 2, 2);
    join_batch(&x, &t, 3, 4, &r);
    CHECK_OK(nmz_net_forward(net, &x, &y));
    CHECK(y->rank == 3 && y->shape[1] == 8 && y->shape[2] == 96);
    y1 = malloc(y->size * sizeof *y1);
    if (y1) memcpy(y1, y->data, y->size * sizeof *y1);
    CHECK_OK(nmz_net_save(net, test_path("join.nmz")));
    CHECK_OK(nmz_net_load(&back, test_path("join.nmz")));
    if (back && y1) {
        CHECK(nmz_net_image_input(back, &c, &h, &w, &p) && c == 1 && h == 4 && w == 4 && p == 4);
        CHECK_OK(nmz_net_forward(back, &x, &y));
        for (i = 0; i < y->size; i++) same &= y->data[i] == y1[i];
        CHECK(same);
    }
    remove(test_path("join.nmz"));
    free(y1);
    nmz_tensor_free(&x);
    nmz_tensor_free(&t);
    nmz_net_free(back);
    nmz_net_free(net);
}

/* ------------------------------------------------------ the image,text CSV */

static int copy_file(const char *from, const char *to) {
    FILE *a = fopen(from, "rb"), *b = fopen(to, "wb");
    char buf[4096];
    size_t n;
    int ok = a && b;
    while (ok && (n = fread(buf, 1, sizeof buf, a)) > 0) ok = fwrite(buf, 1, n, b) == n;
    if (a) fclose(a);
    if (b) fclose(b);
    return ok;
}

static void write_text(const char *path, const char *text) {
    FILE *f = fopen(path, "wb");
    if (f) {
        fputs(text, f);
        fclose(f);
    }
}

#define CAPTIONS "join( image 3x12x16 8:patch:k=4 + text 8 8:embed ) 8:attn=prefix 96:out --seed 5"

static void test_image_csv(void) {
    char csv[512], img[512];
    nmz_text_opts o = nmz_text_defaults();
    nmz_dataset *ds = NULL;
    nmz_net *net = join_model(CAPTIONS, NULL);
    const nmz_vocab *v;
    CHECK(net != NULL);
    if (!net) return;
    snprintf(csv, sizeof csv, "%s", test_path("captions.csv"));
    snprintf(img, sizeof img, "%s", test_path("a.png"));
    CHECK(copy_file("tests/data/png/rgb.png", img));
    write_text(csv, "image,text\na.png,ab\na.png,\"b,a\"\n");
    o.vocab = v = nmz_net_vocab(net);
    o.max_len = nmz_net_context_length(net);
    CHECK(nmz_net_image_input(net, &o.image[0], &o.image[1], &o.image[2], &o.image_steps));
    CHECK_OK(nmz_dataset_load_text_csv(&ds, csv, &o));
    if (ds) { /* a row: the image's 576 values, then \n b , a; its targets: 12 not counted, then b , a \n */
        const float *x = ds->x + ds->n_inputs, *y = ds->y + ds->time_steps;
        CHECK(ds->n_samples == 2 && ds->n_inputs == 576 + 4 && ds->time_steps == 12 + 4 && ds->masked);
        CHECK_NEAR(x[2 * 192 + 5 * 16 + 3], rgb_at(2, 5, 3), 1e-6);
        CHECK(x[576] == (float)nmz_vocab_index(v, '\n') && x[577] == (float)nmz_vocab_index(v, 'b'));
        CHECK(y[0] == -1.0f && y[11] == -1.0f && y[12] == (float)nmz_vocab_index(v, 'b'));
        CHECK(y[14] == (float)nmz_vocab_index(v, 'a') && y[15] == (float)nmz_vocab_index(v, '\n'));
        CHECK_OK(nmz__net_check_dataset(net, ds));
    }
    nmz_dataset_free(ds);
    ds = NULL;
    /* the errors: no image or text column, a missing file, another size, a text longer than the model's */
    write_text(csv, "picture,text\na.png,ab\n");
    CHECK(nmz_dataset_load_text_csv(&ds, csv, &o) != NMZ_OK && strstr(nmz_last_error(), "no column 'image'"));
    write_text(csv, "image,caption\na.png,ab\n");
    CHECK(nmz_dataset_load_text_csv(&ds, csv, &o) != NMZ_OK && strstr(nmz_last_error(), "no column 'text'"));
    write_text(csv, "image,text\na.png,ab\nmissing.png,ab\n");
    CHECK(nmz_dataset_load_text_csv(&ds, csv, &o) != NMZ_OK && strstr(nmz_last_error(), "row 2") &&
          strstr(nmz_last_error(), "missing.png"));
    write_text(csv, "image,text\ndata:image/png;base64,AAAA,ab\n");
    CHECK(nmz_dataset_load_text_csv(&ds, csv, &o) != NMZ_OK && strstr(nmz_last_error(), "data: URI"));
    write_text(csv, "image,text\na.png,abcdefgh\n");
    CHECK(nmz_dataset_load_text_csv(&ds, csv, &o) != NMZ_OK && strstr(nmz_last_error(), "longer than"));
    o.image[1] = 16;
    write_text(csv, "image,text\na.png,ab\n");
    CHECK(nmz_dataset_load_text_csv(&ds, csv, &o) != NMZ_OK && strstr(nmz_last_error(), "16x12"));
    CHECK(ds == NULL);
    o.image_resize = 1; /* ... or fitted */
    CHECK_OK(nmz_dataset_load_text_csv(&ds, csv, &o));
    CHECK(ds && ds->n_inputs == 3 * 16 * 16 + 3); /* the image, then \n a b */
    nmz_dataset_free(ds);
    remove(csv);
    remove(img);
    nmz_net_free(net);
}

static void test_csv_column(void) {
    char csv[512], **v = NULL, *out = NULL;
    const char *repl[2] = {"x,1", "y"};
    size_t n = 0, len = 0;
    snprintf(csv, sizeof csv, "%s", test_path("columns.csv"));
    write_text(csv, "text,image\n\"a, b\",one.png\n\nc,two.png\n");
    CHECK_OK(nmz_csv_column(csv, "image", &v, &n));
    CHECK(n == 2 && v && !strcmp(v[0], "one.png") && !strcmp(v[1], "two.png"));
    nmz_strings_free(v, n);
    CHECK_OK(nmz_csv_replace_column(csv, "image", repl, &out, &len));
    CHECK_MSG(out && len == strlen(out) && !strcmp(out, "text,image\n\"a, b\",\"x,1\"\nc,y\n"), "%s", out ? out : "");
    free(out);
    CHECK(nmz_csv_column(csv, "nope", &v, &n) != NMZ_OK && strstr(nmz_last_error(), "no column 'nope'"));
    remove(csv);
}

static void test_image_path(void) {
    char p[256];
    CHECK_OK(nmz_image_path("/data/set/train.csv", "img/1.png", p, sizeof p));
    CHECK(!strcmp(p, "/data/set/img/1.png"));
    CHECK_OK(nmz_image_path("train.csv", "img/1.png", p, sizeof p));
    CHECK(!strcmp(p, "img/1.png"));
    CHECK_OK(nmz_image_path("/data/set/train.csv", "/abs/1.png", p, sizeof p));
    CHECK(!strcmp(p, "/abs/1.png"));
    CHECK_STATUS(nmz_image_path("a.csv", "data:image/png;base64,AA", p, sizeof p), NMZ_ERR_UNSUPPORTED);
}

/* ------------------------------------------------------ generation */

static void test_generate_after_image(void) {
    nmz_net *net = join_model(CAPTIONS, NULL);
    nmz_gen_opts g = nmz_gen_defaults();
    float px[3 * 12 * 16];
    char *a = NULL, *b = NULL;
    CHECK(net != NULL);
    if (!net) return;
    CHECK_OK(nmz_image_load("tests/data/png/rgb.png", 3, 12, 16, 0, px));
    g.length = 7;
    g.seed = 9;
    CHECK(nmz_net_generate(net, &g, &a, NULL) != NMZ_OK && strstr(nmz_last_error(), "--image"));
    g.image = px;
    CHECK_OK(nmz_net_generate(net, &g, &a, NULL));
    g.no_cache = 1; /* the whole window again at every step: the same text */
    CHECK_OK(nmz_net_generate(net, &g, &b, NULL));
    CHECK_MSG(a && b && !strcmp(a, b), "'%s' vs '%s'", a ? a : "", b ? b : "");
    free(a);
    free(b);
    a = b = NULL;
    g.no_cache = 0;
    g.prime = "ab"; /* a start of the text: the model reads \n a b after the image */
    g.length = 1000; /* past the text's length: it ends there at the latest (as the model trained) */
    CHECK_OK(nmz_net_generate(net, &g, &a, NULL));
    g.no_cache = 1;
    CHECK_OK(nmz_net_generate(net, &g, &b, NULL));
    CHECK_MSG(a && b && !strcmp(a, b), "'%s' vs '%s'", a ? a : "", b ? b : "");
    CHECK_MSG(a && (int)strlen(a) <= nmz_net_context_length(net) - 3, "%d characters", a ? (int)strlen(a) : -1);
    CHECK(nmz_gen_window(net, &g) == 0); /* (never past the window: no note) */
    free(a);
    free(b);
    a = NULL;
    {
        char longp[200];
        memset(longp, 'a', sizeof longp - 1);
        longp[nmz_net_context_length(net)] = '\0'; /* with its start, one more than the text's length */
        g.prime = longp;
        CHECK(nmz_net_generate(net, &g, &a, NULL) != NMZ_OK && strstr(nmz_last_error(), "fills the model's text length"));
    }
    nmz_net_free(net);
}

const test_case join_tests[] = {
    {"join/png_formats", test_png_formats},
    {"join/png_errors", test_png_errors},
    {"join/png_resize", test_png_resize},
    {"join/grammar", test_join_grammar},
    {"join/errors", test_join_errors},
    {"join/gradcheck", test_join_gradcheck},
    {"join/file", test_join_file},
    {"join/image_csv", test_image_csv},
    {"join/csv_column", test_csv_column},
    {"join/image_path", test_image_path},
    {"join/generate_after_image", test_generate_after_image},
    {NULL, NULL}};
