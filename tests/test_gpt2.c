/* test_gpt2.c — the safetensors reader and the GPT-2 importer,
 * on files the test writes itself: a safetensors file with
 * F32, F16 and BF16 tensors, and a tiny GPT-2 directory (config.json,
 * model.safetensors, vocab.json, merges.txt) whose weights must arrive in
 * the right NeuroMZ parameters. */
#include "test.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* ------------------------------------------------ a safetensors writer */

typedef struct st_out {
    const char *name, *dtype;
    int rank;
    int shape[4];
    const unsigned char *bytes;
    size_t n;
} st_out;

static int write_safetensors(const char *path, const st_out *t, int n) {
    char hdr[65536];
    size_t at = 0, off = 0, len;
    int i, k;
    FILE *f;
    unsigned char lb[8];
    at += (size_t)snprintf(hdr + at, sizeof hdr - at, "{\"__metadata__\": {\"format\": \"pt\"}");
    for (i = 0; i < n; i++) {
        at += (size_t)snprintf(hdr + at, sizeof hdr - at, ", \"%s\": {\"dtype\": \"%s\", \"shape\": [", t[i].name, t[i].dtype);
        for (k = 0; k < t[i].rank; k++) at += (size_t)snprintf(hdr + at, sizeof hdr - at, "%s%d", k ? ", " : "", t[i].shape[k]);
        at += (size_t)snprintf(hdr + at, sizeof hdr - at, "], \"data_offsets\": [%zu, %zu]}", off, off + t[i].n);
        off += t[i].n;
    }
    at += (size_t)snprintf(hdr + at, sizeof hdr - at, "}");
    while (at % 8) hdr[at++] = ' '; /* like the reference writer: padded with spaces */
    len = at;
    if (!(f = fopen(path, "wb"))) return 0;
    for (k = 0; k < 8; k++) lb[k] = (unsigned char)((uint64_t)len >> (8 * k));
    fwrite(lb, 1, 8, f);
    fwrite(hdr, 1, len, f);
    for (i = 0; i < n; i++) fwrite(t[i].bytes, 1, t[i].n, f);
    fclose(f);
    return 1;
}

static void put_f32(unsigned char *b, float v) {
    uint32_t u;
    memcpy(&u, &v, 4);
    b[0] = (unsigned char)u, b[1] = (unsigned char)(u >> 8), b[2] = (unsigned char)(u >> 16), b[3] = (unsigned char)(u >> 24);
}

static void test_safetensors(void) {
    unsigned char f32[24], f16[12], bf16[6];
    /* half: 1.0 = 0x3C00, -2.5 = 0xC100, 65504 = 0x7BFF, 2^-24 = 0x0001 (subnormal), +inf = 0x7C00, -0 = 0x8000 */
    static const uint16_t h[6] = {0x3C00, 0xC100, 0x7BFF, 0x0001, 0x7C00, 0x8000};
    /* bfloat16: 1.0 = 0x3F80, -0.5 = 0xBF00, 3.140625 = 0x4049 */
    static const uint16_t bh[3] = {0x3F80, 0xBF00, 0x4049};
    st_out t[3] = {{"a.weight", "F32", 2, {2, 3, 0, 0}, f32, 24}, {"b", "F16", 1, {6, 0, 0, 0}, f16, 12},
                   {"c", "BF16", 2, {1, 3, 0, 0}, bf16, 6}};
    char path[1024];
    nmz_safetensors *st = NULL;
    float out[6];
    int i, rank = 0;
    int64_t shape[8];
    const char *dt = NULL;
    snprintf(path, sizeof path, "%s", test_path("t.safetensors"));
    for (i = 0; i < 6; i++) put_f32(f32 + 4 * i, (float)i * 0.5f - 1.0f);
    for (i = 0; i < 6; i++) f16[2 * i] = (unsigned char)h[i], f16[2 * i + 1] = (unsigned char)(h[i] >> 8);
    for (i = 0; i < 3; i++) bf16[2 * i] = (unsigned char)bh[i], bf16[2 * i + 1] = (unsigned char)(bh[i] >> 8);
    if (!write_safetensors(path, t, 3)) return;
    CHECK_OK(nmz_safetensors_open(&st, path));
    if (!st) return;
    CHECK(nmz_safetensors_count(st) == 3 && nmz_safetensors_find(st, "b") == 1 && nmz_safetensors_find(st, "nope") < 0);
    CHECK_OK(nmz_safetensors_info(st, 0, &rank, shape, &dt));
    CHECK(rank == 2 && shape[0] == 2 && shape[1] == 3 && !strcmp(dt, "F32") && !strcmp(nmz_safetensors_name(st, 0), "a.weight"));
    CHECK_OK(nmz_safetensors_read_f32(st, 0, out, 6));
    CHECK(out[0] == -1.0f && out[5] == 1.5f);
    CHECK_OK(nmz_safetensors_read_f32(st, 1, out, 6));
    CHECK(out[0] == 1.0f && out[1] == -2.5f && out[2] == 65504.0f && out[3] == ldexpf(1.0f, -24) && isinf(out[4]) &&
          out[4] > 0 && out[5] == 0.0f && signbit(out[5]));
    CHECK_OK(nmz_safetensors_read_f32(st, 2, out, 3));
    CHECK(out[0] == 1.0f && out[1] == -0.5f && out[2] == 3.140625f);
    CHECK_STATUS(nmz_safetensors_read_f32(st, 0, out, 5), NMZ_ERR_SHAPE);
    nmz_safetensors_close(st);
    st = NULL;
    /* a header that lies about the sizes */
    t[1].shape[0] = 7;
    if (write_safetensors(path, t, 3)) CHECK_STATUS(nmz_safetensors_open(&st, path), NMZ_ERR_FORMAT);
    CHECK(st == NULL);
    remove(path);
}

/* --------------------------------------------------- a tiny GPT-2 */

static void test_import_gpt2(void) {
    enum { L = 2, H = 2, D = 8, P = 16, F = 32 };
    static const char corpus[] = "the cat sat on the mat. the dog sat on the log. <|endoftext|>a cat and a dog.";
    static const char *const sp[1] = {"<|endoftext|>"};
    const char *dir = test_path("gpt2-tiny");
    char d[1024], p[1200];
    nmz_bpe *b = NULL;
    nmz_net *net = NULL;
    st_out t[2 + 12 * L + 2];
    unsigned char *bufs[2 + 12 * L + 2];
    char names[2 + 12 * L + 2][48];
    int V, n = 0, i, k;
    FILE *f;
    nmz_rng r;
    snprintf(d, sizeof d, "%s", dir);
    if (!test_mkdir(d)) return;
    CHECK_OK(nmz_bpe_train(&b, corpus, sizeof corpus - 1, 280, sp, 1));
    if (!b) return;
    V = nmz_bpe_size(b);
    snprintf(p, sizeof p, "%s/vocab.json", d);
    {
        char m[1200];
        snprintf(m, sizeof m, "%s/merges.txt", d);
        CHECK_OK(nmz_bpe_save_gpt2(b, p, m));
    }
    snprintf(p, sizeof p, "%s/config.json", d);
    if (!(f = fopen(p, "wb"))) return;
    fprintf(f, "{\"architectures\": [\"GPT2LMHeadModel\"], \"model_type\": \"gpt2\",\n"
               " \"activation_function\": \"gelu_new\", \"layer_norm_epsilon\": 1e-05, \"n_ctx\": %d, \"n_embd\": %d,\n"
               " \"n_head\": %d, \"n_layer\": %d, \"n_positions\": %d, \"vocab_size\": %d}\n",
            P, D, H, L, P, V);
    fclose(f);
    /* every tensor filled with numbers that tell where they came from */
    nmz_rng_seed(&r, 11, 0);
#define TENSOR(NM, R0, R1)                                                                                              \
    do {                                                                                                               \
        int cnt = (R0) * ((R1) ? (R1) : 1);                                                                            \
        snprintf(names[n], sizeof names[n], "%s", NM);                                                                 \
        bufs[n] = malloc((size_t)cnt * 4);                                                                             \
        for (k = 0; bufs[n] && k < cnt; k++) put_f32(bufs[n] + 4 * k, (float)(nmz_rng_uniform(&r) - 0.5));           \
        t[n].name = names[n];                                                                                          \
        t[n].dtype = "F32";                                                                                            \
        t[n].rank = (R1) ? 2 : 1;                                                                                      \
        t[n].shape[0] = (R0);                                                                                          \
        t[n].shape[1] = (R1);                                                                                          \
        t[n].bytes = bufs[n];                                                                                          \
        t[n].n = (size_t)cnt * 4;                                                                                      \
        n++;                                                                                                           \
    } while (0)
    TENSOR("wte.weight", V, D);
    TENSOR("wpe.weight", P, D);
    for (i = 0; i < L; i++) {
        char nm[48];
        snprintf(nm, sizeof nm, "h.%d.ln_1.weight", i);
        TENSOR(nm, D, 0);
        snprintf(nm, sizeof nm, "h.%d.ln_1.bias", i);
        TENSOR(nm, D, 0);
        snprintf(nm, sizeof nm, "h.%d.attn.c_attn.weight", i);
        TENSOR(nm, D, 3 * D);
        snprintf(nm, sizeof nm, "h.%d.attn.c_attn.bias", i);
        TENSOR(nm, 3 * D, 0);
        snprintf(nm, sizeof nm, "h.%d.attn.c_proj.weight", i);
        TENSOR(nm, D, D);
        snprintf(nm, sizeof nm, "h.%d.attn.c_proj.bias", i);
        TENSOR(nm, D, 0);
        snprintf(nm, sizeof nm, "h.%d.ln_2.weight", i);
        TENSOR(nm, D, 0);
        snprintf(nm, sizeof nm, "h.%d.ln_2.bias", i);
        TENSOR(nm, D, 0);
        snprintf(nm, sizeof nm, "h.%d.mlp.c_fc.weight", i);
        TENSOR(nm, D, F);
        snprintf(nm, sizeof nm, "h.%d.mlp.c_fc.bias", i);
        TENSOR(nm, F, 0);
        snprintf(nm, sizeof nm, "h.%d.mlp.c_proj.weight", i);
        TENSOR(nm, F, D);
        snprintf(nm, sizeof nm, "h.%d.mlp.c_proj.bias", i);
        TENSOR(nm, D, 0);
    }
    TENSOR("ln_f.weight", D, 0);
    TENSOR("ln_f.bias", D, 0);
#undef TENSOR
    snprintf(p, sizeof p, "%s/model.safetensors", d);
    CHECK(write_safetensors(p, t, n));
    CHECK_OK(nmz_import_gpt2(&net, d, NULL, NULL));
    if (net) {
        /* the parameters, in order: embedding W, positions P, per block 12, final ln g b */
        const nmz_tensor *w;
        float v0, vlast;
        CHECK(nmz_net_layer_count(net) == 2 + L + 3 && nmz_net_tokenizer(net) && nmz_net_context_length(net) == P);
        w = nmz_layer_param_value(nmz_net_layer(net, 0), 0);
        memcpy(&v0, bufs[0], 4);
        CHECK(w && w->size == (int64_t)V * D && w->data[0] == v0);
        w = nmz_layer_param_value(nmz_net_layer(net, 3), 2); /* block 1's W_qkv = h.1.attn.c_attn.weight, as stored */
        memcpy(&v0, bufs[2 + 12 + 2] + 4, 4);
        memcpy(&vlast, bufs[2 + 12 + 2] + 4 * (D * 3 * D - 1), 4);
        CHECK(w && w->shape[0] == D && w->shape[1] == 3 * D && w->data[1] == v0 && w->data[D * 3 * D - 1] == vlast);
        w = nmz_layer_param_value(nmz_net_layer(net, 2 + L), 1); /* ln_f.bias */
        memcpy(&v0, bufs[n - 1], 4);
        CHECK(w && w->data[0] == v0);
        CHECK(nmz_layer_param_count(nmz_net_layer(net, 2 + L + 1)) == 0); /* the head has no bias */
        {
            nmz_gen_opts g = nmz_gen_defaults();
            char *out = NULL;
            g.prime = "the cat";
            g.length = 5;
            CHECK_OK(nmz_net_generate(net, &g, &out, NULL));
            CHECK(out != NULL);
            free(out);
        }
        nmz_net_free(net);
    }
    /* the import registry: the directory or its weights file, the same net */
    {
        nmz_net *a = NULL, *b2 = NULL;
        char wf[1100], g[1100];
        CHECK_OK(nmz_import(&a, d, NULL, NULL));
        snprintf(wf, sizeof wf, "%s/model.safetensors", d);
        CHECK_OK(nmz_import(&b2, wf, NULL, NULL));
        if (a && b2) {
            const nmz_tensor *wa = nmz_layer_param_value(nmz_net_layer(a, 0), 0), *wb = nmz_layer_param_value(nmz_net_layer(b2, 0), 0);
            CHECK(nmz_net_param_count(a) == nmz_net_param_count(b2) && wa && wb && wa->data[0] == wb->data[0]);
        }
        nmz_net_free(a);
        nmz_net_free(b2);
        { /* the files an import reads, copied to another folder at their relative paths: the same model there,
           * byte for byte (what a program sends a server) */
            nmz_import_file *fl = NULL;
            int nf = 0, j, same = 0;
            char rel[400], cp[600], s1[1200], s2[1200], gp[1600];
            CHECK_OK(nmz_import_files(d, &fl, &nf, rel, sizeof rel));
            CHECK(nf == 4 && !strcmp(rel, ".") && !strcmp(fl[0].rel, "model.safetensors") &&
                  !strcmp(fl[1].rel, "config.json") && !strcmp(fl[2].rel, "vocab.json") && !strcmp(fl[3].rel, "merges.txt"));
            snprintf(cp, sizeof cp, "%.590s", test_path("gpt2-copy"));
            if (test_mkdir(cp)) {
                for (j = 0; j < nf; j++) {
                    FILE *in = fopen(fl[j].path, "rb"), *o;
                    char buf[4096];
                    size_t m;
                    snprintf(gp, sizeof gp, "%s/%s", cp, fl[j].rel);
                    o = fopen(gp, "wb");
                    while (in && o && (m = fread(buf, 1, sizeof buf, in)) > 0) fwrite(buf, 1, m, o);
                    if (in) fclose(in);
                    if (o) fclose(o);
                }
                a = b2 = NULL;
                snprintf(gp, sizeof gp, "%s/%s", cp, rel);
                CHECK_OK(nmz_import(&a, d, NULL, NULL));
                CHECK_OK(nmz_import(&b2, gp, NULL, NULL));
                snprintf(s1, sizeof s1, "%s", test_path("imp1.nmz"));
                snprintf(s2, sizeof s2, "%s", test_path("imp2.nmz"));
                if (a && b2 && nmz_net_save(a, s1) == NMZ_OK && nmz_net_save(b2, s2) == NMZ_OK) {
                    FILE *x = fopen(s1, "rb"), *y = fopen(s2, "rb");
                    int c1 = 0, c2 = 0;
                    same = x && y;
                    while (same && (c1 = fgetc(x)) != EOF && (c2 = fgetc(y)) != EOF) same = c1 == c2;
                    if (same) same = c1 == EOF && (c2 = fgetc(y)) == EOF;
                    if (x) fclose(x);
                    if (y) fclose(y);
                }
                CHECK_MSG(same, "the import of the copied files differs from the original's");
                nmz_net_free(a);
                nmz_net_free(b2);
                remove(s1);
                remove(s2);
                for (j = 0; j < nf; j++) {
                    snprintf(gp, sizeof gp, "%s/%s", cp, fl[j].rel);
                    remove(gp);
                }
            }
            free(fl);
            snprintf(wf, sizeof wf, "%s/model.safetensors", d); /* a weights file: its own name to import */
            CHECK_OK(nmz_import_files(wf, &fl, &nf, rel, sizeof rel));
            CHECK(nf == 4 && !strcmp(rel, "model.safetensors"));
            free(fl);
            CHECK_STATUS(nmz_import_files("no-such-checkpoint-dir", &fl, &nf, rel, sizeof rel), NMZ_ERR_IO);
            CHECK(fl == NULL && nf == 0);
        }
        { /* a cut-off GGUF file; a format recognised and refused by name; the registry's rows */
            const char *known[8];
            snprintf(g, sizeof g, "%s/x.gguf", d);
            if ((f = fopen(g, "wb"))) {
                fputs("GGUF\3\0\0\0", f);
                fclose(f);
            }
            a = NULL;
            CHECK_STATUS(nmz_import(&a, g, NULL, NULL), NMZ_ERR_FORMAT);
            CHECK(a == NULL && strstr(nmz_last_error(), "GGUF") != NULL);
            remove(g);
            snprintf(g, sizeof g, "%s/x.keras", d);
            if ((f = fopen(g, "wb"))) {
                fputs("PK\3\4", f);
                fclose(f);
            }
            CHECK_STATUS(nmz_import(&a, g, NULL, NULL), NMZ_ERR_UNSUPPORTED);
            CHECK(a == NULL && strstr(nmz_last_error(), "HDF5") != NULL);
            remove(g);
            CHECK(nmz_import_formats(known, 8) == 4 && !strcmp(known[0], "safetensors") && !strcmp(known[1], "GGUF"));
            CHECK(nmz_import_architectures(known, 8) == 2 && strstr(known[0], "learned positions"));
        }
        snprintf(p, sizeof p, "%s/config.json", d);
        if ((f = fopen(p, "wb"))) {
            fprintf(f, "{\"model_type\": \"bert\", \"architectures\": [\"BertModel\"]}");
            fclose(f);
        }
        a = NULL; /* the name config.json gives is not read; the tensors choose, the settings must fit */
        CHECK_STATUS(nmz_import(&a, d, NULL, NULL), NMZ_ERR_FORMAT);
        CHECK(a == NULL && strstr(nmz_last_error(), "n_layer") && !strstr(nmz_last_error(), "bert"));
        a = NULL;
        CHECK_STATUS(nmz_import(&a, "no-such-checkpoint-dir", NULL, NULL), NMZ_ERR_IO);
        CHECK(strstr(nmz_last_error(), "no file ") != NULL);
    }
    /* what a wrong configuration says */
    snprintf(p, sizeof p, "%s/config.json", d);
    if ((f = fopen(p, "wb"))) {
        fprintf(f, "{\"n_layer\": 1, \"n_head\": 2, \"n_embd\": 8, \"n_positions\": 16, \"vocab_size\": %d, "
                   "\"layer_norm_epsilon\": 1e-06}", V);
        fclose(f);
    }
    net = NULL;
    CHECK_STATUS(nmz_import_gpt2(&net, d, NULL, NULL), NMZ_ERR_UNSUPPORTED);
    CHECK(net == NULL && strstr(nmz_last_error(), "layer_norm_epsilon") != NULL);
    for (i = 0; i < n; i++) free(bufs[i]);
    nmz_bpe_free(b);
    {
        static const char *const files[] = {"config.json", "model.safetensors", "vocab.json", "merges.txt"};
        for (i = 0; i < 4; i++) {
            snprintf(p, sizeof p, "%s/%s", d, files[i]);
            remove(p);
        }
    }
}

const test_case gpt2_tests[] = {
    {"gpt2/safetensors", test_safetensors},
    {"gpt2/import", test_import_gpt2},
    {NULL, NULL},
};
