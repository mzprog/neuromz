/* import.c — models made elsewhere, through two registries.
 *
 *   formats        how the weights are stored: detected from the file's
 *                  first bytes (or, for a directory, the files in it).
 *                  safetensors, GGUF, PyTorch's .bin and ONNX are read
 *                  (weights.c); Keras is recognised and refused
 *                  by name (HDF5 would be a new dependency).
 *   structures     what the weights mean: each row recognises the tensors
 *                  it builds from (never a name the files give
 *                  the model), reads its settings from config.json beside
 *                  the weights or from the GGUF file, builds the NeuroMZ net
 *                  and fills it from the weights.
 *
 * nmz_import(PATH) takes the directory of a checkpoint or its weights file.
 * A program names no architecture: the files say what they are. */
#include "internal.h"
#include "weights.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---------------------------------------------------------------- formats */

typedef struct import_format {
    const char *name;
    const char *file;  /* the weights' usual name in a checkpoint directory */
    int supported;     /* 0: recognised, not read yet */
    int (*detect)(const unsigned char *head, size_t n, const char *path);
} import_format;

static int ends_with(const char *s, const char *tail) {
    size_t a = strlen(s), b = strlen(tail);
    return a >= b && !strcmp(s + a - b, tail);
}

/* a u64 header length, then the JSON header: '{' */
static int is_safetensors(const unsigned char *h, size_t n, const char *path) {
    (void)path;
    return n >= 9 && h[8] == '{' && h[7] == 0 && h[6] == 0 && h[5] == 0;
}
static int is_gguf(const unsigned char *h, size_t n, const char *path) {
    (void)path;
    return n >= 4 && !memcmp(h, "GGUF", 4);
}
/* torch.save: a zip archive (PK) or, before PyTorch 1.6, a pickle (0x80, protocol 2+) */
static int is_torch(const unsigned char *h, size_t n, const char *path) {
    return (ends_with(path, ".bin") || ends_with(path, ".pt") || ends_with(path, ".pth")) && n >= 2 &&
           ((h[0] == 'P' && h[1] == 'K') || h[0] == 0x80);
}
static int is_onnx(const unsigned char *h, size_t n, const char *path) {
    (void)h;
    (void)n;
    return ends_with(path, ".onnx");
}
/* .keras is a zip, .h5 an HDF5 file */
static int is_keras(const unsigned char *h, size_t n, const char *path) {
    return (ends_with(path, ".keras") && n >= 2 && h[0] == 'P' && h[1] == 'K') ||
           (ends_with(path, ".h5") && n >= 8 && !memcmp(h, "\x89HDF\r\n\x1a\n", 8));
}

static const import_format k_formats[] = {
    {"safetensors", "model.safetensors", 1, is_safetensors},
    {"GGUF", "model.gguf", 1, is_gguf},
    {"PyTorch .bin", "pytorch_model.bin", 1, is_torch},
    {"ONNX", "model.onnx", 1, is_onnx},
    {"Keras", "model.keras", 0, is_keras},
};
#define N_FORMATS (sizeof k_formats / sizeof k_formats[0])

static const import_format *detect_file(const char *path) {
    unsigned char head[16];
    size_t n = 0, i;
    FILE *f = nmz__fopen(path, "rb");
    if (!f) return NULL;
    n = fread(head, 1, sizeof head, f);
    fclose(f);
    for (i = 0; i < N_FORMATS; i++)
        if (k_formats[i].detect(head, n, path)) return &k_formats[i];
    return NULL;
}

/* ---------------------------------------------------------- architectures */

typedef struct import_arch {
    const char *name; /* what it builds, for messages */
    const char *needs; /* the tensors it recognises the weights by, for the message when none does */
    int (*probe)(const nmz__import_src *src); /* 1: the weights hold the tensors this row builds from */
    nmz_status (*build)(nmz_net **out, const nmz__import_src *src, nmz_line_fn print, void *user);
} import_arch;

/* a row is chosen by the tensors the weights hold, never by a name the files give the model
 * (config.json's model_type, GGUF's general.architecture): differences between models are data. */
static const import_arch k_archs[] = {
    {"a decoder with learned positions, LayerNorm and a fused attention", "h.N.attn.c_attn (safetensors, .bin, ONNX)",
     nmz__probe_gpt2, nmz__import_gpt2_src},
    {"a decoder with RMSNorm, rotary attention and a gated feed-forward",
     "model.layers.N.self_attn.q_proj and mlp.gate_proj, or GGUF's blk.N.attn_q and ffn_gate", nmz__probe_llama,
     nmz__import_llama},
};
#define N_ARCHS (sizeof k_archs / sizeof k_archs[0])

static void say(nmz_line_fn print, void *user, const char *what, const char *a, const char *b) {
    char line[1200];
    if (!print) return;
    snprintf(line, sizeof line, "%s%s%s", what, a, b);
    print(line, user);
}

/* config.json's text from dir, or from its parent (an ONNX export's onnx/ folder); NULL when there is none */
static char *read_config(const char *dir, char *used, size_t un) {
    char path[1200];
    int k;
    for (k = 0; k < 2; k++) {
        FILE *f;
        long n;
        char *cfg;
        snprintf(path, sizeof path, k ? "%.1100s/../config.json" : "%.1100s/config.json", dir);
        if (!(f = nmz__fopen(path, "rb"))) continue;
        fseek(f, 0, SEEK_END);
        n = ftell(f);
        fseek(f, 0, SEEK_SET);
        if (n <= 0 || n > 1000000 || !(cfg = malloc((size_t)n + 1)) || fread(cfg, 1, (size_t)n, f) != (size_t)n) {
            fclose(f);
            return NULL;
        }
        fclose(f);
        cfg[n] = '\0';
        snprintf(used, un, "%s", path);
        if (k) { /* the checkpoint's folder is the parent: its tokenizer files are there too */
            char *slash = strrchr(used, '/');
            if (slash) *slash = '\0';
        } else {
            char *slash = strrchr(used, '/');
            if (slash) *slash = '\0';
        }
        return cfg;
    }
    return NULL;
}

/* ------------------------------------------------------- the digit rule */

/* the object after "key": in js (its braces matched, strings skipped): its start and length, 0 if none */
static int json_object(const char *js, const char *key, const char **at, size_t *len) {
    char pat[64];
    const char *p, *q;
    int depth = 0;
    snprintf(pat, sizeof pat, "\"%s\"", key);
    if (!(p = strstr(js, pat))) return 0;
    p += strlen(pat);
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n' || *p == ':') p++;
    if (*p != '{') return 0;
    for (q = p; *q; q++) {
        if (*q == '"') {
            for (q++; *q && *q != '"'; q++)
                if (*q == '\\' && q[1]) q++;
            if (!*q) return 0;
        } else if (*q == '{') {
            depth++;
        } else if (*q == '}' && --depth == 0) {
            *at = p;
            *len = (size_t)(q - p + 1);
            return 1;
        }
    }
    return 0;
}

/* the value after "key" inside [p, p + n): true 1, false 0, absent -1 */
static int bool_in(const char *p, size_t n, const char *key) {
    const char *k = NULL, *q;
    size_t kl = strlen(key), i;
    for (i = 0; i + kl + 2 <= n && !k; i++)
        if (p[i] == '"' && !strncmp(p + i + 1, key, kl) && p[i + 1 + kl] == '"') k = p + i + kl + 2;
    if (!k) return -1;
    for (q = k; q < p + n && (*q == ' ' || *q == ':' || *q == '\t' || *q == '\r' || *q == '\n'); q++) {
    }
    if (q + 4 <= p + n && !strncmp(q, "true", 4)) return 1;
    if (q + 5 <= p + n && !strncmp(q, "false", 5)) return 0;
    return -1;
}

static const char *find_in(const char *p, size_t n, const char *needle) {
    size_t nl = strlen(needle), i;
    for (i = 0; i + nl <= n; i++)
        if (!memcmp(p + i, needle, nl)) return p + i;
    return NULL;
}

/* how the tokenizer cuts numbers before BPE, from the model's own files. tokenizer.json beside
 * the weights says it in its pre_tokenizer (a "Digits" step: one by one or whole runs; a Split pattern with
 * \p{N}{1,K}: groups of up to K; else the default). Without it (a GGUF file keeps only a name for its
 * pre-tokenizer) the vocabulary itself shows it: a token with a space before a digit means numbers keep the
 * space before them (the default); otherwise the longest run of digits in one token is the group (1: one by
 * one). No model's name is looked at. */
void nmz__import_digits(const char *dir, nmz_bpe *b, nmz_line_fn print, void *user) {
    char path[1200], line[200];
    FILE *f;
    int rule = NMZ_BPE_DIGITS_GROUPED, from_file = 0, i;
    snprintf(path, sizeof path, "%.1100s/tokenizer.json", dir ? dir : ".");
    if (dir && (f = nmz__fopen(path, "rb")) != NULL) {
        long n;
        char *js = NULL;
        fseek(f, 0, SEEK_END);
        n = ftell(f);
        fseek(f, 0, SEEK_SET);
        if (n > 0 && n < (64L << 20) && (js = malloc((size_t)n + 1)) && fread(js, 1, (size_t)n, f) == (size_t)n) {
            const char *pt, *d;
            size_t pl;
            js[n] = '\0';
            if (json_object(js, "pre_tokenizer", &pt, &pl)) {
                from_file = 1;
                if ((d = find_in(pt, pl, "\"Digits\"")) != NULL) {
                    rule = bool_in(d, pl - (size_t)(d - pt), "individual_digits") == 1 ? 1 : NMZ_BPE_DIGITS_RUNS;
                } else if ((d = find_in(pt, pl, "\\\\p{N}{1,")) != NULL) { /* "\\p{N}{1,3}" as JSON writes it */
                    int k = atoi(d + 9);
                    if (k >= 1 && k < NMZ_BPE_DIGITS_RUNS) rule = k;
                }
            }
        }
        free(js);
        fclose(f);
    }
    if (!from_file) {
        int space_digit = 0, longest = 0;
        for (i = 0; i < nmz_bpe_size(b); i++) {
            size_t len = 0, k, run = 0;
            const unsigned char *t = nmz_bpe_token(b, i, &len);
            for (k = 0; t && k < len; k++) {
                if (t[k] >= '0' && t[k] <= '9') {
                    if (++run > (size_t)longest) longest = (int)run;
                    if (run == 1 && k > 0 && t[k - 1] == ' ') space_digit = 1;
                } else {
                    run = 0;
                }
            }
        }
        if (!space_digit && longest >= 1) rule = longest < NMZ_BPE_DIGITS_RUNS ? longest : NMZ_BPE_DIGITS_RUNS;
    }
    nmz_bpe_set_digits(b, rule);
    if (print) {
        if (rule == NMZ_BPE_DIGITS_GROUPED) snprintf(line, sizeof line, "digits: runs kept with the space before them");
        else if (rule == 1) snprintf(line, sizeof line, "digits: one by one");
        else if (rule == NMZ_BPE_DIGITS_RUNS) snprintf(line, sizeof line, "digits: each run on its own");
        else snprintf(line, sizeof line, "digits: groups of up to %d", rule);
        snprintf(line + strlen(line), sizeof line - strlen(line), " (%s)", from_file ? "tokenizer.json" : "from the vocabulary");
        print(line, user);
    }
}

nmz_status nmz_import(nmz_net **out, const char *path, nmz_line_fn print, void *user) {
    return nmz_import_ex(out, path, print, user, NULL);
}

/* the weights file and its folder for PATH (a folder: the first of the formats' file names there; a file: itself),
 * and its format; a Keras file is refused, saying why */
static nmz_status resolve(const char *path, char *dir, size_t dn, char *weights, size_t wn, const import_format **out) {
    char abs[1200];
    const import_format *fmt = NULL;
    size_t i;
    *out = NULL;
    if (nmz__is_dir(path)) {
        snprintf(dir, dn, "%.1000s", path);
        for (i = 0; i < N_FORMATS && !fmt; i++) {
            snprintf(weights, wn, "%.1000s/%s", dir, k_formats[i].file);
            if (nmz__is_file(weights)) fmt = detect_file(weights);
        }
        if (!fmt)
            return nmz__fail(NMZ_ERR_FORMAT, "%s: no weights file NeuroMZ knows there (model.safetensors, model.gguf, "
                                             "pytorch_model.bin, model.onnx)",
                             nmz__abspath(path, abs, sizeof abs));
    } else if (nmz__is_file(path)) {
        const char *slash = strrchr(path, '/'), *bs = strrchr(path, '\\');
        if (bs && (!slash || bs > slash)) slash = bs;
        snprintf(weights, wn, "%.1000s", path);
        if (slash) snprintf(dir, dn, "%.*s", (int)(slash - path), path);
        else snprintf(dir, dn, ".");
        if (!(fmt = detect_file(path)))
            return nmz__fail(NMZ_ERR_FORMAT, "%s: not a model file NeuroMZ knows (safetensors, GGUF, PyTorch .bin, ONNX)",
                             nmz__abspath(path, abs, sizeof abs));
    } else {
        return nmz__open_fail(path, ENOENT);
    }
    if (!fmt->supported) /* Keras: HDF5 */
        return nmz__fail(NMZ_ERR_UNSUPPORTED, "%s: a Keras file; reading it needs the HDF5 library, which NeuroMZ does not "
                                              "depend on: save the model's weights as safetensors (or ONNX) and import those",
                         nmz__abspath(weights, abs, sizeof abs));
    *out = fmt;
    return NMZ_OK;
}

static const char *base_name(const char *p) {
    const char *slash = strrchr(p, '/'), *bs = strrchr(p, '\\');
    if (bs && (!slash || bs > slash)) slash = bs;
    return slash ? slash + 1 : p;
}

/* 0 added; 1 out of memory; 2 a path too long for nmz_import_file */
static int add_file(nmz_import_file **files, int *n, int *cap, const char *path, const char *prefix, const char *name) {
    nmz_import_file *f;
    if (strlen(path) >= sizeof f->path || strlen(prefix) + strlen(name) >= sizeof f->rel) return 2;
    if (*n == *cap) {
        nmz_import_file *g = realloc(*files, (size_t)(*cap = *cap ? 2 * *cap : 8) * sizeof *g);
        if (!g) return 1;
        *files = g;
    }
    f = &(*files)[(*n)++];
    snprintf(f->path, sizeof f->path, "%.1199s", path);
    snprintf(f->rel, sizeof f->rel, "%.199s%.199s", prefix, name);
    return 0;
}

nmz_status nmz_import_files(const char *path, nmz_import_file **files, int *n, char *import_rel, size_t irn) {
    static const char *const beside[] = {"config.json", "vocab.json", "merges.txt", "tokenizer.json"};
    char dir[1100], weights[1100], root[1200], p[1300], prefix[300] = "", abs[1200];
    const import_format *fmt;
    nmz__weights *w = NULL;
    nmz_status s;
    int cap = 0, i, parent = 0, r = 0;
    if (!path || !files || !n || !import_rel) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    *files = NULL;
    *n = 0;
    if ((s = resolve(path, dir, sizeof dir, weights, sizeof weights, &fmt)) != NMZ_OK) return s;
    snprintf(root, sizeof root, "%s", dir);
    if (strcmp(fmt->name, "GGUF")) { /* config.json beside the weights, or in the folder above (an ONNX export) */
        snprintf(p, sizeof p, "%.1100s/config.json", dir);
        if (!nmz__is_file(p)) {
            snprintf(p, sizeof p, "%.1100s/../config.json", dir);
            if (!nmz__is_file(p)) {
                snprintf(p, sizeof p, "%.1100s/config.json", dir);
                return nmz__fail(NMZ_ERR_IO, "no file %s (the settings of the weights are read from it)",
                                 nmz__abspath(p, abs, sizeof abs));
            }
            parent = 1;
            snprintf(root, sizeof root, "%.1100s/..", dir);
            snprintf(prefix, sizeof prefix, "%.290s/", base_name(dir));
        }
    }
    if ((s = nmz__weights_open(&w, weights, fmt->name)) != NMZ_OK) return s;
    if ((r = add_file(files, n, &cap, weights, prefix, base_name(weights))) != 0) goto done;
    for (i = 1; i < W_MAX_FILES; i++) /* an ONNX file's external data, beside it */
        if (w->files[i] && w->file_names[i][0]) {
            snprintf(p, sizeof p, "%.600s/%.500s", dir, w->file_names[i]);
            if ((r = add_file(files, n, &cap, p, prefix, w->file_names[i])) != 0) goto done;
        }
    if (strcmp(fmt->name, "GGUF")) /* the settings and the tokenizer's files, where the import reads them */
        for (i = 0; i < (int)(sizeof beside / sizeof beside[0]); i++) {
            snprintf(p, sizeof p, "%.1100s/%s", root, beside[i]);
            if (nmz__is_file(p) && (r = add_file(files, n, &cap, p, "", beside[i])) != 0) goto done;
        }
    if (!nmz__is_dir(path)) snprintf(import_rel, irn, "%s%s", prefix, base_name(weights));
    else snprintf(import_rel, irn, "%s", parent ? base_name(dir) : ".");
done:
    nmz__weights_close(w);
    if (r) {
        free(*files);
        *files = NULL;
        *n = 0;
        return r == 1 ? nmz__fail(NMZ_ERR_NOMEM, "out of memory")
                      : nmz__fail(NMZ_ERR_ARG, "%s: a path too long to send", nmz__abspath(path, abs, sizeof abs));
    }
    return NMZ_OK;
}

nmz_status nmz_import_ex(nmz_net **out, const char *path, nmz_line_fn print, void *user, nmz_import_report *report) {
    char dir[1100], weights[1100], abs[1200], cfg_dir[1200], *cfg = NULL;
    const import_format *fmt = NULL;
    const import_arch *arch = NULL;
    nmz__weights *w = NULL;
    nmz__import_src src;
    size_t i;
    nmz_status s;
    if (!out || !path) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    *out = NULL;
    if (report) memset(report, 0, sizeof *report);
    if ((s = resolve(path, dir, sizeof dir, weights, sizeof weights, &fmt)) != NMZ_OK) return s;
    if ((s = nmz__weights_open(&w, weights, fmt->name)) != NMZ_OK) return s;
    memset(&src, 0, sizeof src);
    src.weights = weights;
    src.format = fmt->name;
    src.w = w;
    src.dir = dir;
    if (!strcmp(fmt->name, "GGUF")) { /* the settings are in the file, under its own prefix */
        const char *ga = nmz__weights_meta_str(w, "general.architecture");
        src.gguf = 1;
        snprintf(src.gguf_arch, sizeof src.gguf_arch, "%s", ga ? ga : "");
    } else {
        if (!(cfg = read_config(dir, cfg_dir, sizeof cfg_dir))) {
            char cp[1200];
            snprintf(cp, sizeof cp, "%.1100s/config.json", dir);
            nmz__abspath(cp, abs, sizeof abs);
            s = nmz__fail(NMZ_ERR_IO, "no file %s (the settings of the weights are read from it)", abs);
            goto done;
        }
        src.cfg = cfg;
        src.dir = cfg_dir;
    }
    for (i = 0; i < N_ARCHS && !arch; i++)
        if (k_archs[i].probe(&src)) arch = &k_archs[i];
    if (!arch) {
        char known[600] = "";
        for (i = 0; i < N_ARCHS; i++)
            snprintf(known + strlen(known), sizeof known - strlen(known), "%s%s (%s)", i ? "; " : "", k_archs[i].name,
                     k_archs[i].needs);
        s = nmz__fail(NMZ_ERR_UNSUPPORTED, "%s: its tensors are not a structure NeuroMZ builds; it builds %s",
                      nmz__abspath(weights, abs, sizeof abs), known);
        goto done;
    }
    say(print, user, "format: ", fmt->name, "");
    say(print, user, "structure: ", arch->name, " (from its tensors)");
    s = arch->build(out, &src, print, user);
    if (s == NMZ_OK && w->dequantised[0]) say(print, user, "weights dequantised to float32 from ", w->dequantised, "");
    if (report) {
        snprintf(report->format, sizeof report->format, "%s", fmt->name);
        snprintf(report->architecture, sizeof report->architecture, "%s", arch->name);
        snprintf(report->dequantised, sizeof report->dequantised, "%s", s == NMZ_OK ? w->dequantised : "");
    }
done:
    free(cfg);
    nmz__weights_close(w);
    return s;
}

int nmz_import_formats(const char **names, int max) {
    int k = 0;
    size_t i;
    for (i = 0; i < N_FORMATS; i++)
        if (k_formats[i].supported) {
            if (names && k < max) names[k] = k_formats[i].name;
            k++;
        }
    return k;
}

int nmz_import_architectures(const char **names, int max) {
    size_t i;
    for (i = 0; names && i < N_ARCHS && (int)i < max; i++) names[i] = k_archs[i].name;
    return (int)N_ARCHS;
}
