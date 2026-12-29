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
#include <limits.h>
#include <stdint.h>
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
    char *line;
    if (!print) return;
    line = nmz__aprintf("%s%s%s", what, a, b);
    print(line ? line : what, user); /* (no memory for the whole line: its start) */
    free(line);
}

/* ------------------------------------------------------- config.json */

/* where the value of "key" starts in js (after its colon and white space): NULL when js has no such key */
const char *nmz__json_value(const char *js, const char *key) {
    size_t kl = strlen(key);
    const char *p = js;
    if (!js) return NULL;
    while ((p = strstr(p, key)) != NULL) {
        if (p > js && p[-1] == '"' && p[kl] == '"') {
            p += kl + 1;
            while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n' || *p == ':') p++;
            return p;
        }
        p++;
    }
    return NULL;
}

int nmz__json_number(const char *js, const char *key, double *v) {
    const char *p = nmz__json_value(js, key);
    if (!p || !((*p >= '0' && *p <= '9') || *p == '-' || *p == '.')) return 0;
    *v = strtod(p, NULL);
    return 1;
}

int nmz__json_string(const char *js, const char *key, char **out) {
    const char *p = nmz__json_value(js, key), *q;
    *out = NULL;
    if (!p || *p != '"' || !(q = strchr(p + 1, '"'))) return 0;
    if (!(*out = malloc((size_t)(q - p)))) return -1;
    memcpy(*out, p + 1, (size_t)(q - p - 1));
    (*out)[q - p - 1] = '\0';
    return 1;
}

int nmz__json_int(double v, int lo, int *out) {
    if (!(v >= (double)lo && v <= (double)INT_MAX) || v != (double)(int)v) return 0;
    *out = (int)v;
    return 1;
}

int nmz__json_size(double v, int64_t lo, int64_t *out) {
    if (!(v >= (double)lo && v < 9223372036854775808.0) || v != (double)(int64_t)v) return 0; /* (2^63: past int64_t) */
    *out = (int64_t)v;
    return 1;
}

/* config.json's text from dir, or from its parent (an ONNX export's onnx/ folder), and the folder it is in
 * (*used, malloc'd: the checkpoint's folder, its tokenizer files are there too). NMZ_ERR_IO when there is none */
static nmz_status read_config(const char *dir, char **cfg, char **used) {
    int k;
    *cfg = *used = NULL;
    for (k = 0; k < 2; k++) {
        char *path = nmz__aprintf(k ? "%s/../config.json" : "%s/config.json", dir);
        nmz_status s;
        if (!path) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        if (!nmz__is_file(path)) {
            free(path);
            continue;
        }
        if ((s = nmz__csv_read_all(path, cfg)) != NMZ_OK) {
            free(path);
            return s;
        }
        *strrchr(path, '/') = '\0';
        *used = path;
        return NMZ_OK;
    }
    {
        char *cp = nmz__aprintf("%s/config.json", dir), *abs = cp ? nmz__abspath_dup(cp) : NULL;
        nmz_status s = nmz__fail(NMZ_ERR_IO, "no file %s (the settings of the weights are read from it)",
                                 abs ? abs : cp ? cp : "config.json");
        free(abs);
        free(cp);
        return s;
    }
}

/* ------------------------------------------------------- the digit rule */

/* the object after "key": in js (its braces matched, strings skipped): its start and length, 0 if none */
static int json_object(const char *js, const char *key, const char **at, size_t *len) {
    const char *p = nmz__json_value(js, key), *q;
    int depth = 0;
    if (!p || *p != '{') return 0;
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
    char line[200], *path = dir ? nmz__aprintf("%s/tokenizer.json", dir) : NULL;
    int rule = NMZ_BPE_DIGITS_GROUPED, from_file = 0, i;
    if (path && nmz__is_file(path)) { /* (a file that cannot be read: the vocabulary says it, as without one) */
        char *js = NULL;
        if (nmz__csv_read_all(path, &js) == NMZ_OK) {
            const char *pt, *d;
            size_t pl;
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
    }
    free(path);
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

/* a message naming path in its absolute form: fmt has one %s for it */
static nmz_status fail_at(nmz_status st, const char *fmt, const char *path) {
    char *abs = nmz__abspath_dup(path);
    st = nmz__fail(st, fmt, abs ? abs : path);
    free(abs);
    return st;
}

/* the weights file and its folder for PATH (a folder: the first of the formats' file names there; a file: itself),
 * and its format; a Keras file is refused, saying why. *dir and *weights are malloc'd (NULL on an error) */
static nmz_status resolve(const char *path, char **dir, char **weights, const import_format **out) {
    const import_format *fmt = NULL;
    nmz_status s = NMZ_OK;
    size_t i;
    *out = NULL;
    *dir = *weights = NULL;
    if (nmz__is_dir(path)) {
        if (!(*dir = nmz__strdup(path))) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        for (i = 0; i < N_FORMATS && !fmt; i++) {
            free(*weights);
            if (!(*weights = nmz__aprintf("%s/%s", path, k_formats[i].file))) {
                s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
                goto done;
            }
            if (nmz__is_file(*weights)) fmt = detect_file(*weights);
        }
        if (!fmt)
            s = fail_at(NMZ_ERR_FORMAT, "%s: no weights file NeuroMZ knows there (model.safetensors, model.gguf, "
                                        "pytorch_model.bin, model.onnx)", path);
    } else if (nmz__is_file(path)) {
        const char *slash = strrchr(path, '/'), *bs = strrchr(path, '\\');
        if (bs && (!slash || bs > slash)) slash = bs;
        *weights = nmz__strdup(path);
        if (!slash) {
            *dir = nmz__strdup(".");
        } else if ((*dir = malloc((size_t)(slash - path) + 1)) != NULL) {
            memcpy(*dir, path, (size_t)(slash - path));
            (*dir)[slash - path] = '\0';
        }
        if (!*weights || !*dir) s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        else if (!(fmt = detect_file(path)))
            s = fail_at(NMZ_ERR_FORMAT, "%s: not a model file NeuroMZ knows (safetensors, GGUF, PyTorch .bin, ONNX)", path);
    } else {
        return nmz__open_fail(path, ENOENT);
    }
    if (s == NMZ_OK && !fmt->supported) /* Keras: HDF5 */
        s = fail_at(NMZ_ERR_UNSUPPORTED, "%s: a Keras file; reading it needs the HDF5 library, which NeuroMZ does not "
                                         "depend on: save the model's weights as safetensors (or ONNX) and import those",
                    *weights);
done:
    if (s != NMZ_OK) {
        free(*dir);
        free(*weights);
        *dir = *weights = NULL;
        return s;
    }
    *out = fmt;
    return NMZ_OK;
}

static const char *base_name(const char *p) {
    const char *slash = strrchr(p, '/'), *bs = strrchr(p, '\\');
    if (bs && (!slash || bs > slash)) slash = bs;
    return slash ? slash + 1 : p;
}

/* the files found so far: their paths and rel paths (malloc'd) */
typedef struct file_list {
    char **path, **rel;
    int n, cap;
} file_list;

/* 0 added; -1 out of memory */
static int add_file(file_list *l, const char *path, const char *prefix, const char *name) {
    char *p, *r;
    if (l->n == l->cap) {
        int cap = l->cap ? (l->cap > INT_MAX / 2 ? INT_MAX : 2 * l->cap) : 8;
        char **np, **nr;
        if (cap == l->n) return -1;
        if (!(np = realloc(l->path, (size_t)cap * sizeof *np))) return -1;
        l->path = np;
        if (!(nr = realloc(l->rel, (size_t)cap * sizeof *nr))) return -1;
        l->rel = nr;
        l->cap = cap;
    }
    p = nmz__strdup(path);
    r = nmz__aprintf("%s%s", prefix, name);
    if (!p || !r) {
        free(p);
        free(r);
        return -1;
    }
    l->path[l->n] = p;
    l->rel[l->n++] = r;
    return 0;
}

static void free_list(file_list *l) {
    int i;
    for (i = 0; i < l->n; i++) {
        free(l->path[i]);
        free(l->rel[i]);
    }
    free(l->path);
    free(l->rel);
}

/* the list as one malloc'd block: the n records, then their texts (one free() gives it all back) */
static nmz_status list_block(const file_list *l, nmz_import_file **files) {
    size_t total = (size_t)l->n * sizeof **files, k;
    char *text;
    int i;
    for (i = 0; i < l->n; i++) {
        size_t a = strlen(l->path[i]) + 1, b = strlen(l->rel[i]) + 1;
        if (a > SIZE_MAX - total || b > SIZE_MAX - total - a) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        total += a + b;
    }
    if (!(*files = malloc(total ? total : 1))) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    text = (char *)(*files + l->n);
    for (i = 0; i < l->n; i++) {
        k = strlen(l->path[i]) + 1;
        memcpy(text, l->path[i], k);
        (*files)[i].path = text;
        text += k;
        k = strlen(l->rel[i]) + 1;
        memcpy(text, l->rel[i], k);
        (*files)[i].rel = text;
        text += k;
    }
    return NMZ_OK;
}

nmz_status nmz_import_files(const char *path, nmz_import_file **files, int *n, char *import_rel, size_t irn) {
    static const char *const beside[] = {"config.json", "vocab.json", "merges.txt", "tokenizer.json"};
    char *dir = NULL, *weights = NULL, *root = NULL, *p = NULL, *prefix = NULL, *rel = NULL;
    const import_format *fmt;
    nmz__weights *w = NULL;
    file_list l;
    nmz_status s;
    int i, parent = 0;
    if (!path || !files || !n || !import_rel) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    *files = NULL;
    *n = 0;
    memset(&l, 0, sizeof l);
    if ((s = resolve(path, &dir, &weights, &fmt)) != NMZ_OK) return s;
#define NMZ__OOM(x)                                                                                                    \
    if (!(x)) {                                                                                                        \
        s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");                                                                 \
        goto done;                                                                                                     \
    }
    NMZ__OOM(root = nmz__strdup(dir));
    NMZ__OOM(prefix = nmz__strdup(""));
    if (strcmp(fmt->name, "GGUF")) { /* config.json beside the weights, or in the folder above (an ONNX export) */
        NMZ__OOM(p = nmz__aprintf("%s/config.json", dir));
        if (!nmz__is_file(p)) {
            free(p);
            NMZ__OOM(p = nmz__aprintf("%s/../config.json", dir));
            if (!nmz__is_file(p)) {
                free(p);
                NMZ__OOM(p = nmz__aprintf("%s/config.json", dir));
                s = fail_at(NMZ_ERR_IO, "no file %s (the settings of the weights are read from it)", p);
                goto done;
            }
            parent = 1;
            free(root);
            free(prefix);
            root = prefix = NULL;
            NMZ__OOM(root = nmz__aprintf("%s/..", dir));
            NMZ__OOM(prefix = nmz__aprintf("%s/", base_name(dir)));
        }
        free(p);
        p = NULL;
    }
    if ((s = nmz__weights_open(&w, weights, fmt->name)) != NMZ_OK) goto done;
    NMZ__OOM(add_file(&l, weights, prefix, base_name(weights)) == 0);
    for (i = 1; i < w->n_files; i++) /* an ONNX file's external data, beside it */
        if (w->file_names[i] && w->file_names[i][0]) {
            NMZ__OOM(p = nmz__aprintf("%s/%s", dir, w->file_names[i]));
            NMZ__OOM(add_file(&l, p, prefix, w->file_names[i]) == 0);
            free(p);
            p = NULL;
        }
    if (strcmp(fmt->name, "GGUF")) /* the settings and the tokenizer's files, where the import reads them */
        for (i = 0; i < (int)(sizeof beside / sizeof beside[0]); i++) {
            NMZ__OOM(p = nmz__aprintf("%s/%s", root, beside[i]));
            if (nmz__is_file(p) && add_file(&l, p, "", beside[i]) != 0) {
                s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
                goto done;
            }
            free(p);
            p = NULL;
        }
    rel = !nmz__is_dir(path) ? nmz__aprintf("%s%s", prefix, base_name(weights)) : nmz__strdup(parent ? base_name(dir) : ".");
    NMZ__OOM(rel);
#undef NMZ__OOM
    if (strlen(rel) >= irn) {
        s = nmz__fail(NMZ_ERR_ARG, "import_rel has room for %zu bytes; '%s' needs %zu", irn, rel, strlen(rel) + 1);
        goto done;
    }
    memcpy(import_rel, rel, strlen(rel) + 1);
    if ((s = list_block(&l, files)) == NMZ_OK) *n = l.n;
done:
    nmz__weights_close(w);
    free_list(&l);
    free(dir);
    free(weights);
    free(root);
    free(p);
    free(prefix);
    free(rel);
    return s;
}

nmz_status nmz_import_ex(nmz_net **out, const char *path, nmz_line_fn print, void *user, nmz_import_report *report) {
    char *dir = NULL, *weights = NULL, *cfg_dir = NULL, *cfg = NULL;
    const import_format *fmt = NULL;
    const import_arch *arch = NULL;
    nmz__weights *w = NULL;
    nmz__import_src src;
    size_t i;
    nmz_status s;
    if (!out || !path) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    *out = NULL;
    if (report) {
        memset(report, 0, sizeof *report);
        report->format = report->architecture = "";
    }
    if ((s = resolve(path, &dir, &weights, &fmt)) != NMZ_OK) return s;
    if ((s = nmz__weights_open(&w, weights, fmt->name)) != NMZ_OK) goto done;
    memset(&src, 0, sizeof src);
    src.weights = weights;
    src.format = fmt->name;
    src.w = w;
    src.dir = dir;
    src.gguf_arch = "";
    if (!strcmp(fmt->name, "GGUF")) { /* the settings are in the file, under its own prefix */
        const char *ga = nmz__weights_meta_str(w, "general.architecture");
        src.gguf = 1;
        src.gguf_arch = ga ? ga : "";
    } else {
        if ((s = read_config(dir, &cfg, &cfg_dir)) != NMZ_OK) goto done;
        src.cfg = cfg;
        src.dir = cfg_dir;
    }
    for (i = 0; i < N_ARCHS && !arch; i++)
        if (k_archs[i].probe(&src)) arch = &k_archs[i];
    if (!arch) {
        nmz__sb known = {0};
        char *abs = nmz__abspath_dup(weights);
        for (i = 0; i < N_ARCHS; i++) nmz__sb_add(&known, "%s%s (%s)", i ? "; " : "", k_archs[i].name, k_archs[i].needs);
        s = known.oom ? nmz__fail(NMZ_ERR_NOMEM, "out of memory")
                      : nmz__fail(NMZ_ERR_UNSUPPORTED, "%s: its tensors are not a structure NeuroMZ builds; it builds %s",
                                  abs ? abs : weights, nmz__sb_str(&known));
        nmz__sb_free(&known);
        free(abs);
        goto done;
    }
    say(print, user, "format: ", fmt->name, "");
    say(print, user, "structure: ", arch->name, " (from its tensors)");
    s = arch->build(out, &src, print, user);
    if (s == NMZ_OK && w->dequantised[0]) say(print, user, "weights dequantised to float32 from ", w->dequantised, "");
    if (report) {
        report->format = fmt->name;
        report->architecture = arch->name;
        snprintf(report->dequantised, sizeof report->dequantised, "%s", s == NMZ_OK ? w->dequantised : "");
    }
done:
    free(cfg);
    free(cfg_dir);
    free(dir);
    free(weights);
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
