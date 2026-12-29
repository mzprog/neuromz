/* weights.h — the import registry's one reader of weights files (weights.c):
 * safetensors, GGUF, PyTorch .bin, ONNX initializers.
 * Private to the library. */
#ifndef NMZ_WEIGHTS_H
#define NMZ_WEIGHTS_H

#include "internal.h"

#include <stdio.h>

enum { W_F32, W_F16, W_BF16, W_F64, W_OTHER, W_QUANT }; /* W_QUANT: a GGUF block type read through dequant.c */
enum { META_NUM, META_STR, META_STRS, META_NUMS };
/* the dimensions a tensor's shape is given with (nmz__weights_info, like nmz_safetensors_info): more than any
 * NeuroMZ parameter has (NMZ_MAX_RANK); a tensor of more is read, and refused by its name when it is used */
#define W_RANK 8

typedef struct nmz__wtensor {
    char *name;
    int rank;
    int64_t shape[W_RANK]; /* outermost first (the first W_RANK of rank) */
    int dtype;           /* W_* */
    const char *dtype_name; /* as the file names it (F16, Q4_K, BF16 ...): the readers' static names */
    int quantised;       /* a GGUF block type */
    uint32_t ggml;       /* W_QUANT: its ggml type */
    int transposed;      /* ONNX: stored [in, out] (a folded MatMul constant), given as [out, in] */
    int file;            /* which of files[] holds it */
    int64_t offset;      /* where its first value is in that file (or in blob) */
    int64_t nbytes;
} nmz__wtensor;

typedef struct nmz__meta {
    char *key;
    int kind;            /* META_* */
    double num;
    char *str;
    char **items;        /* META_STRS */
    double *nums;        /* META_NUMS */
    size_t n_items;
} nmz__meta;

typedef struct nmz__weights {
    const char *format;
    nmz_safetensors *st; /* safetensors: its own reader; the table below is empty */
    nmz__wtensor *t;
    int n, cap;
    nmz__meta *meta;     /* GGUF's metadata */
    int n_meta, cap_meta;
    FILE *file;          /* the weights file (tensors of file 0) */
    char **file_names;   /* [1, n_files): the data files beside the weights, by the names the file gives (ONNX
                          * external data); [0] is NULL */
    char **file_paths;   /* their paths: each is opened while a tensor of it is read */
    int n_files, cap_files;
    unsigned char *blob; /* the whole file, when a reader keeps it in memory */
    size_t blob_n;
    /* GGUF: the quantised types its tensors are read from ("Q4_K, Q6_K"), "" if none. Not a cap: the 14 types
     * dequant.c reads, all of them, are 86 bytes with their separators (nmz_import_report's array is the same) */
    char dequantised[96];
} nmz__weights;

nmz_status nmz__weights_open(nmz__weights **out, const char *path, const char *format);
void nmz__weights_close(nmz__weights *w);
int nmz__weights_count(const nmz__weights *w);
const char *nmz__weights_name(const nmz__weights *w, int i);
int nmz__weights_find(const nmz__weights *w, const char *name);
nmz_status nmz__weights_info(const nmz__weights *w, int i, int *rank, int64_t shape[W_RANK], const char **dtype);
nmz_status nmz__weights_read_f32(const nmz__weights *w, int i, float *out, size_t count);
/* GGUF metadata: a number, a string, an array of strings or of numbers (count, -1 when absent) */
int nmz__weights_meta_num(const nmz__weights *w, const char *key, double *v);
const char *nmz__weights_meta_str(const nmz__weights *w, const char *key);
int64_t nmz__weights_meta_strs(const nmz__weights *w, const char *key, char *const **items);
int64_t nmz__weights_meta_nums(const nmz__weights *w, const char *key, const double **nums);

/* what an architecture of the import registry builds from (import.c) */
typedef struct nmz__import_src {
    const char *dir, *weights, *format;
    const nmz__weights *w;
    const char *cfg;    /* config.json's text; NULL for GGUF (its metadata says) */
    int gguf;
    const char *gguf_arch; /* GGUF's general.architecture: the prefix of its settings ("" when none) */
} nmz__import_src;
/* config.json (import.c): where the value of "key" starts (NULL: no such key); a number; a string, malloc'd into
 * *out as it is written (1, 0 when absent or not a string, -1 out of memory); a number as an int of at least lo
 * (0: not one), and as a size (int64_t) of at least lo */
const char *nmz__json_value(const char *js, const char *key);
int nmz__json_number(const char *js, const char *key, double *v);
int nmz__json_string(const char *js, const char *key, char **out);
int nmz__json_int(double v, int lo, int *out);
int nmz__json_size(double v, int64_t lo, int64_t *out);
void nmz__import_digits(const char *dir, nmz_bpe *b, nmz_line_fn print, void *user); /* import.c */
int nmz__probe_gpt2(const nmz__import_src *src);  /* the weights hold its tensors */
int nmz__probe_llama(const nmz__import_src *src);
nmz_status nmz__import_gpt2_src(nmz_net **out, const nmz__import_src *src, nmz_line_fn print, void *user); /* gpt2.c */
nmz_status nmz__import_llama(nmz_net **out, const nmz__import_src *src, nmz_line_fn print, void *user);    /* llama.c */

/* for the readers */
nmz__wtensor *nmz__weights_add(nmz__weights *w, const char *name, size_t name_len);
/* a data file beside the weights (its name as the weights give it, its path): its index (>= 1), -1 out of memory */
int nmz__weights_add_file(nmz__weights *w, const char *name, const char *path);
nmz_status nmz__torch_open(nmz__weights *w, const char *path); /* pytorch_zip.c */
nmz_status nmz__onnx_open(nmz__weights *w, const char *path);  /* onnx.c */
/* dequant.c: a ggml block type's values and bytes per block (0 = not read); n_blocks of it */
int nmz__ggml_block(uint32_t type, int *elems, int *bytes);
void nmz__dequant(uint32_t type, const unsigned char *src, float *dst, size_t n_blocks);

#endif
