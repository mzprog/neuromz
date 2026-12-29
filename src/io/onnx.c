/* onnx.c — an ONNX model's weights for the import registry:
 * the initializers of its graph, read without the graph's operators
 * (the architecture comes from config.json beside the file, as for the
 * other formats). ONNX is protocol buffers:
 *
 *   ModelProto   field 7: graph (GraphProto)
 *   GraphProto   field 5: initializer (TensorProto), repeated
 *   TensorProto  1 dims (int64, repeated), 2 data_type, 8 name,
 *                9 raw_data (bytes), 4 float_data (packed floats),
 *                13 external_data (key/value: location, offset, length),
 *                14 data_location (1 = external)
 *
 * The file is walked with seeks, never read whole: a tensor's values are
 * where its raw_data (or packed float_data) is, in this file or in the
 * external data file it names (beside the model; any number of them, each
 * opened while a tensor of it is read).
 * Types: FLOAT (1), FLOAT16 (10), BFLOAT16 (16), DOUBLE (11); other types
 * are listed and refused when read.
 *
 * An exporter (torch.onnx with constant folding: Hugging Face's ONNX
 * exports) turns a Linear weight into a transposed constant with no name of
 * its own ("onnx::MatMul_8847", [in, out]) used by a node named after the
 * module ("/model/layers.0/self_attn/q_proj/MatMul"). The graph's nodes are
 * read for that alone: such a constant also answers to the module's weight
 * name ("model.layers.0.self_attn.q_proj.weight"), as [out, in], when no
 * initializer has that name already. */
#include "weights.h"

#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct preader {
    FILE *f;
    int64_t pos, size;
    int err; /* 1 corrupt, 2 out of memory */
} preader;

static int rd(preader *p, void *buf, size_t n) {
    if (p->err || fread(buf, 1, n, p->f) != n) return p->err = 1, 0;
    p->pos += (int64_t)n;
    return 1;
}

static uint64_t varint(preader *p) {
    uint64_t v = 0;
    int shift = 0;
    unsigned char b;
    do {
        if (!rd(p, &b, 1) || shift > 63) return p->err = 1, 0;
        v |= (uint64_t)(b & 0x7F) << shift;
        shift += 7;
    } while (b & 0x80);
    return v;
}

/* the end of a length-delimited field: its length read first (p->pos + varint(p) would read pos before the call) */
static int64_t end_of(preader *p) {
    uint64_t n = varint(p);
    if (n > (uint64_t)(INT64_MAX - p->pos)) return p->err = 1, p->pos;
    return p->pos + (int64_t)n;
}

static int skip_to(preader *p, int64_t at) {
    if (p->err || nmz__fseek64(p->f, at, SEEK_SET) != 0) return p->err = 1, 0;
    p->pos = at;
    return 1;
}

/* skip a field of wire type wt */
static void skip_field(preader *p, int wt) {
    switch (wt) {
    case 0: varint(p); break;
    case 1: skip_to(p, p->pos + 8); break;
    case 2: skip_to(p, end_of(p)); break;
    case 5: skip_to(p, p->pos + 4); break;
    default: p->err = 1;
    }
}

typedef struct tinfo {
    char *name;
    int64_t dims[W_RANK]; /* the first W_RANK of rank */
    int rank, dtype, external, packed_floats;
    int64_t count;                   /* its values (-1: more than a file holds) */
    int64_t data, nbytes;            /* raw_data or float_data in this file */
    char *location;                  /* external */
    int64_t ext_offset, ext_length;
} tinfo;

/* a length-delimited text of n bytes, malloc'd (NULL with p->err set: cut off (1) or no memory (2)) */
static char *rd_str(preader *p, uint64_t n) {
    char *s;
    if (p->err) return NULL;
    if (p->pos > p->size || n > (uint64_t)(p->size - p->pos) || n >= SIZE_MAX) return p->err = 1, NULL; /* past the end */
    if (!(s = malloc((size_t)n + 1))) return p->err = 2, NULL;
    if (!rd(p, s, (size_t)n)) {
        free(s);
        return NULL;
    }
    s[n] = '\0';
    return s;
}

/* a dimension of the tensor (its count kept: -1 once past what a file holds) */
static void add_dim(tinfo *t, uint64_t d) {
    if (t->rank < W_RANK) t->dims[t->rank] = (int64_t)d;
    if (t->rank < INT_MAX) t->rank++;
    if (t->count >= 0) {
        if (d > (uint64_t)INT64_MAX || (d && (uint64_t)t->count > (uint64_t)INT64_MAX / 8 / d)) t->count = -1;
        else t->count *= (int64_t)d;
    }
}

/* the key/value of an external_data entry */
static void ext_entry(preader *p, int64_t end, tinfo *t) {
    char *key = NULL, *val = NULL;
    while (!p->err && p->pos < end) {
        uint64_t k = varint(p);
        int field = (int)(k >> 3), wt = (int)(k & 7);
        if (wt == 2 && (field == 1 || field == 2)) {
            char **dst = field == 1 ? &key : &val;
            free(*dst);
            *dst = rd_str(p, varint(p));
        } else {
            skip_field(p, wt);
        }
    }
    if (key && val) {
        if (!strcmp(key, "location")) {
            free(t->location);
            t->location = val;
            val = NULL;
        } else if (!strcmp(key, "offset")) {
            t->ext_offset = strtoll(val, NULL, 10);
        } else if (!strcmp(key, "length")) {
            t->ext_length = strtoll(val, NULL, 10);
        }
    }
    free(key);
    free(val);
}

static void tinfo_free(tinfo *t) {
    free(t->name);
    free(t->location);
    t->name = t->location = NULL;
}

static void tensor(preader *p, int64_t end, tinfo *t) {
    memset(t, 0, sizeof *t);
    t->ext_length = -1;
    t->count = 1;
    while (!p->err && p->pos < end) {
        uint64_t k = varint(p);
        int field = (int)(k >> 3), wt = (int)(k & 7);
        if (field == 1 && wt == 0) { /* dims, one by one */
            add_dim(t, varint(p));
        } else if (field == 1 && wt == 2) { /* dims, packed */
            int64_t e2 = end_of(p);
            while (!p->err && p->pos < e2) add_dim(t, varint(p));
        } else if (field == 2 && wt == 0) {
            t->dtype = (int)varint(p);
        } else if (field == 8 && wt == 2) {
            free(t->name);
            t->name = rd_str(p, varint(p));
        } else if ((field == 9 || field == 4) && wt == 2) { /* raw_data, or packed float_data */
            int64_t e2 = end_of(p);
            t->data = p->pos;
            t->nbytes = e2 - p->pos;
            t->packed_floats = field == 4;
            skip_to(p, e2);
        } else if (field == 13 && wt == 2) {
            int64_t e2 = end_of(p);
            ext_entry(p, e2, t);
            skip_to(p, e2);
        } else if (field == 14 && wt == 0) {
            t->external = varint(p) == 1;
        } else {
            skip_field(p, wt);
        }
    }
}

static const char *dtype_name(int t, int *w, int64_t *es) {
    switch (t) {
    case 1: *w = W_F32, *es = 4; return "FLOAT";
    case 10: *w = W_F16, *es = 2; return "FLOAT16";
    case 16: *w = W_BF16, *es = 2; return "BFLOAT16";
    case 11: *w = W_F64, *es = 8; return "DOUBLE";
    case 2: *w = W_OTHER, *es = 0; return "UINT8";
    case 3: *w = W_OTHER, *es = 0; return "INT8";
    case 6: *w = W_OTHER, *es = 0; return "INT32";
    case 7: *w = W_OTHER, *es = 0; return "INT64";
    case 9: *w = W_OTHER, *es = 0; return "BOOL";
    default: *w = W_OTHER, *es = 0; return "another ONNX type";
    }
}

/* the index of the external file name among w's data files (beside the model, found there now); -1: a name outside
 * the model's folder, -2: out of memory, -3: it cannot be opened (*path: where it was looked for, malloc'd) */
static int ext_file(nmz__weights *w, const char *dir, const char *loc, char **path) {
    int i;
    FILE *f;
    if (!(*path = nmz__aprintf("%s/%s", dir, loc))) return -2;
    if (strstr(loc, "..") || loc[0] == '/' || loc[0] == '\\' || strchr(loc, ':')) return -1; /* beside the model only */
    for (i = 1; i < w->n_files; i++)
        if (!strcmp(w->file_names[i], loc)) return i;
    if (!(f = nmz__fopen(*path, "rb"))) return -3;
    fclose(f);
    return nmz__weights_add_file(w, loc, *path) < 0 ? -2 : w->n_files - 1;
}

/* a MatMul node's name and its second input (malloc'd) */
typedef struct mmnode {
    char *name, *weight;
} mmnode;

/* NodeProto: 1 input (repeated), 3 name, 4 op_type; a MatMul's name and second input into *m (1 = a MatMul; 0: not
 * one, m freed) */
static int node(preader *p, int64_t end, mmnode *m) {
    char *op = NULL;
    int n_in = 0, is;
    m->name = m->weight = NULL;
    while (!p->err && p->pos < end) {
        uint64_t k = varint(p);
        int field = (int)(k >> 3), wt = (int)(k & 7);
        if (wt == 2 && (field == 1 || field == 3 || field == 4)) {
            char **dst = field == 3 ? &m->name : field == 4 ? &op : (n_in++ == 1 ? &m->weight : NULL);
            if (!dst) {
                skip_to(p, end_of(p));
                continue;
            }
            free(*dst);
            *dst = rd_str(p, varint(p));
        } else {
            skip_field(p, wt);
        }
    }
    is = !p->err && op && !strcmp(op, "MatMul") && m->weight && m->weight[0] && m->name && m->name[0];
    free(op);
    if (!is) {
        free(m->name);
        free(m->weight);
        m->name = m->weight = NULL;
    }
    return is;
}

static void mm_free(mmnode *mm, int n) {
    int k;
    for (k = 0; k < n; k++) {
        free(mm[k].name);
        free(mm[k].weight);
    }
    free(mm);
}

static nmz_status onnx_read(nmz__weights *w, const char *path, const char *abs, const char *dir) {
    mmnode *mm = NULL;
    int n_mm = 0, cap_mm = 0;
    preader p;
    int64_t size, graph_end = -1;
    nmz_status s = NMZ_OK;
    FILE *f = nmz__fopen(path, "rb");
    if (!f) return nmz__fail(NMZ_ERR_IO, "cannot open %s", abs);
    w->file = f;
    if (nmz__fseek64(f, 0, SEEK_END) != 0 || (size = nmz__ftell64(f)) <= 0 || nmz__fseek64(f, 0, SEEK_SET) != 0)
        return nmz__fail(NMZ_ERR_IO, "cannot read %s", abs);
    p.f = f;
    p.pos = 0;
    p.size = size;
    p.err = 0;
    while (!p.err && p.pos < size) { /* ModelProto: find the graph */
        uint64_t k = varint(&p);
        int field = (int)(k >> 3), wt = (int)(k & 7);
        if (field == 7 && wt == 2) {
            graph_end = end_of(&p);
            break;
        }
        skip_field(&p, wt);
    }
    if (p.err || graph_end < 0 || graph_end > size) return nmz__fail(NMZ_ERR_FORMAT, "%s: not an ONNX model (no graph)", abs);
    while (!p.err && p.pos < graph_end) { /* GraphProto: its initializers (and its MatMul nodes) */
        uint64_t k = varint(&p);
        int field = (int)(k >> 3), wt = (int)(k & 7);
        if (field == 1 && wt == 2) {
            int64_t end = end_of(&p);
            mmnode mn;
            if (node(&p, end, &mn)) {
                if (n_mm == cap_mm) {
                    int cap = cap_mm ? (cap_mm > INT_MAX / 2 ? INT_MAX : cap_mm * 2) : 64;
                    mmnode *t2 = cap > cap_mm ? realloc(mm, (size_t)cap * sizeof *t2) : NULL;
                    if (!t2) {
                        free(mn.name);
                        free(mn.weight);
                        s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
                        goto done;
                    }
                    mm = t2;
                    cap_mm = cap;
                }
                mm[n_mm++] = mn;
            }
            skip_to(&p, end);
        } else if (field == 5 && wt == 2) {
            int64_t end = end_of(&p), es;
            tinfo t;
            nmz__wtensor *wt2;
            int d, wtype;
            tensor(&p, end, &t);
            if (p.err) {
                tinfo_free(&t);
                break;
            }
            skip_to(&p, end);
            if (!t.name || !t.name[0]) {
                tinfo_free(&t);
                continue;
            }
            if (!(wt2 = nmz__weights_add(w, t.name, strlen(t.name)))) {
                tinfo_free(&t);
                s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
                goto done;
            }
            wt2->rank = t.rank;
            for (d = 0; d < t.rank && d < W_RANK; d++) wt2->shape[d] = t.dims[d];
            wt2->dtype_name = dtype_name(t.dtype, &wtype, &es);
            wt2->dtype = wtype;
            if (t.packed_floats && t.dtype != 1) wt2->dtype = W_OTHER; /* float_data holds FLOAT only */
            if (t.count < 0) {
                s = nmz__fail(NMZ_ERR_FORMAT, "%s: tensor '%s' has more values than a file holds", abs, t.name);
                tinfo_free(&t);
                goto done;
            }
            if (t.external) { /* its values in a data file beside the model (an export of 2 GB or more) */
                char *ep = NULL;
                int fi = t.location && t.location[0] ? ext_file(w, dir, t.location, &ep) : -1;
                if (fi < 0) {
                    if (!t.location || !t.location[0])
                        s = nmz__fail(NMZ_ERR_FORMAT, "%s: tensor '%s' is in an external data file it does not name", abs,
                                      t.name);
                    else if (fi == -1)
                        s = nmz__fail(NMZ_ERR_FORMAT, "%s: tensor '%s' is in '%s', outside the model's folder: only "
                                                      "data files beside the model are read", abs, t.name, t.location);
                    else if (fi == -2)
                        s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
                    else {
                        char *eabs = nmz__abspath_dup(ep);
                        s = nmz__fail(NMZ_ERR_IO, "%s: tensor '%s' is in the data file %s, which cannot be opened (an ONNX "
                                                  "model's data file stays beside it, under the name the model gives)",
                                      abs, t.name, eabs ? eabs : ep);
                        free(eabs);
                    }
                    free(ep);
                    tinfo_free(&t);
                    goto done;
                }
                free(ep);
                wt2->file = fi;
                wt2->offset = t.ext_offset;
                wt2->nbytes = t.ext_length >= 0 ? t.ext_length : t.count * es;
            } else {
                wt2->offset = t.data;
                wt2->nbytes = t.nbytes;
            }
            if (es && wt2->nbytes != t.count * es) wt2->nbytes = -1; /* not count values: refused when read */
            tinfo_free(&t);
        } else {
            skip_field(&p, wt);
        }
    }
    if (p.err) {
        s = p.err == 2 ? nmz__fail(NMZ_ERR_NOMEM, "out of memory")
                       : nmz__fail(NMZ_ERR_FORMAT, "%s: a corrupt ONNX graph (at byte %lld of %lld)", abs, (long long)p.pos,
                                   (long long)graph_end);
        goto done;
    }
    { /* folded Linear weights answer to their module's name too */
        int k, n0 = w->n;
        for (k = 0; k < n_mm; k++) {
            const char *nm = mm[k].name + (mm[k].name[0] == '/');
            size_t L = strlen(nm), j;
            char *alias;
            int src = -1, q;
            if (L < 8 || strcmp(nm + L - 7, "/MatMul")) continue;
            if (!(alias = malloc(L + 1))) { /* L - 7 + ".weight" + its end */
                s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
                goto done;
            }
            memcpy(alias, nm, L - 7);
            strcpy(alias + L - 7, ".weight");
            for (j = 0; alias[j]; j++)
                if (alias[j] == '/') alias[j] = '.';
            for (q = 0; q < n0 && src < 0; q++)
                if (!strcmp(w->t[q].name, mm[k].weight)) src = q;
            if (src < 0 || w->t[src].rank != 2 || nmz__weights_find(w, alias) >= 0) {
                free(alias);
                continue;
            }
            {
                nmz__wtensor *a = nmz__weights_add(w, alias, strlen(alias)), *s2;
                free(alias);
                if (!a) {
                    s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
                    goto done;
                }
                s2 = &w->t[src]; /* after the add: the table may have moved */
                {
                    char *keep = a->name;
                    *a = *s2;
                    a->name = keep;
                }
                a->shape[0] = s2->shape[1];
                a->shape[1] = s2->shape[0];
                a->transposed = 1;
            }
        }
    }
    if (!w->n) s = nmz__fail(NMZ_ERR_FORMAT, "%s: its graph has no initializers (no weights)", abs);
done:
    mm_free(mm, n_mm);
    return s;
}

nmz_status nmz__onnx_open(nmz__weights *w, const char *path) {
    char *abs = nmz__abspath_dup(path), *dir;
    const char *slash = strrchr(path, '/'), *bs = strrchr(path, '\\');
    nmz_status s;
    if (bs && (!slash || bs > slash)) slash = bs;
    if (!slash) {
        dir = nmz__strdup(".");
    } else if ((dir = malloc((size_t)(slash - path) + 1)) != NULL) {
        memcpy(dir, path, (size_t)(slash - path));
        dir[slash - path] = '\0';
    }
    s = dir ? onnx_read(w, path, abs ? abs : path, dir) : nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    free(dir);
    free(abs);
    return s;
}
