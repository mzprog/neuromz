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
 * external data file it names (beside the model; at most 3 such files).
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

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct preader {
    FILE *f;
    int64_t pos;
    int err;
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
    int64_t n = (int64_t)varint(p);
    return p->pos + n;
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
    case 2: {
        uint64_t n = varint(p);
        skip_to(p, p->pos + (int64_t)n);
        break;
    }
    case 5: skip_to(p, p->pos + 4); break;
    default: p->err = 1;
    }
}

typedef struct tinfo {
    char name[256];
    int64_t dims[8];
    int rank, dtype, external, packed_floats;
    int64_t data, nbytes;            /* raw_data or float_data in this file */
    char location[512];              /* external */
    int64_t ext_offset, ext_length;
} tinfo;

/* the key/value of an external_data entry */
static void ext_entry(preader *p, int64_t end, tinfo *t) {
    char key[64] = "", val[512] = "";
    while (!p->err && p->pos < end) {
        uint64_t k = varint(p);
        int field = (int)(k >> 3), wt = (int)(k & 7);
        if (wt == 2 && (field == 1 || field == 2)) {
            uint64_t n = varint(p);
            char *dst = field == 1 ? key : val;
            size_t cap = field == 1 ? sizeof key : sizeof val;
            if (n >= cap) {
                skip_to(p, p->pos + (int64_t)n);
                continue;
            }
            rd(p, dst, (size_t)n);
            dst[n] = '\0';
        } else {
            skip_field(p, wt);
        }
    }
    if (!strcmp(key, "location")) snprintf(t->location, sizeof t->location, "%s", val);
    else if (!strcmp(key, "offset")) t->ext_offset = strtoll(val, NULL, 10);
    else if (!strcmp(key, "length")) t->ext_length = strtoll(val, NULL, 10);
}

static void tensor(preader *p, int64_t end, tinfo *t) {
    memset(t, 0, sizeof *t);
    t->ext_length = -1;
    while (!p->err && p->pos < end) {
        uint64_t k = varint(p);
        int field = (int)(k >> 3), wt = (int)(k & 7);
        if (field == 1 && wt == 0) { /* dims, one by one */
            if (t->rank < 8) t->dims[t->rank] = (int64_t)varint(p);
            else varint(p);
            t->rank++;
        } else if (field == 1 && wt == 2) { /* dims, packed */
            int64_t e2 = end_of(p);
            while (!p->err && p->pos < e2) {
                uint64_t d = varint(p);
                if (t->rank < 8) t->dims[t->rank] = (int64_t)d;
                t->rank++;
            }
        } else if (field == 2 && wt == 0) {
            t->dtype = (int)varint(p);
        } else if (field == 8 && wt == 2) {
            uint64_t n = varint(p);
            if (n < sizeof t->name) {
                rd(p, t->name, (size_t)n);
                t->name[n] = '\0';
            } else {
                skip_to(p, p->pos + (int64_t)n);
                t->name[0] = '\0';
            }
        } else if ((field == 9 || field == 4) && wt == 2) { /* raw_data, or packed float_data */
            uint64_t n = varint(p);
            t->data = p->pos;
            t->nbytes = (int64_t)n;
            t->packed_floats = field == 4;
            skip_to(p, p->pos + (int64_t)n);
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

/* the index of the external file name in files[] (opened beside the model); -1: a name outside the model's folder,
 * -2: more data files than there is room for, -3: it cannot be opened (*path: where it was looked for) */
static int ext_file(nmz__weights *w, const char *dir, const char *loc, char names[W_MAX_FILES][512], char *path,
                    size_t pn) {
    int i;
    snprintf(path, pn, "%.600s/%.500s", dir, loc);
    if (strstr(loc, "..") || loc[0] == '/' || loc[0] == '\\' || strchr(loc, ':')) return -1; /* beside the model only */
    for (i = 1; i < W_MAX_FILES; i++)
        if (w->files[i] && !strcmp(names[i], loc)) return i;
    for (i = 1; i < W_MAX_FILES; i++)
        if (!w->files[i]) {
            if (!(w->files[i] = nmz__fopen(path, "rb"))) return -3;
            snprintf(names[i], sizeof names[i], "%s", loc);
            return i;
        }
    return -2;
}

/* a MatMul node's name and its second input */
typedef struct mmnode {
    char name[256], weight[256];
} mmnode;

/* NodeProto: 1 input (repeated), 3 name, 4 op_type; a MatMul's name and second input into *m (1 = a MatMul) */
static int node(preader *p, int64_t end, mmnode *m) {
    char op[32] = "";
    int n_in = 0;
    m->name[0] = m->weight[0] = '\0';
    while (!p->err && p->pos < end) {
        uint64_t k = varint(p);
        int field = (int)(k >> 3), wt = (int)(k & 7);
        if (wt == 2 && (field == 1 || field == 3 || field == 4)) {
            uint64_t n = varint(p);
            char *dst = field == 3 ? m->name : field == 4 ? op : (n_in++ == 1 ? m->weight : NULL);
            size_t cap = field == 4 ? sizeof op : sizeof m->name;
            if (!dst || n >= cap) {
                skip_to(p, p->pos + (int64_t)n);
                continue;
            }
            rd(p, dst, (size_t)n);
            dst[n] = '\0';
        } else {
            skip_field(p, wt);
        }
    }
    return !strcmp(op, "MatMul") && m->weight[0] && m->name[0];
}

nmz_status nmz__onnx_open(nmz__weights *w, const char *path) {
    char abs[1200], dir[1100], names[W_MAX_FILES][512];
    mmnode *mm = NULL;
    int n_mm = 0, cap_mm = 0;
    preader p;
    int64_t size, graph_end = -1;
    FILE *f = nmz__fopen(path, "rb");
    const char *slash;
    nmz__abspath(path, abs, sizeof abs);
    if (!f) return nmz__fail(NMZ_ERR_IO, "cannot open %s", abs);
    w->files[0] = f;
    memset(names, 0, sizeof names);
    slash = strrchr(path, '/');
    if (strrchr(path, '\\') && (!slash || strrchr(path, '\\') > slash)) slash = strrchr(path, '\\');
    if (slash) snprintf(dir, sizeof dir, "%.*s", (int)(slash - path), path);
    else snprintf(dir, sizeof dir, ".");
    if (nmz__fseek64(f, 0, SEEK_END) != 0 || (size = nmz__ftell64(f)) <= 0 || nmz__fseek64(f, 0, SEEK_SET) != 0)
        return nmz__fail(NMZ_ERR_IO, "cannot read %s", abs);
    p.f = f;
    p.pos = 0;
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
                    int cap = cap_mm ? cap_mm * 2 : 64;
                    mmnode *t2 = realloc(mm, (size_t)cap * sizeof *t2);
                    if (!t2) {
                        free(mm);
                        return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
                    }
                    mm = t2;
                    cap_mm = cap;
                }
                mm[n_mm++] = mn;
            }
            skip_to(&p, end);
        } else if (field == 5 && wt == 2) {
            int64_t end = end_of(&p), count = 1, es;
            tinfo t;
            nmz__wtensor *wt2;
            int d, wtype;
            tensor(&p, end, &t);
            if (p.err) break;
            skip_to(&p, end);
            if (!t.name[0]) continue;
            if (!(wt2 = nmz__weights_add(w, t.name, strlen(t.name)))) {
                free(mm);
                return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
            }
            wt2->rank = t.rank > 8 ? 8 : t.rank;
            for (d = 0; d < wt2->rank; d++) {
                wt2->shape[d] = t.dims[d];
                count *= t.dims[d];
            }
            snprintf(wt2->dtype_name, sizeof wt2->dtype_name, "%s", dtype_name(t.dtype, &wtype, &es));
            wt2->dtype = wtype;
            if (t.packed_floats && t.dtype != 1) wt2->dtype = W_OTHER; /* float_data holds FLOAT only */
            if (t.external) { /* its values in a data file beside the model (an export of 2 GB or more) */
                char ep[1200], eabs[1200];
                int fi = t.location[0] ? ext_file(w, dir, t.location, names, ep, sizeof ep) : -1;
                if (fi < 0) {
                    free(mm);
                    if (!t.location[0])
                        return nmz__fail(NMZ_ERR_FORMAT, "%s: tensor '%s' is in an external data file it does not name",
                                         abs, t.name);
                    if (fi == -1)
                        return nmz__fail(NMZ_ERR_FORMAT, "%s: tensor '%s' is in '%s', outside the model's folder: only "
                                                         "data files beside the model are read", abs, t.name, t.location);
                    if (fi == -2)
                        return nmz__fail(NMZ_ERR_UNSUPPORTED, "%s: the weights are in more than %d data files", abs,
                                         W_MAX_FILES - 1);
                    return nmz__fail(NMZ_ERR_IO, "%s: tensor '%s' is in the data file %s, which cannot be opened (an ONNX "
                                                 "model's data file stays beside it, under the name the model gives)",
                                     abs, t.name, nmz__abspath(ep, eabs, sizeof eabs));
                }
                wt2->file = fi;
                wt2->offset = t.ext_offset;
                wt2->nbytes = t.ext_length >= 0 ? t.ext_length : count * es;
            } else {
                wt2->offset = t.data;
                wt2->nbytes = t.nbytes;
            }
            if (es && wt2->nbytes != count * es) wt2->nbytes = -1; /* not count values: refused when read */
        } else {
            skip_field(&p, wt);
        }
    }
    if (p.err) {
        free(mm);
        return nmz__fail(NMZ_ERR_FORMAT, "%s: a corrupt ONNX graph (at byte %lld of %lld)", abs, (long long)p.pos, (long long)graph_end);
    }
    { /* folded Linear weights answer to their module's name too */
        int k, n0 = w->n;
        for (k = 0; k < n_mm; k++) {
            char alias[300];
            const char *nm = mm[k].name + (mm[k].name[0] == '/');
            size_t L = strlen(nm), j;
            int src = -1, q;
            if (L < 8 || strcmp(nm + L - 7, "/MatMul") || L - 7 + 8 >= sizeof alias) continue;
            memcpy(alias, nm, L - 7);
            strcpy(alias + L - 7, ".weight");
            for (j = 0; alias[j]; j++)
                if (alias[j] == '/') alias[j] = '.';
            for (q = 0; q < n0 && src < 0; q++)
                if (!strcmp(w->t[q].name, mm[k].weight)) src = q;
            if (src < 0 || w->t[src].rank != 2 || nmz__weights_find(w, alias) >= 0) continue;
            {
                nmz__wtensor *a = nmz__weights_add(w, alias, strlen(alias)), *s2;
                if (!a) {
                    free(mm);
                    return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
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
    free(mm);
    if (!w->n) return nmz__fail(NMZ_ERR_FORMAT, "%s: its graph has no initializers (no weights)", abs);
    return NMZ_OK;
}
