/* pytorch_zip.c — PyTorch's .bin / .pt (torch.save since PyTorch 1.6) for the
 * import registry: a zip archive whose data.pkl is a
 * pickle of the state dict and whose data/<key> entries are the tensors'
 * storages, stored uncompressed.
 *
 * A pickle is a program for Python's pickle machine: unpickling it may call
 * any function it names. This reader runs no code. It is a stack machine of
 * its own that knows the opcodes a state dict uses and builds only dicts,
 * lists, tuples, strings, numbers and tensor records; the only callables it
 * accepts are the ones a state dict names, and it does not call them:
 *
 *   collections.OrderedDict()             an empty dict
 *   torch._utils._rebuild_tensor_v2(...)  a tensor record (storage, offset,
 *                                         shape, stride)
 *   torch._utils._rebuild_parameter(...)  the tensor inside
 *   torch.FloatStorage, HalfStorage, BFloat16Storage, DoubleStorage, ...
 *                                         a storage's element type (in the
 *                                         persistent id of a storage)
 *
 * Any other global is refused by name, before anything is built from it.
 * A tensor must be contiguous; its values are read from its storage's entry
 * at their offset, like a safetensors tensor. */
#include "weights.h"

#include <limits.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---------------------------------------------------------------- zip */

typedef struct zentry {
    char *name;
    int64_t data; /* the offset of its bytes in the file */
    int64_t size;
    int method;
} zentry;

static uint32_t le32(const unsigned char *p) { return (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24; }
static uint16_t le16(const unsigned char *p) { return (uint16_t)(p[0] | p[1] << 8); }
static uint64_t le64(const unsigned char *p) { return (uint64_t)le32(p) | (uint64_t)le32(p + 4) << 32; }

/* tail: the end of central directory record (22 bytes) and its longest comment (65535): the zip format's, kept */
static int zip_entries(FILE *f, zentry **out, int *n_out, char *why, size_t wn) {
    unsigned char tail[65557], *eocd = NULL, h[64], *ex = NULL;
    int64_t size, start, cd_off, cd_size;
    int64_t i, n;
    size_t got;
    zentry *e = NULL;
    int k = 0;
    if (nmz__fseek64(f, 0, SEEK_END) != 0 || (size = nmz__ftell64(f)) < 22) return snprintf(why, wn, "not a zip archive"), -1;
    start = size > (int64_t)sizeof tail ? size - (int64_t)sizeof tail : 0;
    if (nmz__fseek64(f, start, SEEK_SET) != 0) return snprintf(why, wn, "cannot read it"), -1;
    got = fread(tail, 1, (size_t)(size - start), f);
    for (i = (int64_t)got - 22; i >= 0 && !eocd; i--)
        if (le32(tail + i) == 0x06054b50u) eocd = tail + i;
    if (!eocd) return snprintf(why, wn, "not a zip archive (no end of central directory)"), -1;
    n = le16(eocd + 10);
    cd_size = le32(eocd + 12);
    cd_off = le32(eocd + 16);
    if (n == 0xFFFF || cd_off == 0xFFFFFFFF || cd_size == 0xFFFFFFFF) { /* zip64: the locator just before */
        const unsigned char *loc = eocd - 20;
        int64_t z64;
        if (loc < tail || le32(loc) != 0x07064b50u) return snprintf(why, wn, "a zip64 archive without its locator"), -1;
        z64 = (int64_t)le64(loc + 8);
        if (nmz__fseek64(f, z64, SEEK_SET) != 0 || fread(h, 1, 56, f) != 56 || le32(h) != 0x06064b50u)
            return snprintf(why, wn, "a corrupt zip64 directory"), -1;
        n = (int64_t)le64(h + 32);
        cd_size = (int64_t)le64(h + 40);
        cd_off = (int64_t)le64(h + 48);
    }
    /* each entry of the directory takes at least 46 bytes of it: more entries than that are corrupt */
    if (n < 1 || cd_off < 0 || cd_size < 0 || cd_off > size || cd_size > size - cd_off || n > cd_size / 46)
        return snprintf(why, wn, "a corrupt zip directory"), -1;
    if (n > INT_MAX) return snprintf(why, wn, "more entries than NeuroMZ counts (an int)"), -1;
    if (!(e = calloc((size_t)n, sizeof *e)) || !(ex = malloc(65535))) { /* an extra field's longest (its u16 length) */
        free(e);
        return snprintf(why, wn, "out of memory"), -2;
    }
    if (nmz__fseek64(f, cd_off, SEEK_SET) != 0) goto bad;
    for (i = 0; i < n; i++) {
        uint16_t nl, xl, cl;
        int64_t csize, lho;
        if (fread(h, 1, 46, f) != 46 || le32(h) != 0x02014b50u) goto bad;
        e[k].method = le16(h + 10);
        csize = le32(h + 20);
        e[k].size = le32(h + 24);
        lho = le32(h + 42);
        nl = le16(h + 28);
        xl = le16(h + 30);
        cl = le16(h + 32);
        if (!(e[k].name = malloc((size_t)nl + 1)) || fread(e[k].name, 1, nl, f) != nl) goto bad;
        e[k].name[nl] = '\0';
        if (fread(ex, 1, xl, f) != xl) goto bad;
        { /* zip64 sizes and offset in the extra field, in this order, for the fields that were 0xFFFFFFFF */
            int p = 0;
            while (p + 4 <= xl) {
                uint16_t id = le16(ex + p), len = le16(ex + p + 2);
                if (id == 1) {
                    int q = p + 4;
                    if (e[k].size == 0xFFFFFFFF && q + 8 <= p + 4 + len) e[k].size = (int64_t)le64(ex + q), q += 8;
                    if (csize == 0xFFFFFFFF && q + 8 <= p + 4 + len) csize = (int64_t)le64(ex + q), q += 8;
                    if (lho == 0xFFFFFFFF && q + 8 <= p + 4 + len) lho = (int64_t)le64(ex + q);
                }
                p += 4 + len;
            }
        }
        if (nmz__fseek64(f, cl, SEEK_CUR) != 0) goto bad;
        e[k].data = lho; /* the local header for now */
        k++;
    }
    for (i = 0; i < k; i++) { /* the data follows the local header and its own name and extra field */
        if (nmz__fseek64(f, e[i].data, SEEK_SET) != 0 || fread(h, 1, 30, f) != 30 || le32(h) != 0x04034b50u) goto bad;
        e[i].data += 30 + le16(h + 26) + le16(h + 28);
        /* a stored entry's bytes are in the file (a compressed one's size is its size unpacked) */
        if (e[i].data < 0 || e[i].data > size || (e[i].method == 0 && (e[i].size < 0 || e[i].size > size - e[i].data)))
            goto bad;
    }
    free(ex);
    *out = e;
    *n_out = k;
    return 0;
bad:
    for (i = 0; i < k + 1 && i < n; i++) free(e[i].name);
    free(e);
    free(ex);
    return snprintf(why, wn, "a corrupt zip directory"), -1;
}

/* ------------------------------------------------------------- pickle */

enum { V_NONE, V_BOOL, V_INT, V_FLOAT, V_STR, V_TUPLE, V_LIST, V_DICT, V_GLOBAL, V_STORAGE, V_TENSOR, V_MARK };

typedef struct pval pval;
struct pval {
    int kind;
    int64_t i;
    double f;
    char *s;         /* V_STR, V_GLOBAL ("module.name"), V_STORAGE (its key) */
    pval **items;    /* V_TUPLE, V_LIST; V_DICT: key, value, key, value ... */
    int n, cap;
    /* V_STORAGE: s = key, dtype; V_TENSOR: storage key, dtype, offset, shape, stride */
    int dtype;
    const char *dtype_name; /* storage_dtype's */
    int64_t offset, shape[W_RANK], stride[W_RANK];
    int rank;
    pval *next_all;  /* every value made, to free them */
};

typedef struct pvm {
    const unsigned char *p, *end;
    pval **stack;
    int sp, cap;
    pval **memo;
    int64_t n_memo;
    pval *all;
    size_t size;  /* the pickle's bytes */
    char *why;    /* malloc'd: why it stopped */
    int oom;
} pvm;

/* why the machine stops (the first reason kept); -1 */
static int pv_why(pvm *m, const char *fmt, ...)
#if defined(__GNUC__)
    __attribute__((format(printf, 2, 3)))
#endif
    ;
static int pv_why(pvm *m, const char *fmt, ...) {
    va_list ap;
    if (m->why || m->oom) return -1;
    va_start(ap, fmt);
    m->why = nmz__vaprintf(fmt, ap);
    va_end(ap);
    if (!m->why) m->oom = 1;
    return -1;
}

static pval *mk(pvm *m, int kind) {
    pval *v = calloc(1, sizeof *v);
    if (!v) return NULL;
    v->kind = kind;
    v->next_all = m->all;
    m->all = v;
    return v;
}

static int push(pvm *m, pval *v) {
    if (!v) return (m->oom = 1, -1);
    if (m->sp == m->cap) {
        int cap = m->cap ? m->cap * 2 : 64;
        pval **s = realloc(m->stack, (size_t)cap * sizeof *s);
        if (!s) return (m->oom = 1, -1);
        m->stack = s;
        m->cap = cap;
    }
    m->stack[m->sp++] = v;
    return 0;
}

static pval *pop(pvm *m) { return m->sp > 0 ? m->stack[--m->sp] : NULL; }

static int add_item(pval *c, pval *v) {
    if (c->n == c->cap) {
        int cap = c->cap ? c->cap * 2 : 8;
        pval **it = realloc(c->items, (size_t)cap * sizeof *it);
        if (!it) return -1;
        c->items = it;
        c->cap = cap;
    }
    c->items[c->n++] = v;
    return 0;
}

/* the values above the last MARK, as a new container of kind (the MARK popped) */
static pval *pop_mark(pvm *m, int kind) {
    int k = m->sp - 1, j;
    pval *c;
    while (k >= 0 && m->stack[k]->kind != V_MARK) k--;
    if (k < 0 || !(c = mk(m, kind))) return NULL;
    for (j = k + 1; j < m->sp; j++)
        if (add_item(c, m->stack[j])) return NULL;
    m->sp = k;
    return c;
}

static int need(pvm *m, size_t n) {
    if ((size_t)(m->end - m->p) < n) return pv_why(m, "the pickle is cut off");
    return 0;
}

static pval *str_of(pvm *m, size_t n) {
    pval *v;
    if (need(m, n) || !(v = mk(m, V_STR)) || !(v->s = malloc(n + 1))) return NULL;
    memcpy(v->s, m->p, n);
    v->s[n] = '\0';
    m->p += n;
    return v;
}

static int memo_put(pvm *m, int64_t idx, pval *v) {
    /* a pickler numbers its memo from 0, one entry per opcode at most: an index past the pickle's bytes is corrupt */
    if (idx < 0 || (uint64_t)idx > m->size) return pv_why(m, "a memo index out of range");
    if (idx >= m->n_memo) {
        int64_t n = idx + 1 > m->n_memo * 2 ? idx + 1 : m->n_memo * 2;
        pval **t = realloc(m->memo, (size_t)n * sizeof *t);
        if (!t) return (m->oom = 1, -1);
        memset(t + m->n_memo, 0, (size_t)(n - m->n_memo) * sizeof *t);
        m->memo = t;
        m->n_memo = n;
    }
    m->memo[idx] = v;
    return 0;
}

/* a storage class's element type (and its name) */
static int storage_dtype(const char *g, const char **name) {
    static const struct {
        const char *cls;
        int dtype;
        const char *name;
    } k[] = {{"torch.FloatStorage", W_F32, "F32"},       {"torch.HalfStorage", W_F16, "F16"},
             {"torch.BFloat16Storage", W_BF16, "BF16"}, {"torch.DoubleStorage", W_F64, "F64"},
             {"torch.LongStorage", W_OTHER, "I64"},     {"torch.IntStorage", W_OTHER, "I32"},
             {"torch.ShortStorage", W_OTHER, "I16"},    {"torch.CharStorage", W_OTHER, "I8"},
             {"torch.ByteStorage", W_OTHER, "U8"},      {"torch.BoolStorage", W_OTHER, "BOOL"}};
    size_t i;
    for (i = 0; i < sizeof k / sizeof k[0]; i++)
        if (!strcmp(g, k[i].cls)) {
            if (name) *name = k[i].name;
            return k[i].dtype;
        }
    return -1;
}

static int is_known_global(const char *g) {
    return !strcmp(g, "collections.OrderedDict") || !strcmp(g, "torch._utils._rebuild_tensor_v2") ||
           !strcmp(g, "torch._utils._rebuild_parameter") || !strcmp(g, "torch._utils._rebuild_parameter_with_state") ||
           storage_dtype(g, NULL) >= 0;
}

static char *dupstr(const char *s) { /* strdup is not ISO C (MSVC names it _strdup) */
    size_t n = strlen(s) + 1;
    char *d = malloc(n);
    if (d) memcpy(d, s, n);
    return d;
}

static int64_t as_int(const pval *v, int *ok) {
    if (v && (v->kind == V_INT || v->kind == V_BOOL)) return v->i;
    *ok = 0;
    return 0;
}

/* REDUCE of a known global: what it would have made, made here without calling anything */
static pval *reduce(pvm *m, const pval *g, const pval *args) {
    if (!strcmp(g->s, "collections.OrderedDict")) return mk(m, V_DICT);
    if (!strcmp(g->s, "torch._utils._rebuild_parameter") || !strcmp(g->s, "torch._utils._rebuild_parameter_with_state")) {
        if (args->kind != V_TUPLE || args->n < 1 || args->items[0]->kind != V_TENSOR) return NULL;
        return args->items[0];
    }
    if (!strcmp(g->s, "torch._utils._rebuild_tensor_v2")) { /* (storage, offset, size, stride, requires_grad, hooks, ...) */
        const pval *st, *sz, *sd;
        pval *t;
        int ok = 1, k;
        if (args->kind != V_TUPLE || args->n < 4) return NULL;
        st = args->items[0];
        sz = args->items[2];
        sd = args->items[3];
        if (st->kind != V_STORAGE || sz->kind != V_TUPLE || sd->kind != V_TUPLE || sz->n != sd->n) return NULL;
        if (sz->n > W_RANK) {
            pv_why(m, "a tensor of %d dimensions; NeuroMZ's parameters have at most %d", sz->n, NMZ_MAX_RANK);
            return NULL;
        }
        if (!(t = mk(m, V_TENSOR))) return NULL;
        t->s = st->s ? dupstr(st->s) : NULL;
        t->dtype = st->dtype;
        t->dtype_name = st->dtype_name;
        t->offset = as_int(args->items[1], &ok);
        t->rank = sz->n;
        for (k = 0; k < sz->n; k++) {
            t->shape[k] = as_int(sz->items[k], &ok);
            t->stride[k] = as_int(sd->items[k], &ok);
        }
        if (!ok || !t->s) return NULL;
        return t;
    }
    return NULL;
}

static int run(pvm *m) {
    while (m->p < m->end) {
        unsigned char op = *m->p++;
        pval *v, *a, *b;
        int64_t n;
        switch (op) {
        case 0x80: /* PROTO */
            if (need(m, 1)) return -1;
            m->p++;
            break;
        case 0x95: /* FRAME */
            if (need(m, 8)) return -1;
            m->p += 8;
            break;
        case '.': return 0; /* STOP */
        case '(': if (push(m, mk(m, V_MARK))) return -1; break;
        case '}': if (push(m, mk(m, V_DICT))) return -1; break;
        case ']': if (push(m, mk(m, V_LIST))) return -1; break;
        case ')': if (push(m, mk(m, V_TUPLE))) return -1; break;
        case 'N': if (push(m, mk(m, V_NONE))) return -1; break;
        case 0x88:
        case 0x89:
            if (!(v = mk(m, V_BOOL))) return (m->oom = 1, -1);
            v->i = op == 0x88;
            if (push(m, v)) return -1;
            break;
        case 'K':
        case 'M':
        case 'J': {
            int nb = op == 'K' ? 1 : op == 'M' ? 2 : 4;
            if (need(m, (size_t)nb) || !(v = mk(m, V_INT))) return -1;
            v->i = nb == 1 ? m->p[0] : nb == 2 ? le16(m->p) : (int32_t)le32(m->p);
            m->p += nb;
            if (push(m, v)) return -1;
            break;
        }
        case 0x8a: { /* LONG1: n little-endian two's complement bytes */
            int nb, k;
            uint64_t u = 0;
            if (need(m, 1)) return -1;
            nb = *m->p++;
            if (nb > 8 || need(m, (size_t)nb) || !(v = mk(m, V_INT))) return pv_why(m, "a long integer");
            for (k = nb - 1; k >= 0; k--) u = u << 8 | m->p[k];
            if (nb && nb < 8 && (m->p[nb - 1] & 0x80)) u |= ~(uint64_t)0 << (8 * nb);
            v->i = (int64_t)u;
            m->p += nb;
            if (push(m, v)) return -1;
            break;
        }
        case 'G': { /* BINFLOAT, big-endian */
            uint64_t u = 0;
            int k;
            if (need(m, 8) || !(v = mk(m, V_FLOAT))) return -1;
            for (k = 0; k < 8; k++) u = u << 8 | m->p[k];
            memcpy(&v->f, &u, 8);
            m->p += 8;
            if (push(m, v)) return -1;
            break;
        }
        case 'X':
        case 'B':
            if (need(m, 4)) return -1;
            n = le32(m->p);
            m->p += 4;
            if (push(m, str_of(m, (size_t)n))) return -1;
            break;
        case 0x8c:
        case 'C':
        case 'U':
            if (need(m, 1)) return -1;
            n = *m->p++;
            if (push(m, str_of(m, (size_t)n))) return -1;
            break;
        case 0x8d:
        case 0x8e:
            if (need(m, 8)) return -1;
            n = (int64_t)le64(m->p);
            m->p += 8;
            if (n < 0 || push(m, str_of(m, (size_t)n))) return -1;
            break;
        case 't': if (push(m, pop_mark(m, V_TUPLE))) return -1; break;
        case 0x85:
        case 0x86:
        case 0x87: {
            int k, c = op - 0x84;
            if (m->sp < c || !(v = mk(m, V_TUPLE))) return pv_why(m, "a tuple of an empty stack");
            for (k = m->sp - c; k < m->sp; k++)
                if (add_item(v, m->stack[k])) return -1;
            m->sp -= c;
            if (push(m, v)) return -1;
            break;
        }
        case 'l': if (push(m, pop_mark(m, V_LIST))) return -1; break;
        case 'd': if (push(m, pop_mark(m, V_DICT))) return -1; break;
        case 'a': /* APPEND */
            if (!(v = pop(m)) || m->sp < 1 || m->stack[m->sp - 1]->kind != V_LIST || add_item(m->stack[m->sp - 1], v))
                return pv_why(m, "APPEND to a value that is not a list");
            break;
        case 'e': { /* APPENDS */
            pval *items = pop_mark(m, V_TUPLE);
            int k;
            if (!items || m->sp < 1 || m->stack[m->sp - 1]->kind != V_LIST)
                return pv_why(m, "APPENDS to a value that is not a list");
            for (k = 0; k < items->n; k++)
                if (add_item(m->stack[m->sp - 1], items->items[k])) return -1;
            break;
        }
        case 's': /* SETITEM */
            b = pop(m);
            a = pop(m);
            if (!a || !b || m->sp < 1 || m->stack[m->sp - 1]->kind != V_DICT || add_item(m->stack[m->sp - 1], a) ||
                add_item(m->stack[m->sp - 1], b))
                return pv_why(m, "SETITEM on a value that is not a dict");
            break;
        case 'u': { /* SETITEMS */
            pval *items = pop_mark(m, V_TUPLE);
            int k;
            if (!items || items->n % 2 || m->sp < 1 || m->stack[m->sp - 1]->kind != V_DICT)
                return pv_why(m, "SETITEMS on a value that is not a dict");
            for (k = 0; k < items->n; k++)
                if (add_item(m->stack[m->sp - 1], items->items[k])) return -1;
            break;
        }
        case 'c': { /* GLOBAL "module\nname\n" */
            const unsigned char *nl1 = memchr(m->p, '\n', (size_t)(m->end - m->p)), *nl2;
            if (!nl1 || !(nl2 = memchr(nl1 + 1, '\n', (size_t)(m->end - nl1 - 1))) || !(v = mk(m, V_GLOBAL)) ||
                !(v->s = malloc((size_t)(nl2 - m->p) + 1)))
                return pv_why(m, "a corrupt GLOBAL");
            memcpy(v->s, m->p, (size_t)(nl1 - m->p));
            v->s[nl1 - m->p] = '.';
            memcpy(v->s + (nl1 - m->p) + 1, nl1 + 1, (size_t)(nl2 - nl1 - 1));
            v->s[nl2 - m->p] = '\0';
            m->p = nl2 + 1;
            if (!is_known_global(v->s))
                return pv_why(m, "the pickle names %s, which a state dict does not use; NeuroMZ runs no code from a model "
                                 "file", v->s);
            if (push(m, v)) return -1;
            break;
        }
        case 0x93: { /* STACK_GLOBAL */
            b = pop(m);
            a = pop(m);
            if (!a || !b || a->kind != V_STR || b->kind != V_STR || !(v = mk(m, V_GLOBAL)) ||
                !(v->s = malloc(strlen(a->s) + strlen(b->s) + 2)))
                return pv_why(m, "a corrupt STACK_GLOBAL");
            sprintf(v->s, "%s.%s", a->s, b->s);
            if (!is_known_global(v->s))
                return pv_why(m, "the pickle names %s, which a state dict does not use; NeuroMZ runs no code from a model "
                                 "file", v->s);
            if (push(m, v)) return -1;
            break;
        }
        case 'q':
            if (need(m, 1) || m->sp < 1 || memo_put(m, m->p[0], m->stack[m->sp - 1])) return -1;
            m->p++;
            break;
        case 'r':
            if (need(m, 4) || m->sp < 1 || memo_put(m, le32(m->p), m->stack[m->sp - 1])) return -1;
            m->p += 4;
            break;
        case 0x94:
            if (m->sp < 1) return -1;
            {
                int64_t idx = 0;
                while (idx < m->n_memo && m->memo[idx]) idx++;
                if (memo_put(m, idx, m->stack[m->sp - 1])) return -1;
            }
            break;
        case 'h':
        case 'j':
            if (need(m, op == 'h' ? 1 : 4)) return -1;
            n = op == 'h' ? m->p[0] : (int64_t)le32(m->p);
            m->p += op == 'h' ? 1 : 4;
            if (n < 0 || n >= m->n_memo || !m->memo[n]) return pv_why(m, "a memo entry that is not there");
            if (push(m, m->memo[n])) return -1;
            break;
        case 'Q': { /* BINPERSID: ("storage", StorageClass, key, location, numel) */
            pval *pid = pop(m);
            if (!pid || pid->kind != V_TUPLE || pid->n < 3 || pid->items[0]->kind != V_STR || strcmp(pid->items[0]->s, "storage") ||
                pid->items[1]->kind != V_GLOBAL || pid->items[2]->kind != V_STR || !(v = mk(m, V_STORAGE)))
                return pv_why(m, "a persistent id that is not a storage");
            v->dtype = storage_dtype(pid->items[1]->s, &v->dtype_name);
            if (v->dtype < 0) return pv_why(m, "a storage of %s", pid->items[1]->s);
            if (!(v->s = dupstr(pid->items[2]->s))) return -1;
            if (push(m, v)) return -1;
            break;
        }
        case 'R': { /* REDUCE: callable(args), made here only for the known globals */
            pval *args = pop(m), *g = pop(m);
            if (!args || !g || g->kind != V_GLOBAL)
                return pv_why(m, "REDUCE of something that is not a known function");
            if (!(v = reduce(m, g, args)))
                return pv_why(m, "%s with arguments NeuroMZ does not expect", g->s);
            if (push(m, v)) return -1;
            break;
        }
        case 0x81: /* NEWOBJ: cls.__new__(cls, *args): only OrderedDict */
            a = pop(m);
            b = pop(m);
            if (!a || !b || b->kind != V_GLOBAL || strcmp(b->s, "collections.OrderedDict"))
                return pv_why(m, "NEWOBJ of %s", b && b->s ? b->s : "?");
            if (push(m, mk(m, V_DICT))) return -1;
            break;
        case 'b': /* BUILD: an object's state (an OrderedDict's _metadata): dropped */
            if (!pop(m) || m->sp < 1) return pv_why(m, "BUILD on an empty stack");
            break;
        case '0': /* POP */
            if (!pop(m)) return -1;
            break;
        case '1': /* POP_MARK */
            if (!pop_mark(m, V_TUPLE)) return -1;
            break;
        case '2': /* DUP */
            if (m->sp < 1 || push(m, m->stack[m->sp - 1])) return -1;
            break;
        default:
            return pv_why(m, "pickle opcode 0x%02X, which a state dict does not use", op);
        }
    }
    return pv_why(m, "the pickle has no STOP");
}

static void pvm_free(pvm *m) {
    pval *v = m->all;
    while (v) {
        pval *n = v->next_all;
        free(v->s);
        free(v->items);
        free(v);
        v = n;
    }
    free(m->stack);
    free(m->memo);
    free(m->why);
}

/* the dict of tensors: the top value, or its "state_dict" / "model" entry */
static const pval *state_dict(const pval *top) {
    int k;
    if (!top || top->kind != V_DICT) return NULL;
    for (k = 0; k + 1 < top->n; k += 2)
        if (top->items[k + 1]->kind == V_TENSOR) return top;
    for (k = 0; k + 1 < top->n; k += 2)
        if (top->items[k]->kind == V_STR && (!strcmp(top->items[k]->s, "state_dict") || !strcmp(top->items[k]->s, "model")))
            return state_dict(top->items[k + 1]);
    return NULL;
}

static nmz_status torch_read(nmz__weights *w, const char *path, const char *abs) {
    char why[300], *prefix = NULL, *want = NULL, *entry = NULL;
    zentry *e = NULL;
    int n = 0, i, k, z;
    FILE *f = nmz__fopen(path, "rb");
    unsigned char *pkl = NULL;
    pvm m;
    const pval *sd;
    nmz_status s = NMZ_OK;
    if (!f) return nmz__fail(NMZ_ERR_IO, "cannot open %s", abs);
    w->file = f;
    {
        unsigned char h[2];
        if (fread(h, 1, 2, f) == 2 && h[0] == 0x80)
            return nmz__fail(NMZ_ERR_UNSUPPORTED, "%s: a PyTorch file from before PyTorch 1.6 (one pickle, no zip): load and "
                                                  "torch.save it again with a newer PyTorch, or save its safetensors", abs);
    }
    if ((z = zip_entries(f, &e, &n, why, sizeof why)) != 0)
        return z == -2 ? nmz__fail(NMZ_ERR_NOMEM, "out of memory") : nmz__fail(NMZ_ERR_FORMAT, "%s: %s", abs, why);
    memset(&m, 0, sizeof m);
    for (i = 0; i < n; i++) { /* <prefix>/data.pkl */
        size_t L = strlen(e[i].name);
        if (L >= 9 && !strcmp(e[i].name + L - 9, "/data.pkl")) {
            if (!(prefix = malloc(L - 8))) {
                s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
                goto done;
            }
            memcpy(prefix, e[i].name, L - 9);
            prefix[L - 9] = '\0';
            break;
        }
    }
    if (i == n) {
        s = nmz__fail(NMZ_ERR_FORMAT, "%s: a zip archive without data.pkl: not a torch.save file", abs);
        goto done;
    }
    if (e[i].method != 0) {
        s = nmz__fail(NMZ_ERR_UNSUPPORTED, "%s: data.pkl is compressed (method %d); torch.save stores it as it is", abs, e[i].method);
        goto done;
    }
    if (e[i].size < 0 || (uint64_t)e[i].size >= SIZE_MAX) {
        s = nmz__fail(NMZ_ERR_FORMAT, "%s: a corrupt size of data.pkl", abs);
        goto done;
    }
    if (!(want = nmz__aprintf("%s/byteorder", prefix))) {
        s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        goto done;
    }
    for (k = 0; k < n; k++) { /* a big-endian file */
        if (!strcmp(e[k].name, want) && e[k].size >= 3) {
            char bo[8] = "";
            if (nmz__fseek64(f, e[k].data, SEEK_SET) == 0 && fread(bo, 1, 3, f) == 3 && !strncmp(bo, "big", 3)) {
                s = nmz__fail(NMZ_ERR_UNSUPPORTED, "%s: its tensors are big-endian", abs);
                goto done;
            }
        }
    }
    if ((s = nmz__host_memory_check((size_t)e[i].size, "reading the pickle of a PyTorch file (data.pkl)")) != NMZ_OK)
        goto done;
    if (!(pkl = malloc(e[i].size ? (size_t)e[i].size : 1))) {
        s = nmz__fail(NMZ_ERR_NOMEM, "out of memory (data.pkl: %lld bytes)", (long long)e[i].size);
        goto done;
    }
    if (nmz__fseek64(f, e[i].data, SEEK_SET) != 0 || fread(pkl, 1, (size_t)e[i].size, f) != (size_t)e[i].size) {
        s = nmz__fail(NMZ_ERR_FORMAT, "%s: cannot read data.pkl", abs);
        goto done;
    }
    m.p = pkl;
    m.end = pkl + e[i].size;
    m.size = (size_t)e[i].size;
    if (run(&m) || m.sp < 1) {
        s = m.oom ? nmz__fail(NMZ_ERR_NOMEM, "out of memory")
                  : nmz__fail(NMZ_ERR_UNSUPPORTED, "%s: %s", abs, m.why ? m.why : "an empty pickle");
        goto done;
    }
    if (!(sd = state_dict(m.stack[m.sp - 1]))) {
        s = nmz__fail(NMZ_ERR_FORMAT, "%s: its pickle is not a dict of tensors (a state dict)", abs);
        goto done;
    }
    for (k = 0; k + 1 < sd->n; k += 2) {
        const pval *key = sd->items[k], *t = sd->items[k + 1];
        nmz__wtensor *wt;
        int64_t count = 1, want_stride = 1, es;
        int d, j, big = 0;
        if (key->kind != V_STR || t->kind != V_TENSOR) continue; /* not a tensor (a buffer's metadata, a number) */
        for (d = t->rank - 1; d >= 0; d--) { /* contiguous: row-major strides */
            if (t->shape[d] != 1 && t->stride[d] != want_stride) break;
            if (t->shape[d] < 0 || (t->shape[d] && want_stride > INT64_MAX / 8 / t->shape[d])) {
                big = 1;
                break;
            }
            want_stride *= t->shape[d];
        }
        if (big) {
            s = nmz__fail(NMZ_ERR_FORMAT, "%s: tensor '%s' has a corrupt shape", abs, key->s);
            goto done;
        }
        if (d >= 0) {
            s = nmz__fail(NMZ_ERR_UNSUPPORTED, "%s: tensor '%s' is not contiguous (strides); save it with .contiguous()", abs, key->s);
            goto done;
        }
        for (d = 0; d < t->rank; d++) count *= t->shape[d]; /* (at most INT64_MAX / 8: the strides' check) */
        free(entry);
        if (!(entry = nmz__aprintf("%s/data/%s", prefix, t->s))) {
            s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
            goto done;
        }
        for (j = 0; j < n && strcmp(e[j].name, entry); j++) {
        }
        if (j == n || e[j].method != 0) {
            s = nmz__fail(NMZ_ERR_FORMAT, "%s: tensor '%s': its storage %s is %s", abs, key->s, entry, j == n ? "missing" : "compressed");
            goto done;
        }
        es = t->dtype == W_F32 ? 4 : t->dtype == W_F64 ? 8 : t->dtype == W_OTHER ? 0 : 2;
        if (!(wt = nmz__weights_add(w, key->s, strlen(key->s)))) {
            s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
            goto done;
        }
        wt->rank = t->rank;
        memcpy(wt->shape, t->shape, sizeof wt->shape);
        wt->dtype = t->dtype;
        wt->dtype_name = t->dtype_name;
        if (es && (t->offset < 0 || t->offset > INT64_MAX / 8 || t->offset * es > e[j].size ||
                   count * es > e[j].size - t->offset * es)) {
            s = nmz__fail(NMZ_ERR_FORMAT, "%s: tensor '%s' runs past its storage", abs, key->s);
            goto done;
        }
        wt->offset = e[j].data + t->offset * es;
        wt->nbytes = count * es;
    }
    if (!w->n) s = nmz__fail(NMZ_ERR_FORMAT, "%s: its state dict has no tensors", abs);
done:
    pvm_free(&m);
    free(pkl);
    free(prefix);
    free(want);
    free(entry);
    for (i = 0; i < n; i++) free(e[i].name);
    free(e);
    return s;
}

nmz_status nmz__torch_open(nmz__weights *w, const char *path) {
    char *abs = nmz__abspath_dup(path);
    nmz_status s = torch_read(w, path, abs ? abs : path);
    free(abs);
    return s;
}
