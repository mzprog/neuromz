/* collection.c — collections: texts and their vectors made by one model, in one append-only file (NAME.nmzc), with
 * an HNSW index (NAME.nmzc.hnsw) once they are many (2.3.0, round 6d; NMZ_HAVE_COLLECTIONS; docs/FORMATS.md).
 *
 * The file: a header (the model that makes the vectors: its name, version and fingerprint, and D), then records,
 * each with its CRC: a block of items (their texts, where they came from, their vectors), or removal marks (ids).
 * Records are only appended; an interrupted write loses at most the last one (opening checks the tail and, when
 * the collection is opened to be written, cuts it off). Removed items' space comes back by a compaction: the live
 * items written again into a new file, their ids kept, which then replaces the old one; remove does it when the
 * removed items pass compact_removed percent of those in the file.
 *
 * In memory: per block its place (no texts, no vectors), per id its block, place in it and source (12 bytes), and
 * a bit for a removed id. An exact search streams the vectors from the file a block at a time, so a collection
 * larger than memory is searched too. The index (hierarchical navigable small worlds, Malkov & Yashunin 2018) holds
 * its graph and a copy of the vectors in memory: loaded (or built) at the first search or add that needs it, after
 * the memory check; kept up to date by every add (inserted) and remove (marked: the node stays as a path and is
 * never returned; rebuilt when the marked pass hnsw_rebuild_removed percent); written back by flush and close.
 * An index file older than the items is caught up (the newer items inserted), one of another file (a compaction
 * since) or damaged is rebuilt. Levels come from a hash of the id: the same items added in the same order give the
 * same graph.
 *
 * Threads: readers (search, get, next, info, sources) may share a collection; the file is read under its lock,
 * the numbers computed outside it. Writers need the collection to themselves (the caller's lock). */
#include "internal.h"

#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#define HEAD_MAGIC "NMZC"
#define REC_MAGIC "NMZR"
#define IDX_MAGIC "NMZH"
#define FORMAT_VERSION 1u
#define REC_ITEMS 1
#define REC_REMOVE 2
#define REC_HEAD 16 /* "NMZR", type, 3 zero bytes, u64 payload bytes */
#define REC_TAIL 4  /* CRC-32 of the head's last 12 bytes and the payload */
#define BLOCK_FIXED 40
#define META_BYTES 40
#define NONE32 UINT32_MAX
#define COMPACT_BLOCK 4096 /* items per block a compaction writes */
#define PAGE_BITS 14       /* index nodes per page: 16384 */
#define PAGE_N ((int64_t)1 << PAGE_BITS)

/* ------------------------------------------------------------------------------------------------ bytes */

static void put32(unsigned char *p, uint32_t v) {
    p[0] = (unsigned char)v, p[1] = (unsigned char)(v >> 8), p[2] = (unsigned char)(v >> 16), p[3] = (unsigned char)(v >> 24);
}
static void put64(unsigned char *p, uint64_t v) {
    put32(p, (uint32_t)v);
    put32(p + 4, (uint32_t)(v >> 32));
}
static uint32_t get32(const unsigned char *p) {
    return (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24;
}
static uint64_t get64(const unsigned char *p) { return (uint64_t)get32(p) | (uint64_t)get32(p + 4) << 32; }
static int little_endian(void) {
    const uint32_t one = 1;
    return *(const unsigned char *)&one == 1;
}

/* ------------------------------------------------------------------------------------------------ the store */

typedef struct cblock {
    int64_t rec;           /* the record's head */
    int64_t first_id;      /* its ids first_id .. first_id + n - 1, or -1: ids listed */
    int64_t n, live;
    int64_t version, time;
    int64_t meta, vec, text; /* where its meta entries, vectors and texts start */
    int64_t *ids;          /* a listed block's ids (a compaction's: its live items, with gaps), else NULL */
} cblock;

#define BID(bl, i) ((bl)->ids ? (bl)->ids[i] : (bl)->first_id + (i))

typedef struct cloc {
    uint32_t blk, at, src; /* blk NONE32: no such id (never, or dropped by a compaction) */
} cloc;

typedef struct hnsw hnsw;

struct nmz_coll {
    char *path, *ipath;
    FILE *f;
    int writable;
    nmz__mutex *mu;   /* the file's reads, the visited lists */
    nmz__mutex *ixmu; /* a reader loading the index */
    nmz_coll_params p;
    /* the header */
    char *name, *fp;
    int64_t dim, version0, created, next_base, hlen;
    uint64_t file_id;
    int64_t end;           /* the end of the last good record: the file's length */
    int64_t changed, repaired;
    /* blocks and ids */
    cblock *b;
    int64_t nb, capb;
    cloc *loc;
    unsigned char *gone; /* a bit per id: removed (or no such item) */
    int64_t next_id, cap_id;
    int64_t items, in_file; /* live items; items in the file (live and removed) */
    /* sources: [0] is "" */
    char **sname;
    int64_t *scount;
    int64_t ns, caps;
    int64_t *shash, hcap; /* open addressing: index + 1, 0 empty */
    /* the index */
    hnsw *ix;
    int ix_tried;     /* its load (or build) failed for memory: not again until something changes */
    char *ix_why;     /* ... saying why */
    int ix_dirty;
    int building;     /* an index is being built (nmz_coll_index_begin .. finish): under mu */
    int compact_due;  /* a compaction waits for that build */
};

static int is_gone(const nmz_coll *c, int64_t id) {
    return id < 0 || id >= c->next_id || (c->gone[id >> 3] >> (id & 7) & 1);
}
static void set_gone(nmz_coll *c, int64_t id) { c->gone[id >> 3] |= (unsigned char)(1u << (id & 7)); }

static uint64_t str_hash(const char *s) {
    uint64_t h = 1469598103934665603ULL;
    for (; *s; s++) {
        h ^= (unsigned char)*s;
        h *= 1099511628211ULL;
    }
    return h;
}

static nmz_status rehash(nmz_coll *c, int64_t cap) {
    int64_t *t = calloc((size_t)cap, sizeof *t), i;
    if (!t) return nmz__fail(NMZ_ERR_NOMEM, "out of memory for a collection's sources");
    for (i = 0; i < c->ns; i++) {
        int64_t h = (int64_t)(str_hash(c->sname[i]) & (uint64_t)(cap - 1));
        while (t[h]) h = (h + 1) & (cap - 1);
        t[h] = i + 1;
    }
    free(c->shash);
    c->shash = t;
    c->hcap = cap;
    return NMZ_OK;
}

/* the source's index, added when new (-1: no memory, the message set) */
static int64_t source_index(nmz_coll *c, const char *s) {
    int64_t h;
    if (!s) s = "";
    if (c->hcap) {
        h = (int64_t)(str_hash(s) & (uint64_t)(c->hcap - 1));
        while (c->shash[h]) {
            if (!strcmp(c->sname[c->shash[h] - 1], s)) return c->shash[h] - 1;
            h = (h + 1) & (c->hcap - 1);
        }
    }
    if (c->ns >= UINT32_MAX - 1) return nmz__fail(NMZ_ERR_ARG, "a collection holds at most %u sources", UINT32_MAX - 1), -1;
    if (c->ns == c->caps) {
        const int64_t nc = c->caps ? c->caps * 2 : 16;
        char **a = realloc(c->sname, (size_t)nc * sizeof *a);
        int64_t *n;
        if (!a) return nmz__fail(NMZ_ERR_NOMEM, "out of memory for a collection's sources"), -1;
        c->sname = a;
        if (!(n = realloc(c->scount, (size_t)nc * sizeof *n))) return nmz__fail(NMZ_ERR_NOMEM, "out of memory for a collection's sources"), -1;
        c->scount = n;
        c->caps = nc;
    }
    if (!(c->sname[c->ns] = nmz__strdup(s))) return nmz__fail(NMZ_ERR_NOMEM, "out of memory for a collection's sources"), -1;
    c->scount[c->ns] = 0;
    c->ns++;
    if (c->ns * 2 > c->hcap) {
        if (rehash(c, c->hcap ? c->hcap * 2 : 64) != NMZ_OK) {
            c->ns--;
            free(c->sname[c->ns]);
            return -1;
        }
    } else {
        h = (int64_t)(str_hash(s) & (uint64_t)(c->hcap - 1));
        while (c->shash[h]) h = (h + 1) & (c->hcap - 1);
        c->shash[h] = c->ns;
    }
    return c->ns - 1;
}

static nmz_status grow_ids(nmz_coll *c, int64_t upto) {
    if (upto > c->cap_id) {
        int64_t nc = c->cap_id ? c->cap_id : 1024, i;
        cloc *l;
        unsigned char *g;
        while (nc < upto) nc = nc > INT64_MAX / 2 ? upto : nc * 2;
        if ((uint64_t)nc > SIZE_MAX / sizeof *l) return nmz__fail(NMZ_ERR_NOMEM, "too many items for this machine");
        if (nmz__host_memory_check((size_t)(nc - c->cap_id) * (sizeof *l) + (size_t)(nc - c->cap_id) / 8 + 1,
                                   "a collection's item table") != NMZ_OK)
            return NMZ_ERR_NOMEM;
        if (!(l = realloc(c->loc, (size_t)nc * sizeof *l))) return nmz__fail(NMZ_ERR_NOMEM, "out of memory for a collection's %" PRId64 " items", nc);
        c->loc = l;
        if (!(g = realloc(c->gone, (size_t)(nc + 7) / 8))) return nmz__fail(NMZ_ERR_NOMEM, "out of memory for a collection's %" PRId64 " items", nc);
        memset(g + (c->cap_id + 7) / 8, 0xFF, (size_t)((nc + 7) / 8 - (c->cap_id + 7) / 8));
        for (i = c->cap_id; i < c->cap_id + 8 && i < nc; i++) g[i >> 3] |= (unsigned char)(1u << (i & 7));
        for (i = c->cap_id; i < nc; i++) l[i].blk = NONE32;
        c->gone = g;
        c->cap_id = nc;
    }
    return NMZ_OK;
}

static nmz_status add_block(nmz_coll *c, const cblock *bl) {
    if (c->nb >= (int64_t)NONE32 - 1) return nmz__fail(NMZ_ERR_ARG, "a collection holds at most %u records of items: compact it", NONE32 - 1);
    if (c->nb == c->capb) {
        const int64_t nc = c->capb ? c->capb * 2 : 64;
        cblock *a = realloc(c->b, (size_t)nc * sizeof *a);
        if (!a) return nmz__fail(NMZ_ERR_NOMEM, "out of memory for a collection's records");
        c->b = a;
        c->capb = nc;
    }
    c->b[c->nb++] = *bl;
    return NMZ_OK;
}

static nmz_status read_at(nmz_coll *c, int64_t off, void *buf, size_t n) {
    if (n == 0) return NMZ_OK;
    if (nmz__fseek64(c->f, off, SEEK_SET) != 0 || fread(buf, 1, n, c->f) != n)
        return nmz__fail(NMZ_ERR_IO, "cannot read the collection '%s' at byte %" PRId64, c->path, off);
    return NMZ_OK;
}

/* ------------------------------------------------------------------------------------------------ HNSW */

struct hnsw {
    int64_t D, M, M0, efc;
    int64_t n, pages;       /* nodes; pages allocated */
    float **vec;            /* [pages][PAGE_N × D] */
    uint32_t **l0;          /* [pages][PAGE_N × (M0 + 1)]: count, then links */
    int64_t **id;           /* [pages][PAGE_N] */
    unsigned char **lev;    /* [pages][PAGE_N] */
    uint32_t ***up;         /* [pages][PAGE_N] → NULL or [level × (M + 1)] */
    int64_t entry;          /* -1: empty */
    int maxlev;
    uint32_t *node_of;      /* item id → node, NONE32 */
    int64_t cap_id;
    int64_t marked;         /* nodes whose items are removed */
    int64_t covered_bytes, covered_next; /* the file's state the graph reflects (for the file written) */
    double ml;
    struct vis *free_vis;   /* visited lists to reuse (taken under the collection's lock) */
};

typedef struct vis {
    uint32_t *tag;
    int64_t cap;
    uint32_t gen;
    struct vis *next;
} vis;

/* the locks of an insertion by several threads at once (as hnswlib's): one per node, around its links (read, or
 * written), and one for the entry point and the top level (held through the insertion of a node above the top) */
typedef struct hlocks {
#ifdef _OPENMP
    omp_lock_t *node;
    omp_lock_t glob;
#endif
    int64_t n;
} hlocks;

#define HV(h, i) ((h)->vec[(i) >> PAGE_BITS] + ((i) & (PAGE_N - 1)) * (h)->D)
#define HL0(h, i) ((h)->l0[(i) >> PAGE_BITS] + ((i) & (PAGE_N - 1)) * ((h)->M0 + 1))
#define HID(h, i) ((h)->id[(i) >> PAGE_BITS][(i) & (PAGE_N - 1)])
#define HLEV(h, i) ((h)->lev[(i) >> PAGE_BITS][(i) & (PAGE_N - 1)])
#define HUP(h, i) ((h)->up[(i) >> PAGE_BITS][(i) & (PAGE_N - 1)])

static void node_lock(hlocks *lk, int64_t i) {
#ifdef _OPENMP
    if (lk) omp_set_lock(&lk->node[i]);
#else
    (void)lk, (void)i;
#endif
}
static void node_unlock(hlocks *lk, int64_t i) {
#ifdef _OPENMP
    if (lk) omp_unset_lock(&lk->node[i]);
#else
    (void)lk, (void)i;
#endif
}

static float dot(const float *a, const float *b, int64_t D) {
    float s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0, s6 = 0, s7 = 0;
    int64_t j = 0;
    for (; j + 8 <= D; j += 8) {
        s0 += a[j] * b[j], s1 += a[j + 1] * b[j + 1], s2 += a[j + 2] * b[j + 2], s3 += a[j + 3] * b[j + 3];
        s4 += a[j + 4] * b[j + 4], s5 += a[j + 5] * b[j + 5], s6 += a[j + 6] * b[j + 6], s7 += a[j + 7] * b[j + 7];
    }
    for (; j < D; j++) s0 += a[j] * b[j];
    return ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));
}

/* bytes a node takes in memory (its vector, links, id, level; the upper levels' links on average) */
static size_t node_bytes(int64_t D, int64_t M) {
    return (size_t)D * 4 + (size_t)(2 * M + 1) * 4 + 9 + (size_t)((M + 1) * 4 + 8) / 4 + 1;
}

static void hnsw_free(hnsw *h) {
    int64_t p, i;
    vis *v;
    if (!h) return;
    for (p = 0; p < h->pages; p++) {
        if (h->up && h->up[p]) {
            for (i = 0; i < PAGE_N; i++) free(h->up[p][i]);
            free(h->up[p]);
        }
        free(h->vec[p]);
        free(h->l0[p]);
        free(h->id[p]);
        free(h->lev[p]);
    }
    free(h->vec);
    free(h->l0);
    free(h->id);
    free(h->lev);
    free(h->up);
    free(h->node_of);
    while ((v = h->free_vis)) {
        h->free_vis = v->next;
        free(v->tag);
        free(v);
    }
    free(h);
}

static hnsw *hnsw_new(int64_t D, int64_t M, int64_t efc) {
    hnsw *h = calloc(1, sizeof *h);
    if (!h) return NULL;
    h->D = D;
    h->M = M < 2 ? 2 : M;
    h->M0 = 2 * h->M;
    h->efc = efc < h->M ? h->M : efc;
    h->entry = -1;
    h->ml = 1.0 / log((double)h->M);
    return h;
}

static int hnsw_node_room(hnsw *h, int64_t n) {
    while (n > h->pages * PAGE_N) {
        const int64_t p = h->pages;
        float **v = realloc(h->vec, (size_t)(p + 1) * sizeof *v);
        uint32_t **l = NULL, ***u = NULL;
        int64_t **d = NULL;
        unsigned char **e = NULL;
        if (v) h->vec = v;
        if (v && (l = realloc(h->l0, (size_t)(p + 1) * sizeof *l))) h->l0 = l;
        if (l && (d = realloc(h->id, (size_t)(p + 1) * sizeof *d))) h->id = d;
        if (d && (e = realloc(h->lev, (size_t)(p + 1) * sizeof *e))) h->lev = e;
        if (e && (u = realloc(h->up, (size_t)(p + 1) * sizeof *u))) h->up = u;
        if (!u) return -1;
        h->vec[p] = malloc((size_t)PAGE_N * (size_t)h->D * sizeof(float));
        h->l0[p] = malloc((size_t)PAGE_N * (size_t)(h->M0 + 1) * sizeof(uint32_t));
        h->id[p] = malloc((size_t)PAGE_N * sizeof(int64_t));
        h->lev[p] = malloc((size_t)PAGE_N);
        h->up[p] = calloc((size_t)PAGE_N, sizeof(uint32_t *));
        h->pages++; /* (what was allocated goes with the index) */
        if (!h->vec[p] || !h->l0[p] || !h->id[p] || !h->lev[p] || !h->up[p]) return -1;
    }
    return 0;
}

static int hnsw_id_room(hnsw *h, int64_t ids) {
    if (ids > h->cap_id) {
        int64_t nc = h->cap_id ? h->cap_id : 1024, i;
        uint32_t *a;
        while (nc < ids) nc *= 2;
        if (!(a = realloc(h->node_of, (size_t)nc * sizeof *a))) return -1;
        for (i = h->cap_id; i < nc; i++) a[i] = NONE32;
        h->node_of = a;
        h->cap_id = nc;
    }
    return 0;
}

static int level_of(int64_t id, double ml) {
    uint64_t z = (uint64_t)id + 0x9E3779B97F4A7C15ULL;
    double u;
    int l;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z ^= z >> 31;
    u = ((double)(z >> 11) + 1.0) / 9007199254740993.0; /* (0, 1] */
    l = (int)floor(-log(u) * ml);
    return l > 60 ? 60 : l;
}

/* a visited list for at least cap nodes, at a new generation */
static vis *vis_fit(vis *v, int64_t cap) {
    if (!v && !(v = calloc(1, sizeof *v))) return NULL;
    if (v->cap < cap) {
        uint32_t *t = realloc(v->tag, (size_t)(cap + PAGE_N) * sizeof *t);
        if (!t) {
            free(v->tag);
            free(v);
            return NULL;
        }
        memset(t + v->cap, 0, (size_t)(cap + PAGE_N - v->cap) * sizeof *t);
        v->tag = t;
        v->cap = cap + PAGE_N;
    }
    if (++v->gen == 0) { /* wrapped: every tag cleared */
        memset(v->tag, 0, (size_t)v->cap * sizeof *v->tag);
        v->gen = 1;
    }
    return v;
}

static void vis_free(vis *v) {
    if (v) free(v->tag);
    free(v);
}

/* a search's visited list: one the index keeps for reuse (its list under mu), or a new one */
static vis *vis_take(nmz__mutex *mu, hnsw *h) {
    vis *v;
    nmz__mutex_lock(mu);
    v = h->free_vis;
    if (v) h->free_vis = v->next;
    nmz__mutex_unlock(mu);
    return vis_fit(v, h->n);
}

static void vis_give(nmz__mutex *mu, hnsw *h, vis *v) {
    if (!v) return;
    nmz__mutex_lock(mu);
    v->next = h->free_vis;
    h->free_vis = v;
    nmz__mutex_unlock(mu);
}

/* a heap of (distance, node): max-heap (the farthest on top) or min-heap */
typedef struct hent {
    float d;
    uint32_t n;
} hent;
typedef struct heap {
    hent *a;
    int64_t n, cap;
    int max;
} heap;

static int hless(const heap *q, hent x, hent y) { return q->max ? x.d > y.d : x.d < y.d; }

static int hpush(heap *q, float d, uint32_t n) {
    int64_t i;
    hent e;
    if (q->n == q->cap) {
        const int64_t nc = q->cap ? q->cap * 2 : 64;
        hent *a = realloc(q->a, (size_t)nc * sizeof *a);
        if (!a) return -1;
        q->a = a;
        q->cap = nc;
    }
    e.d = d;
    e.n = n;
    i = q->n++;
    while (i > 0 && hless(q, e, q->a[(i - 1) / 2])) {
        q->a[i] = q->a[(i - 1) / 2];
        i = (i - 1) / 2;
    }
    q->a[i] = e;
    return 0;
}

static hent hpop(heap *q) {
    hent top = q->a[0], last = q->a[--q->n];
    int64_t i = 0;
    for (;;) {
        int64_t k = 2 * i + 1;
        if (k >= q->n) break;
        if (k + 1 < q->n && hless(q, q->a[k + 1], q->a[k])) k++;
        if (!hless(q, q->a[k], last)) break;
        q->a[i] = q->a[k];
        i = k;
    }
    if (q->n > 0) q->a[i] = last;
    return top;
}

static uint32_t *links(const hnsw *h, int64_t i, int lc) { return lc == 0 ? HL0(h, i) : HUP(h, i) + (size_t)(lc - 1) * (size_t)(h->M + 1); }

/* node i's links at level lc to read: in place, or (other threads inserting: lk) a copy into buf taken under its lock */
static const uint32_t *links_read(const hnsw *h, int64_t i, int lc, hlocks *lk, uint32_t *buf) {
    const uint32_t *l = links(h, i, lc);
    if (!lk) return l;
    node_lock(lk, i);
    buf[0] = l[0];
    memcpy(buf + 1, l + 1, (size_t)l[0] * sizeof *buf);
    node_unlock(lk, i);
    return buf;
}

/* per thread: what an insertion or a search works in */
typedef struct hscratch {
    vis *v;
    heap W, C;
    hent *tmp, *eps;
    uint32_t *sel, *lbuf;
    int64_t eps_cap;
} hscratch;

static void scratch_free(hscratch *s) {
    vis_free(s->v);
    free(s->W.a);
    free(s->C.a);
    free(s->tmp);
    free(s->eps);
    free(s->sel);
    free(s->lbuf);
    memset(s, 0, sizeof *s);
}

static int scratch_init(hscratch *s, const hnsw *h) {
    const size_t k = (size_t)(h->M0 + 2 + h->efc);
    memset(s, 0, sizeof *s);
    if (!(s->tmp = malloc(k * sizeof *s->tmp)) || !(s->sel = malloc(k * sizeof *s->sel)) ||
        !(s->lbuf = malloc((size_t)(h->M0 + 1) * sizeof *s->lbuf))) {
        scratch_free(s);
        return -1;
    }
    return 0;
}

/* the ef nearest of q at level lc from the entries (W: a max-heap of at most ef, the result); skip: a removed node
 * is a path but not a result (mk: the marks, NULL: none) */
static int search_layer(const hnsw *h, const float *q, const hent *eps, int64_t n_ep, int64_t ef, int lc, vis *v, heap *W,
                        heap *C, const nmz_coll *mk, hlocks *lk, uint32_t *lbuf) {
    int64_t i;
    C->n = 0;
    C->max = 0;
    W->n = 0;
    W->max = 1;
    for (i = 0; i < n_ep; i++) {
        const uint32_t e = eps[i].n;
        if (v->tag[e] == v->gen) continue;
        v->tag[e] = v->gen;
        if (hpush(C, eps[i].d, e)) return -1;
        if (!mk || !is_gone(mk, HID(h, e))) {
            if (hpush(W, eps[i].d, e)) return -1;
            if (W->n > ef) hpop(W);
        }
    }
    while (C->n > 0) {
        const hent cur = hpop(C);
        const uint32_t *lk0;
        uint32_t k;
        if (W->n >= ef && cur.d > W->a[0].d) break;
        lk0 = links_read(h, cur.n, lc, lk, lbuf);
        for (k = 0; k < lk0[0]; k++) {
            const uint32_t e = lk0[1 + k];
            float d;
            if (v->tag[e] == v->gen) continue;
            v->tag[e] = v->gen;
            d = -dot(q, HV(h, e), h->D);
            if (W->n < ef || d < W->a[0].d) {
                if (hpush(C, d, e)) return -1;
                if (!mk || !is_gone(mk, HID(h, e))) {
                    if (hpush(W, d, e)) return -1;
                    if (W->n > ef) hpop(W);
                }
            }
        }
    }
    return 0;
}

/* the heuristic: from candidates (nearest first), those nearer to q than to any kept before, at most m */
static int64_t select_links(const hnsw *h, const hent *cand, int64_t n, int64_t m, uint32_t *out) {
    int64_t i, j, kept = 0;
    for (i = 0; i < n && kept < m; i++) {
        const float *cv = HV(h, cand[i].n);
        int ok = 1;
        for (j = 0; j < kept && ok; j++)
            if (-dot(cv, HV(h, out[j]), h->D) < cand[i].d) ok = 0;
        if (ok) out[kept++] = cand[i].n;
    }
    return kept;
}

static int by_dist(const void *a, const void *b) {
    const hent *x = a, *y = b;
    return x->d < y->d ? -1 : x->d > y->d ? 1 : (x->n > y->n) - (x->n < y->n);
}

/* node e at level lc gets a link to node q (pruned with the heuristic when it has too many), under e's lock */
static void link_back(hnsw *h, uint32_t e, uint32_t q, int lc, hent *tmp, uint32_t *sel, hlocks *lk) {
    uint32_t *l;
    const int64_t mx = lc == 0 ? h->M0 : h->M;
    int64_t k, kept;
    node_lock(lk, e);
    l = links(h, e, lc);
    for (k = 0; k < (int64_t)l[0]; k++)
        if (l[1 + k] == q) goto done;
    if ((int64_t)l[0] < mx) {
        l[1 + l[0]++] = q;
        goto done;
    }
    for (k = 0; k < (int64_t)l[0]; k++) {
        tmp[k].n = l[1 + k];
        tmp[k].d = -dot(HV(h, e), HV(h, l[1 + k]), h->D);
    }
    tmp[k].n = q;
    tmp[k].d = -dot(HV(h, e), HV(h, q), h->D);
    qsort(tmp, (size_t)(k + 1), sizeof *tmp, by_dist);
    kept = select_links(h, tmp, k + 1, mx, sel);
    l[0] = (uint32_t)kept;
    memcpy(l + 1, sel, (size_t)kept * sizeof *sel);
done:
    node_unlock(lk, e);
}

/* item id with vector x as node q (placed, not linked: nothing leads to it yet) */
static int place_node(hnsw *h, int64_t q, int64_t id, const float *x) {
    const int L = level_of(id, h->ml);
    memcpy(HV(h, q), x, (size_t)h->D * sizeof *x);
    HID(h, q) = id;
    HLEV(h, q) = (unsigned char)L;
    memset(HL0(h, q), 0, (size_t)(h->M0 + 1) * sizeof(uint32_t));
    HUP(h, q) = NULL;
    if (L > 0 && !(HUP(h, q) = calloc((size_t)L * (size_t)(h->M + 1), sizeof(uint32_t)))) return -1;
    h->node_of[id] = (uint32_t)q;
    return 0;
}

/* placed node q linked into the graph (other threads may link theirs at the same time: lk) */
static int link_node(hnsw *h, int64_t q, hlocks *lk, hscratch *s) {
    const float *x = HV(h, q);
    const int L = HLEV(h, q);
    int lc, top, hold = 0;
    int64_t entry, n_ep, nodes;
    hent ep;
#ifdef _OPENMP
    if (lk) omp_set_lock(&lk->glob);
#endif
    entry = h->entry;
    top = h->maxlev;
    if (entry < 0) { /* the first */
        h->entry = q;
        h->maxlev = L;
#ifdef _OPENMP
        if (lk) omp_unset_lock(&lk->glob);
#endif
        return 0;
    }
    hold = L > top; /* (a new top: the entry point waits for it) */
#ifdef _OPENMP
    if (lk && !hold) omp_unset_lock(&lk->glob);
#endif
    nodes = lk ? lk->n : h->n;
    if (!(s->v = vis_fit(s->v, nodes))) goto oom;
    ep.n = (uint32_t)entry;
    ep.d = -dot(x, HV(h, entry), h->D);
    for (lc = top; lc > L; lc--) { /* greedy down to the node's own top level */
        int moved = 1;
        while (moved) {
            const uint32_t *l = links_read(h, ep.n, lc, lk, s->lbuf);
            uint32_t k;
            moved = 0;
            for (k = 0; k < l[0]; k++) {
                const float d = -dot(x, HV(h, l[1 + k]), h->D);
                if (d < ep.d) {
                    ep.d = d;
                    ep.n = l[1 + k];
                    moved = 1;
                }
            }
        }
    }
    if (s->eps_cap < 1) {
        hent *e = realloc(s->eps, sizeof *e);
        if (!e) goto oom;
        s->eps = e;
        s->eps_cap = 1;
    }
    s->eps[0] = ep;
    n_ep = 1;
    for (lc = L < top ? L : top; lc >= 0; lc--) {
        int64_t k, nw, kept;
        uint32_t *mine;
        if (s->v->gen == UINT32_MAX) { /* (a new generation per level) */
            memset(s->v->tag, 0, (size_t)s->v->cap * sizeof *s->v->tag);
            s->v->gen = 0;
        }
        s->v->gen++;
        if (search_layer(h, x, s->eps, n_ep, h->efc, lc, s->v, &s->W, &s->C, NULL, lk, s->lbuf)) goto oom;
        nw = s->W.n;
        for (k = nw - 1; k >= 0; k--) s->tmp[k] = hpop(&s->W); /* nearest first */
        kept = select_links(h, s->tmp, nw, lc == 0 ? h->M0 : h->M, s->sel);
        node_lock(lk, q);
        mine = links(h, q, lc);
        mine[0] = (uint32_t)kept;
        memcpy(mine + 1, s->sel, (size_t)kept * sizeof *s->sel);
        node_unlock(lk, q);
        if (nw > s->eps_cap) {
            hent *e = realloc(s->eps, (size_t)nw * sizeof *e);
            if (!e) goto oom;
            s->eps = e;
            s->eps_cap = nw;
        }
        memcpy(s->eps, s->tmp, (size_t)nw * sizeof *s->eps);
        n_ep = nw;
        for (k = 0; k < kept; k++) {
            const uint32_t e = s->sel[k];
            link_back(h, e, (uint32_t)q, lc, s->tmp + nw, s->sel + kept, lk);
        }
    }
    if (hold) {
        h->maxlev = L;
        h->entry = q;
#ifdef _OPENMP
        if (lk) omp_unset_lock(&lk->glob);
#endif
    }
    return 0;
oom:
#ifdef _OPENMP
    if (lk && hold) omp_unset_lock(&lk->glob);
#endif
    return -1;
}

/* item id with vector x as a new node (the vector copied), on this thread alone */
static nmz_status hnsw_insert(nmz__mutex *mu, hnsw *h, int64_t id, const float *x) {
    const int64_t q = h->n;
    hscratch s;
    int r;
    if (q >= (int64_t)NONE32 - 1) return nmz__fail(NMZ_ERR_ARG, "an index holds at most %u items", NONE32 - 1);
    if (hnsw_node_room(h, q + 1) || hnsw_id_room(h, id + 1) || place_node(h, q, id, x))
        return nmz__fail(NMZ_ERR_NOMEM, "out of memory for the collection's index");
    h->n++;
    if (scratch_init(&s, h)) return nmz__fail(NMZ_ERR_NOMEM, "out of memory for the collection's index");
    nmz__mutex_lock(mu); /* (a visited list the index keeps) */
    s.v = h->free_vis;
    if (s.v) h->free_vis = s.v->next;
    nmz__mutex_unlock(mu);
    r = link_node(h, q, NULL, &s);
    if (s.v) vis_give(mu, h, s.v);
    s.v = NULL;
    scratch_free(&s);
    return r ? nmz__fail(NMZ_ERR_NOMEM, "out of memory for the collection's index") : NMZ_OK;
}

/* nodes first .. h->n - 1 (placed) linked, by the library's threads (nmz_threads) when there are many: each node
 * by one thread, the graph's links under the nodes' locks. 0, or -1 (memory). stop: polled between nodes (non-zero
 * stops: -2) */
static int link_many(hnsw *h, int64_t first, int (*stop)(void *), void *su) {
    const int64_t last = h->n;
    int threads = nmz_threads(), bad = 0;
    int64_t i;
    hlocks lk, *lkp = NULL;
    if (first >= last) return 0;
    if ((int64_t)threads > last - first) threads = (int)(last - first);
    if (threads < 1) threads = 1;
#ifdef _OPENMP
    if (threads > 1) {
        lk.n = h->n;
        if ((uint64_t)h->n > SIZE_MAX / sizeof *lk.node || !(lk.node = malloc((size_t)h->n * sizeof *lk.node))) return -1;
        for (i = 0; i < h->n; i++) omp_init_lock(&lk.node[i]);
        omp_init_lock(&lk.glob);
        lkp = &lk;
    }
#endif
    if (!lkp) {
        hscratch s;
        if (scratch_init(&s, h)) return -1;
        for (i = first; i < last && !bad; i++) {
            if (stop && stop(su)) bad = -2;
            else if (link_node(h, i, NULL, &s)) bad = -1;
        }
        scratch_free(&s);
        return bad;
    }
#ifdef _OPENMP
    {
        int64_t next = first;
        if (h->entry < 0) { /* the first node alone: the entry point */
            hscratch s;
            if (scratch_init(&s, h) || link_node(h, first, NULL, &s)) bad = -1;
            scratch_free(&s);
            next = first + 1;
        }
#pragma omp parallel num_threads(threads)
        {
            hscratch s;
            int mine_bad = scratch_init(&s, h) ? -1 : 0;
            for (;;) {
                int64_t q;
                int stopped = 0;
#pragma omp critical(nmz_coll_link_next)
                {
                    if (bad || mine_bad) q = last;
                    else if (stop && stop(su)) {
                        q = last;
                        stopped = 1;
                    } else {
                        q = next++;
                    }
                    if (stopped && !bad) bad = -2;
                }
                if (q >= last) break;
                if (link_node(h, q, lkp, &s)) mine_bad = -1;
            }
            scratch_free(&s);
            if (mine_bad) {
#pragma omp critical(nmz_coll_link_next)
                if (!bad) bad = mine_bad;
            }
        }
        for (i = 0; i < lk.n; i++) omp_destroy_lock(&lk.node[i]);
        omp_destroy_lock(&lk.glob);
        free(lk.node);
    }
#endif
    return bad;
}

/* the index's k nearest live items of q into hits (best first) */
static nmz_status hnsw_search(nmz_coll *c, hnsw *h, const float *q, int64_t k, nmz_coll_hit *hits, int64_t *n) {
    hent ep;
    heap W, C;
    vis *v;
    int lc;
    int64_t ef = c->p.hnsw_ef_search > k ? c->p.hnsw_ef_search : k, i, m;
    hent *res;
    *n = 0;
    if (h->entry < 0) return NMZ_OK;
    memset(&W, 0, sizeof W);
    memset(&C, 0, sizeof C);
    if (!(v = vis_take(c->mu, h))) return nmz__fail(NMZ_ERR_NOMEM, "out of memory for a search");
    ep.n = (uint32_t)h->entry;
    ep.d = -dot(q, HV(h, h->entry), h->D);
    for (lc = h->maxlev; lc > 0; lc--) {
        int moved = 1;
        while (moved) {
            const uint32_t *lk = links(h, ep.n, lc);
            uint32_t j;
            moved = 0;
            for (j = 0; j < lk[0]; j++) {
                const float d = -dot(q, HV(h, lk[1 + j]), h->D);
                if (d < ep.d) {
                    ep.d = d;
                    ep.n = lk[1 + j];
                    moved = 1;
                }
            }
        }
    }
    if (search_layer(h, q, &ep, 1, ef, 0, v, &W, &C, c, NULL, NULL)) {
        vis_give(c->mu, h, v);
        free(W.a);
        free(C.a);
        return nmz__fail(NMZ_ERR_NOMEM, "out of memory for a search");
    }
    vis_give(c->mu, h, v);
    free(C.a);
    m = W.n;
    if (!(res = malloc((size_t)(m > 0 ? m : 1) * sizeof *res))) {
        free(W.a);
        return nmz__fail(NMZ_ERR_NOMEM, "out of memory for a search");
    }
    for (i = m - 1; i >= 0; i--) res[i] = hpop(&W);
    free(W.a);
    /* nearest first, equal scores the smaller id first */
    for (i = 0; i < m && *n < k; i++) {
        hits[*n].id = HID(h, res[i].n);
        hits[*n].score = -res[i].d;
        (*n)++;
    }
    free(res);
    {
        int64_t a, b2;
        for (a = 1; a < *n; a++) { /* ties: by id (a short insertion pass) */
            nmz_coll_hit t = hits[a];
            for (b2 = a; b2 > 0 && hits[b2 - 1].score == t.score && hits[b2 - 1].id > t.id; b2--) hits[b2] = hits[b2 - 1];
            hits[b2] = t;
        }
    }
    return NMZ_OK;
}

/* ------------------------------------------------------------------------------------------------ open, create */

static nmz_coll *coll_alloc(const char *path, const nmz_coll_params *p) {
    nmz_coll *c = calloc(1, sizeof *c);
    if (!c) return NULL;
    c->p = p ? *p : nmz_coll_params_defaults();
    c->path = nmz__strdup(path);
    c->ipath = nmz__aprintf("%s.hnsw", path);
    c->mu = nmz__mutex_new();
    c->ixmu = nmz__mutex_new();
    if (!c->path || !c->ipath || !c->mu || !c->ixmu || source_index(c, "") != 0) {
        nmz_coll_close(c);
        return NULL;
    }
    return c;
}

nmz_coll_params nmz_coll_params_defaults(void) {
    nmz_coll_params p;
    p.hnsw_min_items = 20000;
    p.hnsw_m = 16;
    p.hnsw_ef_construction = 200;
    p.hnsw_ef_search = 100;
    p.hnsw_rebuild_removed = 20;
    p.compact_removed = 30;
    p.hnsw_background = 0;
    return p;
}

static nmz_status check_params(const nmz_coll_params *p) {
    if (!p) return NMZ_OK;
    if (p->hnsw_min_items < 0) return nmz__fail(NMZ_ERR_ARG, "hnsw_min_items is 0 or more (got %" PRId64 ")", p->hnsw_min_items);
    if (p->hnsw_m < 2) return nmz__fail(NMZ_ERR_ARG, "hnsw_m is 2 or more (got %" PRId64 ")", p->hnsw_m);
    if (p->hnsw_ef_construction < 1) return nmz__fail(NMZ_ERR_ARG, "hnsw_ef_construction is 1 or more (got %" PRId64 ")", p->hnsw_ef_construction);
    if (p->hnsw_ef_search < 1) return nmz__fail(NMZ_ERR_ARG, "hnsw_ef_search is 1 or more (got %" PRId64 ")", p->hnsw_ef_search);
    if (p->hnsw_rebuild_removed < 1 || p->hnsw_rebuild_removed > 100)
        return nmz__fail(NMZ_ERR_ARG, "hnsw_rebuild_removed is a percent, 1 to 100 (got %d)", p->hnsw_rebuild_removed);
    if (p->compact_removed < 0 || p->compact_removed > 100)
        return nmz__fail(NMZ_ERR_ARG, "compact_removed is a percent, 0 (never) to 100 (got %d)", p->compact_removed);
    return NMZ_OK;
}

static uint64_t new_file_id(const void *salt) {
    static volatile uint64_t counter;
    uint64_t z = (uint64_t)time(NULL) * 0x9E3779B97F4A7C15ULL ^ (uint64_t)(uintptr_t)salt ^ (uint64_t)clock();
    z += ++counter * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

/* the header bytes (malloc'd, *n of them) */
static unsigned char *head_bytes(const char *name, const char *fp, int64_t dim, int64_t version, int64_t created,
                                 int64_t next_base, uint64_t file_id, size_t *n) {
    const size_t ln = strlen(name), lf = strlen(fp), H = 64 + 4 + ln + 4 + lf + 4;
    unsigned char *h = calloc(1, H);
    if (!h) return NULL;
    memcpy(h, HEAD_MAGIC, 4);
    put32(h + 4, FORMAT_VERSION);
    put32(h + 8, (uint32_t)H);
    put32(h + 12, 0);
    put64(h + 16, (uint64_t)dim);
    put64(h + 24, (uint64_t)version);
    put64(h + 32, (uint64_t)created);
    put64(h + 40, (uint64_t)next_base);
    put64(h + 48, file_id);
    put64(h + 56, 0);
    put32(h + 64, (uint32_t)ln);
    memcpy(h + 68, name, ln);
    put32(h + 68 + ln, (uint32_t)lf);
    memcpy(h + 72 + ln, fp, lf);
    put32(h + H - 4, nmz__crc32(0, h, H - 4));
    *n = H;
    return h;
}

nmz_status nmz_coll_create(const char *path, const nmz_coll_model *m, const nmz_coll_params *p, nmz_coll **out) {
    nmz_coll *c;
    unsigned char *h;
    size_t n;
    FILE *f;
    nmz_status s;
    if (out) *out = NULL;
    if (!path || !m || !out) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    if (!little_endian()) return nmz__fail(NMZ_ERR_UNSUPPORTED, "collections need a little-endian machine");
    if ((s = check_params(p)) != NMZ_OK) return s;
    if (!m->name || !*m->name) return nmz__fail(NMZ_ERR_ARG, "a collection needs its model's name");
    if (m->dim < 1) return nmz__fail(NMZ_ERR_ARG, "a collection's vectors have 1 value or more (got %" PRId64 ")", m->dim);
    if (strlen(m->name) > UINT32_MAX / 2 || (m->fingerprint && strlen(m->fingerprint) > 64))
        return nmz__fail(NMZ_ERR_ARG, "the model's name or fingerprint is too long for a collection");
    if (nmz__is_file(path) || nmz__is_dir(path)) return nmz__fail(NMZ_ERR_STATE, "'%s' is there already: a collection is made as a new file", path);
    if (!(c = coll_alloc(path, p))) return nmz__fail(NMZ_ERR_NOMEM, "out of memory for a collection");
    c->name = nmz__strdup(m->name);
    c->fp = nmz__strdup(m->fingerprint ? m->fingerprint : "");
    c->dim = m->dim;
    c->version0 = m->version;
    c->created = c->changed = (int64_t)time(NULL);
    c->file_id = new_file_id(c);
    c->writable = 1;
    if (!c->name || !c->fp || !(h = head_bytes(c->name, c->fp, c->dim, c->version0, c->created, 0, c->file_id, &n))) {
        nmz_coll_close(c);
        return nmz__fail(NMZ_ERR_NOMEM, "out of memory for a collection");
    }
    if (!(f = nmz__fopen(path, "wb"))) {
        free(h);
        nmz_coll_close(c);
        return nmz__fail(NMZ_ERR_IO, "cannot make the collection '%s': %s", path, strerror(errno));
    }
    if (fwrite(h, 1, n, f) != n || nmz__fsync(f) != 0) {
        free(h);
        fclose(f);
        nmz__remove(path);
        nmz_coll_close(c);
        return nmz__fail(NMZ_ERR_IO, "cannot write the collection '%s'", path);
    }
    free(h);
    fclose(f);
    nmz__remove(c->ipath); /* (an index of a file that was there before) */
    c->hlen = c->end = (int64_t)n;
    if (!(c->f = nmz__fopen(path, "r+b"))) {
        nmz_coll_close(c);
        return nmz__fail(NMZ_ERR_IO, "cannot open the collection '%s': %s", path, strerror(errno));
    }
    *out = c;
    return NMZ_OK;
}

/* the record at off: its type and payload bytes, or 0 (no whole head there) */
static int rec_head(nmz_coll *c, int64_t off, int64_t size, int *type, uint64_t *plen) {
    unsigned char hd[REC_HEAD];
    if (size - off < REC_HEAD + REC_TAIL || read_at(c, off, hd, REC_HEAD) != NMZ_OK) return 0;
    if (memcmp(hd, REC_MAGIC, 4) || hd[5] || hd[6] || hd[7] || (hd[4] != REC_ITEMS && hd[4] != REC_REMOVE)) return 0;
    *type = hd[4];
    *plen = get64(hd + 8);
    return *plen <= (uint64_t)(size - off - REC_HEAD - REC_TAIL);
}

/* the CRC of the record at off (its payload of plen bytes) checked: 1 = right */
static int rec_crc_ok(nmz_coll *c, int64_t off, uint64_t plen) {
    unsigned char buf[65536], tail[4];
    uint32_t crc;
    uint64_t done = 0;
    if (read_at(c, off + 4, buf, 12) != NMZ_OK) return 0;
    crc = nmz__crc32(0, buf, 12);
    while (done < plen) {
        const size_t k = plen - done < sizeof buf ? (size_t)(plen - done) : sizeof buf;
        if (read_at(c, off + REC_HEAD + (int64_t)done, buf, k) != NMZ_OK) return 0;
        crc = nmz__crc32(crc, buf, k);
        done += k;
    }
    if (read_at(c, off + REC_HEAD + (int64_t)plen, tail, 4) != NMZ_OK) return 0;
    return get32(tail) == crc;
}

/* a block's record read into memory (its place, its ids' entries) */
static nmz_status load_items(nmz_coll *c, int64_t off, uint64_t plen) {
    unsigned char fx[BLOCK_FIXED], *pre = NULL;
    cblock bl;
    int64_t n, ns, i, pos;
    uint64_t sb, prelen;
    int64_t *smap = NULL;
    nmz_status s;
    if (plen < BLOCK_FIXED) return nmz__fail(NMZ_ERR_FORMAT, "the collection '%s' is damaged at byte %" PRId64 " (a short record)", c->path, off);
    if ((s = read_at(c, off + REC_HEAD, fx, BLOCK_FIXED)) != NMZ_OK) return s;
    memset(&bl, 0, sizeof bl);
    bl.rec = off;
    bl.first_id = (int64_t)get64(fx);
    n = get32(fx + 8);
    ns = get32(fx + 12);
    sb = get64(fx + 16);
    bl.version = (int64_t)get64(fx + 24);
    bl.time = (int64_t)get64(fx + 32);
    bl.n = n;
    prelen = sb + (bl.first_id < 0 ? (uint64_t)n * 8 : 0) + (uint64_t)n * 4;
    pos = BLOCK_FIXED + (int64_t)prelen;
    pos = (pos + 7) & ~(int64_t)7;
    bl.meta = off + REC_HEAD + pos;
    bl.vec = bl.meta + n * META_BYTES;
    bl.text = bl.vec + n * c->dim * 4;
    if (sb > plen || prelen > plen || bl.text > off + REC_HEAD + (int64_t)plen || ns > n + 1)
        return nmz__fail(NMZ_ERR_FORMAT, "the collection '%s' is damaged at byte %" PRId64 " (a record's sizes)", c->path, off);
    if (!(pre = malloc((size_t)prelen + 1)) || !(smap = malloc((size_t)(ns > 0 ? ns : 1) * sizeof *smap))) {
        free(pre);
        return nmz__fail(NMZ_ERR_NOMEM, "out of memory for the collection '%s'", c->path);
    }
    if ((s = read_at(c, off + REC_HEAD + BLOCK_FIXED, pre, (size_t)prelen)) != NMZ_OK) goto out;
    { /* its sources */
        uint64_t at = 0;
        for (i = 0; i < ns; i++) {
            uint32_t l;
            char *str;
            if (at + 4 > sb || (l = get32(pre + at), at + 4 + l > sb)) {
                s = nmz__fail(NMZ_ERR_FORMAT, "the collection '%s' is damaged at byte %" PRId64 " (a record's sources)", c->path, off);
                goto out;
            }
            if (!(str = malloc((size_t)l + 1))) {
                s = nmz__fail(NMZ_ERR_NOMEM, "out of memory for the collection '%s'", c->path);
                goto out;
            }
            memcpy(str, pre + at + 4, l);
            str[l] = '\0';
            smap[i] = source_index(c, str);
            free(str);
            if (smap[i] < 0) {
                s = nmz__last_status();
                goto out;
            }
            at += 4 + l;
        }
    }
    {
        const unsigned char *ids = pre + sb, *src = ids + (bl.first_id < 0 ? n * 8 : 0);
        int64_t hi = bl.first_id >= 0 ? bl.first_id + n : 0;
        for (i = 0; bl.first_id < 0 && i < n; i++)
            if ((int64_t)get64(ids + 8 * i) + 1 > hi) hi = (int64_t)get64(ids + 8 * i) + 1;
        if (bl.first_id < -1 || hi < 0) {
            s = nmz__fail(NMZ_ERR_FORMAT, "the collection '%s' is damaged at byte %" PRId64 " (its ids)", c->path, off);
            goto out;
        }
        if ((s = grow_ids(c, hi)) != NMZ_OK) goto out;
        if (bl.first_id < 0) {
            if (!(bl.ids = malloc((size_t)(n > 0 ? n : 1) * sizeof *bl.ids))) {
                s = nmz__fail(NMZ_ERR_NOMEM, "out of memory for the collection '%s'", c->path);
                goto out;
            }
            for (i = 0; i < n; i++) bl.ids[i] = (int64_t)get64(ids + 8 * i);
        }
        for (i = 0; i < n; i++) {
            const int64_t id = BID(&bl, i);
            const uint32_t si = get32(src + 4 * i);
            if (id < 0 || (si != NONE32 && si >= (uint32_t)ns) || c->loc[id].blk != NONE32) {
                s = nmz__fail(NMZ_ERR_FORMAT, "the collection '%s' is damaged at byte %" PRId64 " (an item's id or source)", c->path, off);
                goto out;
            }
            c->loc[id].blk = (uint32_t)c->nb;
            c->loc[id].at = (uint32_t)i;
            c->loc[id].src = si == NONE32 ? 0 : (uint32_t)smap[si];
            c->gone[id >> 3] &= (unsigned char)~(1u << (id & 7));
            c->scount[c->loc[id].src]++;
        }
        if (hi > c->next_id) c->next_id = hi;
    }
    bl.live = n;
    c->items += n;
    c->in_file += n;
    if (bl.time > c->changed) c->changed = bl.time;
    if ((s = add_block(c, &bl)) == NMZ_OK) bl.ids = NULL; /* (the block's now) */
out:
    free(bl.ids);
    free(pre);
    free(smap);
    return s;
}

static void mark_removed(nmz_coll *c, int64_t id) {
    cloc *l;
    if (is_gone(c, id)) return;
    l = &c->loc[id];
    set_gone(c, id);
    c->b[l->blk].live--;
    c->scount[l->src]--;
    c->items--;
    if (c->ix && id < c->ix->cap_id && c->ix->node_of[id] != NONE32) c->ix->marked++;
}

static nmz_status load_removals(nmz_coll *c, int64_t off, uint64_t plen) {
    unsigned char fx[16], buf[8192];
    uint64_t n, done = 0;
    int64_t t;
    nmz_status s;
    if (plen < 16) return nmz__fail(NMZ_ERR_FORMAT, "the collection '%s' is damaged at byte %" PRId64 " (a short record)", c->path, off);
    if ((s = read_at(c, off + REC_HEAD, fx, 16)) != NMZ_OK) return s;
    n = get64(fx);
    t = (int64_t)get64(fx + 8);
    if (n > (plen - 16) / 8) return nmz__fail(NMZ_ERR_FORMAT, "the collection '%s' is damaged at byte %" PRId64 " (removal marks)", c->path, off);
    while (done < n) {
        const uint64_t k = n - done < sizeof buf / 8 ? n - done : sizeof buf / 8;
        uint64_t i;
        if ((s = read_at(c, off + REC_HEAD + 16 + (int64_t)done * 8, buf, (size_t)k * 8)) != NMZ_OK) return s;
        for (i = 0; i < k; i++) mark_removed(c, (int64_t)get64(buf + 8 * i));
        done += k;
    }
    if (t > c->changed) c->changed = t;
    return NMZ_OK;
}

/* a valid record somewhere after off: 1 (the file is damaged in its middle, not cut at its end) */
static int record_after(nmz_coll *c, int64_t off, int64_t size) {
    unsigned char buf[65536];
    int64_t at = off + 1;
    while (at < size) {
        const size_t k = size - at < (int64_t)sizeof buf ? (size_t)(size - at) : sizeof buf;
        size_t i;
        if (read_at(c, at, buf, k) != NMZ_OK) return 0;
        for (i = 0; i + 4 <= k; i++)
            if (!memcmp(buf + i, REC_MAGIC, 4)) {
                int type;
                uint64_t plen;
                const int64_t r = at + (int64_t)i;
                if (rec_head(c, r, size, &type, &plen) && rec_crc_ok(c, r, plen)) return 1;
            }
        if (k < 4) break;
        at += (int64_t)k - 3;
    }
    return 0;
}

nmz_status nmz_coll_open(const char *path, const nmz_coll_params *p, int writable, nmz_coll **out) {
    nmz_coll *c;
    unsigned char fix[72], *h = NULL;
    int64_t size, off;
    uint32_t H, ln, lf;
    nmz_status s = NMZ_OK;
    if (out) *out = NULL;
    if (!path || !out) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    if (!little_endian()) return nmz__fail(NMZ_ERR_UNSUPPORTED, "collections need a little-endian machine");
    if ((s = check_params(p)) != NMZ_OK) return s;
    if (!nmz__is_file(path)) return nmz__fail(NMZ_ERR_IO, "there is no collection '%s'", path);
    if (!(c = coll_alloc(path, p))) return nmz__fail(NMZ_ERR_NOMEM, "out of memory for a collection");
    c->writable = writable != 0;
    if (!(c->f = nmz__fopen(path, writable ? "r+b" : "rb"))) {
        s = nmz__fail(NMZ_ERR_IO, "cannot open the collection '%s': %s", path, strerror(errno));
        goto fail;
    }
    size = nmz__fseek64(c->f, 0, SEEK_END) == 0 ? nmz__ftell64(c->f) : -1;
    if (size < 76 || read_at(c, 0, fix, 72) != NMZ_OK || memcmp(fix, HEAD_MAGIC, 4)) {
        s = nmz__fail(NMZ_ERR_FORMAT, "'%s' is not a NeuroMZ collection", path);
        goto fail;
    }
    if (get32(fix + 4) != FORMAT_VERSION) {
        s = nmz__fail(NMZ_ERR_FORMAT, "the collection '%s' is of format %u, which this library does not read (it reads %u)",
                      path, get32(fix + 4), FORMAT_VERSION);
        goto fail;
    }
    H = get32(fix + 8);
    if (H < 76 || H > size || !(h = malloc(H)) || read_at(c, 0, h, H) != NMZ_OK || nmz__crc32(0, h, H - 4) != get32(h + H - 4) ||
        (ln = get32(h + 64), (uint64_t)ln + 76 > H) || (lf = get32(h + 68 + ln), (uint64_t)ln + lf + 76 != H)) {
        s = h ? nmz__fail(NMZ_ERR_FORMAT, "the collection '%s' has a damaged header", path)
              : nmz__fail(NMZ_ERR_NOMEM, "out of memory for the collection '%s'", path);
        goto fail;
    }
    c->dim = (int64_t)get64(h + 16);
    c->version0 = (int64_t)get64(h + 24);
    c->created = c->changed = (int64_t)get64(h + 32);
    c->next_base = (int64_t)get64(h + 40);
    c->file_id = get64(h + 48);
    c->name = malloc((size_t)ln + 1);
    c->fp = malloc((size_t)lf + 1);
    if (!c->name || !c->fp) {
        s = nmz__fail(NMZ_ERR_NOMEM, "out of memory for the collection '%s'", path);
        goto fail;
    }
    memcpy(c->name, h + 68, ln);
    c->name[ln] = '\0';
    memcpy(c->fp, h + 72 + ln, lf);
    c->fp[lf] = '\0';
    if (c->dim < 1 || c->next_base < 0) {
        s = nmz__fail(NMZ_ERR_FORMAT, "the collection '%s' has a damaged header", path);
        goto fail;
    }
    c->hlen = H;
    if ((s = grow_ids(c, c->next_base)) != NMZ_OK) goto fail;
    c->next_id = c->next_base;
    for (off = H; off < size;) {
        int type;
        uint64_t plen;
        const int whole = rec_head(c, off, size, &type, &plen);
        const int64_t rend = whole ? off + REC_HEAD + (int64_t)plen + REC_TAIL : size;
        if (!whole || (rend == size && !rec_crc_ok(c, off, plen))) { /* the tail: an interrupted write, or damage */
            if (record_after(c, off, size)) {
                s = nmz__fail(NMZ_ERR_FORMAT, "the collection '%s' is damaged at byte %" PRId64 " (records follow it)", path, off);
                goto fail;
            }
            c->repaired = size - off;
            break;
        }
        s = type == REC_ITEMS ? load_items(c, off, plen) : load_removals(c, off, plen);
        if (s != NMZ_OK) goto fail;
        off = rend;
    }
    c->end = off;
    if (c->repaired && writable && nmz__ftruncate(c->f, c->end) != 0) {
        s = nmz__fail(NMZ_ERR_IO, "cannot cut the interrupted write off the collection '%s': %s", path, strerror(errno));
        goto fail;
    }
    free(h);
    *out = c;
    return NMZ_OK;
fail:
    free(h);
    nmz_coll_close(c);
    return s;
}

nmz_status nmz_coll_set_params(nmz_coll *c, const nmz_coll_params *p) {
    nmz_status s;
    if (!c || !p) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    if ((s = check_params(p)) != NMZ_OK) return s;
    c->p = *p;
    c->ix_tried = 0;
    return NMZ_OK;
}

nmz_status nmz_coll_model_of(const nmz_coll *c, nmz_coll_model *out) {
    if (!c || !out) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    out->name = c->name;
    out->version = c->version0;
    out->fingerprint = c->fp;
    out->dim = c->dim;
    if (c->nb > 0) out->version = c->b[c->nb - 1].version;
    return NMZ_OK;
}

nmz_status nmz_coll_check_model(const nmz_coll *c, const nmz_coll_model *m) {
    if (!c || !m || !m->name) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    if (strcmp(c->name, m->name))
        return nmz__fail(NMZ_ERR_STATE, "its vectors were made by the model '%s' (%" PRId64 " values each), not by '%s': use '%s', or make a collection of '%s'",
                         c->name, c->dim, m->name, c->name, m->name);
    if (m->dim != c->dim)
        return nmz__fail(NMZ_ERR_STATE, "its vectors were made by '%s' with %" PRId64 " values each; '%s' now makes %" PRId64 ": the model changed its size, so its vectors no longer compare (make a new collection)",
                         c->name, c->dim, m->name, m->dim);
    if (m->fingerprint && *m->fingerprint && *c->fp && strcmp(m->fingerprint, c->fp))
        return nmz__fail(NMZ_ERR_STATE, "its vectors were made by another model called '%s' (another structure or tokenizer): use that model, or make a new collection", c->name);
    return NMZ_OK;
}

/* ------------------------------------------------------------------------------------------------ writing */

typedef struct wcrc {
    FILE *f;
    uint32_t crc;
    int err;
} wcrc;

static void wput(wcrc *w, const void *p, size_t n) {
    if (w->err || n == 0) return;
    w->crc = nmz__crc32(w->crc, p, n);
    if (fwrite(p, 1, n, w->f) != n) w->err = 1;
}

/* a record appended: its head, its payload from the pieces, its CRC; on the disk before it counts */
static nmz_status append_record(nmz_coll *c, int type, uint64_t plen, void (*body)(wcrc *, void *), void *user) {
    unsigned char hd[REC_HEAD], tl[4];
    wcrc w;
    if (!c->writable) return nmz__fail(NMZ_ERR_STATE, "the collection '%s' was opened to be read", c->path);
    memcpy(hd, REC_MAGIC, 4);
    hd[4] = (unsigned char)type;
    hd[5] = hd[6] = hd[7] = 0;
    put64(hd + 8, plen);
    if (nmz__fseek64(c->f, c->end, SEEK_SET) != 0) return nmz__fail(NMZ_ERR_IO, "cannot write the collection '%s'", c->path);
    w.f = c->f;
    w.err = fwrite(hd, 1, REC_HEAD, c->f) != REC_HEAD;
    w.crc = nmz__crc32(0, hd + 4, 12);
    body(&w, user);
    put32(tl, w.crc);
    if (!w.err && fwrite(tl, 1, 4, c->f) != 4) w.err = 1;
    if (!w.err && nmz__fsync(c->f) != 0) w.err = 1;
    if (w.err || nmz__ftell64(c->f) != c->end + REC_HEAD + (int64_t)plen + REC_TAIL) {
        const int e = errno;
        nmz__ftruncate(c->f, c->end); /* (what was written goes; opening would drop it anyway) */
        return nmz__fail(NMZ_ERR_IO, "cannot write the collection '%s': %s", c->path, e ? strerror(e) : "short write");
    }
    c->end += REC_HEAD + (int64_t)plen + REC_TAIL;
    c->changed = (int64_t)time(NULL);
    return NMZ_OK;
}

typedef struct items_body {
    const nmz_coll *c;
    const nmz_coll_new *it;
    const int64_t *ids;     /* NULL: first_id on */
    int64_t n, first_id, version, time, ns;
    const char **srcs;      /* the block's sources */
    const uint32_t *sidx;   /* per item: its source in srcs */
    uint64_t sb, prelen, pad;
    const float *const *vecs; /* per item: its vector (compaction: read from the file); NULL: it->vec */
} items_body;

static void items_write(wcrc *w, void *user) {
    items_body *b = user;
    unsigned char fx[BLOCK_FIXED], t[META_BYTES], z[8] = {0};
    int64_t i;
    uint64_t at = 0;
    put64(fx, (uint64_t)(b->ids ? -1 : b->first_id));
    put32(fx + 8, (uint32_t)b->n);
    put32(fx + 12, (uint32_t)b->ns);
    put64(fx + 16, b->sb);
    put64(fx + 24, (uint64_t)b->version);
    put64(fx + 32, (uint64_t)b->time);
    wput(w, fx, BLOCK_FIXED);
    for (i = 0; i < b->ns; i++) {
        const uint32_t l = (uint32_t)strlen(b->srcs[i]);
        put32(t, l);
        wput(w, t, 4);
        wput(w, b->srcs[i], l);
    }
    for (i = 0; b->ids && i < b->n; i++) {
        put64(t, (uint64_t)b->ids[i]);
        wput(w, t, 8);
    }
    for (i = 0; i < b->n; i++) {
        put32(t, b->sidx[i]);
        wput(w, t, 4);
    }
    wput(w, z, (size_t)b->pad);
    for (i = 0; i < b->n; i++) {
        put64(t, (uint64_t)b->it[i].start);
        put64(t + 8, (uint64_t)b->it[i].end);
        put64(t + 16, (uint64_t)b->it[i].line);
        put64(t + 24, at);
        put64(t + 32, (uint64_t)b->it[i].len);
        wput(w, t, META_BYTES);
        at += b->it[i].len;
    }
    for (i = 0; i < b->n; i++) wput(w, b->vecs ? b->vecs[i] : b->it[i].vec, (size_t)b->c->dim * 4);
    for (i = 0; i < b->n; i++) wput(w, b->it[i].text, b->it[i].len);
}

/* the items as a block record (ids: NULL for new ones from next_id); its place kept in memory */
static nmz_status write_items(nmz_coll *c, const nmz_coll_new *it, const int64_t *ids, int64_t n, int64_t version,
                              const float *const *vecs, int64_t *first) {
    items_body b;
    const char **srcs = NULL;
    uint32_t *sidx = NULL;
    int64_t i, j, ns = 0, pos, rec = c->end, base = c->next_id, hi;
    uint64_t texts = 0, plen;
    nmz_status s;
    memset(&b, 0, sizeof b);
    if (!(srcs = malloc((size_t)n * sizeof *srcs)) || !(sidx = malloc((size_t)n * sizeof *sidx))) {
        free(srcs);
        return nmz__fail(NMZ_ERR_NOMEM, "out of memory for %" PRId64 " items", n);
    }
    b.sb = 0;
    for (i = 0; i < n; i++) { /* the block's own sources (few: a file's chunks share one) */
        const char *src = it[i].source ? it[i].source : "";
        if (!*src) {
            sidx[i] = NONE32;
            continue;
        }
        for (j = ns - 1; j >= 0 && strcmp(srcs[j], src); j--) {
        }
        if (j < 0) {
            j = ns;
            srcs[ns++] = src;
            b.sb += 4 + strlen(src);
        }
        sidx[i] = (uint32_t)j;
        texts += it[i].len;
    }
    for (i = 0; i < n; i++)
        if (!*(it[i].source ? it[i].source : "")) texts += it[i].len;
    pos = BLOCK_FIXED + (int64_t)b.sb + (ids ? n * 8 : 0) + n * 4;
    b.pad = (uint64_t)(((pos + 7) & ~(int64_t)7) - pos);
    plen = (uint64_t)pos + b.pad + (uint64_t)n * META_BYTES + (uint64_t)n * (uint64_t)c->dim * 4 + texts;
    hi = ids ? 0 : base + n;
    for (i = 0; ids && i < n; i++)
        if (ids[i] + 1 > hi) hi = ids[i] + 1;
    if ((s = grow_ids(c, hi > c->next_id ? hi : c->next_id)) != NMZ_OK) goto out;
    b.c = c;
    b.it = it;
    b.ids = ids;
    b.n = n;
    b.first_id = base;
    b.version = version;
    b.time = (int64_t)time(NULL);
    b.ns = ns;
    b.srcs = srcs;
    b.sidx = sidx;
    b.vecs = vecs;
    if ((s = append_record(c, REC_ITEMS, plen, items_write, &b)) != NMZ_OK) goto out;
    { /* in memory as opening would read it */
        cblock bl;
        memset(&bl, 0, sizeof bl);
        bl.rec = rec;
        bl.first_id = ids ? -1 : base;
        bl.n = bl.live = n;
        bl.version = version;
        bl.time = b.time;
        bl.meta = rec + REC_HEAD + pos + (int64_t)b.pad;
        bl.vec = bl.meta + n * META_BYTES;
        bl.text = bl.vec + n * c->dim * 4;
        if (ids) {
            if (!(bl.ids = malloc((size_t)n * sizeof *bl.ids))) {
                s = nmz__fail(NMZ_ERR_NOMEM, "out of memory for %" PRId64 " items", n);
                goto out;
            }
            memcpy(bl.ids, ids, (size_t)n * sizeof *bl.ids);
        }
        if ((s = add_block(c, &bl)) != NMZ_OK) { /* (in the file: the next open reads it) */
            free(bl.ids);
            goto out;
        }
        for (i = 0; i < n; i++) {
            const int64_t id = ids ? ids[i] : base + i;
            const int64_t g = sidx[i] == NONE32 ? 0 : source_index(c, srcs[sidx[i]]);
            if (g < 0) {
                s = nmz__last_status();
                goto out;
            }
            c->loc[id].blk = (uint32_t)(c->nb - 1);
            c->loc[id].at = (uint32_t)i;
            c->loc[id].src = (uint32_t)g;
            c->gone[id >> 3] &= (unsigned char)~(1u << (id & 7));
            c->scount[g]++;
        }
        if (hi > c->next_id) c->next_id = hi;
        c->items += n;
        c->in_file += n;
    }
    if (first) *first = ids ? (n ? ids[0] : -1) : base;
out:
    free(srcs);
    free(sidx);
    return s;
}

/* ------------------------------------------------------------------------------------------------ the index */

/* what the index is built from: the collection itself (under its lock: mu), or a build's copy of it (its own file) */
typedef struct cview {
    FILE *f;
    nmz__mutex *mu;
    const char *path, *ipath;
    const cblock *b;
    int64_t nb;
    const unsigned char *gone;
    int64_t next_id, end, items, dim;
    uint64_t file_id;
} cview;

static cview view_of(nmz_coll *c) {
    cview v;
    v.f = c->f;
    v.mu = c->mu;
    v.path = c->path;
    v.ipath = c->ipath;
    v.b = c->b;
    v.nb = c->nb;
    v.gone = c->gone;
    v.next_id = c->next_id;
    v.end = c->end;
    v.items = c->items;
    v.dim = c->dim;
    v.file_id = c->file_id;
    return v;
}

static int v_gone(const cview *v, int64_t id) { return id < 0 || id >= v->next_id || (v->gone[id >> 3] >> (id & 7) & 1); }

struct nmz_coll_build {
    cview v;               /* the collection as begin (or refresh) saw it: the copies below, its own file */
    cblock *b;             /* (their ids copied) */
    unsigned char *gone;
    nmz_coll_params p;
    hnsw *h;               /* the graph so far */
    int64_t have_next;     /* the ids below it are in h (or were removed when they were looked at) */
    int saved;             /* the index file holds h as it is */
    int threads;
    nmz_status st;         /* run's failure, and why */
    char *why;
    nmz__mutex *mu;        /* cancel */
    int cancel;
    char *path, *ipath;    /* (its own: a build may outlive its collection, to be abandoned) */
};

static nmz_status ix_fail(nmz_coll *c, nmz_status s) {
    free(c->ix_why);
    c->ix_why = nmz__strdup(nmz_last_error());
    c->ix_tried = 1;
    return s;
}

/* memory an index of `nodes` takes (and, built by threads, their locks) */
static size_t ix_need(int64_t dim, int64_t M, int64_t next_id, int64_t nodes, int threads) {
    size_t n = nmz__add_sat(nmz__mul_sat((size_t)(nodes > 0 ? nodes : 0), node_bytes(dim, M)), (size_t)(next_id > 0 ? next_id : 0) * 4);
#ifdef _OPENMP
    if (threads > 1) n = nmz__add_sat(n, nmz__mul_sat((size_t)(nodes > 0 ? nodes : 0), sizeof(omp_lock_t)));
#else
    (void)threads;
#endif
    return n;
}

static nmz_status ix_memory(int64_t dim, int64_t M, int64_t next_id, int64_t nodes, int threads) {
    const size_t need = ix_need(dim, M, next_id, nodes, threads);
    char *why;
    nmz_status s = nmz__host_memory_check(need, "the collection's index");
    if (s != NMZ_ERR_NOMEM) return s;
    why = nmz__strdup(nmz_last_error());
    s = nmz__fail(NMZ_ERR_NOMEM, "%s (%" PRId64 " items of %" PRId64 " values): an exact search does not need it (it reads the vectors from the file)",
                  why ? why : "the collection's index does not fit in memory", nodes, dim);
    free(why);
    return s;
}

/* every live item's vector from id from_id on (with_gone: the removed ones still in the file too), in file order:
 * fn(user, id, vec) (the file read a block at a time, under the view's lock) */
static nmz_status each_vector(const cview *cv, int64_t from_id, int with_gone, nmz_status (*fn)(void *, int64_t, const float *),
                              void *user) {
    int64_t b, i, cap = 0;
    float *buf = NULL;
    nmz_status s = NMZ_OK;
    for (b = 0; b < cv->nb && s == NMZ_OK; b++) {
        const cblock *bl = &cv->b[b];
        int64_t chunk = bl->n, at;
        if (bl->live == 0 && !with_gone) continue;
        if (!bl->ids && bl->first_id + bl->n <= from_id) continue;
        if (chunk > 4096) chunk = 4096;
        if (chunk > cap) {
            float *nbuf = realloc(buf, (size_t)chunk * (size_t)cv->dim * sizeof *nbuf);
            if (!nbuf) {
                s = nmz__fail(NMZ_ERR_NOMEM, "out of memory for the vectors");
                break;
            }
            buf = nbuf;
            cap = chunk;
        }
        for (at = 0; at < bl->n && s == NMZ_OK; at += chunk) {
            const int64_t k = bl->n - at < chunk ? bl->n - at : chunk;
            if (cv->mu) nmz__mutex_lock(cv->mu);
            if (nmz__fseek64(cv->f, bl->vec + at * cv->dim * 4, SEEK_SET) != 0 ||
                fread(buf, 1, (size_t)k * (size_t)cv->dim * 4, cv->f) != (size_t)k * (size_t)cv->dim * 4)
                s = nmz__fail(NMZ_ERR_IO, "cannot read the collection '%s' at byte %" PRId64, cv->path, bl->vec + at * cv->dim * 4);
            if (cv->mu) nmz__mutex_unlock(cv->mu);
            for (i = 0; i < k && s == NMZ_OK; i++) {
                const int64_t id = BID(bl, at + i);
                if (id < from_id || (!with_gone && v_gone(cv, id))) continue;
                s = fn(user, id, buf + i * cv->dim);
            }
        }
    }
    free(buf);
    return s;
}

/* an item placed as a new node of h (linked later), unless it is there */
static nmz_status place_fn(void *user, int64_t id, const float *v) {
    hnsw *h = user;
    if (id < h->cap_id && h->node_of[id] != NONE32) return NMZ_OK;
    if (h->n >= (int64_t)NONE32 - 1) return nmz__fail(NMZ_ERR_ARG, "an index holds at most %u items", NONE32 - 1);
    if (hnsw_node_room(h, h->n + 1) || hnsw_id_room(h, id + 1) || place_node(h, h->n, id, v))
        return nmz__fail(NMZ_ERR_NOMEM, "out of memory for the collection's index");
    h->n++;
    return NMZ_OK;
}

/* the vectors of the index's nodes read from the collection (the removed items' still in it too: they are paths);
 * filled: a byte per node, set */
typedef struct fill_ctx {
    hnsw *h;
    unsigned char *filled;
} fill_ctx;

static nmz_status fill_fn(void *user, int64_t id, const float *v) {
    fill_ctx *x = user;
    hnsw *h = x->h;
    if (id < h->cap_id && h->node_of[id] != NONE32) {
        memcpy(HV(h, h->node_of[id]), v, (size_t)h->D * 4);
        x->filled[h->node_of[id]] = 1;
    }
    return NMZ_OK;
}

/* the index file read: 0, -1 (missing, of another file, damaged: built again) or -2 (no memory for it); *filled: a
 * byte per node, 1 for those whose vectors it carries (malloc'd) */
static int ix_read(const cview *cv, int threads, hnsw **out, unsigned char **filled) {
    FILE *f = nmz__fopen(cv->ipath, "rb");
    unsigned char hd[96];
    int64_t n, i, size;
    hnsw *h = NULL;
    unsigned char *all = NULL;
    uint32_t crc;
    size_t len;
    *out = NULL;
    *filled = NULL;
    if (!f) return -1;
    size = nmz__fseek64(f, 0, SEEK_END) == 0 ? nmz__ftell64(f) : -1;
    if (size < 108 || nmz__fseek64(f, 0, SEEK_SET) != 0 || fread(hd, 1, 96, f) != 96 || memcmp(hd, IDX_MAGIC, 4) ||
        get32(hd + 4) != FORMAT_VERSION || (int64_t)get64(hd + 16) != cv->dim || get64(hd + 80) != cv->file_id ||
        (int64_t)get64(hd + 64) > cv->end || (int64_t)get64(hd + 72) > cv->next_id)
        goto bad;
    n = (int64_t)get64(hd + 40);
    if (n < 0 || n > (int64_t)NONE32 - 2) goto bad;
    if (!(h = hnsw_new(cv->dim, (int64_t)get64(hd + 24), (int64_t)get64(hd + 32)))) goto bad;
    if (h->M != (int64_t)get64(hd + 24)) goto bad;
    len = (size_t)(size - 96);
    if (nmz__host_memory_check(nmz__add_sat(len, ix_need(cv->dim, h->M, cv->next_id, cv->items > n ? cv->items : n, threads)),
                               "the collection's index") != NMZ_OK) {
        fclose(f);
        hnsw_free(h);
        return -2;
    }
    if (!(all = malloc(len)) || fread(all, 1, len, f) != len) goto bad;
    crc = nmz__crc32(nmz__crc32(0, hd, 96), all, len - 4);
    if (crc != get32(all + len - 4)) goto bad;
    h->entry = (int64_t)get64(hd + 48);
    h->maxlev = (int)get64(hd + 56);
    h->covered_bytes = (int64_t)get64(hd + 64);
    h->covered_next = (int64_t)get64(hd + 72);
    if (hnsw_node_room(h, n) || hnsw_id_room(h, cv->next_id > 0 ? cv->next_id : 1)) goto bad;
    {
        const unsigned char *p = all, *e = all + len - 4;
        for (i = 0; i < n; i++) {
            int64_t id;
            if (p + 9 > e) goto bad;
            id = (int64_t)get64(p);
            if (id < 0 || id >= h->covered_next || h->node_of[id] != NONE32) goto bad;
            HID(h, i) = id;
            HLEV(h, i) = p[8];
            HUP(h, i) = NULL;
            h->node_of[id] = (uint32_t)i;
            p += 9;
        }
        h->n = n;
        for (i = 0; i < n; i++) {
            uint32_t *l = HL0(h, i), k;
            if (p + 4 * (h->M0 + 1) > e) goto bad;
            for (k = 0; k < (uint32_t)(h->M0 + 1); k++) l[k] = get32(p + 4 * k);
            if (l[0] > (uint32_t)h->M0) goto bad;
            for (k = 0; k < l[0]; k++)
                if (l[1 + k] >= (uint32_t)n) goto bad;
            p += 4 * (h->M0 + 1);
        }
        for (i = 0; i < n; i++) {
            const int L = HLEV(h, i);
            uint32_t *u, k;
            int64_t q;
            if (!L) continue;
            if (p + 4 * (size_t)L * (size_t)(h->M + 1) > e || !(u = malloc((size_t)L * (size_t)(h->M + 1) * 4))) goto bad;
            HUP(h, i) = u;
            for (q = 0; q < (int64_t)L * (h->M + 1); q++) u[q] = get32(p + 4 * q);
            for (q = 0; q < L; q++) {
                if (u[q * (h->M + 1)] > (uint32_t)h->M) goto bad;
                for (k = 0; k < u[q * (h->M + 1)]; k++)
                    if (u[q * (h->M + 1) + 1 + k] >= (uint32_t)n) goto bad;
            }
            p += 4 * (size_t)L * (size_t)(h->M + 1);
        }
        { /* the vectors of the removed items' nodes (a compaction takes them out of the collection) */
            uint64_t cnt, k;
            if (p + 8 > e || !(*filled = calloc((size_t)(n > 0 ? n : 1), 1))) goto bad;
            cnt = get64(p);
            p += 8;
            if (cnt > (uint64_t)n || (uint64_t)(e - p) / (4 + 4 * (uint64_t)h->D) < cnt) goto bad;
            for (k = 0; k < cnt; k++) {
                const uint32_t q = get32(p);
                int64_t j;
                float *x;
                if (q >= (uint32_t)n || (*filled)[q]) goto bad;
                x = HV(h, q);
                for (j = 0; j < h->D; j++) {
                    const uint32_t bits = get32(p + 4 + 4 * j);
                    memcpy(&x[j], &bits, 4);
                }
                (*filled)[q] = 1;
                p += 4 + 4 * (size_t)h->D;
            }
        }
        if (p != e || (n > 0 && (h->entry < 0 || h->entry >= n || h->maxlev != HLEV(h, h->entry))) || (n == 0 && h->entry != -1)) goto bad;
    }
    free(all);
    fclose(f);
    *out = h;
    return 0;
bad:
    free(all);
    fclose(f);
    hnsw_free(h);
    free(*filled);
    *filled = NULL;
    return -1;
}

static void wr32(wcrc *w, uint32_t v) {
    unsigned char b[4];
    put32(b, v);
    wput(w, b, 4);
}

/* graph h as the index file for the collection's state gv (its end, next id, identity; the removed items' nodes carry
 * their vectors): a new file of a name of its own (a reader and a writer may both write one) renamed over the old in
 * one step */
static nmz_status ix_write_file(const cview *gv, hnsw *h) {
    const char *ipath = gv->ipath;
    const int64_t end = gv->end, next_id = gv->next_id;
    const uint64_t file_id = gv->file_id;
    uint64_t carried = 0;
    char *tmp;
    FILE *f;
    wcrc w;
    unsigned char hd[96], b[9];
    int64_t i, q;
    if (!(tmp = nmz__aprintf("%s.%016" PRIx64 ".tmp", ipath, new_file_id(h)))) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    if (!(f = nmz__fopen(tmp, "wb"))) {
        nmz_status s = nmz__fail(NMZ_ERR_IO, "cannot write the collection's index '%s': %s", tmp, strerror(errno));
        free(tmp);
        return s;
    }
    memset(hd, 0, sizeof hd);
    memcpy(hd, IDX_MAGIC, 4);
    put32(hd + 4, FORMAT_VERSION);
    put64(hd + 16, (uint64_t)h->D);
    put64(hd + 24, (uint64_t)h->M);
    put64(hd + 32, (uint64_t)h->efc);
    put64(hd + 40, (uint64_t)h->n);
    put64(hd + 48, (uint64_t)h->entry);
    put64(hd + 56, (uint64_t)h->maxlev);
    put64(hd + 64, (uint64_t)end);
    put64(hd + 72, (uint64_t)next_id);
    put64(hd + 80, file_id);
    w.f = f;
    w.crc = 0;
    w.err = 0;
    wput(&w, hd, 96);
    for (i = 0; i < h->n; i++) {
        put64(b, (uint64_t)HID(h, i));
        b[8] = HLEV(h, i);
        wput(&w, b, 9);
    }
    for (i = 0; i < h->n; i++) { /* (the count, the links, then 0: not what a pruned list left there) */
        const uint32_t *l = HL0(h, i);
        for (q = 0; q <= h->M0; q++) wr32(&w, q == 0 || q <= (int64_t)l[0] ? l[q] : 0);
    }
    for (i = 0; i < h->n; i++) {
        const uint32_t *u = HUP(h, i);
        int64_t lv;
        for (lv = 0; u && lv < HLEV(h, i); lv++) {
            const uint32_t *x = u + lv * (h->M + 1);
            for (q = 0; q <= h->M; q++) wr32(&w, q == 0 || q <= (int64_t)x[0] ? x[q] : 0);
        }
    }
    for (i = 0; i < h->n; i++) carried += v_gone(gv, HID(h, i)) != 0;
    {
        unsigned char c8[8];
        put64(c8, carried);
        wput(&w, c8, 8);
    }
    for (i = 0; i < h->n; i++) {
        const float *x = HV(h, i);
        if (!v_gone(gv, HID(h, i))) continue;
        wr32(&w, (uint32_t)i);
        for (q = 0; q < h->D; q++) {
            uint32_t bits;
            memcpy(&bits, &x[q], 4);
            wr32(&w, bits);
        }
    }
    {
        unsigned char t[4];
        put32(t, w.crc);
        if (!w.err && fwrite(t, 1, 4, f) != 4) w.err = 1;
    }
    if (!w.err && nmz__fsync(f) != 0) w.err = 1;
    if (fclose(f) != 0) w.err = 1;
    if (!w.err && nmz__rename(tmp, ipath) != 0) w.err = 1; /* (over the old one: nmz__rename replaces it) */
    if (w.err) {
        nmz__remove(tmp);
        free(tmp);
        return nmz__fail(NMZ_ERR_IO, "cannot write the collection's index '%s'", ipath);
    }
    free(tmp);
    h->covered_bytes = end;
    h->covered_next = next_id;
    return NMZ_OK;
}

static int want_index(const nmz_coll *c) { return c->items > 0 && c->items >= c->p.hnsw_min_items; }

static int rebuild_due(const nmz_coll *c) {
    return c->ix && c->ix->n > 0 && c->ix->marked * 100 > (int64_t)c->p.hnsw_rebuild_removed * c->ix->n;
}

static int is_building(nmz_coll *c) {
    int b;
    nmz__mutex_lock(c->mu);
    b = c->building;
    nmz__mutex_unlock(c->mu);
    return b;
}

static void build_free(nmz_coll_build *b) {
    int64_t i;
    if (!b) return;
    if (b->v.f) fclose(b->v.f);
    for (i = 0; b->b && i < b->v.nb; i++) free(b->b[i].ids);
    free(b->b);
    free(b->gone);
    hnsw_free(b->h);
    free(b->why);
    free(b->path);
    free(b->ipath);
    nmz__mutex_free(b->mu);
    free(b);
}

/* the build's copy of the collection as it is now (its blocks, their ids, the removed bits) */
static nmz_status build_copy(nmz_coll_build *b, nmz_coll *c) {
    cblock *nb = NULL;
    unsigned char *g = NULL;
    const size_t gbytes = (size_t)(c->next_id + 7) / 8 + 1;
    int64_t i;
    if (!(nb = calloc((size_t)(c->nb > 0 ? c->nb : 1), sizeof *nb)) || !(g = malloc(gbytes))) {
        free(nb);
        return nmz__fail(NMZ_ERR_NOMEM, "out of memory for the collection's index");
    }
    for (i = 0; i < c->nb; i++) {
        nb[i] = c->b[i];
        nb[i].ids = NULL;
        if (c->b[i].ids) {
            if (!(nb[i].ids = malloc((size_t)c->b[i].n * sizeof *nb[i].ids))) {
                while (i-- > 0) free(nb[i].ids);
                free(nb);
                free(g);
                return nmz__fail(NMZ_ERR_NOMEM, "out of memory for the collection's index");
            }
            memcpy(nb[i].ids, c->b[i].ids, (size_t)c->b[i].n * sizeof *nb[i].ids);
        }
    }
    memcpy(g, c->gone, gbytes - 1);
    g[gbytes - 1] = 0xFF;
    for (i = 0; b->b && i < b->v.nb; i++) free(b->b[i].ids);
    free(b->b);
    free(b->gone);
    b->b = nb;
    b->gone = g;
    b->v.b = nb;
    b->v.nb = c->nb;
    b->v.gone = g;
    b->v.next_id = c->next_id;
    b->v.end = c->end;
    b->v.items = c->items;
    b->v.dim = c->dim;
    b->v.file_id = c->file_id;
    return NMZ_OK;
}

nmz_status nmz_coll_index_begin(nmz_coll *c, nmz_coll_build **out) {
    nmz_coll_build *b;
    nmz_status s;
    if (out) *out = NULL;
    if (!c || !out) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    nmz__mutex_lock(c->mu);
    if (c->building) {
        nmz__mutex_unlock(c->mu);
        return nmz__fail(NMZ_ERR_STATE, "the index of the collection '%s' is being built already", c->path);
    }
    c->building = 1;
    nmz__mutex_unlock(c->mu);
    if (!(b = calloc(1, sizeof *b)) || !(b->mu = nmz__mutex_new())) {
        free(b);
        s = nmz__fail(NMZ_ERR_NOMEM, "out of memory for the collection's index");
        goto fail;
    }
    b->p = c->p;
    if (!(b->path = nmz__strdup(c->path)) || !(b->ipath = nmz__strdup(c->ipath))) {
        s = nmz__fail(NMZ_ERR_NOMEM, "out of memory for the collection's index");
        goto fail;
    }
    b->v.path = b->path;
    b->v.ipath = b->ipath;
    b->threads = nmz_threads();
    if ((s = build_copy(b, c)) != NMZ_OK) goto fail;
    if (!(b->v.f = nmz__fopen(c->path, "rb"))) {
        s = nmz__fail(NMZ_ERR_IO, "cannot read the collection '%s': %s", c->path, strerror(errno));
        goto fail;
    }
    *out = b;
    return NMZ_OK;
fail:
    build_free(b);
    nmz__mutex_lock(c->mu);
    c->building = 0;
    nmz__mutex_unlock(c->mu);
    return s;
}

nmz_status nmz_coll_index_refresh(nmz_coll *c, nmz_coll_build *b, int64_t *pending) {
    nmz_status s;
    if (pending) *pending = 0;
    if (!c || !b) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    if ((s = build_copy(b, c)) != NMZ_OK) return s;
    if (pending) *pending = c->next_id > b->have_next ? c->next_id - b->have_next : 0;
    return NMZ_OK;
}

void nmz_coll_index_cancel(nmz_coll_build *b) {
    if (!b) return;
    nmz__mutex_lock(b->mu);
    b->cancel = 1;
    nmz__mutex_unlock(b->mu);
}

static int build_stopped(void *user) {
    nmz_coll_build *b = user;
    int r;
    nmz__mutex_lock(b->mu);
    r = b->cancel;
    nmz__mutex_unlock(b->mu);
    return r;
}

static nmz_status build_fail(nmz_coll_build *b, nmz_status s) {
    b->st = s;
    free(b->why);
    b->why = nmz__strdup(nmz_last_error());
    return s;
}

nmz_status nmz_coll_index_run(nmz_coll_build *b) {
    hnsw *h;
    int64_t first;
    int r;
    nmz_status s;
    if (!b) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    if (b->st != NMZ_OK) return nmz__fail(b->st, "%s", b->why ? b->why : "the index could not be built");
    if (build_stopped(b)) return nmz__fail(NMZ_ERR_STATE, "the index's build was stopped");
    if (!b->h) { /* its file (caught up below), or a new graph */
        if ((s = ix_memory(b->v.dim, b->p.hnsw_m, b->v.next_id, b->v.items, b->threads)) != NMZ_OK) return build_fail(b, s);
        unsigned char *filled = NULL;
        r = ix_read(&b->v, b->threads, &h, &filled);
        if (r == -2) {
            char *why = nmz__strdup(nmz_last_error());
            s = nmz__fail(NMZ_ERR_NOMEM, "%s (%" PRId64 " items of %" PRId64 " values): an exact search does not need it (it reads the vectors from the file)",
                          why ? why : "the collection's index does not fit in memory", b->v.items, b->v.dim);
            free(why);
            return build_fail(b, s);
        }
        if (r == 0) {
            int64_t id, k;
            fill_ctx fx;
            fx.h = h;
            fx.filled = filled;
            s = each_vector(&b->v, 0, 1, fill_fn, &fx); /* its vectors from the collection (every node's: else anew) */
            if (s != NMZ_OK) {
                free(filled);
                hnsw_free(h);
                return build_fail(b, s);
            }
            for (k = 0; k < h->n && filled[k]; k++) {
            }
            free(filled);
            if (k < h->n) { /* a node whose vector neither file has */
                hnsw_free(h);
                h = NULL;
            } else {
                h->marked = 0; /* the removed since counted */
                for (id = 0; id < h->cap_id && id < b->v.next_id; id++)
                    if (h->node_of[id] != NONE32 && v_gone(&b->v, id)) h->marked++;
            }
            if (h && h->n > 0 && h->marked * 100 > (int64_t)b->p.hnsw_rebuild_removed * h->n) { /* too many removed: anew */
                hnsw_free(h);
                h = NULL;
            } else {
                b->have_next = h->covered_next;
                b->saved = 1;
            }
        }
        if (r != 0 || !h) {
            if (!(h = hnsw_new(b->v.dim, b->p.hnsw_m, b->p.hnsw_ef_construction)))
                return build_fail(b, nmz__fail(NMZ_ERR_NOMEM, "out of memory for the collection's index"));
            if (hnsw_node_room(h, b->v.items) || hnsw_id_room(h, b->v.next_id > 0 ? b->v.next_id : 1)) {
                hnsw_free(h);
                return build_fail(b, nmz__fail(NMZ_ERR_NOMEM, "out of memory for the collection's index"));
            }
            b->have_next = 0;
            b->saved = 0;
        }
        b->h = h;
    }
    h = b->h;
    first = h->n; /* the items it lacks placed (read from the file), then linked by the threads */
    if (b->have_next < b->v.next_id) {
        if ((s = each_vector(&b->v, b->have_next, 0, place_fn, h)) != NMZ_OK) return build_fail(b, s);
        b->have_next = b->v.next_id;
    }
    if (h->n > first) {
        r = link_many(h, first, build_stopped, b);
        if (r == -2) return nmz__fail(NMZ_ERR_STATE, "the index's build was stopped");
        if (r) return build_fail(b, nmz__fail(NMZ_ERR_NOMEM, "out of memory for the collection's index"));
        b->saved = 0;
    }
    if (!b->saved) /* (a collection whose folder is not writable keeps its index in memory only) */
        b->saved = ix_write_file(&b->v, h) == NMZ_OK;
    return NMZ_OK;
}

void nmz_coll_index_abandon(nmz_coll *c, nmz_coll_build *b) {
    if (c) {
        nmz__mutex_lock(c->mu);
        c->building = 0;
        nmz__mutex_unlock(c->mu);
    }
    build_free(b);
}

nmz_status nmz_coll_index_finish(nmz_coll *c, nmz_coll_build *b) {
    hnsw *h;
    cview v;
    int64_t first, id;
    nmz_status s = NMZ_OK;
    if (!c || !b) {
        build_free(b);
        return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    }
    if (b->st != NMZ_OK || !b->h) { /* its failure (memory: not again until something changes) */
        s = b->st != NMZ_OK ? b->st : NMZ_ERR_STATE;
        if (b->st != NMZ_OK) {
            nmz__fail(s, "%s", b->why ? b->why : "the index could not be built");
            if (s == NMZ_ERR_NOMEM) ix_fail(c, s);
        } else {
            nmz__fail(s, "the index's build did not run");
        }
        nmz_coll_index_abandon(c, b);
        return s;
    }
    h = b->h;
    first = h->n; /* what was added since the build's copy: from the collection itself */
    if (b->have_next < c->next_id) {
        v = view_of(c);
        s = each_vector(&v, b->have_next, 0, place_fn, h);
        if (s == NMZ_OK && h->n > first && link_many(h, first, NULL, NULL)) s = nmz__fail(NMZ_ERR_NOMEM, "out of memory for the collection's index");
        if (s != NMZ_OK) {
            if (s == NMZ_ERR_NOMEM) ix_fail(c, s);
            nmz_coll_index_abandon(c, b);
            return s;
        }
    }
    if (hnsw_id_room(h, c->next_id > 0 ? c->next_id : 1)) {
        nmz_coll_index_abandon(c, b);
        return ix_fail(c, nmz__fail(NMZ_ERR_NOMEM, "out of memory for the collection's index"));
    }
    h->marked = 0; /* the removed ones as they are now */
    for (id = 0; id < c->next_id && id < h->cap_id; id++)
        if (h->node_of[id] != NONE32 && is_gone(c, id)) h->marked++;
    b->h = NULL;
    nmz__mutex_lock(c->mu);
    hnsw_free(c->ix);
    c->ix = h;
    c->ix_dirty = !b->saved || h->n > first || b->v.file_id != c->file_id;
    c->ix_tried = 0;
    c->building = 0;
    nmz__mutex_unlock(c->mu);
    build_free(b);
    if (c->compact_due && c->writable) { /* the compaction a removal left for after the build */
        c->compact_due = 0;
        if (c->p.compact_removed > 0 && c->in_file > 0 && (c->in_file - c->items) * 100 > (int64_t)c->p.compact_removed * c->in_file)
            s = nmz_coll_compact(c);
    }
    return s;
}

int nmz_coll_index_wanted(nmz_coll *c) {
    if (!c || !want_index(c) || c->ix_tried || is_building(c)) return 0;
    return !c->ix || rebuild_due(c);
}

/* the index built (or loaded and caught up) now, by this call (the library's default; hnsw_background 0) */
static nmz_status ix_ready(nmz_coll *c) {
    nmz_coll_build *b = NULL;
    nmz_status s;
    if (c->ix && !rebuild_due(c)) return NMZ_OK;
    if (c->ix_tried) return nmz__fail(NMZ_ERR_NOMEM, "%s", c->ix_why ? c->ix_why : "the collection's index does not fit in memory");
    if ((s = nmz_coll_index_begin(c, &b)) != NMZ_OK) return s;
    nmz_coll_index_run(b); /* (a failure is kept in b: finish says it) */
    return nmz_coll_index_finish(c, b);
}

nmz_status nmz_coll_flush(nmz_coll *c) {
    nmz_status s;
    if (!c) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    if (!c->writable) return NMZ_OK;
    if (!want_index(c)) {
        if (nmz__is_file(c->ipath)) nmz__remove(c->ipath); /* too few items for one */
        return NMZ_OK;
    }
    if (!c->ix || !c->ix_dirty) return NMZ_OK;
    {
        cview v = view_of(c);
        if ((s = ix_write_file(&v, c->ix)) == NMZ_OK) c->ix_dirty = 0;
    }
    return s;
}

void nmz_coll_close(nmz_coll *c) {
    int64_t i;
    if (!c) return;
    if (c->f && c->writable) nmz_coll_flush(c); /* (a failure: the next open catches the index up) */
    if (c->f) fclose(c->f);
    hnsw_free(c->ix);
    for (i = 0; i < c->ns; i++) free(c->sname[i]);
    free(c->sname);
    free(c->scount);
    free(c->shash);
    for (i = 0; i < c->nb; i++) free(c->b[i].ids);
    free(c->b);
    free(c->loc);
    free(c->gone);
    free(c->name);
    free(c->fp);
    free(c->path);
    free(c->ipath);
    free(c->ix_why);
    nmz__mutex_free(c->mu);
    nmz__mutex_free(c->ixmu);
    free(c);
}

/* ------------------------------------------------------------------------------------------------ add, remove */

nmz_status nmz_coll_add(nmz_coll *c, const nmz_coll_model *m, const nmz_coll_new *items, int64_t n, int64_t *first_id) {
    int64_t i, first = -1;
    nmz_status s;
    if (first_id) *first_id = -1;
    if (!c || !m || (n > 0 && !items) || n < 0) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    if ((s = nmz_coll_check_model(c, m)) != NMZ_OK) return s;
    if (n > (int64_t)UINT32_MAX) return nmz__fail(NMZ_ERR_ARG, "at most %u items go in one call", UINT32_MAX);
    for (i = 0; i < n; i++) {
        int64_t j;
        if (!items[i].vec || (items[i].len > 0 && !items[i].text)) return nmz__fail(NMZ_ERR_ARG, "item %" PRId64 " has no vector or no text", i + 1);
        for (j = 0; j < c->dim; j++)
            if (!isfinite(items[i].vec[j])) return nmz__fail(NMZ_ERR_ARG, "item %" PRId64 "'s vector has a value that is not a number", i + 1);
    }
    if (n == 0) return NMZ_OK;
    if ((s = write_items(c, items, NULL, n, m->version, NULL, &first)) != NMZ_OK) return s;
    if (first_id) *first_id = first;
    if (c->ix) { /* kept up to date (during a build too: the build catches up with the file) */
        for (i = 0; i < n && s == NMZ_OK; i++) s = hnsw_insert(c->mu, c->ix, first + i, items[i].vec);
        c->ix_dirty = 1;
        if (s != NMZ_OK) { /* (its memory: dropped, built again when it fits) */
            nmz__mutex_lock(c->mu);
            hnsw_free(c->ix);
            c->ix = NULL;
            nmz__mutex_unlock(c->mu);
            ix_fail(c, s);
        }
    } else if (want_index(c)) {
        c->ix_tried = 0;
        if (!c->p.hnsw_background && !is_building(c) && ix_ready(c) != NMZ_OK) { /* the items are in; the index waits */
        }
    }
    return NMZ_OK;
}

typedef struct rm_body {
    const int64_t *ids;
    int64_t n, time;
} rm_body;

static void rm_write(wcrc *w, void *user) {
    rm_body *b = user;
    unsigned char t[16];
    int64_t i;
    put64(t, (uint64_t)b->n);
    put64(t + 8, (uint64_t)b->time);
    wput(w, t, 16);
    for (i = 0; i < b->n; i++) {
        put64(t, (uint64_t)b->ids[i]);
        wput(w, t, 8);
    }
}

static nmz_status after_removal(nmz_coll *c) {
    const int building = is_building(c);
    if (rebuild_due(c)) { /* rebuilt from the live items: now, or by the caller's build (the old one serves until then) */
        c->ix_tried = 0;
        if (!want_index(c)) {
            nmz__mutex_lock(c->mu);
            hnsw_free(c->ix);
            c->ix = NULL;
            nmz__mutex_unlock(c->mu);
        } else if (!c->p.hnsw_background && !building) {
            ix_ready(c);
        }
    }
    if (c->p.compact_removed > 0 && c->in_file > 0 && (c->in_file - c->items) * 100 > (int64_t)c->p.compact_removed * c->in_file) {
        if (building) { /* (after the build: it reads the file as it is) */
            c->compact_due = 1;
            return NMZ_OK;
        }
        return nmz_coll_compact(c);
    }
    return NMZ_OK;
}

static nmz_status remove_list(nmz_coll *c, int64_t *ids, int64_t n, int64_t *removed) {
    rm_body b;
    int64_t i, k = 0;
    nmz_status s;
    for (i = 0; i < n; i++) { /* the live ones, once each */
        if (is_gone(c, ids[i])) continue;
        set_gone(c, ids[i]); /* (for the duplicates; put back below) */
        ids[k++] = ids[i];
    }
    for (i = 0; i < k; i++) c->gone[ids[i] >> 3] &= (unsigned char)~(1u << (ids[i] & 7));
    if (removed) *removed = k;
    if (k == 0) return NMZ_OK;
    b.ids = ids;
    b.n = k;
    b.time = (int64_t)time(NULL);
    if ((s = append_record(c, REC_REMOVE, 16 + (uint64_t)k * 8, rm_write, &b)) != NMZ_OK) {
        if (removed) *removed = 0;
        return s;
    }
    for (i = 0; i < k; i++) mark_removed(c, ids[i]);
    if (c->ix) c->ix_dirty = 1;
    return after_removal(c);
}

nmz_status nmz_coll_remove(nmz_coll *c, const int64_t *ids, int64_t n, int64_t *removed) {
    int64_t *copy;
    nmz_status s;
    if (removed) *removed = 0;
    if (!c || (n > 0 && !ids) || n < 0) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    if (!c->writable) return nmz__fail(NMZ_ERR_STATE, "the collection '%s' was opened to be read", c->path);
    if (n == 0) return NMZ_OK;
    if (!(copy = malloc((size_t)n * sizeof *copy))) return nmz__fail(NMZ_ERR_NOMEM, "out of memory for %" PRId64 " ids", n);
    memcpy(copy, ids, (size_t)n * sizeof *copy);
    s = remove_list(c, copy, n, removed);
    free(copy);
    return s;
}

nmz_status nmz_coll_remove_source(nmz_coll *c, const char *source, int64_t *removed) {
    int64_t si, id, k = 0, *ids;
    nmz_status s;
    if (removed) *removed = 0;
    if (!c || !source) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    if (!c->writable) return nmz__fail(NMZ_ERR_STATE, "the collection '%s' was opened to be read", c->path);
    for (si = 0; si < c->ns && strcmp(c->sname[si], source); si++) {
    }
    if (si == c->ns || c->scount[si] == 0) return NMZ_OK;
    if (!(ids = malloc((size_t)c->scount[si] * sizeof *ids))) return nmz__fail(NMZ_ERR_NOMEM, "out of memory for %" PRId64 " ids", c->scount[si]);
    for (id = 0; id < c->next_id && k < c->scount[si]; id++)
        if (!is_gone(c, id) && c->loc[id].src == (uint32_t)si) ids[k++] = id;
    s = remove_list(c, ids, k, removed);
    free(ids);
    return s;
}

/* ------------------------------------------------------------------------------------------------ compaction */

nmz_status nmz_coll_compact(nmz_coll *c) {
    nmz_coll *t = NULL;
    char *tmp = NULL;
    unsigned char *h = NULL;
    size_t hn;
    FILE *f;
    int64_t id = 0, i;
    nmz_coll_new *it = NULL;
    int64_t *ids = NULL;
    float *vecs = NULL;
    const float **vp = NULL;
    int64_t *vers = NULL;
    nmz_status s = NMZ_OK;
    if (!c) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    if (!c->writable) return nmz__fail(NMZ_ERR_STATE, "the collection '%s' was opened to be read", c->path);
    if (is_building(c))
        return nmz__fail(NMZ_ERR_STATE, "the collection '%s' is not compacted while its index is being built (the build reads the file): "
                         "compact it after the build", c->path);
    c->compact_due = 0;
    if (!(tmp = nmz__aprintf("%s.compact", c->path)) ||
        !(h = head_bytes(c->name, c->fp, c->dim, c->version0, c->created, c->next_id, new_file_id(c), &hn))) {
        free(tmp);
        return nmz__fail(NMZ_ERR_NOMEM, "out of memory for a compaction");
    }
    if (!(f = nmz__fopen(tmp, "wb")) || fwrite(h, 1, hn, f) != hn || nmz__fsync(f) != 0) {
        if (f) fclose(f);
        nmz__remove(tmp);
        s = nmz__fail(NMZ_ERR_IO, "cannot write '%s' for a compaction", tmp);
        free(tmp);
        free(h);
        return s;
    }
    fclose(f);
    free(h);
    if ((s = nmz_coll_open(tmp, &c->p, 1, &t)) != NMZ_OK) goto out;
    if (!(it = calloc(COMPACT_BLOCK, sizeof *it)) || !(ids = malloc(COMPACT_BLOCK * sizeof *ids)) ||
        !(vecs = malloc((size_t)COMPACT_BLOCK * (size_t)c->dim * sizeof *vecs)) || !(vp = malloc(COMPACT_BLOCK * sizeof *vp)) ||
        !(vers = malloc(COMPACT_BLOCK * sizeof *vers))) {
        s = nmz__fail(NMZ_ERR_NOMEM, "out of memory for a compaction");
        goto out;
    }
    while (id < c->next_id && s == NMZ_OK) { /* the live items, COMPACT_BLOCK at a time, of one model version each */
        int64_t n = 0;
        for (; id < c->next_id && n < COMPACT_BLOCK; id++) {
            nmz_coll_item item;
            if (is_gone(c, id)) continue;
            if (n > 0 && c->b[c->loc[id].blk].version != vers[0]) break;
            if ((s = nmz_coll_get(c, id, &item, vecs + n * c->dim)) != NMZ_OK) break;
            it[n].text = item.text;
            it[n].len = item.len;
            it[n].source = item.source;
            it[n].start = item.start;
            it[n].end = item.end;
            it[n].line = item.line;
            vp[n] = vecs + n * c->dim;
            vers[n] = item.version;
            ids[n] = id;
            n++;
        }
        if (s == NMZ_OK && n > 0) s = write_items(t, it, ids, n, vers[0], vp, NULL);
        for (i = 0; i < n; i++) free((char *)it[i].text);
    }
    if (s != NMZ_OK) goto out;
    t->writable = 0; /* (no index of its own written) */
    nmz_coll_close(t);
    t = NULL;
    fclose(c->f);
    c->f = NULL;
    if (nmz__rename(tmp, c->path) != 0) {
        nmz__remove(c->path); /* rename() does not overwrite on Windows */
        if (nmz__rename(tmp, c->path) != 0) s = nmz__fail(NMZ_ERR_IO, "cannot replace '%s' with its compaction: %s", c->path, strerror(errno));
    }
    { /* the collection read again as it now is (its ids kept; its index kept: the same ids and vectors, written anew
       * for the new file) */
        nmz_coll *n2 = NULL;
        nmz_status s2 = nmz_coll_open(c->path, &c->p, 1, &n2);
        hnsw *keep = NULL;
        if (s2 != NMZ_OK) {
            if (s == NMZ_OK) s = s2;
            goto out;
        }
        keep = c->ix; /* (its removed nodes' vectors stay in it, and go into its file) */
        c->ix = NULL;
        nmz__remove(c->ipath);
        for (i = 0; i < c->ns; i++) free(c->sname[i]);
        free(c->sname);
        free(c->scount);
        free(c->shash);
        for (i = 0; i < c->nb; i++) free(c->b[i].ids);
        free(c->b);
        free(c->loc);
        free(c->gone);
        free(c->name);
        free(c->fp);
        free(c->ix_why);
        free(n2->path);
        free(n2->ipath);
        nmz__mutex_free(n2->mu);
        nmz__mutex_free(n2->ixmu);
        n2->path = c->path;
        n2->ipath = c->ipath;
        n2->mu = c->mu;
        n2->ixmu = c->ixmu;
        n2->p = c->p;
        *c = *n2;
        free(n2);
        c->ix_tried = 0;
        c->ix = keep;
        c->ix_dirty = keep != NULL;
        if (!keep && want_index(c) && !c->p.hnsw_background) ix_ready(c);
    }
out:
    if (t) {
        t->writable = 0;
        nmz_coll_close(t);
    }
    if (s != NMZ_OK) nmz__remove(tmp);
    free(tmp);
    free(it);
    free(ids);
    free(vecs);
    free(vp);
    free(vers);
    return s;
}

/* ------------------------------------------------------------------------------------------------ reading */

nmz_status nmz_coll_info_get(nmz_coll *c, nmz_coll_info *out) {
    int64_t b, lo = INT64_MAX, hi = INT64_MIN;
    if (!c || !out) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    memset(out, 0, sizeof *out);
    out->items = c->items;
    out->removed = c->in_file - c->items;
    out->dim = c->dim;
    out->next_id = c->next_id;
    for (b = 1; b < c->ns; b++) out->sources += c->scount[b] > 0;
    out->bytes = c->end;
    nmz__mutex_lock(c->mu);
    {
        FILE *f = nmz__fopen(c->ipath, "rb");
        if (f) {
            out->index_bytes = nmz__fseek64(f, 0, SEEK_END) == 0 ? nmz__ftell64(f) : 0;
            fclose(f);
        }
    }
    if (c->ix) {
        out->index_nodes = c->ix->n;
        out->index_removed = c->ix->marked;
    }
    out->index_building = c->building;
    nmz__mutex_unlock(c->mu);
    out->indexed = want_index(c);
    for (b = 0; b < c->nb; b++)
        if (c->b[b].live > 0) {
            if (c->b[b].version < lo) lo = c->b[b].version;
            if (c->b[b].version > hi) hi = c->b[b].version;
        }
    out->version_oldest = lo == INT64_MAX ? c->version0 : lo;
    out->version_newest = hi == INT64_MIN ? c->version0 : hi;
    out->created = c->created;
    out->changed = c->changed;
    out->repaired = c->repaired;
    return NMZ_OK;
}

static int hit_worse(const nmz_coll_hit *a, const nmz_coll_hit *b) { /* a ranks below b */
    return a->score < b->score || (a->score == b->score && a->id > b->id);
}

/* a min-heap of the k best so far: the worst on top */
static void top_push(nmz_coll_hit *h, int64_t *n, int64_t k, int64_t id, float score) {
    nmz_coll_hit e;
    int64_t i;
    e.id = id;
    e.score = score;
    if (*n == k) {
        if (!hit_worse(&h[0], &e)) return;
        i = 0; /* the worst replaced, sifted down */
        for (;;) {
            int64_t q = 2 * i + 1;
            if (q >= k) break;
            if (q + 1 < k && hit_worse(&h[q + 1], &h[q])) q++;
            if (!hit_worse(&h[q], &e)) break;
            h[i] = h[q];
            i = q;
        }
        h[i] = e;
        return;
    }
    i = (*n)++;
    while (i > 0 && hit_worse(&e, &h[(i - 1) / 2])) {
        h[i] = h[(i - 1) / 2];
        i = (i - 1) / 2;
    }
    h[i] = e;
}

static int hit_cmp(const void *a, const void *b) {
    const nmz_coll_hit *x = a, *y = b;
    return hit_worse(x, y) ? 1 : hit_worse(y, x) ? -1 : 0;
}

static nmz_status exact_search(nmz_coll *c, const float *q, int64_t k, nmz_coll_hit *hits, int64_t *n) {
    int64_t b, cap = 0, i;
    float *buf = NULL;
    nmz_status s = NMZ_OK;
    *n = 0;
    for (b = 0; b < c->nb && s == NMZ_OK; b++) {
        const cblock *bl = &c->b[b];
        int64_t chunk = bl->n, at;
        if (bl->live == 0) continue;
        if (chunk > 4096) chunk = 4096;
        if (chunk > cap) {
            float *nb = realloc(buf, (size_t)chunk * (size_t)c->dim * sizeof *nb);
            if (!nb) {
                s = nmz__fail(NMZ_ERR_NOMEM, "out of memory for a search");
                break;
            }
            buf = nb;
            cap = chunk;
        }
        for (at = 0; at < bl->n && s == NMZ_OK; at += chunk) {
            const int64_t m = bl->n - at < chunk ? bl->n - at : chunk;
            nmz__mutex_lock(c->mu);
            s = read_at(c, bl->vec + at * c->dim * 4, buf, (size_t)m * (size_t)c->dim * 4);
            nmz__mutex_unlock(c->mu);
            for (i = 0; s == NMZ_OK && i < m; i++) {
                const int64_t id = BID(bl, at + i);
                if (!is_gone(c, id)) top_push(hits, n, k, id, dot(q, buf + i * c->dim, c->dim));
            }
        }
    }
    free(buf);
    if (s == NMZ_OK) qsort(hits, (size_t)*n, sizeof *hits, hit_cmp);
    return s;
}

nmz_status nmz_coll_search(nmz_coll *c, const float *vec, int64_t k, int exact, nmz_coll_hit *hits, int64_t *n,
                           const char **method) {
    int64_t i;
    nmz_status s;
    if (n) *n = 0;
    if (method) *method = "exact";
    if (!c || !vec || !hits || !n) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    if (k < 1) return nmz__fail(NMZ_ERR_ARG, "a search asks for 1 item or more (got %" PRId64 ")", k);
    for (i = 0; i < c->dim; i++)
        if (!isfinite(vec[i])) return nmz__fail(NMZ_ERR_ARG, "the vector searched for has a value that is not a number");
    if (k > c->items) k = c->items;
    if (k == 0) return NMZ_OK;
    if (!exact && want_index(c)) {
        int use = 1;
        nmz__mutex_lock(c->ixmu); /* (a reader may load it: one at a time) */
        if (c->ix) s = NMZ_OK;
        else if (c->ix_tried) s = nmz__fail(NMZ_ERR_NOMEM, "%s", c->ix_why ? c->ix_why : "the collection's index does not fit in memory");
        else if (c->p.hnsw_background || is_building(c)) use = 0, s = NMZ_OK; /* exact until the caller's build is done */
        else s = ix_ready(c);
        nmz__mutex_unlock(c->ixmu);
        if (s != NMZ_OK) return s;
        if (use && c->ix) {
            if (method) *method = "hnsw";
            s = hnsw_search(c, c->ix, vec, k, hits, n);
        } else {
            s = exact_search(c, vec, k, hits, n);
        }
    } else {
        s = exact_search(c, vec, k, hits, n);
    }
    for (i = 0; s == NMZ_OK && i < *n; i++) { /* where each came from */
        const cloc *l = &c->loc[hits[i].id];
        unsigned char m[META_BYTES];
        nmz__mutex_lock(c->mu);
        s = read_at(c, c->b[l->blk].meta + (int64_t)l->at * META_BYTES, m, META_BYTES);
        nmz__mutex_unlock(c->mu);
        hits[i].start = (int64_t)get64(m);
        hits[i].end = (int64_t)get64(m + 8);
        hits[i].line = (int64_t)get64(m + 16);
    }
    return s;
}

nmz_status nmz_coll_get(nmz_coll *c, int64_t id, nmz_coll_item *out, float *vec) {
    const cloc *l;
    const cblock *bl;
    unsigned char m[META_BYTES];
    uint64_t tat, tlen;
    nmz_status s;
    if (!c || !out) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    memset(out, 0, sizeof *out);
    if (is_gone(c, id)) return nmz__fail(NMZ_ERR_NOT_FOUND, "the collection has no item %" PRId64, id);
    l = &c->loc[id];
    bl = &c->b[l->blk];
    nmz__mutex_lock(c->mu);
    s = read_at(c, bl->meta + (int64_t)l->at * META_BYTES, m, META_BYTES);
    nmz__mutex_unlock(c->mu);
    if (s != NMZ_OK) return s;
    tat = get64(m + 24);
    tlen = get64(m + 32);
    if (tat > (uint64_t)(c->end - bl->text) || tlen > (uint64_t)(c->end - bl->text) - tat || tlen >= SIZE_MAX)
        return nmz__fail(NMZ_ERR_FORMAT, "the collection '%s' is damaged at item %" PRId64, c->path, id);
    if (nmz__host_memory_check((size_t)tlen + 1, "an item's text") != NMZ_OK) return NMZ_ERR_NOMEM;
    if (!(out->text = malloc((size_t)tlen + 1))) return nmz__fail(NMZ_ERR_NOMEM, "out of memory for an item's text");
    nmz__mutex_lock(c->mu);
    s = read_at(c, bl->text + (int64_t)tat, out->text, (size_t)tlen);
    if (s == NMZ_OK && vec) s = read_at(c, bl->vec + (int64_t)l->at * c->dim * 4, vec, (size_t)c->dim * 4);
    nmz__mutex_unlock(c->mu);
    if (s != NMZ_OK) {
        free(out->text);
        out->text = NULL;
        return s;
    }
    out->text[tlen] = '\0';
    out->len = (size_t)tlen;
    out->id = id;
    out->source = c->sname[l->src];
    out->start = (int64_t)get64(m);
    out->end = (int64_t)get64(m + 8);
    out->line = (int64_t)get64(m + 16);
    out->version = bl->version;
    return NMZ_OK;
}

nmz_status nmz_coll_next(nmz_coll *c, int64_t after, int64_t *id) {
    int64_t i;
    if (!c || !id) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    *id = -1;
    for (i = after < 0 ? 0 : after + 1; i < c->next_id; i++) {
        if ((i & 7) == 0 && c->gone[i >> 3] == 0xFF) {
            i += 7;
            continue;
        }
        if (!is_gone(c, i)) {
            *id = i;
            return NMZ_OK;
        }
    }
    return nmz__fail(NMZ_ERR_NOT_FOUND, "no item after %" PRId64, after);
}

static int src_cmp(const void *a, const void *b) { return strcmp(*(char *const *)a, *(char *const *)b); }

nmz_status nmz_coll_sources(nmz_coll *c, nmz_coll_source_fn fn, void *user) {
    int64_t i, k = 0;
    char **names;
    if (!c || !fn) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    if (!(names = malloc((size_t)(c->ns > 0 ? c->ns : 1) * sizeof *names))) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    for (i = 1; i < c->ns; i++)
        if (c->scount[i] > 0) names[k++] = c->sname[i];
    qsort(names, (size_t)k, sizeof *names, src_cmp); /* by name */
    for (i = 0; i < k; i++) {
        int64_t si = source_index(c, names[i]);
        if (fn(user, names[i], si >= 0 ? c->scount[si] : 0)) break;
    }
    free(names);
    return NMZ_OK;
}

nmz_status nmz_coll_verify(nmz_coll *c) {
    int64_t off;
    if (!c) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    for (off = c->hlen; off < c->end;) {
        int type;
        uint64_t plen;
        nmz__mutex_lock(c->mu);
        if (!rec_head(c, off, c->end, &type, &plen) || !rec_crc_ok(c, off, plen)) {
            nmz__mutex_unlock(c->mu);
            return nmz__fail(NMZ_ERR_FORMAT, "the collection '%s' is damaged at byte %" PRId64, c->path, off);
        }
        nmz__mutex_unlock(c->mu);
        off += REC_HEAD + (int64_t)plen + REC_TAIL;
    }
    return NMZ_OK;
}
