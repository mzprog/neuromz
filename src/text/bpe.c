/* bpe.c — a byte-level BPE tokenizer: byte-pair
 * encoding (Sennrich et al. 2016) over bytes, the way GPT-2 does it
 * (Radford et al. 2019), so that a tokenizer trained here and GPT-2's own
 * files (vocab.json + merges.txt) work the same way.
 *
 *   - Text is first cut into pre-tokens with GPT-2's pattern
 *         's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
 *     (written out by hand below: letters, numbers and white space are
 *     Unicode classes, unicode_tables.h), so a merge never crosses a word
 *     boundary and " the" is one piece, its space included.
 *   - Every pre-token starts as its bytes (256 base tokens, so any text,
 *     Arabic or invalid UTF-8 included, can be encoded), then the merge
 *     with the lowest rank among adjacent pairs is applied everywhere in
 *     the piece, again and again, until no pair has a merge.
 *   - Special tokens (e.g. "<|endoftext|>") are matched literally in the
 *     text before that, when the caller allows them.
 *   - Training counts the pre-tokens of a corpus and repeatedly merges the
 *     most frequent adjacent pair (ties: the smaller pair of ids), keeping
 *     the counts up to date per word and the candidates in a heap.
 * GPT-2's files map each byte to a printable code point (bytes_to_unicode)
 * so that tokens are JSON strings; that mapping is used only at the file
 * boundary. */
#include "internal.h"
#include "unicode_tables.h"

#include <errno.h>
#include <limits.h>
#include <stdlib.h>
#include <string.h>

struct nmz_bpe {
    int n;                /* tokens                                      */
    unsigned char **tok;  /* bytes of each token                         */
    int *len;
    int n_merges;         /* merges in rank order: left + right -> result */
    int *ml, *mr, *mres;
    size_t cap;           /* pair -> rank (open addressing, power of 2)   */
    uint64_t *keys;
    int *ranks;           /* rank + 1; 0 = empty slot                     */
    int byte_id[256];     /* token of each single byte                    */
    int n_special;
    int *special;         /* ids of the special tokens                   */
    int digits;           /* NMZ_BPE_DIGITS_GROUPED (GPT-2), 1 = one by one, N = groups of up to
                             N, NMZ_BPE_DIGITS_RUNS = whole runs on their own                              */
    int tok_cap, merge_cap; /* room in tok/len and in ml/mr/mres (bpe_alloc's; grown by add_token, add_merge) */
    struct bpe_recipe *recipe; /* how `new --bpe` built it (nmz_bpe_build_file), NULL: unknown           */
};

/* a token's bytes (or any byte string) */
typedef struct bpe_bytes {
    unsigned char *p;
    size_t n;
} bpe_bytes;

/* what a tokenizer was built from and how, so that it can be built again (the "bpe_recipe" section) */
typedef struct bpe_recipe {
    char *data;            /* the text's name, as given when it was built */
    unsigned char sha[32]; /* the file's SHA-256                          */
    uint64_t data_bytes;
    int size;              /* the tokens asked for                        */
    nmz_bpe_rules rules;
    bpe_bytes *req;        /* required tokens, as given                   */
    int n_req;
    bpe_bytes *rem;        /* removed tokens                              */
    int n_rem;
} bpe_recipe;

/* ------------------------------------------------------------ Unicode */

static int in_ranges(const uint32_t (*r)[2], size_t n, uint32_t cp) {
    size_t lo = 0, hi = n;
    while (lo < hi) {
        size_t mid = (lo + hi) / 2;
        if (cp < r[mid][0]) hi = mid;
        else if (cp > r[mid][1]) lo = mid + 1;
        else return 1;
    }
    return 0;
}

static int is_letter(uint32_t cp) {
    if (cp < 0x80) return (cp | 32u) - 'a' < 26u;
    return in_ranges(k_uni_letters, sizeof k_uni_letters / sizeof k_uni_letters[0], cp);
}

static int is_number(uint32_t cp) {
    if (cp < 0x80) return cp - '0' < 10u;
    return in_ranges(k_uni_numbers, sizeof k_uni_numbers / sizeof k_uni_numbers[0], cp);
}

/* the Unicode White_Space property */
static int is_space(uint32_t cp) {
    return (cp >= 0x09 && cp <= 0x0D) || cp == 0x20 || cp == 0x85 || cp == 0xA0 || cp == 0x1680 ||
           (cp >= 0x2000 && cp <= 0x200A) || cp == 0x2028 || cp == 0x2029 || cp == 0x202F || cp == 0x205F ||
           cp == 0x3000;
}

enum { C_LETTER = 1, C_NUMBER = 2, C_SPACE = 3, C_OTHER = 4 };

/* one code point of s[i..n): its value and byte length; an invalid byte is
 * a one-byte "other" character (its byte is kept) */
static uint32_t next_cp(const unsigned char *s, size_t i, size_t n, int *nb) {
    unsigned c = s[i];
    uint32_t cp;
    int k, need;
    if (c < 0x80) {
        *nb = 1;
        return c;
    }
    if (c >= 0xC2 && c <= 0xDF) need = 1, cp = c & 0x1Fu;
    else if (c >= 0xE0 && c <= 0xEF) need = 2, cp = c & 0x0Fu;
    else if (c >= 0xF0 && c <= 0xF4) need = 3, cp = c & 0x07u;
    else {
        *nb = 1;
        return 0xFFFFFFFFu;
    }
    if (i + (size_t)need >= n) { /* the sequence is cut off */
        *nb = 1;
        return 0xFFFFFFFFu;
    }
    for (k = 1; k <= need; k++) {
        unsigned d = s[i + (size_t)k];
        if ((d & 0xC0u) != 0x80u) {
            *nb = 1;
            return 0xFFFFFFFFu;
        }
        cp = cp << 6 | (d & 0x3Fu);
    }
    if ((need == 2 && (cp < 0x800 || (cp >= 0xD800 && cp <= 0xDFFF))) || (need == 3 && (cp < 0x10000 || cp > 0x10FFFF))) {
        *nb = 1;
        return 0xFFFFFFFFu;
    }
    *nb = need + 1;
    return cp;
}

static int class_of(uint32_t cp) {
    if (cp == 0xFFFFFFFFu) return C_OTHER;
    if (is_letter(cp)) return C_LETTER;
    if (is_number(cp)) return C_NUMBER;
    if (is_space(cp)) return C_SPACE;
    return C_OTHER;
}

/* Pre-tokenize s[0..n) with GPT-2's pattern: calls fn(piece, len, user) for
 * every piece in order (0 = continue). Code points are decoded once into
 * cls/off (per code point: class and byte offset). */
typedef int (*piece_fn)(const unsigned char *p, size_t n, void *user);

/* GPT-2's pattern over code points [i0, m) of the decoded text */
static int pattern_pieces(const unsigned char *s, const unsigned char *cls, const size_t *off, const uint32_t *cpv,
                          size_t i0, size_t m, piece_fn fn, void *user) {
    size_t i;
    for (i = i0; i < m;) {
        size_t j = i;
        uint32_t c = cpv[i];
        if (c == '\'' && i + 1 < m) { /* 's 't 're 've 'm 'll 'd */
            /* case-sensitive; the alternatives cannot overlap */
            uint32_t a = cpv[i + 1], b = i + 2 < m ? cpv[i + 2] : 0;
            if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) j = i + 3;
            else if (a == 's' || a == 't' || a == 'm' || a == 'd') j = i + 2;
        }
        if (j == i) {
            size_t k = i;
            int want = 0;
            if (c == ' ' && i + 1 < m && cls[i + 1] != C_SPACE) { /* ` ?` then a class run */
                want = cls[i + 1];
                k = i + 1;
            } else if (cls[i] != C_SPACE) {
                want = cls[i];
            }
            if (want) {
                while (k < m && cls[k] == want) k++;
                j = k;
            } else { /* white space: \s+(?!\S) then \s+ */
                size_t e = i;
                while (e < m && cls[e] == C_SPACE) e++;
                if (e == m) j = e;
                else if (e - 1 > i) j = e - 1;
                else j = e;
            }
        }
        if (fn(s + off[i], off[j] - off[i], user)) return 1;
        i = j;
    }
    return 0;
}

static nmz_status pretokenize(const unsigned char *s, size_t n, int digits, piece_fn fn, void *user) {
    size_t m = 0, i, cap = n + 1;
    unsigned char *cls = malloc(cap);
    size_t *off = malloc((cap + 1) * sizeof *off);
    uint32_t *cpv = malloc(cap * sizeof *cpv);
    if (!cls || !off || !cpv) {
        free(cls), free(off), free(cpv);
        return nmz__fail(NMZ_ERR_NOMEM, "out of memory (pre-tokenizing %zu bytes)", n);
    }
    for (i = 0; i < n;) {
        int nb;
        uint32_t cp = next_cp(s, i, n, &nb);
        off[m] = i;
        cpv[m] = cp;
        cls[m] = (unsigned char)class_of(cp);
        m++;
        i += (size_t)nb;
    }
    off[m] = n;
    if (digits == NMZ_BPE_DIGITS_GROUPED) {
        pattern_pieces(s, cls, off, cpv, 0, m, fn, user);
    } else { /* numbers are pieces of their own (in groups of up to `digits`); the pattern runs on
              * the text between them, each part alone (Hugging Face's Digits pre-tokenizer, then ByteLevel) */
        for (i = 0; i < m;) {
            size_t e = i;
            if (cls[i] == C_NUMBER) {
                while (e < m && cls[e] == C_NUMBER) e++;
                while (i < e) {
                    size_t k = digits == NMZ_BPE_DIGITS_RUNS || (size_t)digits >= e - i ? e : i + (size_t)digits;
                    if (fn(s + off[i], off[k] - off[i], user)) goto out;
                    i = k;
                }
            } else {
                while (e < m && cls[e] != C_NUMBER) e++;
                if (pattern_pieces(s, cls, off, cpv, i, e, fn, user)) goto out;
                i = e;
            }
        }
    }
out:
    free(cls);
    free(off);
    free(cpv);
    return NMZ_OK;
}

/* ------------------------------------------------------------ pair map */

static uint64_t mix64(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    return x ^ (x >> 33);
}

static uint64_t pair_key(int a, int b) { return (uint64_t)(uint32_t)a << 32 | (uint32_t)b; }

static nmz_status index_merges(nmz_bpe *b) {
    size_t cap = 16, i;
    int r;
    while (cap < (size_t)b->n_merges * 2 + 16) cap *= 2;
    free(b->keys);
    free(b->ranks);
    b->keys = calloc(cap, sizeof *b->keys);
    b->ranks = calloc(cap, sizeof *b->ranks);
    b->cap = cap;
    if (!b->keys || !b->ranks) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    for (r = 0; r < b->n_merges; r++) {
        uint64_t k = pair_key(b->ml[r], b->mr[r]);
        for (i = (size_t)mix64(k) & (cap - 1); b->ranks[i]; i = (i + 1) & (cap - 1))
            if (b->keys[i] == k) break;
        if (!b->ranks[i]) { /* the first (lowest) rank of a pair wins */
            b->keys[i] = k;
            b->ranks[i] = r + 1;
        }
    }
    return NMZ_OK;
}

static int rank_of(const nmz_bpe *b, int l, int r) {
    uint64_t k = pair_key(l, r);
    size_t i;
    if (!b->cap) return -1;
    for (i = (size_t)mix64(k) & (b->cap - 1); b->ranks[i]; i = (i + 1) & (b->cap - 1))
        if (b->keys[i] == k) return b->ranks[i] - 1;
    return -1;
}

/* ------------------------------------------------------------ the object */

static void bytes_list_free(bpe_bytes *v, int n) {
    int i;
    for (i = 0; v && i < n; i++) free(v[i].p);
    free(v);
}

static void recipe_free(bpe_recipe *r) {
    if (!r) return;
    free(r->data);
    bytes_list_free(r->req, r->n_req);
    bytes_list_free(r->rem, r->n_rem);
    free(r);
}

/* a copy of p[0..n) in *out (one byte more, a NUL after them): 0 = no memory */
static int bytes_dup(bpe_bytes *out, const unsigned char *p, size_t n) {
    out->p = malloc(n + 1);
    out->n = n;
    if (!out->p) return 0;
    if (n) memcpy(out->p, p, n);
    out->p[n] = 0;
    return 1;
}

/* a copy of the list v[0..n) (*out NULL when n is 0): 0 = no memory */
static int bytes_list_dup(bpe_bytes **out, const bpe_bytes *v, int n) {
    int i;
    *out = NULL;
    if (n <= 0) return 1;
    if (!(*out = calloc((size_t)n, sizeof **out))) return 0;
    for (i = 0; i < n; i++)
        if (!bytes_dup(&(*out)[i], v[i].p, v[i].n)) {
            bytes_list_free(*out, n);
            *out = NULL;
            return 0;
        }
    return 1;
}

static bpe_recipe *recipe_copy(const bpe_recipe *r) {
    bpe_recipe *c;
    if (!r || !(c = calloc(1, sizeof *c))) return NULL;
    *c = *r;
    c->data = NULL;
    c->req = c->rem = NULL;
    c->n_req = c->n_rem = 0;
    if ((r->data && !(c->data = nmz__strdup(r->data))) || !bytes_list_dup(&c->req, r->req, r->n_req)) {
        recipe_free(c);
        return NULL;
    }
    c->n_req = r->n_req;
    if (!bytes_list_dup(&c->rem, r->rem, r->n_rem)) {
        recipe_free(c);
        return NULL;
    }
    c->n_rem = r->n_rem;
    return c;
}

void nmz_bpe_free(nmz_bpe *b) {
    int i;
    if (!b) return;
    recipe_free(b->recipe);
    for (i = 0; b->tok && i < b->n; i++) free(b->tok[i]);
    free(b->tok);
    free(b->len);
    free(b->ml);
    free(b->mr);
    free(b->mres);
    free(b->keys);
    free(b->ranks);
    free(b->special);
    free(b);
}

int nmz_bpe_size(const nmz_bpe *b) { return b ? b->n : 0; }
int nmz_bpe_merge_count(const nmz_bpe *b) { return b ? b->n_merges : 0; }

const unsigned char *nmz_bpe_token(const nmz_bpe *b, int id, size_t *len) {
    if (!b || id < 0 || id >= b->n) {
        if (len) *len = 0;
        return NULL;
    }
    if (len) *len = (size_t)b->len[id];
    return b->tok[id];
}

int nmz_bpe_special_count(const nmz_bpe *b) { return b ? b->n_special : 0; }
int nmz_bpe_digits(const nmz_bpe *b) { return b ? b->digits : NMZ_BPE_DIGITS_GROUPED; }

nmz_status nmz_bpe_set_digits(nmz_bpe *b, int rule) {
    if (!b) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    if (rule < 0 || rule > NMZ_BPE_DIGITS_RUNS)
        return nmz__fail(NMZ_ERR_ARG, "a digit rule is 0 (grouped), 1 (one by one), 2..%d (groups of up to N) or %d (whole runs)",
                         NMZ_BPE_DIGITS_RUNS - 1, NMZ_BPE_DIGITS_RUNS);
    b->digits = rule;
    return NMZ_OK;
}
int nmz_bpe_special_id(const nmz_bpe *b, int i) { return b && i >= 0 && i < b->n_special ? b->special[i] : -1; }

int nmz_bpe_find(const nmz_bpe *b, const char *s) { return s ? nmz_bpe_find_n(b, s, strlen(s)) : -1; }

int nmz_bpe_find_n(const nmz_bpe *b, const void *token, size_t n) { /* its bytes with their length: a zero byte too */
    int i;
    if (!b || (!token && n)) return -1;
    for (i = 0; i < b->n; i++)
        if ((size_t)b->len[i] == n && (!n || !memcmp(b->tok[i], token, n))) return i;
    return -1;
}

static nmz_status bpe_alloc(nmz_bpe **out, int n_tokens, int n_merges, int n_special) {
    nmz_bpe *b = calloc(1, sizeof *b);
    if (!b) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    b->tok = calloc((size_t)n_tokens + 1, sizeof *b->tok);
    b->len = calloc((size_t)n_tokens + 1, sizeof *b->len);
    b->ml = malloc(((size_t)n_merges + 1) * sizeof *b->ml);
    b->mr = malloc(((size_t)n_merges + 1) * sizeof *b->mr);
    b->mres = malloc(((size_t)n_merges + 1) * sizeof *b->mres);
    b->special = malloc(((size_t)n_special + 1) * sizeof *b->special);
    if (!b->tok || !b->len || !b->ml || !b->mr || !b->mres || !b->special) {
        nmz_bpe_free(b);
        return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    }
    b->tok_cap = n_tokens + 1;
    b->merge_cap = n_merges + 1;
    *out = b;
    return NMZ_OK;
}

static nmz_status set_token(nmz_bpe *b, int id, const unsigned char *p, size_t n) {
    unsigned char *c = malloc(n ? n : 1);
    if (!c) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    if (n) memcpy(c, p, n);
    free(b->tok[id]);
    b->tok[id] = c;
    b->len[id] = (int)n;
    return NMZ_OK;
}

/* checks shared by every way a tokenizer is made: merges are of existing tokens into their concatenation.
 * A byte may have no token of its own (SmolLM's vocabulary leaves out bytes no UTF-8 text has,
 * 0xC0, 0xF5..0xFF, and a few control characters); encoding drops such a byte, as Hugging Face's BPE does
 * without an unknown token. At least the printable ASCII bytes must be there. */
static nmz_status finish(nmz_bpe *b) {
    int i, r;
    for (i = 0; i < 256; i++) b->byte_id[i] = -1;
    for (i = 0; i < b->n; i++)
        if (b->len[i] == 1 && b->byte_id[b->tok[i][0]] < 0) b->byte_id[b->tok[i][0]] = i;
    for (i = 0x20; i < 0x7F; i++)
        if (b->byte_id[i] < 0) return nmz__fail(NMZ_ERR_FORMAT, "the tokenizer has no token for the byte 0x%02X", (unsigned)i);
    for (r = 0; r < b->n_merges; r++) {
        int l = b->ml[r], rr = b->mr[r], m = b->mres[r];
        if (l < 0 || l >= b->n || rr < 0 || rr >= b->n || m < 0 || m >= b->n || b->len[m] != b->len[l] + b->len[rr] ||
            memcmp(b->tok[m], b->tok[l], (size_t)b->len[l]) || memcmp(b->tok[m] + b->len[l], b->tok[rr], (size_t)b->len[rr]))
            return nmz__fail(NMZ_ERR_FORMAT, "merge %d of the tokenizer is not the concatenation of two tokens", r);
    }
    for (i = 0; i < b->n_special; i++)
        if (b->special[i] < 0 || b->special[i] >= b->n || b->len[b->special[i]] == 0)
            return nmz__fail(NMZ_ERR_FORMAT, "a special token of the tokenizer is out of range");
    return index_merges(b);
}

nmz_status nmz_bpe_copy(nmz_bpe **out, const nmz_bpe *b) {
    nmz_bpe *c = NULL;
    nmz_status s;
    int i;
    if (!out || !b) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    *out = NULL;
    if ((s = bpe_alloc(&c, b->n, b->n_merges, b->n_special)) != NMZ_OK) return s;
    c->n = b->n;
    for (i = 0; i < b->n; i++)
        if ((s = set_token(c, i, b->tok[i], (size_t)b->len[i])) != NMZ_OK) goto fail;
    c->n_merges = b->n_merges;
    memcpy(c->ml, b->ml, (size_t)b->n_merges * sizeof *c->ml);
    memcpy(c->mr, b->mr, (size_t)b->n_merges * sizeof *c->mr);
    memcpy(c->mres, b->mres, (size_t)b->n_merges * sizeof *c->mres);
    c->n_special = b->n_special;
    memcpy(c->special, b->special, (size_t)b->n_special * sizeof *c->special);
    c->digits = b->digits;
    if (b->recipe && !(c->recipe = recipe_copy(b->recipe))) {
        s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        goto fail;
    }
    if ((s = finish(c)) != NMZ_OK) goto fail;
    *out = c;
    return NMZ_OK;
fail:
    nmz_bpe_free(c);
    return s;
}

/* ------------------------------------------------------------ encoding */

/* growing int array */
typedef struct ivec {
    int *v;
    size_t n, cap;
} ivec;

static int ivec_push(ivec *a, int x) {
    if (a->n == a->cap) {
        size_t cap = a->cap ? a->cap * 2 : 256;
        int *p = realloc(a->v, cap * sizeof *p);
        if (!p) return 0;
        a->v = p;
        a->cap = cap;
    }
    a->v[a->n++] = x;
    return 1;
}

/* the merges applied to one pre-token: ids[0..n) in place, returns the new length */
static size_t merge_piece(const nmz_bpe *b, int *ids, size_t n) {
    while (n >= 2) {
        int best = INT_MAX, l = 0, r = 0;
        size_t k, w;
        for (k = 0; k + 1 < n; k++) {
            int rk = rank_of(b, ids[k], ids[k + 1]);
            if (rk >= 0 && rk < best) best = rk;
        }
        if (best == INT_MAX) break;
        l = b->ml[best];
        r = b->mr[best];
        for (k = 0, w = 0; k < n;) {
            if (k + 1 < n && ids[k] == l && ids[k + 1] == r) {
                ids[w++] = b->mres[best];
                k += 2;
            } else {
                ids[w++] = ids[k++];
            }
        }
        n = w;
    }
    return n;
}

/* a cache of pre-token -> ids for one encode call (corpora repeat their words) */
typedef struct cache_slot {
    uint64_t h;
    unsigned char *key;
    size_t klen;
    int *ids;
    int n;
} cache_slot;

typedef struct enc_ctx {
    const nmz_bpe *b;
    ivec out;
    cache_slot *slots;
    size_t cap, used;
    int *tmp;
    size_t tmp_cap;
    int failed;
} enc_ctx;

static uint64_t fnv64(const unsigned char *p, size_t n) {
    uint64_t h = 1469598103934665603ULL;
    size_t i;
    for (i = 0; i < n; i++) h = (h ^ p[i]) * 1099511628211ULL;
    return h;
}

static int cache_grow(enc_ctx *c) {
    size_t cap = c->cap ? c->cap * 2 : 4096, i;
    cache_slot *s = calloc(cap, sizeof *s);
    if (!s) return 0;
    for (i = 0; i < c->cap; i++)
        if (c->slots[i].key) {
            size_t j = (size_t)c->slots[i].h & (cap - 1);
            while (s[j].key) j = (j + 1) & (cap - 1);
            s[j] = c->slots[i];
        }
    free(c->slots);
    c->slots = s;
    c->cap = cap;
    return 1;
}

static int encode_piece(const unsigned char *p, size_t n, void *user) {
    enc_ctx *c = user;
    uint64_t h = fnv64(p, n);
    size_t j, k, m;
    if (n == 0) return 0;
    if (n <= 64 && c->cap) { /* short pieces are cached */
        for (j = (size_t)h & (c->cap - 1); c->slots[j].key; j = (j + 1) & (c->cap - 1))
            if (c->slots[j].h == h && c->slots[j].klen == n && !memcmp(c->slots[j].key, p, n)) {
                for (k = 0; k < (size_t)c->slots[j].n; k++)
                    if (!ivec_push(&c->out, c->slots[j].ids[k])) return c->failed = 1;
                return 0;
            }
    }
    if (n > c->tmp_cap) {
        int *t = realloc(c->tmp, n * sizeof *t);
        if (!t) return c->failed = 1;
        c->tmp = t;
        c->tmp_cap = n;
    }
    for (k = 0, m = 0; k < n; k++) /* a byte the tokenizer has no token for is dropped */
        if (c->b->byte_id[p[k]] >= 0) c->tmp[m++] = c->b->byte_id[p[k]];
    m = merge_piece(c->b, c->tmp, m);
    for (k = 0; k < m; k++)
        if (!ivec_push(&c->out, c->tmp[k])) return c->failed = 1;
    if (n <= 64) {
        cache_slot sl;
        if ((c->used + 1) * 2 > c->cap && !cache_grow(c)) return 0; /* no cache: still correct */
        sl.h = h;
        sl.klen = n;
        sl.n = (int)m;
        sl.key = malloc(n);
        sl.ids = malloc(m * sizeof *sl.ids);
        if (!sl.key || !sl.ids) {
            free(sl.key);
            free(sl.ids);
            return 0;
        }
        memcpy(sl.key, p, n);
        memcpy(sl.ids, c->tmp, m * sizeof *sl.ids);
        for (j = (size_t)h & (c->cap - 1); c->slots[j].key; j = (j + 1) & (c->cap - 1)) {
        }
        c->slots[j] = sl;
        c->used++;
    }
    return 0;
}

/* the earliest special token in s[from..n): its index (or -1) and position */
static int next_special(const nmz_bpe *b, const unsigned char *s, size_t from, size_t n, size_t *at) {
    size_t i;
    int k, best = -1;
    size_t best_at = n;
    if (!b->n_special) return -1;
    for (i = from; i < n && i < best_at; i++) {
        for (k = 0; k < b->n_special; k++) {
            int id = b->special[k];
            size_t L = (size_t)b->len[id];
            if (L && i + L <= n && s[i] == b->tok[id][0] && !memcmp(s + i, b->tok[id], L)) {
                if (best < 0 || i < best_at || (i == best_at && L > (size_t)b->len[b->special[best]])) {
                    best = k;
                    best_at = i;
                }
            }
        }
        if (best >= 0) break;
    }
    *at = best_at;
    return best;
}

nmz_status nmz_bpe_encode(const nmz_bpe *b, const char *text, size_t n, int allow_special, int **ids, size_t *n_ids) {
    enc_ctx c;
    const unsigned char *s = (const unsigned char *)text;
    size_t pos = 0, i;
    nmz_status st = NMZ_OK;
    if (!b || (!text && n) || !ids || !n_ids) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    *ids = NULL;
    *n_ids = 0;
    memset(&c, 0, sizeof c);
    c.b = b;
    if (!cache_grow(&c)) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    while (pos < n) {
        size_t at = n;
        int k = allow_special ? next_special(b, s, pos, n, &at) : -1;
        if (k < 0) at = n;
        if (at > pos && (st = pretokenize(s + pos, at - pos, b->digits, encode_piece, &c)) != NMZ_OK) break;
        if (c.failed) break;
        if (k < 0) break;
        if (!ivec_push(&c.out, b->special[k])) {
            c.failed = 1;
            break;
        }
        pos = at + (size_t)b->len[b->special[k]];
    }
    for (i = 0; i < c.cap; i++) {
        free(c.slots[i].key);
        free(c.slots[i].ids);
    }
    free(c.slots);
    free(c.tmp);
    if (st == NMZ_OK && c.failed) st = nmz__fail(NMZ_ERR_NOMEM, "out of memory (encoding %zu bytes)", n);
    if (st != NMZ_OK) {
        free(c.out.v);
        return st;
    }
    if (!c.out.v && !(c.out.v = malloc(sizeof *c.out.v))) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    *ids = c.out.v;
    *n_ids = c.out.n;
    return NMZ_OK;
}

nmz_status nmz_bpe_decode(const nmz_bpe *b, const int *ids, size_t n, char **out, size_t *out_len) {
    size_t total = 0, i, at = 0;
    char *s;
    if (!b || (!ids && n) || !out) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    *out = NULL;
    for (i = 0; i < n; i++) {
        if (ids[i] < 0 || ids[i] >= b->n) return nmz__fail(NMZ_ERR_ARG, "token id %d is not in the tokenizer (0..%d)", ids[i], b->n - 1);
        total += (size_t)b->len[ids[i]];
    }
    if (!(s = malloc(total + 1))) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    for (i = 0; i < n; i++) {
        memcpy(s + at, b->tok[ids[i]], (size_t)b->len[ids[i]]);
        at += (size_t)b->len[ids[i]];
    }
    s[at] = '\0';
    *out = s;
    if (out_len) *out_len = at;
    return NMZ_OK;
}

/* ------------------------------------------------------------ training */

typedef struct word {
    int *sym;
    int64_t n;
    long long count;
    int stamp; /* the merge that last rewrote it */
} word;

typedef struct wmap { /* pre-token bytes -> word index */
    uint64_t *h;
    int64_t *idx;
    size_t cap, used;
} wmap;

typedef struct pent { /* a pair's count and the words that may contain it */
    uint64_t key;
    long long count;
    int64_t *words;
    int64_t nw, cw;
    int used;
    int banned; /* a merge the rules refuse: never pushed again */
} pent;

typedef struct pmap {
    pent *e;
    size_t cap, used;
} pmap;

typedef struct hnode {
    long long count;
    int l, r;
} hnode;

typedef struct heap {
    hnode *v;
    size_t n, cap;
} heap;

typedef struct train_ctx {
    word *w;
    size_t nw, cw;
    wmap wm;
    const unsigned char *text; /* for the words' bytes (first occurrence) */
    int failed;
} train_ctx;

static int better(const hnode *a, const hnode *b) { /* max count; ties: smaller pair */
    if (a->count != b->count) return a->count > b->count;
    if (a->l != b->l) return a->l < b->l;
    return a->r < b->r;
}

static int heap_push(heap *h, long long count, int l, int r) {
    size_t i;
    if (h->n == h->cap) {
        size_t cap = h->cap ? h->cap * 2 : 1024;
        hnode *p = realloc(h->v, cap * sizeof *p);
        if (!p) return 0;
        h->v = p;
        h->cap = cap;
    }
    i = h->n++;
    h->v[i].count = count;
    h->v[i].l = l;
    h->v[i].r = r;
    while (i > 0) {
        size_t p = (i - 1) / 2;
        hnode t;
        if (!better(&h->v[i], &h->v[p])) break;
        t = h->v[i], h->v[i] = h->v[p], h->v[p] = t;
        i = p;
    }
    return 1;
}

static hnode heap_pop(heap *h) {
    hnode top = h->v[0];
    size_t i = 0;
    h->v[0] = h->v[--h->n];
    for (;;) {
        size_t l = 2 * i + 1, r = l + 1, m = i;
        hnode t;
        if (l < h->n && better(&h->v[l], &h->v[m])) m = l;
        if (r < h->n && better(&h->v[r], &h->v[m])) m = r;
        if (m == i) break;
        t = h->v[i], h->v[i] = h->v[m], h->v[m] = t;
        i = m;
    }
    return top;
}

static pent *pmap_get(pmap *m, uint64_t key, int create) {
    size_t i;
    if (create && (m->used + 1) * 2 > m->cap) {
        size_t cap = m->cap ? m->cap * 2 : 65536, j;
        pent *e = calloc(cap, sizeof *e);
        if (!e) return NULL;
        for (j = 0; j < m->cap; j++)
            if (m->e[j].used) {
                size_t k = (size_t)mix64(m->e[j].key) & (cap - 1);
                while (e[k].used) k = (k + 1) & (cap - 1);
                e[k] = m->e[j];
            }
        free(m->e);
        m->e = e;
        m->cap = cap;
    }
    if (!m->cap) return NULL;
    for (i = (size_t)mix64(key) & (m->cap - 1); m->e[i].used; i = (i + 1) & (m->cap - 1))
        if (m->e[i].key == key) return &m->e[i];
    if (!create) return NULL;
    m->e[i].used = 1;
    m->e[i].key = key;
    m->used++;
    return &m->e[i];
}

static int pent_add_word(pent *p, int64_t w) {
    if (p->nw && p->words[p->nw - 1] == w) return 1;
    if (p->nw == p->cw) {
        int64_t cw = p->cw ? p->cw * 2 : 4;
        int64_t *v = realloc(p->words, (size_t)cw * sizeof *v);
        if (!v) return 0;
        p->words = v;
        p->cw = cw;
    }
    p->words[p->nw++] = w;
    return 1;
}

static int count_piece(const unsigned char *p, size_t n, void *user) {
    train_ctx *c = user;
    uint64_t h = fnv64(p, n);
    size_t j;
    if (n == 0) return 0;
    if ((c->wm.used + 1) * 2 > c->wm.cap) {
        size_t cap = c->wm.cap ? c->wm.cap * 2 : 65536, i;
        uint64_t *hh = calloc(cap, sizeof *hh);
        int64_t *ii = malloc(cap * sizeof *ii);
        if (!hh || !ii) {
            free(hh), free(ii);
            return c->failed = 1;
        }
        for (i = 0; i < cap; i++) ii[i] = -1;
        for (i = 0; i < c->wm.cap; i++)
            if (c->wm.idx[i] >= 0) {
                size_t k = (size_t)c->wm.h[i] & (cap - 1);
                while (ii[k] >= 0) k = (k + 1) & (cap - 1);
                hh[k] = c->wm.h[i];
                ii[k] = c->wm.idx[i];
            }
        free(c->wm.h);
        free(c->wm.idx);
        c->wm.h = hh;
        c->wm.idx = ii;
        c->wm.cap = cap;
    }
    for (j = (size_t)h & (c->wm.cap - 1); c->wm.idx[j] >= 0; j = (j + 1) & (c->wm.cap - 1)) {
        word *w = &c->w[c->wm.idx[j]];
        if (c->wm.h[j] == h && (size_t)w->n == n) {
            size_t k;
            for (k = 0; k < n && w->sym[k] == p[k]; k++) {
            }
            if (k == n) {
                w->count++;
                return 0;
            }
        }
    }
    if (c->nw == c->cw) {
        size_t cw = c->cw ? c->cw * 2 : 65536;
        word *v = realloc(c->w, cw * sizeof *v);
        if (!v) return c->failed = 1;
        c->w = v;
        c->cw = cw;
    }
    {
        word *w = &c->w[c->nw];
        size_t k;
        w->sym = malloc(n * sizeof *w->sym);
        if (!w->sym) return c->failed = 1;
        for (k = 0; k < n; k++) w->sym[k] = p[k]; /* the byte tokens are ids 0..255 while training */
        w->n = (int64_t)n;
        w->count = 1;
        w->stamp = -1;
    }
    c->wm.h[j] = h;
    c->wm.idx[j] = (int64_t)c->nw++;
    c->wm.used++;
    return 0;
}

/* add (sign = +1) or remove (-1) the adjacent pairs of word wi */
static int word_pairs(pmap *pm, heap *hp, const word *w, int64_t wi, int sign) {
    int64_t k;
    for (k = 0; k + 1 < w->n; k++) {
        pent *p = pmap_get(pm, pair_key(w->sym[k], w->sym[k + 1]), 1);
        if (!p) return 0;
        p->count += sign * w->count;
        if (sign > 0) {
            if (!pent_add_word(p, wi)) return 0;
            if (!p->banned && !heap_push(hp, p->count, w->sym[k], w->sym[k + 1])) return 0;
        }
    }
    return 1;
}

/* ------------------------------------------------- byte strings: sets and maps */

/* a set of byte strings (the removed tokens) */
typedef struct bset {
    bpe_bytes *v;
    int n, cap_v;
    int *idx; /* index + 1; 0 = empty */
    size_t cap;
} bset;

static void bset_free(bset *s) {
    bytes_list_free(s->v, s->n);
    free(s->idx);
    memset(s, 0, sizeof *s);
}

static int bset_has(const bset *s, const unsigned char *p, size_t n) {
    size_t i;
    if (!s || !s->cap) return 0;
    for (i = (size_t)fnv64(p, n) & (s->cap - 1); s->idx[i]; i = (i + 1) & (s->cap - 1)) {
        const bpe_bytes *e = &s->v[s->idx[i] - 1];
        if (e->n == n && (!n || !memcmp(e->p, p, n))) return 1;
    }
    return 0;
}

/* 0 = no memory (already there: 1) */
static int bset_add(bset *s, const unsigned char *p, size_t n) {
    size_t i;
    if (bset_has(s, p, n)) return 1;
    if ((size_t)(s->n + 1) * 2 > s->cap) {
        size_t cap = s->cap ? s->cap * 2 : 64, j;
        int *idx = calloc(cap, sizeof *idx), k;
        if (!idx) return 0;
        for (k = 0; k < s->n; k++) {
            for (j = (size_t)fnv64(s->v[k].p, s->v[k].n) & (cap - 1); idx[j]; j = (j + 1) & (cap - 1)) {
            }
            idx[j] = k + 1;
        }
        free(s->idx);
        s->idx = idx;
        s->cap = cap;
    }
    if (s->n == s->cap_v) {
        int cv = s->cap_v ? s->cap_v * 2 : 16;
        bpe_bytes *v = realloc(s->v, (size_t)cv * sizeof *v);
        if (!v) return 0;
        s->v = v;
        s->cap_v = cv;
    }
    if (!bytes_dup(&s->v[s->n], p, n)) return 0;
    for (i = (size_t)fnv64(p, n) & (s->cap - 1); s->idx[i]; i = (i + 1) & (s->cap - 1)) {
    }
    s->idx[i] = ++s->n;
    return 1;
}

/* token bytes -> id over a tokenizer that grows (the required tokens' merges) */
typedef struct idmap {
    int *id; /* id + 1; 0 = empty */
    size_t cap, used;
} idmap;

static int idmap_find(const idmap *m, const nmz_bpe *b, const unsigned char *p, size_t n) {
    size_t i;
    if (!m->cap) return -1;
    for (i = (size_t)fnv64(p, n) & (m->cap - 1); m->id[i]; i = (i + 1) & (m->cap - 1)) {
        int t = m->id[i] - 1;
        if ((size_t)b->len[t] == n && !memcmp(b->tok[t], p, n)) return t;
    }
    return -1;
}

/* 0 = no memory; the first id of equal bytes stays */
static int idmap_put(idmap *m, const nmz_bpe *b, int id) {
    size_t i;
    if (idmap_find(m, b, b->tok[id], (size_t)b->len[id]) >= 0) return 1;
    if ((m->used + 1) * 2 > m->cap) {
        size_t cap = m->cap ? m->cap * 2 : 1024, j, k;
        int *v = calloc(cap, sizeof *v);
        if (!v) return 0;
        for (k = 0; k < m->cap; k++)
            if (m->id[k]) {
                int t = m->id[k] - 1;
                for (j = (size_t)fnv64(b->tok[t], (size_t)b->len[t]) & (cap - 1); v[j]; j = (j + 1) & (cap - 1)) {
                }
                v[j] = t + 1;
            }
        free(m->id);
        m->id = v;
        m->cap = cap;
    }
    for (i = (size_t)fnv64(b->tok[id], (size_t)b->len[id]) & (m->cap - 1); m->id[i]; i = (i + 1) & (m->cap - 1)) {
    }
    m->id[i] = id + 1;
    m->used++;
    return 1;
}

/* ------------------------------------------------- the rules a learned merge keeps */

nmz_bpe_rules nmz_bpe_rules_defaults(void) {
    nmz_bpe_rules r;
    r.digits = NMZ_BPE_DIGITS_GROUPED;
    r.max_repeat = 4;
    r.symbols_apart = 1;
    return r;
}

nmz_bpe_build_opts nmz_bpe_build_defaults(void) {
    nmz_bpe_build_opts o;
    memset(&o, 0, sizeof o);
    o.rules = nmz_bpe_rules_defaults();
    return o;
}

/* may a merge make the token p[0..n)? (bytes of a character cut off at either end count as neither a symbol nor a
 * letter: they are on the way to one) */
static int token_allowed(const nmz_bpe_rules *r, const unsigned char *p, size_t n) {
    size_t i = 0;
    int sym = 0, alnum = 0, run = 0;
    uint32_t prev = 0xFFFFFFFFu;
    if (!r->max_repeat && !r->symbols_apart) return 1;
    while (i < n) {
        int nb, c;
        uint32_t cp = next_cp(p, i, n, &nb);
        c = cp == 0xFFFFFFFFu ? 0 : class_of(cp);
        if (c == C_OTHER) {
            sym = 1;
            run = cp == prev ? run + 1 : 1;
            prev = cp;
            if (r->max_repeat > 0 && run > r->max_repeat) return 0;
        } else {
            prev = 0xFFFFFFFFu;
            run = 0;
            alnum |= c == C_LETTER || c == C_NUMBER;
        }
        i += (size_t)nb;
    }
    return !(r->symbols_apart && sym && alnum);
}

/* special tokens that cut a text: the earliest in s[from..n), the longest there (as encoding matches them) */
typedef struct sp_cut {
    const bpe_bytes *v;
    int n;
    unsigned char first[256]; /* a special token starts with this byte */
} sp_cut;

static void sp_cut_init(sp_cut *c, const bpe_bytes *v, int n) {
    int i;
    c->v = v;
    c->n = n;
    memset(c->first, 0, sizeof c->first);
    for (i = 0; i < n; i++)
        if (v[i].n) c->first[v[i].p[0]] = 1;
}

static int sp_cut_next(const sp_cut *c, const unsigned char *s, size_t from, size_t n, size_t *at, size_t *len) {
    size_t k;
    int i;
    for (k = from; k < n && c->n; k++) {
        size_t best = 0;
        if (!c->first[s[k]]) continue;
        for (i = 0; i < c->n; i++)
            if (c->v[i].n > best && k + c->v[i].n <= n && !memcmp(s + k, c->v[i].p, c->v[i].n)) best = c->v[i].n;
        if (best) {
            *at = k;
            *len = best;
            return 1;
        }
    }
    *at = n;
    *len = 0;
    return 0;
}

/* ------------------------------------------------- learning under the rules */

typedef struct learn_in {
    const unsigned char *s;
    size_t n;
    int places;                /* merges to learn at most (each a token)  */
    nmz_bpe_rules rules;
    const sp_cut *cut;         /* the special tokens that cut the text   */
    const bset *banned;        /* tokens never made                       */
} learn_in;

/* the greedy merges on counted words, after b's merges: up to `places` new tokens, each a merge appended after
 * b's. A merge the rules refuse, or one making a banned token's bytes, is never learned; with `exists`, nor one
 * making bytes a token of b already has (no second token of the same bytes). A new token goes at b->n (b->n grows)
 * or, with `slots`, at slots[0], slots[1], ... (free places of b, their old bytes replaced). *made: how many. */
static int room_one(nmz_bpe *b);
static nmz_status grow(nmz_bpe *b, train_ctx *c, pmap *pm, heap *hp, int places, const nmz_bpe_rules *rules,
                       const bset *banned, idmap *exists, const int *slots, int *made) {
    int n_new = 0;
    *made = 0;
    while (n_new < places && hp->n > 0) {
        hnode top = heap_pop(hp);
        pent *p = pmap_get(pm, pair_key(top.l, top.r), 0), *q;
        int id, l = top.l, r = top.r, rank;
        int64_t w_i;
        unsigned char *cat;
        size_t cl;
        if (!p || p->banned || p->count != top.count) continue; /* stale, or a merge the rules refuse */
        if (p->count < 2) break;                                /* nothing left worth merging */
        cl = (size_t)b->len[l] + (size_t)b->len[r];
        if (!(cat = malloc(cl ? cl : 1))) goto nomem;
        memcpy(cat, b->tok[l], (size_t)b->len[l]);
        memcpy(cat + b->len[l], b->tok[r], (size_t)b->len[r]);
        if (!token_allowed(rules, cat, cl) || bset_has(banned, cat, cl) || (exists && idmap_find(exists, b, cat, cl) >= 0)) {
            free(cat);
            p->banned = 1; /* never again (its count may change: it stays out) */
            continue;
        }
        if (!room_one(b)) {
            free(cat);
            goto nomem;
        }
        if (slots) {
            id = slots[n_new];
            free(b->tok[id]);
        } else {
            id = b->n++;
        }
        b->tok[id] = cat;
        b->len[id] = (int)cl;
        if (exists && !idmap_put(exists, b, id)) goto nomem;
        rank = b->n_merges++;
        b->ml[rank] = l;
        b->mr[rank] = r;
        b->mres[rank] = id;
        /* every word that may hold the pair: its pairs out, the merge, its pairs in */
        for (w_i = 0; w_i < p->nw; w_i++) {
            int64_t wi = p->words[w_i], a, z;
            int has = 0;
            word *w = &c->w[wi];
            if (w->stamp == n_new) continue;
            for (a = 0; a + 1 < w->n; a++)
                if (w->sym[a] == l && w->sym[a + 1] == r) has = 1;
            if (!has) continue;
            w->stamp = n_new;
            if (!word_pairs(pm, hp, w, wi, -1)) goto nomem;
            for (a = 0, z = 0; a < w->n;) {
                if (a + 1 < w->n && w->sym[a] == l && w->sym[a + 1] == r) {
                    w->sym[z++] = id;
                    a += 2;
                } else {
                    w->sym[z++] = w->sym[a++];
                }
            }
            w->n = z;
            if (!word_pairs(pm, hp, w, wi, +1)) goto nomem;
            p = pmap_get(pm, pair_key(l, r), 0); /* the map may have grown */
            if (!p) break;
        }
        q = pmap_get(pm, pair_key(l, r), 0);
        if (q) q->count = 0;
        n_new++;
    }
    *made = n_new;
    return NMZ_OK;
nomem:
    *made = n_new;
    return nmz__fail(NMZ_ERR_NOMEM, "out of memory (training the tokenizer)");
}

/* the merges learned from a text: the 256 bytes (ids 0..255) and a token per merge, in rank order (256 + rank); no
 * special tokens yet. b->byte_id and the index are not set (finish, or prefix_of, does). */
static nmz_status learn(nmz_bpe **out, const learn_in *in) {
    train_ctx c;
    pmap pm;
    heap hp;
    nmz_bpe *b = NULL;
    int i, n_merges = 0;
    size_t pos = 0, k;
    nmz_status st = NMZ_OK;
    *out = NULL;
    memset(&c, 0, sizeof c);
    memset(&pm, 0, sizeof pm);
    memset(&hp, 0, sizeof hp);
    c.text = in->s;
    /* the pre-tokens of the text between special tokens, counted */
    while (pos < in->n && !c.failed) {
        size_t at, L;
        sp_cut_next(in->cut, in->s, pos, in->n, &at, &L);
        if (at > pos && (st = pretokenize(in->s + pos, at - pos, in->rules.digits, count_piece, &c)) != NMZ_OK) goto done;
        pos = at + L;
    }
    if (c.failed) {
        st = nmz__fail(NMZ_ERR_NOMEM, "out of memory (counting the words of %zu bytes)", in->n);
        goto done;
    }
    if ((st = bpe_alloc(&b, 256 + in->places, in->places, 0)) != NMZ_OK) goto done;
    for (i = 0; i < 256; i++) {
        unsigned char byte = (unsigned char)i;
        if ((st = set_token(b, i, &byte, 1)) != NMZ_OK) goto done;
    }
    b->n = 256;
    b->digits = in->rules.digits;
    for (k = 0; k < c.nw; k++)
        if (!word_pairs(&pm, &hp, &c.w[k], (int64_t)k, +1)) goto nomem;
    if ((st = grow(b, &c, &pm, &hp, in->places, &in->rules, in->banned, NULL, NULL, &n_merges)) != NMZ_OK) goto done;
    *out = b;
    b = NULL;
    goto done;
nomem:
    st = nmz__fail(NMZ_ERR_NOMEM, "out of memory (training the tokenizer)");
done:
    for (k = 0; k < c.nw; k++) free(c.w[k].sym);
    free(c.w);
    free(c.wm.h);
    free(c.wm.idx);
    for (k = 0; k < pm.cap; k++) free(pm.e[k].words);
    free(pm.e);
    free(hp.v);
    nmz_bpe_free(b);
    return st;
}

/* room for one more token and one more merge in b: 0 = no memory */
static int room_one(nmz_bpe *b) {
    if (b->n + 1 >= b->tok_cap) {
        int cap = b->tok_cap * 2 + 16;
        unsigned char **t = realloc(b->tok, (size_t)cap * sizeof *t);
        int *l;
        if (!t) return 0;
        b->tok = t;
        if (!(l = realloc(b->len, (size_t)cap * sizeof *l))) return 0;
        b->len = l;
        memset(b->tok + b->tok_cap, 0, (size_t)(cap - b->tok_cap) * sizeof *t);
        memset(b->len + b->tok_cap, 0, (size_t)(cap - b->tok_cap) * sizeof *l);
        b->tok_cap = cap;
    }
    if (b->n_merges + 1 >= b->merge_cap) {
        int cap = b->merge_cap * 2 + 16, *v;
        if (!(v = realloc(b->ml, (size_t)cap * sizeof *v))) return 0;
        b->ml = v;
        if (!(v = realloc(b->mr, (size_t)cap * sizeof *v))) return 0;
        b->mr = v;
        if (!(v = realloc(b->mres, (size_t)cap * sizeof *v))) return 0;
        b->mres = v;
        b->merge_cap = cap;
    }
    return 1;
}

/* a merge l + r -> res after every other, in the index too: 0 = no memory */
static int add_merge(nmz_bpe *b, int l, int r, int res) {
    uint64_t k = pair_key(l, r);
    size_t i;
    if (!room_one(b)) return 0;
    b->ml[b->n_merges] = l;
    b->mr[b->n_merges] = r;
    b->mres[b->n_merges] = res;
    b->n_merges++;
    if ((size_t)b->n_merges * 2 + 16 > b->cap) return index_merges(b) == NMZ_OK;
    for (i = (size_t)mix64(k) & (b->cap - 1); b->ranks[i]; i = (i + 1) & (b->cap - 1))
        if (b->keys[i] == k) return 1; /* (the lower rank stays) */
    b->keys[i] = k;
    b->ranks[i] = b->n_merges;
    return 1;
}

/* the first B merges of a learned tokenizer, as a tokenizer of their own (no special tokens) */
static nmz_status prefix_of(nmz_bpe **out, const nmz_bpe *L, int B) {
    nmz_bpe *b = NULL;
    nmz_status s;
    int i;
    *out = NULL;
    if ((s = bpe_alloc(&b, 256 + B, B, 0)) != NMZ_OK) return s;
    for (i = 0; i < 256 + B; i++)
        if ((s = set_token(b, i, L->tok[i], (size_t)L->len[i])) != NMZ_OK) {
            nmz_bpe_free(b);
            return s;
        }
    b->n = 256 + B;
    memcpy(b->ml, L->ml, (size_t)B * sizeof *b->ml);
    memcpy(b->mr, L->mr, (size_t)B * sizeof *b->mr);
    memcpy(b->mres, L->mres, (size_t)B * sizeof *b->mres);
    b->n_merges = B;
    b->digits = L->digits;
    for (i = 0; i < 256; i++) b->byte_id[i] = i;
    if ((s = index_merges(b)) != NMZ_OK) {
        nmz_bpe_free(b);
        return s;
    }
    *out = b;
    return NMZ_OK;
}

/* a text's ids as one piece (no pre-tokenizing): its bytes merged by rank. *ids malloc'd */
static int piece_ids(const nmz_bpe *b, const unsigned char *p, size_t n, int **ids, size_t *m) {
    size_t k, j = 0;
    if (!(*ids = malloc((n ? n : 1) * sizeof **ids))) return 0;
    for (k = 0; k < n; k++)
        if (b->byte_id[p[k]] >= 0) (*ids)[j++] = b->byte_id[p[k]];
    *m = merge_piece(b, *ids, j);
    return 1;
}

/* the label of a token's bytes for a message (␣ for a space, as the views show it), malloc'd */
static char *bytes_label(const unsigned char *p, size_t n) {
    char *o = malloc(n * 4 + 3), *w = o;
    size_t i = 0;
    if (!o) return NULL;
    while (i < n) {
        int nb;
        uint32_t cp = next_cp(p, i, n, &nb);
        if (cp == ' ') memcpy(w, "\xe2\x90\xa3", 3), w += 3;
        else if (cp == '\n') memcpy(w, "\xe2\x8f\x8e", 3), w += 3;
        else if (cp == '\t') memcpy(w, "\\t", 2), w += 2;
        else if (cp == 0xFFFFFFFFu || cp < 0x20 || cp == 0x7F) {
            static const char hx[] = "0123456789ABCDEF";
            w[0] = '\\', w[1] = 'x', w[2] = hx[p[i] >> 4], w[3] = hx[p[i] & 15];
            w += 4;
        } else {
            memcpy(w, p + i, (size_t)nb);
            w += nb;
        }
        i += (size_t)nb;
    }
    *w = '\0';
    return o;
}

/* the required ordinary tokens joined after the merges b has: each encoded with them, its pieces joined left to
 * right by merges at the end (an intermediate that is a removed token: the next pair instead), so that its own
 * text encodes to it. *new_tokens: the tokens added. */
static nmz_status add_required(nmz_bpe *b, const bpe_bytes *req, int n_req, const bset *banned, int *new_tokens) {
    idmap m;
    int i, *ids = NULL;
    size_t k;
    nmz_status s = NMZ_OK;
    memset(&m, 0, sizeof m);
    *new_tokens = 0;
    for (i = 0; i < b->n; i++)
        if (!idmap_put(&m, b, i)) goto nomem;
    for (i = 0; i < n_req; i++) {
        size_t cnt = 0;
        free(ids);
        if (!piece_ids(b, req[i].p, req[i].n, &ids, &cnt)) goto nomem;
        while (cnt > 1) {
            size_t j, at = cnt;
            int res, l, r, rk;
            unsigned char *cat = NULL;
            size_t cl = 0;
            for (j = 0; j + 1 < cnt; j++) {
                size_t la = (size_t)b->len[ids[j]], lb = (size_t)b->len[ids[j + 1]];
                unsigned char *t = malloc(la + lb);
                if (!t) goto nomem;
                memcpy(t, b->tok[ids[j]], la);
                memcpy(t + la, b->tok[ids[j + 1]], lb);
                if (cnt == 2 || !bset_has(banned, t, la + lb)) {
                    at = j;
                    cat = t;
                    cl = la + lb;
                    break;
                }
                free(t);
            }
            if (at == cnt) {
                char *lab = bytes_label(req[i].p, req[i].n);
                s = nmz__fail(NMZ_ERR_STATE, "The required token '%s' can only be built from a removed token: nothing "
                              "was removed.", lab ? lab : "?");
                free(lab);
                goto out;
            }
            l = ids[at];
            r = ids[at + 1];
            if ((rk = rank_of(b, l, r)) >= 0) {
                res = b->mres[rk];
            } else {
                if ((res = idmap_find(&m, b, cat, cl)) < 0) {
                    if (!room_one(b)) {
                        free(cat);
                        goto nomem;
                    }
                    res = b->n;
                    b->tok[res] = cat;
                    b->len[res] = (int)cl;
                    cat = NULL;
                    b->n++;
                    (*new_tokens)++;
                    if (!idmap_put(&m, b, res)) goto nomem;
                }
                if (!add_merge(b, l, r, res)) {
                    free(cat);
                    goto nomem;
                }
            }
            free(cat);
            ids[at] = res;
            for (k = at + 1; k + 1 < cnt; k++) ids[k] = ids[k + 1];
            cnt--;
        }
    }
    /* each one's text encodes to it */
    for (i = 0; i < n_req; i++) {
        size_t cnt = 0;
        free(ids);
        if (!piece_ids(b, req[i].p, req[i].n, &ids, &cnt)) goto nomem;
        if (cnt != 1 || (size_t)b->len[ids[0]] != req[i].n || memcmp(b->tok[ids[0]], req[i].p, req[i].n)) {
            char *lab = bytes_label(req[i].p, req[i].n);
            s = nmz__fail(NMZ_ERR_STATE, "The required token '%s' could not be made one token by merges.", lab ? lab : "?");
            free(lab);
            goto out;
        }
    }
    goto out;
nomem:
    s = nmz__fail(NMZ_ERR_NOMEM, "out of memory (the required tokens)");
out:
    free(ids);
    free(m.id);
    return s;
}

/* does the pre-tokenizer keep t whole (one piece)? */
typedef struct one_piece {
    size_t n, pieces, first;
} one_piece;

static int count_one(const unsigned char *p, size_t n, void *user) {
    one_piece *o = user;
    (void)p;
    if (!o->pieces) o->first = n;
    o->pieces++;
    return 0;
}

static int is_one_piece(const unsigned char *t, size_t n, int digits) {
    one_piece o;
    memset(&o, 0, sizeof o);
    if (pretokenize(t, n, digits, count_one, &o) != NMZ_OK) return 0;
    return o.pieces == 1 && o.first == n;
}

static int starts_word(const unsigned char *t, size_t n) {
    int nb;
    uint32_t cp;
    if (!n) return 0;
    cp = next_cp(t, 0, n, &nb);
    return cp != 0xFFFFFFFFu && (class_of(cp) == C_LETTER || class_of(cp) == C_NUMBER);
}

/* a list of byte strings that grows */
typedef struct blist {
    bpe_bytes *v;
    int n, cap;
} blist;

static int blist_has(const blist *l, const unsigned char *p, size_t n) {
    int i;
    for (i = 0; i < l->n; i++)
        if (l->v[i].n == n && !memcmp(l->v[i].p, p, n)) return 1;
    return 0;
}

static int blist_add(blist *l, const unsigned char *p, size_t n) {
    if (l->n == l->cap) {
        int cap = l->cap ? l->cap * 2 : 16;
        bpe_bytes *v = realloc(l->v, (size_t)cap * sizeof *v);
        if (!v) return 0;
        l->v = v;
        l->cap = cap;
    }
    if (!bytes_dup(&l->v[l->n], p, n)) return 0;
    l->n++;
    return 1;
}

static int cmp_len(const void *a, const void *b) {
    const bpe_bytes *x = a, *y = b;
    if (x->n != y->n) return x->n < y->n ? -1 : 1;
    return memcmp(x->p, y->p, x->n);
}

static nmz_status build_impl(nmz_bpe **out, const unsigned char *s, size_t n, const nmz_bpe_build_opts *o) {
    blist sp, ord;
    bset banned;
    sp_cut cut;
    learn_in in;
    nmz_bpe *L = NULL, *t = NULL;
    nmz_status st = NMZ_OK;
    int i, places, B, cost = 0, L_n;
    memset(&sp, 0, sizeof sp);
    memset(&ord, 0, sizeof ord);
    memset(&banned, 0, sizeof banned);
    *out = NULL;
    if (o->n_specials < 0 || (o->n_specials && !o->specials) || o->n_required < 0 || (o->n_required && !o->required) ||
        o->n_removed < 0 || (o->n_removed && (!o->removed || !o->removed_len)))
        return nmz__fail(NMZ_ERR_ARG, "n_specials, n_required and n_removed must be >= 0, with their lists set");
    if (o->rules.digits < 0 || o->rules.digits > NMZ_BPE_DIGITS_RUNS)
        return nmz__fail(NMZ_ERR_ARG, "The digit rule is grouped, runs, or a group size from 1 to %d.", NMZ_BPE_DIGITS_RUNS - 1);
    if (o->rules.max_repeat < 0) return nmz__fail(NMZ_ERR_ARG, "The longest run of one symbol is 0 (any length) or more.");
    for (i = 0; i < o->n_specials; i++) {
        if (!o->specials[i] || !*o->specials[i]) return nmz__fail(NMZ_ERR_ARG, "an empty special token");
        if (!blist_has(&sp, (const unsigned char *)o->specials[i], strlen(o->specials[i])) &&
            !blist_add(&sp, (const unsigned char *)o->specials[i], strlen(o->specials[i])))
            goto nomem;
    }
    for (i = 0; i < o->n_removed; i++)
        if (!bset_add(&banned, o->removed[i], o->removed_len[i])) goto nomem;
    /* the required tokens: ordinary ones (one piece) and special ones (cut by the pre-tokenizer) */
    for (i = 0; i < o->n_required; i++) {
        const unsigned char *r = (const unsigned char *)(o->required[i] ? o->required[i] : "");
        size_t rn = strlen((const char *)r), v;
        unsigned char *sp_form;
        if (!rn) continue;
        if (!(sp_form = malloc(rn + 2))) goto nomem;
        sp_form[0] = ' ';
        memcpy(sp_form + 1, r, rn);
        for (v = 0; v < (starts_word(r, rn) ? 2u : 1u); v++) {
            const unsigned char *p = v ? sp_form : r;
            size_t pn = rn + v;
            if (pn == 1 || blist_has(&sp, p, pn) || blist_has(&ord, p, pn)) continue;
            if (bset_has(&banned, p, pn)) {
                char *lab = bytes_label(p, pn);
                st = nmz__fail(NMZ_ERR_ARG, "'%s' is both required and removed.", lab ? lab : "?");
                free(lab);
                free(sp_form);
                goto done;
            }
            if (!(is_one_piece(p, pn, o->rules.digits) ? blist_add(&ord, p, pn) : blist_add(&sp, p, pn))) {
                free(sp_form);
                goto nomem;
            }
        }
        free(sp_form);
    }
    /* (token ids are floats in a model, exact below 2^24: the vocabulary's only bound besides memory) */
    places = o->vocab_size - 256 - sp.n;
    if (o->vocab_size > NMZ_MAX_VOCAB || places < 0) {
        if (o->n_required)
            st = nmz__fail(NMZ_ERR_ARG, "%d tokens are too few: the 256 bytes and the %d special token%s (the required "
                           "ones that are no single piece among them) need %d.", o->vocab_size, sp.n, sp.n == 1 ? "" : "s",
                           256 + sp.n);
        else
            st = nmz__fail(NMZ_ERR_ARG, "a byte-level vocabulary needs 256 + %d special tokens at least (and at most %d), got %d",
                           sp.n, NMZ_MAX_VOCAB, o->vocab_size);
        goto done;
    }
    if (ord.n) qsort(ord.v, (size_t)ord.n, sizeof *ord.v, cmp_len); /* shorter first: longer ones build on them */
    sp_cut_init(&cut, sp.v, sp.n);
    in.s = s;
    in.n = n;
    in.places = places;
    in.rules = o->rules;
    in.cut = &cut;
    in.banned = &banned;
    if ((st = learn(&L, &in)) != NMZ_OK) goto done;
    L_n = L->n_merges;
    /* the learned merges cut back until they and the required tokens fit: B + cost(B) <= places */
    for (B = L_n;;) {
        if ((st = prefix_of(&t, L, B)) != NMZ_OK) goto done;
        if ((st = add_required(t, ord.v, ord.n, &banned, &cost)) != NMZ_OK) goto done;
        if (B + cost <= places) break;
        nmz_bpe_free(t);
        t = NULL;
        if (places - cost < B) B = places - cost;
        else B--;
        if (B < 0) {
            st = nmz__fail(NMZ_ERR_ARG, "%d tokens are too few for the required tokens: they need %d place%s besides the "
                           "256 bytes and %d special token%s.", o->vocab_size, cost, cost == 1 ? "" : "s", sp.n,
                           sp.n == 1 ? "" : "s");
            goto done;
        }
    }
    while (B < L_n && ord.n) { /* back up while one more learned merge still fits */
        nmz_bpe *t2 = NULL;
        int c2 = 0;
        if ((st = prefix_of(&t2, L, B + 1)) != NMZ_OK) goto done;
        if ((st = add_required(t2, ord.v, ord.n, &banned, &c2)) != NMZ_OK) {
            nmz_bpe_free(t2);
            goto done;
        }
        if (B + 1 + c2 > places) {
            nmz_bpe_free(t2);
            break;
        }
        nmz_bpe_free(t);
        t = t2;
        B++;
    }
    /* the special tokens last: the end of a text first */
    {
        int *spv = realloc(t->special, ((size_t)sp.n + 1) * sizeof *spv);
        if (!spv) goto nomem;
        t->special = spv;
    }
    for (i = 0; i < sp.n; i++) {
        if (!room_one(t)) goto nomem;
        if ((st = set_token(t, t->n, sp.v[i].p, sp.v[i].n)) != NMZ_OK) goto done;
        t->special[i] = t->n++;
    }
    t->n_special = sp.n;
    if (t->n_merges > t->n) { /* (a reader before 2.3.0 checks merges <= tokens) */
        st = nmz__fail(NMZ_ERR_STATE, "the required tokens made more merges than the tokenizer has tokens");
        goto done;
    }
    if ((st = finish(t)) != NMZ_OK) goto done;
    /* how it was built (its source, when a file, set by build_from_file): the required tokens as given, the removed */
    if (!(t->recipe = calloc(1, sizeof *t->recipe))) goto nomem;
    t->recipe->size = o->vocab_size;
    t->recipe->rules = o->rules;
    if (o->n_required > 0) {
        if (!(t->recipe->req = calloc((size_t)o->n_required, sizeof *t->recipe->req))) goto nomem;
        for (i = 0; i < o->n_required; i++) {
            const char *q = o->required[i] ? o->required[i] : "";
            if (!bytes_dup(&t->recipe->req[t->recipe->n_req], (const unsigned char *)q, strlen(q))) goto nomem;
            t->recipe->n_req++;
        }
    }
    if (o->n_removed > 0) {
        if (!(t->recipe->rem = calloc((size_t)o->n_removed, sizeof *t->recipe->rem))) goto nomem;
        for (i = 0; i < o->n_removed; i++) {
            if (!bytes_dup(&t->recipe->rem[t->recipe->n_rem], o->removed[i], o->removed_len[i])) goto nomem;
            t->recipe->n_rem++;
        }
    }
    *out = t;
    t = NULL;
    goto done;
nomem:
    st = nmz__fail(NMZ_ERR_NOMEM, "out of memory (training the tokenizer)");
done:
    nmz_bpe_free(L);
    nmz_bpe_free(t);
    bytes_list_free(sp.v, sp.n);
    bytes_list_free(ord.v, ord.n);
    bset_free(&banned);
    return st;
}

nmz_status nmz_bpe_build(nmz_bpe **out, const char *text, size_t n, const nmz_bpe_build_opts *o) {
    if (!out || (!text && n) || !o) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    *out = NULL;
    return build_impl(out, (const unsigned char *)(text ? text : ""), n, o);
}

nmz_status nmz_bpe_train(nmz_bpe **out, const char *text, size_t n, int vocab_size, const char *const *specials,
                         int n_specials) {
    nmz_bpe_build_opts o = nmz_bpe_build_defaults();
    if (!out || (!text && n)) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    *out = NULL;
    if (n_specials < 0 || (n_specials && !specials)) return nmz__fail(NMZ_ERR_ARG, "n_specials must be >= 0, with specials set");
    /* token ids are floats in a model (exact below 2^24): the vocabulary's only bound besides memory */
    if ((long long)vocab_size < 256LL + n_specials || vocab_size > NMZ_MAX_VOCAB)
        return nmz__fail(NMZ_ERR_ARG, "a byte-level vocabulary needs 256 + %d special tokens at least (and at most %d), got %d",
                         n_specials, NMZ_MAX_VOCAB, vocab_size);
    o.vocab_size = vocab_size;
    o.rules.max_repeat = 0; /* GPT-2's way: no rules */
    o.rules.symbols_apart = 0;
    o.specials = specials;
    o.n_specials = n_specials;
    return build_impl(out, (const unsigned char *)(text ? text : ""), n, &o);
}

/* ------------------------------------------------- GPT-2's file format */

/* room for n bytes in *buf (*cap of them now): 0 = no memory */
static int bytes_room(unsigned char **buf, size_t *cap, size_t n) {
    unsigned char *p;
    if (n <= *cap && *buf) return 1;
    if (!(p = realloc(*buf, n ? n : 1))) return 0;
    *buf = p;
    *cap = n ? n : 1;
    return 1;
}

/* the special tokens found as GPT-2's are: longer than a byte and made by no merge ("<|endoftext|>"), every one of
 * them in id order (b->special grown to hold them). 0 = no memory */
static int find_specials(nmz_bpe *b, const int *made) {
    int i, k = 0, *sp;
    for (i = 0; i < b->n; i++) k += b->len[i] > 1 && !made[i];
    if (!(sp = realloc(b->special, ((size_t)k + 1) * sizeof *sp))) return 0;
    b->special = sp;
    b->n_special = 0;
    for (i = 0; i < b->n; i++)
        if (b->len[i] > 1 && !made[i]) b->special[b->n_special++] = i;
    return 1;
}

/* GPT-2's bytes_to_unicode: printable bytes stand for themselves, the
 * others for 256, 257, … in byte order */
static void byte_map(uint32_t fwd[256], int inv[324]) {
    int b, n = 0;
    for (b = 0; b < 324; b++) inv[b] = -1;
    for (b = 0; b < 256; b++) {
        int printable = (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF);
        fwd[b] = printable ? (uint32_t)b : (uint32_t)(256 + n++);
        inv[fwd[b]] = b;
    }
}

static nmz_status read_all(const char *path, char **buf, size_t *len) {
    FILE *f = nmz__fopen(path, "rb");
    int64_t sz;
    if (!f) return nmz__open_fail(path, errno);
    /* 64-bit offsets: a file past 2 GiB too (long is 32 bits on Windows) */
    if (nmz__fseek64(f, 0, SEEK_END) != 0 || (sz = nmz__ftell64(f)) < 0 || nmz__fseek64(f, 0, SEEK_SET) != 0 ||
        (uint64_t)sz >= SIZE_MAX) {
        fclose(f);
        return nmz__fail(NMZ_ERR_IO, "cannot read '%s'", path);
    }
    *buf = malloc((size_t)sz + 1);
    if (!*buf) {
        fclose(f);
        return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    }
    if (fread(*buf, 1, (size_t)sz, f) != (size_t)sz) {
        fclose(f);
        free(*buf);
        *buf = NULL;
        return nmz__fail(NMZ_ERR_IO, "cannot read '%s'", path);
    }
    fclose(f);
    (*buf)[sz] = '\0';
    *len = (size_t)sz;
    return NMZ_OK;
}

/* a JSON string at p (after the quote) as code points mapped back to bytes
 * into out (at most cap); returns the position after the closing quote */
static const char *json_token(const char *p, const char *end, const int *inv, unsigned char *out, size_t cap, size_t *n,
                              int *bad) {
    *n = 0;
    while (p < end && *p != '"') {
        uint32_t cp;
        int nb;
        if (*p == '\\') {
            p++;
            if (p >= end) break;
            switch (*p) {
            case 'n': cp = '\n'; p++; break;
            case 't': cp = '\t'; p++; break;
            case 'r': cp = '\r'; p++; break;
            case 'b': cp = '\b'; p++; break;
            case 'f': cp = '\f'; p++; break;
            case 'u': {
                unsigned v = 0;
                int k;
                for (k = 1; k <= 4 && p + k < end; k++) {
                    char h = p[k];
                    v = v * 16 + (unsigned)(h >= '0' && h <= '9' ? h - '0' : h >= 'a' && h <= 'f' ? h - 'a' + 10 : h >= 'A' && h <= 'F' ? h - 'A' + 10 : 0);
                }
                p += 5;
                cp = v;
                if (v >= 0xD800 && v <= 0xDBFF && p + 6 <= end && p[0] == '\\' && p[1] == 'u') { /* surrogate pair */
                    unsigned lo = 0;
                    for (k = 2; k < 6; k++) {
                        char h = p[k];
                        lo = lo * 16 + (unsigned)(h >= '0' && h <= '9' ? h - '0' : h >= 'a' && h <= 'f' ? h - 'a' + 10 : h >= 'A' && h <= 'F' ? h - 'A' + 10 : 0);
                    }
                    cp = 0x10000u + ((v - 0xD800u) << 10) + (lo - 0xDC00u);
                    p += 6;
                }
                break;
            }
            default: cp = (unsigned char)*p++; break; /* \" \\ \/ */
            }
        } else {
            cp = next_cp((const unsigned char *)p, 0, (size_t)(end - p), &nb);
            p += nb;
        }
        if (cp >= 324 || inv[cp] < 0) *bad = 1;
        else if (*n < cap) out[(*n)++] = (unsigned char)inv[cp];
        else *bad = 1;
    }
    return p < end ? p + 1 : p;
}

/* token bytes -> id (for merges.txt) */
typedef struct tmap {
    uint64_t *h;
    int *id;
    size_t cap;
} tmap;

static int tmap_find(const tmap *m, const nmz_bpe *b, const unsigned char *p, size_t n) {
    uint64_t h = fnv64(p, n);
    size_t i;
    for (i = (size_t)h & (m->cap - 1); m->id[i] >= 0; i = (i + 1) & (m->cap - 1))
        if (m->h[i] == h && (size_t)b->len[m->id[i]] == n && !memcmp(b->tok[m->id[i]], p, n)) return m->id[i];
    return -1;
}

nmz_status nmz_bpe_load_gpt2(nmz_bpe **out, const char *vocab_json, const char *merges_txt) {
    char *vj = NULL, *mt = NULL;
    size_t vn = 0, mn = 0, i;
    uint32_t fwd[256];
    int inv[324], count = 0, nm = 0, bad = 0, *made = NULL;
    int64_t max_id = -1;
    size_t entries = 0, cap_tok = 0;
    unsigned char *tok = NULL; /* a token's bytes: no longer than its JSON text, so vn bytes hold any */
    nmz_bpe *b = NULL;
    tmap tm;
    const char *p, *end;
    nmz_status s;
    if (!out || !vocab_json || !merges_txt) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    *out = NULL;
    memset(&tm, 0, sizeof tm);
    byte_map(fwd, inv);
    if ((s = read_all(vocab_json, &vj, &vn)) != NMZ_OK) return s;
    if ((s = read_all(merges_txt, &mt, &mn)) != NMZ_OK) goto done;
    /* pass 1: the largest id and the number of entries */
    end = vj + vn;
    for (p = vj; p < end; p++) {
        if (*p == ':') {
            const char *q = p + 1;
            int64_t v;
            while (q < end && (*q == ' ' || *q == '\t' || *q == '\r' || *q == '\n')) q++;
            v = strtoll(q, NULL, 10);
            if (v > max_id) max_id = v;
            entries++;
        } else if (*p == '"') { /* skip strings (they may hold ':') */
            for (p++; p < end && *p != '"'; p++)
                if (*p == '\\') p++;
        }
    }
    /* ids are floats in a model (exact below 2^24): the only bound besides memory */
    if (entries < 256 || max_id < 0 || (size_t)max_id + 1 != entries || entries > (size_t)NMZ_MAX_VOCAB) {
        s = nmz__fail(NMZ_ERR_FORMAT, "%s: not a GPT-2 vocab.json (%zu entries, largest id %" PRId64 "; at most %d)", vocab_json,
                      entries, max_id, NMZ_MAX_VOCAB);
        goto done;
    }
    count = (int)entries;
    for (p = mt, i = 0; p < mt + mn; p++)
        if (*p == '\n') i++;
    if (i >= (size_t)INT_MAX) {
        s = nmz__fail(NMZ_ERR_FORMAT, "%s: %zu lines, more merges than a tokenizer holds (%d)", merges_txt, i, INT_MAX - 1);
        goto done;
    }
    if (!bytes_room(&tok, &cap_tok, vn + 1)) {
        s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        goto done;
    }
    if ((s = bpe_alloc(&b, count, (int)i + 1, 0)) != NMZ_OK) goto done;
    b->n = count;
    /* pass 2: the tokens */
    for (p = vj; p < end;) {
        size_t n = 0;
        int64_t v;
        while (p < end && *p != '"') p++;
        if (p >= end) break;
        p = json_token(p + 1, end, inv, tok, cap_tok, &n, &bad);
        while (p < end && *p != ':') p++;
        if (p >= end) break;
        v = strtoll(p + 1, (char **)&p, 10);
        if (v < 0 || v >= count || b->tok[v]) {
            s = nmz__fail(NMZ_ERR_FORMAT, "%s: id %" PRId64 " is out of range or appears twice", vocab_json, v);
            goto done;
        }
        if ((s = set_token(b, (int)v, tok, n)) != NMZ_OK) goto done;
    }
    for (i = 0; i < (size_t)count; i++)
        if (!b->tok[i]) {
            s = nmz__fail(NMZ_ERR_FORMAT, "%s: id %zu is missing", vocab_json, i);
            goto done;
        }
    if (bad) {
        s = nmz__fail(NMZ_ERR_FORMAT, "%s: a token is not in GPT-2's byte-to-character map", vocab_json);
        goto done;
    }
    /* bytes -> id */
    tm.cap = 16;
    while (tm.cap < (size_t)count * 2) tm.cap *= 2;
    tm.h = calloc(tm.cap, sizeof *tm.h);
    tm.id = malloc(tm.cap * sizeof *tm.id);
    made = calloc((size_t)count, sizeof *made);
    if (!tm.h || !tm.id || !made) {
        s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        goto done;
    }
    for (i = 0; i < tm.cap; i++) tm.id[i] = -1;
    for (i = 0; i < (size_t)count; i++) {
        uint64_t h = fnv64(b->tok[i], (size_t)b->len[i]);
        size_t j = (size_t)h & (tm.cap - 1);
        if (tmap_find(&tm, b, b->tok[i], (size_t)b->len[i]) >= 0) continue; /* the first id of duplicate bytes */
        while (tm.id[j] >= 0) j = (j + 1) & (tm.cap - 1);
        tm.h[j] = h;
        tm.id[j] = (int)i;
    }
    /* merges.txt: "#version: 0.2", then "A B" per line in rank order */
    for (p = mt; p < mt + mn;) {
        const char *eol = memchr(p, '\n', (size_t)(mt + mn - p)), *sp;
        const char *le = eol ? eol : mt + mn;
        size_t na = 0, nb2 = 0;
        unsigned char *ab = tok; /* A's bytes, then B's (at most the line's own bytes: the buffer holds vn + 1) */
        int la, lb, lab, bad2 = 0;
        if (le > p && le[-1] == '\r') le--;
        if (le == p || (le - p >= 8 && !memcmp(p, "#version", 8))) {
            p = eol ? eol + 1 : mt + mn;
            continue;
        }
        sp = memchr(p, ' ', (size_t)(le - p));
        if (!sp) {
            s = nmz__fail(NMZ_ERR_FORMAT, "%s: line %d is not \"A B\"", merges_txt, nm + 2);
            goto done;
        }
        /* each half is code points of the byte map (no quotes, no escapes) */
        if ((size_t)(le - p) + 1 > cap_tok && !bytes_room(&tok, &cap_tok, (size_t)(le - p) + 1)) {
            s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
            goto done;
        }
        ab = tok;
        {
            const char *q;
            for (q = p; q < sp;) {
                int k;
                uint32_t cp = next_cp((const unsigned char *)q, 0, (size_t)(sp - q), &k);
                q += k;
                if (cp >= 324 || inv[cp] < 0) bad2 = 1;
                else ab[na++] = (unsigned char)inv[cp];
            }
            for (q = sp + 1; q < le;) {
                int k;
                uint32_t cp = next_cp((const unsigned char *)q, 0, (size_t)(le - q), &k);
                q += k;
                if (cp >= 324 || inv[cp] < 0) bad2 = 1;
                else ab[na + nb2++] = (unsigned char)inv[cp];
            }
        }
        la = bad2 ? -1 : tmap_find(&tm, b, ab, na);
        lb = bad2 ? -1 : tmap_find(&tm, b, ab + na, nb2);
        lab = bad2 ? -1 : tmap_find(&tm, b, ab, na + nb2);
        if (la < 0 || lb < 0 || lab < 0) {
            s = nmz__fail(NMZ_ERR_FORMAT, "%s: line %d merges tokens that vocab.json does not have", merges_txt, nm + 2);
            goto done;
        }
        b->ml[nm] = la;
        b->mr[nm] = lb;
        b->mres[nm] = lab;
        made[lab] = 1;
        nm++;
        p = eol ? eol + 1 : mt + mn;
    }
    b->n_merges = nm;
    /* special tokens: longer than a byte and made by no merge ("<|endoftext|>"), all of them */
    s = find_specials(b, made) ? finish(b) : nmz__fail(NMZ_ERR_NOMEM, "out of memory");
done:
    free(tok);
    free(vj);
    free(mt);
    free(tm.h);
    free(tm.id);
    free(made);
    if (s == NMZ_OK)
        *out = b;
    else
        nmz_bpe_free(b);
    return s;
}

/* the bytes of a token written in GPT-2's byte-to-character map (no quotes, no escapes): 0 = ok (out holds len
 * bytes at least: a token's bytes are no more than its text's) */
static int unmap(const char *s, size_t len, const int *inv, unsigned char *out, size_t *n) {
    size_t i = 0;
    *n = 0;
    while (i < len) {
        int k;
        uint32_t cp = next_cp((const unsigned char *)s, i, len, &k);
        i += (size_t)k;
        if (cp >= 324 || inv[cp] < 0) return -1;
        out[(*n)++] = (unsigned char)inv[cp];
    }
    return 0;
}

/* a byte-level BPE from lists, as a GGUF file keeps one (tokenizer.ggml.tokens: each token in
 * GPT-2's byte map, by id; tokenizer.ggml.merges: "A B" in rank order). The same tokenizer as vocab.json +
 * merges.txt give (nmz_bpe_load_gpt2), special tokens found the same way. */
nmz_status nmz__bpe_from_lists(nmz_bpe **out, char *const *tokens, int n, char *const *merges, int n_merges, const char *what) {
    uint32_t fwd[256];
    int inv[324], *made = NULL, i, nm = 0;
    unsigned char *tok = NULL; /* a token's (or a merge's) bytes, as long as its text */
    size_t cap_tok = 0;
    nmz_bpe *b = NULL;
    tmap tm;
    nmz_status s;
    if (!out || !tokens || (!merges && n_merges)) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    *out = NULL;
    memset(&tm, 0, sizeof tm);
    byte_map(fwd, inv);
    /* ids are floats in a model (exact below 2^24): the only bound besides memory */
    if (n < 256 || n > NMZ_MAX_VOCAB || n_merges < 0 || n_merges == INT_MAX)
        return nmz__fail(NMZ_ERR_FORMAT, "%s: %d tokens is not a byte-level BPE (256..%d)", what, n, NMZ_MAX_VOCAB);
    if ((s = bpe_alloc(&b, n, n_merges + 1, 0)) != NMZ_OK) return s;
    b->n = n;
    for (i = 0; i < n; i++) {
        size_t len = 0, tl = tokens[i] ? strlen(tokens[i]) : 0;
        if (tokens[i] && !bytes_room(&tok, &cap_tok, tl)) {
            s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
            goto done;
        }
        if (!tokens[i] || unmap(tokens[i], tl, inv, tok, &len)) {
            s = nmz__fail(NMZ_ERR_FORMAT, "%s: token %d is not in GPT-2's byte-to-character map", what, i);
            goto done;
        }
        if ((s = set_token(b, i, tok, len)) != NMZ_OK) goto done;
    }
    tm.cap = 16;
    while (tm.cap < (size_t)n * 2) tm.cap *= 2;
    tm.h = calloc(tm.cap, sizeof *tm.h);
    tm.id = malloc(tm.cap * sizeof *tm.id);
    made = calloc((size_t)n, sizeof *made);
    if (!tm.h || !tm.id || !made) {
        s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        goto done;
    }
    for (i = 0; i < (int)tm.cap; i++) tm.id[i] = -1;
    for (i = 0; i < n; i++) {
        uint64_t h = fnv64(b->tok[i], (size_t)b->len[i]);
        size_t j = (size_t)h & (tm.cap - 1);
        if (tmap_find(&tm, b, b->tok[i], (size_t)b->len[i]) >= 0) continue; /* the first id of duplicate bytes */
        while (tm.id[j] >= 0) j = (j + 1) & (tm.cap - 1);
        tm.h[j] = h;
        tm.id[j] = i;
    }
    for (i = 0; i < n_merges; i++) {
        const char *m = merges[i], *sp = m ? strchr(m, ' ') : NULL;
        size_t na = 0, nb2 = 0, ml = m ? strlen(m) : 0;
        unsigned char *ab;
        int la, lb, lab;
        if (!bytes_room(&tok, &cap_tok, ml)) {
            s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
            goto done;
        }
        ab = tok; /* A's bytes, then B's */
        if (!sp || unmap(m, (size_t)(sp - m), inv, ab, &na) || unmap(sp + 1, strlen(sp + 1), inv, ab + na, &nb2)) {
            s = nmz__fail(NMZ_ERR_FORMAT, "%s: merge %d is not \"A B\" in GPT-2's byte map", what, i);
            goto done;
        }
        la = tmap_find(&tm, b, ab, na);
        lb = tmap_find(&tm, b, ab + na, nb2);
        lab = tmap_find(&tm, b, ab, na + nb2);
        if (la < 0 || lb < 0 || lab < 0) {
            s = nmz__fail(NMZ_ERR_FORMAT, "%s: merge %d joins tokens the vocabulary does not have", what, i);
            goto done;
        }
        b->ml[nm] = la;
        b->mr[nm] = lb;
        b->mres[nm] = lab;
        made[lab] = 1;
        nm++;
    }
    b->n_merges = nm;
    s = find_specials(b, made) ? finish(b) : nmz__fail(NMZ_ERR_NOMEM, "out of memory");
done:
    free(tok);
    free(tm.h);
    free(tm.id);
    free(made);
    if (s == NMZ_OK)
        *out = b;
    else
        nmz_bpe_free(b);
    return s;
}

static void put_mapped(FILE *f, const unsigned char *t, int n, const uint32_t *fwd, int json) {
    int k;
    for (k = 0; k < n; k++) {
        uint32_t cp = fwd[t[k]];
        char u[5];
        if (json && (cp == '"' || cp == '\\')) fputc('\\', f);
        nmz_utf8_encode(cp, u);
        fputs(u, f);
    }
}

nmz_status nmz_bpe_save_gpt2(const nmz_bpe *b, const char *vocab_json, const char *merges_txt) {
    FILE *f;
    uint32_t fwd[256];
    int inv[324], i;
    if (!b || !vocab_json || !merges_txt) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    byte_map(fwd, inv);
    if (!(f = nmz__fopen(vocab_json, "wb"))) return nmz__fail(NMZ_ERR_IO, "cannot write '%s': %s", vocab_json, strerror(errno));
    fputc('{', f);
    for (i = 0; i < b->n; i++) {
        fputs(i ? ", \"" : "\"", f);
        put_mapped(f, b->tok[i], b->len[i], fwd, 1);
        fprintf(f, "\": %d", i);
    }
    fputs("}\n", f);
    if (fclose(f) != 0) return nmz__fail(NMZ_ERR_IO, "cannot write '%s'", vocab_json);
    if (!(f = nmz__fopen(merges_txt, "wb"))) return nmz__fail(NMZ_ERR_IO, "cannot write '%s': %s", merges_txt, strerror(errno));
    fputs("#version: 0.2\n", f);
    for (i = 0; i < b->n_merges; i++) {
        put_mapped(f, b->tok[b->ml[i]], b->len[b->ml[i]], fwd, 0);
        fputc(' ', f);
        put_mapped(f, b->tok[b->mr[i]], b->len[b->mr[i]], fwd, 0);
        fputc('\n', f);
    }
    if (fclose(f) != 0) return nmz__fail(NMZ_ERR_IO, "cannot write '%s'", merges_txt);
    return NMZ_OK;
}

nmz_status nmz_bpe_train_file(nmz_bpe **out, const char *path, int vocab_size, const char *const *specials, int n_specials,
                              size_t *n_bytes) {
    char *t = NULL;
    size_t n = 0, i, k = 0;
    nmz_status s;
    if (!out || !path) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    if ((s = read_all(path, &t, &n)) != NMZ_OK) return s;
    /* as the text loader reads it: no BOM, CR LF -> LF */
    i = n >= 3 && (unsigned char)t[0] == 0xEF && (unsigned char)t[1] == 0xBB && (unsigned char)t[2] == 0xBF ? 3 : 0;
    for (; i < n; i++) {
        if (t[i] == '\r') {
            if (i + 1 < n && t[i + 1] == '\n') continue;
            t[k++] = '\n';
        } else {
            t[k++] = t[i];
        }
    }
    if (n_bytes) *n_bytes = k;
    s = nmz_bpe_train(out, t, k, vocab_size, specials, n_specials);
    free(t);
    return s;
}

/* --tokenizer PATH: a directory with GPT-2's vocab.json and merges.txt, or a
 * model file whose tokenizer is taken */
nmz_status nmz__load_tokenizer(const char *path, nmz_bpe **out) {
    char *vj, *mt;
    FILE *f;
    nmz_status s;
    size_t n = strlen(path);
    *out = NULL;
    if (n >= 4 && !strcmp(path + n - 4, ".nmz")) {
        nmz_net *net = NULL;
        s = nmz_net_load(&net, path);
        if (s != NMZ_OK) return s;
        if (!nmz_net_tokenizer(net)) {
            nmz_net_free(net);
            return nmz__fail(NMZ_ERR_ARG, "%s has no BPE tokenizer", path);
        }
        s = nmz_bpe_copy(out, nmz_net_tokenizer(net));
        nmz_net_free(net);
        return s;
    }
    vj = nmz__aprintf("%s/vocab.json", path);
    mt = nmz__aprintf("%s/merges.txt", path);
    if (!vj || !mt) {
        s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    } else if (!(f = nmz__fopen(vj, "rb"))) {
        s = nmz__fail(NMZ_ERR_IO, "--tokenizer %s: no vocab.json there (a directory with GPT-2's vocab.json and "
                                  "merges.txt, or a .nmz model with a tokenizer)", path);
    } else {
        fclose(f);
        s = nmz_bpe_load_gpt2(out, vj, mt);
    }
    free(vj);
    free(mt);
    return s;
}

/* ------------------------------------------------- in model files (io/nmz.c) */

/* section "bpe": u32 1 (the pre-tokenizer: GPT-2's), u32 tokens, per token
 * u32 length + bytes, u32 merges, per merge u32 left right result, u32
 * special tokens, per special u32 id */
nmz_status nmz__bpe_write(const nmz_bpe *b, nmz_writer *w, nmz_status (*put)(nmz_writer *, const void *, size_t)) {
    int i;
    nmz_write_u32(w, b->digits == NMZ_BPE_DIGITS_GROUPED ? 1 : 2); /* 2: the digit rule follows */
    nmz_write_u32(w, (uint32_t)b->n);
    for (i = 0; i < b->n; i++) {
        nmz_write_u32(w, (uint32_t)b->len[i]);
        put(w, b->tok[i], (size_t)b->len[i]);
    }
    nmz_write_u32(w, (uint32_t)b->n_merges);
    for (i = 0; i < b->n_merges; i++) {
        nmz_write_u32(w, (uint32_t)b->ml[i]);
        nmz_write_u32(w, (uint32_t)b->mr[i]);
        nmz_write_u32(w, (uint32_t)b->mres[i]);
    }
    nmz_write_u32(w, (uint32_t)b->n_special);
    for (i = 0; i < b->n_special; i++) nmz_write_u32(w, (uint32_t)b->special[i]);
    if (b->digits != NMZ_BPE_DIGITS_GROUPED) nmz_write_u32(w, (uint32_t)b->digits);
    return NMZ_OK;
}

nmz_status nmz__bpe_read(nmz_bpe **out, nmz_reader *r, nmz_status (*get)(nmz_reader *, void *, size_t)) {
    uint32_t version = 0, n = 0, nm = 0, ns = 0, v, i;
    nmz_bpe *b = NULL;
    nmz_status s;
    *out = NULL;
    nmz_read_u32(r, &version);
    if (nmz_read_u32(r, &n) != NMZ_OK) return nmz__last_status();
    /* (2.2 read at most 10,000,000 tokens of 4096 bytes and 64 special tokens; ids are floats in a model, exact
     * below 2^24: that is the bound now, and a token is as long as it is) */
    if ((version != 1 && version != 2) || n < 256 || n > (uint32_t)NMZ_MAX_VOCAB)
        return nmz__fail(NMZ_ERR_FORMAT, "corrupt bpe section");
    if ((s = bpe_alloc(&b, (int)n, 1, 0)) != NMZ_OK) return s;
    b->n = (int)n;
    for (i = 0; i < n; i++) {
        unsigned char *t;
        if (nmz_read_u32(r, &v) != NMZ_OK || v > (uint32_t)INT_MAX) {
            nmz_bpe_free(b);
            return nmz__fail(NMZ_ERR_FORMAT, "corrupt bpe section");
        }
        if (!(t = malloc(v ? v : 1))) {
            nmz_bpe_free(b);
            return nmz__fail(NMZ_ERR_NOMEM, "out of memory (a token of %u bytes)", (unsigned)v);
        }
        if (get(r, t, v) != NMZ_OK) {
            free(t);
            nmz_bpe_free(b);
            return nmz__fail(NMZ_ERR_FORMAT, "corrupt bpe section");
        }
        b->tok[i] = t; /* its own bytes, as set_token would copy them */
        b->len[i] = (int)v;
    }
    if (nmz_read_u32(r, &nm) != NMZ_OK || nm > n) {
        nmz_bpe_free(b);
        return nmz__fail(NMZ_ERR_FORMAT, "corrupt bpe section");
    }
    free(b->ml), free(b->mr), free(b->mres);
    b->ml = malloc(((size_t)nm + 1) * sizeof *b->ml);
    b->mr = malloc(((size_t)nm + 1) * sizeof *b->mr);
    b->mres = malloc(((size_t)nm + 1) * sizeof *b->mres);
    if (!b->ml || !b->mr || !b->mres) {
        nmz_bpe_free(b);
        return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    }
    for (i = 0; i < nm; i++) {
        uint32_t a = 0, c = 0, d = 0;
        nmz_read_u32(r, &a);
        nmz_read_u32(r, &c);
        if (nmz_read_u32(r, &d) != NMZ_OK) {
            nmz_bpe_free(b);
            return nmz__fail(NMZ_ERR_FORMAT, "corrupt bpe section");
        }
        b->ml[i] = (int)a;
        b->mr[i] = (int)c;
        b->mres[i] = (int)d;
    }
    b->n_merges = (int)nm;
    if (nmz_read_u32(r, &ns) != NMZ_OK || ns > n) { /* each one a token */
        nmz_bpe_free(b);
        return nmz__fail(NMZ_ERR_FORMAT, "corrupt bpe section");
    }
    {
        int *sp = realloc(b->special, ((size_t)ns + 1) * sizeof *sp);
        if (!sp) {
            nmz_bpe_free(b);
            return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        }
        b->special = sp;
    }
    for (i = 0; i < ns; i++) {
        if (nmz_read_u32(r, &v) != NMZ_OK) {
            nmz_bpe_free(b);
            return nmz__fail(NMZ_ERR_FORMAT, "corrupt bpe section");
        }
        b->special[i] = (int)v;
    }
    b->n_special = (int)ns;
    if (version == 2) { /* the digit rule; version 1 is GPT-2's */
        if (nmz_read_u32(r, &v) != NMZ_OK || v < 1 || v > NMZ_BPE_DIGITS_RUNS) {
            nmz_bpe_free(b);
            return nmz__fail(NMZ_ERR_FORMAT, "corrupt bpe section (digit rule)");
        }
        b->digits = (int)v;
    }
    if ((s = finish(b)) != NMZ_OK) {
        nmz_bpe_free(b);
        return s;
    }
    *out = b;
    return NMZ_OK;
}

/* ------------------------------------------------- SHA-256 (FIPS 180-4): a source text's identity */

typedef struct sha256_ctx {
    uint32_t h[8];
    unsigned char buf[64];
    uint64_t len;
    size_t used;
} sha256_ctx;

static const uint32_t k_sha[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};

#define ROR32(x, n) (((x) >> (n)) | ((x) << (32 - (n))))

static void sha256_block(sha256_ctx *c, const unsigned char *p) {
    uint32_t w[64], a, b, d, e, f, g, h, cc, t1, t2;
    int i;
    for (i = 0; i < 16; i++)
        w[i] = (uint32_t)p[4 * i] << 24 | (uint32_t)p[4 * i + 1] << 16 | (uint32_t)p[4 * i + 2] << 8 | p[4 * i + 3];
    for (i = 16; i < 64; i++) {
        uint32_t s0 = ROR32(w[i - 15], 7) ^ ROR32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = ROR32(w[i - 2], 17) ^ ROR32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    a = c->h[0], b = c->h[1], cc = c->h[2], d = c->h[3], e = c->h[4], f = c->h[5], g = c->h[6], h = c->h[7];
    for (i = 0; i < 64; i++) {
        t1 = h + (ROR32(e, 6) ^ ROR32(e, 11) ^ ROR32(e, 25)) + ((e & f) ^ (~e & g)) + k_sha[i] + w[i];
        t2 = (ROR32(a, 2) ^ ROR32(a, 13) ^ ROR32(a, 22)) + ((a & b) ^ (a & cc) ^ (b & cc));
        h = g, g = f, f = e, e = d + t1, d = cc, cc = b, b = a, a = t1 + t2;
    }
    c->h[0] += a, c->h[1] += b, c->h[2] += cc, c->h[3] += d, c->h[4] += e, c->h[5] += f, c->h[6] += g, c->h[7] += h;
}

static void sha256_init(sha256_ctx *c) {
    static const uint32_t h0[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                                   0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    memcpy(c->h, h0, sizeof h0);
    c->len = 0;
    c->used = 0;
}

static void sha256_add(sha256_ctx *c, const unsigned char *p, size_t n) {
    c->len += n;
    while (n) {
        size_t k = 64 - c->used < n ? 64 - c->used : n;
        memcpy(c->buf + c->used, p, k);
        c->used += k;
        p += k;
        n -= k;
        if (c->used == 64) {
            sha256_block(c, c->buf);
            c->used = 0;
        }
    }
}

static void sha256_end(sha256_ctx *c, unsigned char out[32]) {
    uint64_t bits = c->len * 8;
    unsigned char pad = 0x80, z = 0, L[8];
    int i;
    sha256_add(c, &pad, 1);
    while (c->used != 56) sha256_add(c, &z, 1);
    for (i = 0; i < 8; i++) L[i] = (unsigned char)(bits >> (56 - 8 * i));
    sha256_add(c, L, 8);
    for (i = 0; i < 8; i++) {
        out[4 * i] = (unsigned char)(c->h[i] >> 24);
        out[4 * i + 1] = (unsigned char)(c->h[i] >> 16);
        out[4 * i + 2] = (unsigned char)(c->h[i] >> 8);
        out[4 * i + 3] = (unsigned char)c->h[i];
    }
}

/* a file's SHA-256 and size, read in pieces: 0, or -1 when it cannot be read (errno kept) */
static int sha256_file(const char *path, unsigned char out[32], uint64_t *bytes) {
    FILE *f = nmz__fopen(path, "rb");
    unsigned char buf[65536];
    size_t k;
    sha256_ctx c;
    int bad;
    if (!f) return -1;
    sha256_init(&c);
    while ((k = fread(buf, 1, sizeof buf, f)) > 0) sha256_add(&c, buf, k);
    bad = ferror(f);
    fclose(f);
    if (bad) return -1;
    *bytes = c.len;
    sha256_end(&c, out);
    return 0;
}

/* tests: the SHA-256 of bytes, hex */
void nmz__sha256_hex(const void *p, size_t n, char hex[65]) {
    sha256_ctx c;
    unsigned char d[32];
    int i;
    sha256_init(&c);
    sha256_add(&c, p, n);
    sha256_end(&c, d);
    for (i = 0; i < 32; i++) snprintf(hex + 2 * i, 3, "%02x", d[i]);
}

/* ------------------------------------------------- a file's text, the recipe */

/* the text of a file as the text loader reads it (no BOM, CR LF -> LF), from its bytes in place: its new length */
static size_t as_text(char *t, size_t n) {
    size_t i = n >= 3 && (unsigned char)t[0] == 0xEF && (unsigned char)t[1] == 0xBB && (unsigned char)t[2] == 0xBF ? 3 : 0,
           k = 0;
    for (; i < n; i++) {
        if (t[i] == '\r') {
            if (i + 1 < n && t[i + 1] == '\n') continue;
            t[k++] = '\n';
        } else {
            t[k++] = t[i];
        }
    }
    return k;
}

/* build from a file's bytes (read whole), with the recipe kept: name, its SHA-256 and size */
static nmz_status build_from_file(nmz_bpe **out, const char *path, const char *name, const nmz_bpe_build_opts *o,
                                  size_t *n_bytes, const unsigned char *want_sha) {
    char *t = NULL;
    size_t n = 0, k;
    sha256_ctx c;
    unsigned char sha[32];
    nmz_status s;
    bpe_recipe *r;
    if ((s = read_all(path, &t, &n)) != NMZ_OK) return s;
    sha256_init(&c);
    sha256_add(&c, (const unsigned char *)t, n);
    sha256_end(&c, sha);
    if (want_sha && memcmp(sha, want_sha, 32)) {
        free(t);
        return nmz__fail(NMZ_ERR_STATE, "The text the tokenizer was learned from, %s, has changed since the tokenizer was "
                         "built (its SHA-256 differs), so the places of removed tokens could not be filled the same way: "
                         "nothing was removed.", name ? name : path);
    }
    k = as_text(t, n);
    if (n_bytes) *n_bytes = k;
    s = build_impl(out, (const unsigned char *)t, k, o);
    free(t);
    if (s != NMZ_OK) return s;
    r = (*out)->recipe; /* (build_impl's) its source */
    if (!(r->data = nmz__strdup(name ? name : path))) {
        nmz_bpe_free(*out);
        *out = NULL;
        return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    }
    memcpy(r->sha, sha, 32);
    r->data_bytes = (uint64_t)n;
    return NMZ_OK;
}

nmz_status nmz_bpe_build_file(nmz_bpe **out, const char *path, const char *name, const nmz_bpe_build_opts *o,
                              size_t *n_bytes) {
    if (!out || !path || !o) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    *out = NULL;
    return build_from_file(out, path, name, o, n_bytes, NULL);
}

/* the required-tokens file's format */
nmz_status nmz_bpe_required_parse(const char *text, size_t n, char ***tokens, int *n_tokens) {
    const unsigned char *s = (const unsigned char *)text;
    size_t i = 0, cap = 0;
    char **v = NULL;
    int cnt = 0;
    if (!tokens || !n_tokens || (!text && n)) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    *tokens = NULL;
    *n_tokens = 0;
    if (n >= 3 && s[0] == 0xEF && s[1] == 0xBB && s[2] == 0xBF) i = 3;
    while (i < n) {
        size_t a = i, e, k;
        char *t, *w;
        while (i < n && s[i] != '\n') i++;
        e = i;
        if (i < n) i++;
        while (a < e && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r')) a++;
        while (e > a && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\r')) e--;
        if (a == e) continue;
        if (!(t = malloc(e - a + 1))) goto nomem;
        for (k = a, w = t; k < e; k++) {
            if (s[k] == '\\' && k + 1 < e && strchr("stn\\", s[k + 1])) {
                char c = (char)s[++k];
                *w++ = c == 's' ? ' ' : c == 't' ? '\t' : c == 'n' ? '\n' : '\\';
            } else {
                *w++ = (char)s[k];
            }
        }
        *w = '\0';
        if (!*t || memchr(t, '\0', (size_t)(w - t))) { /* (a NUL byte cannot be a token here) */
            free(t);
            continue;
        }
        if ((size_t)cnt == cap) {
            size_t c2 = cap ? cap * 2 : 16;
            char **nv = realloc(v, c2 * sizeof *nv);
            if (!nv) {
                free(t);
                goto nomem;
            }
            v = nv;
            cap = c2;
        }
        v[cnt++] = t;
    }
    *tokens = v;
    *n_tokens = cnt;
    return NMZ_OK;
nomem:
    nmz_bpe_required_free(v, cnt);
    return nmz__fail(NMZ_ERR_NOMEM, "out of memory (the required tokens)");
}

nmz_status nmz_bpe_required_read(const char *path, char ***tokens, int *n_tokens) {
    char *t = NULL;
    size_t n = 0;
    nmz_status s;
    if (!path || !tokens || !n_tokens) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    *tokens = NULL;
    *n_tokens = 0;
    if ((s = read_all(path, &t, &n)) != NMZ_OK) return s;
    s = nmz_bpe_required_parse(t, n, tokens, n_tokens);
    free(t);
    return s;
}

void nmz_bpe_required_free(char **tokens, int n_tokens) {
    int i;
    for (i = 0; tokens && i < n_tokens; i++) free(tokens[i]);
    free(tokens);
}

int nmz_bpe_get_recipe(const nmz_bpe *b, nmz_bpe_recipe *out) {
    const bpe_recipe *r = b ? b->recipe : NULL;
    int i;
    if (!r || !r->data) return 0; /* (a tokenizer learned from a text in memory keeps no source) */
    if (out) {
        memset(out, 0, sizeof *out);
        out->data = r->data;
        for (i = 0; i < 32; i++) snprintf(out->sha256 + 2 * i, 3, "%02x", r->sha[i]);
        out->data_bytes = r->data_bytes;
        out->size = r->size;
        out->rules = r->rules;
        out->n_required = r->n_req;
        out->n_removed = r->n_rem;
    }
    return 1;
}

const unsigned char *nmz_bpe_required_token(const nmz_bpe *b, int i, size_t *len) {
    const bpe_recipe *r = b ? b->recipe : NULL;
    if (!r || i < 0 || i >= r->n_req) {
        if (len) *len = 0;
        return NULL;
    }
    if (len) *len = r->req[i].n;
    return r->req[i].p;
}

const unsigned char *nmz_bpe_removed_token(const nmz_bpe *b, int i, size_t *len) {
    const bpe_recipe *r = b ? b->recipe : NULL;
    if (!r || i < 0 || i >= r->n_rem) {
        if (len) *len = 0;
        return NULL;
    }
    if (len) *len = r->rem[i].n;
    return r->rem[i].p;
}

int nmz_bpe_is_required(const nmz_bpe *b, int id) {
    const bpe_recipe *r = b ? b->recipe : NULL;
    int i;
    size_t L;
    if (!r || id < 0 || id >= b->n) return 0;
    L = (size_t)b->len[id];
    for (i = 0; i < r->n_req; i++) {
        const bpe_bytes *q = &r->req[i];
        if (q->n == L && !memcmp(q->p, b->tok[id], L)) return 1;
        if (q->n + 1 == L && b->tok[id][0] == ' ' && starts_word(q->p, q->n) && !memcmp(q->p, b->tok[id] + 1, q->n))
            return 1;
    }
    return 0;
}

int nmz_bpe_is_special(const nmz_bpe *b, int id) {
    int i;
    for (i = 0; b && i < b->n_special; i++)
        if (b->special[i] == id) return 1;
    return 0;
}

int nmz_bpe_token_parts(const nmz_bpe *b, int id, int *left, int *right) {
    int r;
    if (left) *left = -1;
    if (right) *right = -1;
    if (!b || id < 0 || id >= b->n || nmz_bpe_is_special(b, id)) return 0;
    for (r = 0; r < b->n_merges; r++)
        if (b->mres[r] == id) {
            if (left) *left = b->ml[r];
            if (right) *right = b->mr[r];
            return 1;
        }
    return 0;
}

/* ------------------------------------------------- the review: what goes, the refill */

int nmz__bpe_has_recipe(const nmz_bpe *b) { return b && b->recipe && b->recipe->data; }

void nmz__bpe_drop_recipe(nmz_bpe *b) {
    if (!b) return;
    recipe_free(b->recipe);
    b->recipe = NULL;
}

/* b without the merges that join a token of mark[] or make one (the tokens stay, their places free): *out */
static nmz_status without_merges(const nmz_bpe *b, const unsigned char *mark, nmz_bpe **out) {
    nmz_bpe *w = NULL;
    nmz_status s;
    int r, k = 0;
    if ((s = nmz_bpe_copy(&w, b)) != NMZ_OK) return s;
    for (r = 0; r < w->n_merges; r++)
        if (!mark[w->ml[r]] && !mark[w->mr[r]] && !mark[w->mres[r]]) {
            w->ml[k] = w->ml[r];
            w->mr[k] = w->mr[r];
            w->mres[k] = w->mres[r];
            k++;
        }
    w->n_merges = k;
    if ((s = index_merges(w)) != NMZ_OK) {
        nmz_bpe_free(w);
        return s;
    }
    *out = w;
    return NMZ_OK;
}

/* the required tokens of b (ordinary ones) that w no longer makes whole: the first, or -1 */
static int required_broken(const nmz_bpe *b, const nmz_bpe *w) {
    int i, *ids = NULL;
    size_t cap = 0;
    for (i = 0; i < b->n; i++) {
        size_t k, m = 0, L = (size_t)b->len[i];
        if (!nmz_bpe_is_required(b, i) || nmz_bpe_is_special(b, i) || L < 2) continue;
        if (L > cap) {
            int *v = realloc(ids, L * sizeof *v);
            if (!v) {
                free(ids);
                return -2;
            }
            ids = v;
            cap = L;
        }
        for (k = 0; k < L; k++)
            if (w->byte_id[b->tok[i][k]] >= 0) ids[m++] = w->byte_id[b->tok[i][k]];
        m = merge_piece(w, ids, m);
        if (m != 1 || ids[0] != i) {
            free(ids);
            return i;
        }
    }
    free(ids);
    return -1;
}

nmz_status nmz__bpe_going(const nmz_bpe *b, const int *ids, int n, int **going, int *n_going) {
    unsigned char *mark = NULL;
    int i, r, changed, cnt = 0;
    int *prod = NULL, *badp = NULL;
    nmz_status s = NMZ_OK;
    *going = NULL;
    *n_going = 0;
    if (n <= 0 || !ids) return nmz__fail(NMZ_ERR_ARG, "Name at least one token to remove.");
    if (!(mark = calloc((size_t)b->n, 1)) || !(prod = calloc((size_t)b->n, sizeof *prod)) ||
        !(badp = calloc((size_t)b->n, sizeof *badp)))
        goto nomem;
    for (i = 0; i < n; i++) {
        int id = ids[i];
        char *lab;
        if (id < 0 || id >= b->n) {
            s = nmz__fail(NMZ_ERR_ARG, "There is no token with id %d (the tokenizer has 0 to %d).", id, b->n - 1);
            goto out;
        }
        lab = bytes_label(b->tok[id], (size_t)b->len[id]);
        if (b->len[id] == 1 && b->byte_id[b->tok[id][0]] == id)
            s = nmz__fail(NMZ_ERR_ARG, "'%s' is one of the 256 byte tokens every text is made of: it cannot be removed.",
                          lab ? lab : "?");
        else if (b->n_special && b->special[0] == id)
            s = nmz__fail(NMZ_ERR_ARG, "'%s' marks the end of a text: it cannot be removed.", lab ? lab : "?");
        else if (nmz_bpe_is_required(b, id))
            s = nmz__fail(NMZ_ERR_ARG, "'%s' is a required token of this tokenizer: it cannot be removed.", lab ? lab : "?");
        else if (nmz_bpe_is_special(b, id))
            s = nmz__fail(NMZ_ERR_ARG, "'%s' is a special token of this tokenizer: it cannot be removed.", lab ? lab : "?");
        free(lab);
        if (s != NMZ_OK) goto out;
        mark[id] = 1;
    }
    /* a token goes with them when every merge that makes it joins one that goes (required ones stay: rebuilt) */
    for (r = 0; r < b->n_merges; r++) prod[b->mres[r]]++;
    do {
        changed = 0;
        memset(badp, 0, (size_t)b->n * sizeof *badp);
        for (r = 0; r < b->n_merges; r++)
            if (mark[b->ml[r]] || mark[b->mr[r]]) badp[b->mres[r]]++;
        for (i = 0; i < b->n; i++)
            if (!mark[i] && prod[i] && badp[i] == prod[i] && !nmz_bpe_is_required(b, i)) {
                mark[i] = 1;
                changed = 1;
            }
    } while (changed);
    /* the required tokens must stay whole: refused (before anyone is asked) when they would not */
    {
        nmz_bpe *w = NULL;
        int broken;
        if ((s = without_merges(b, mark, &w)) != NMZ_OK) goto out;
        broken = required_broken(b, w);
        nmz_bpe_free(w);
        if (broken == -2) goto nomem;
        if (broken >= 0) {
            char *lab = bytes_label(b->tok[broken], (size_t)b->len[broken]);
            s = nmz__fail(NMZ_ERR_ARG, "The required token '%s' is built on %s, so %s cannot be removed: nothing was "
                          "removed.", lab ? lab : "?", n == 1 ? "this token" : "these tokens", n == 1 ? "it" : "they");
            free(lab);
            goto out;
        }
    }
    for (i = 0; i < b->n; i++) cnt += mark[i];
    if (!(*going = malloc((size_t)cnt * sizeof **going + 1))) goto nomem;
    for (i = 0, cnt = 0; i < b->n; i++)
        if (mark[i]) (*going)[cnt++] = i;
    *n_going = cnt;
    goto out;
nomem:
    s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
out:
    free(mark);
    free(prod);
    free(badp);
    return s;
}

nmz_status nmz__bpe_source_check(const nmz_bpe *b, const char *path) {
    unsigned char sha[32];
    uint64_t bytes = 0;
    const bpe_recipe *r = b->recipe;
    if (sha256_file(path, sha, &bytes) != 0)
        return nmz__fail(NMZ_ERR_IO, "The text the tokenizer was learned from, %s, is not available any more, so the places "
                         "of removed tokens could not be filled: nothing was removed.", r->data);
    if (bytes != r->data_bytes || memcmp(sha, r->sha, 32))
        return nmz__fail(NMZ_ERR_STATE, "The text the tokenizer was learned from, %s, has changed since the tokenizer was "
                         "built (its SHA-256 differs), so the places of removed tokens could not be filled the same way: "
                         "nothing was removed.", r->data);
    return NMZ_OK;
}

/* the tokenizer without the going tokens, their places filled with the next merges learned from the same text: every
 * other token keeps its id and bytes, every merge that stays keeps its order, and the new ones come after them, each
 * making a new token in a going token's id (ascending). Banned: the going tokens and those removed before. */
nmz_status nmz__bpe_refill(const nmz_bpe *old, const char *path, const int *going, int n_going, nmz_bpe **out) {
    const bpe_recipe *r = old->recipe;
    unsigned char *mark = NULL, sha[32];
    nmz_bpe *w = NULL;
    bset banned;
    idmap exists;
    bpe_bytes *spv = NULL;
    sp_cut cut;
    train_ctx c;
    pmap pm;
    heap hp;
    sha256_ctx sc;
    char *t = NULL;
    size_t n = 0, pos = 0, k;
    int i, made = 0;
    nmz_status s = NMZ_OK;
    *out = NULL;
    memset(&banned, 0, sizeof banned);
    memset(&exists, 0, sizeof exists);
    memset(&c, 0, sizeof c);
    memset(&pm, 0, sizeof pm);
    memset(&hp, 0, sizeof hp);
    if ((s = read_all(path, &t, &n)) != NMZ_OK)
        return nmz__fail(NMZ_ERR_IO, "The text the tokenizer was learned from, %s, is not available any more, so the places "
                         "of removed tokens could not be filled: nothing was removed.", r->data);
    sha256_init(&sc);
    sha256_add(&sc, (const unsigned char *)t, n);
    sha256_end(&sc, sha);
    if (memcmp(sha, r->sha, 32)) {
        s = nmz__fail(NMZ_ERR_STATE, "The text the tokenizer was learned from, %s, has changed since the tokenizer was "
                      "built (its SHA-256 differs), so the places of removed tokens could not be filled the same way: "
                      "nothing was removed.", r->data);
        goto done;
    }
    n = as_text(t, n);
    if (!(mark = calloc((size_t)old->n + 1, 1))) goto nomem;
    for (i = 0; i < n_going; i++) mark[going[i]] = 1;
    if ((s = without_merges(old, mark, &w)) != NMZ_OK) goto done;
    /* never made again: the going tokens, those removed before; nor a second token of bytes one has */
    for (i = 0; i < r->n_rem; i++)
        if (!bset_add(&banned, r->rem[i].p, r->rem[i].n)) goto nomem;
    for (i = 0; i < n_going; i++)
        if (!bset_add(&banned, old->tok[going[i]], (size_t)old->len[going[i]])) goto nomem;
    for (i = 0; i < w->n; i++)
        if (!mark[i] && !idmap_put(&exists, w, i)) goto nomem;
    /* the text's pre-tokens between its special tokens, counted, each with the merges that stay */
    if (!(spv = calloc((size_t)w->n_special + 1, sizeof *spv))) goto nomem;
    for (i = 0; i < w->n_special; i++) {
        spv[i].p = w->tok[w->special[i]];
        spv[i].n = (size_t)w->len[w->special[i]];
    }
    sp_cut_init(&cut, spv, w->n_special);
    c.text = (const unsigned char *)t;
    while (pos < n && !c.failed) {
        size_t at, L;
        sp_cut_next(&cut, (const unsigned char *)t, pos, n, &at, &L);
        if (at > pos && (s = pretokenize((const unsigned char *)t + pos, at - pos, r->rules.digits, count_piece, &c)) != NMZ_OK)
            goto done;
        pos = at + L;
    }
    if (c.failed) goto nomem;
    for (k = 0; k < c.nw; k++) {
        word *wd = &c.w[k];
        int64_t a, m = 0;
        for (a = 0; a < wd->n; a++) /* (counted as bytes: the tokenizer's byte tokens) */
            if (w->byte_id[wd->sym[a]] >= 0) wd->sym[m++] = w->byte_id[wd->sym[a]];
        wd->n = (int64_t)merge_piece(w, wd->sym, (size_t)m);
        if (!word_pairs(&pm, &hp, wd, (int64_t)k, +1)) goto nomem;
    }
    if ((s = grow(w, &c, &pm, &hp, n_going, &r->rules, &banned, &exists, going, &made)) != NMZ_OK) goto done;
    if (made < n_going) {
        s = nmz__fail(NMZ_ERR_STATE, "Only %d of the %d free %s could be filled: the text has no more pairs that occur "
                      "twice. Nothing was removed.", made, n_going, n_going == 1 ? "place" : "places");
        goto done;
    }
    if (w->n_merges > w->n) { /* (a reader before 2.3.0 checks merges <= tokens) */
        s = nmz__fail(NMZ_ERR_STATE, "the tokenizer would have more merges than tokens: nothing was removed");
        goto done;
    }
    /* what it was built from, and the removed tokens, these too */
    {
        bpe_recipe *nr = recipe_copy(r);
        bpe_bytes *v;
        if (!nr) goto nomem;
        recipe_free(w->recipe);
        w->recipe = nr;
        if (!(v = realloc(nr->rem, ((size_t)nr->n_rem + (size_t)n_going + 1) * sizeof *v))) goto nomem;
        nr->rem = v;
        for (i = 0; i < n_going; i++) {
            if (!bytes_dup(&nr->rem[nr->n_rem], old->tok[going[i]], (size_t)old->len[going[i]])) goto nomem;
            nr->n_rem++;
        }
    }
    if ((s = finish(w)) != NMZ_OK) goto done;
    if (required_broken(w, w) >= 0) { /* (cannot be: the merges that make them stay, first) */
        s = nmz__fail(NMZ_ERR_STATE, "a required token would no longer be whole: nothing was removed");
        goto done;
    }
    *out = w;
    w = NULL;
    goto done;
nomem:
    s = nmz__fail(NMZ_ERR_NOMEM, "out of memory (filling the places of removed tokens)");
done:
    for (k = 0; k < c.nw; k++) free(c.w[k].sym);
    free(c.w);
    free(c.wm.h);
    free(c.wm.idx);
    for (k = 0; k < pm.cap; k++) free(pm.e[k].words);
    free(pm.e);
    free(hp.v);
    free(spv);
    free(exists.id);
    bset_free(&banned);
    free(mark);
    free(t);
    nmz_bpe_free(w);
    return s;
}

/* "bpe_recipe": u32 1, u32 n + bytes the data's name, 32 bytes SHA-256, u32 low + u32 high the file's bytes, u32 size
 * asked, u32 digit rule, u32 max_repeat, u32 symbols_apart, u32 n required + each (u32 len, bytes), u32 n removed +
 * each (u32 len, bytes) */
nmz_status nmz__bpe_recipe_write(const nmz_bpe *b, nmz_writer *w, nmz_status (*put)(nmz_writer *, const void *, size_t)) {
    const bpe_recipe *r = b->recipe;
    int i;
    size_t dn = strlen(r->data);
    nmz_write_u32(w, 1u);
    nmz_write_u32(w, (uint32_t)dn);
    put(w, r->data, dn);
    put(w, r->sha, 32);
    nmz_write_u32(w, (uint32_t)(r->data_bytes & 0xFFFFFFFFu));
    nmz_write_u32(w, (uint32_t)(r->data_bytes >> 32));
    nmz_write_u32(w, (uint32_t)r->size);
    nmz_write_u32(w, (uint32_t)r->rules.digits);
    nmz_write_u32(w, (uint32_t)r->rules.max_repeat);
    nmz_write_u32(w, (uint32_t)r->rules.symbols_apart);
    nmz_write_u32(w, (uint32_t)r->n_req);
    for (i = 0; i < r->n_req; i++) {
        nmz_write_u32(w, (uint32_t)r->req[i].n);
        put(w, r->req[i].p, r->req[i].n);
    }
    nmz_write_u32(w, (uint32_t)r->n_rem);
    for (i = 0; i < r->n_rem; i++) {
        nmz_write_u32(w, (uint32_t)r->rem[i].n);
        put(w, r->rem[i].p, r->rem[i].n);
    }
    return NMZ_OK;
}

/* a list of n byte strings, each u32 len + bytes, no longer than *left bytes in all */
static int read_list(nmz_reader *r, nmz_status (*get)(nmz_reader *, void *, size_t), uint64_t *left, bpe_bytes **out,
                     int *n_out) {
    uint32_t n = 0, i, len;
    *out = NULL;
    *n_out = 0;
    if (*left < 4 || nmz_read_u32(r, &n) != NMZ_OK) return 0;
    *left -= 4;
    if ((uint64_t)n * 4 > *left || n > (uint32_t)INT_MAX) return 0;
    if (!n) return 1;
    if (!(*out = calloc(n, sizeof **out))) return 0;
    for (i = 0; i < n; i++) {
        if (*left < 4 || nmz_read_u32(r, &len) != NMZ_OK) return 0;
        *left -= 4;
        if (len > *left || !((*out)[i].p = malloc((size_t)len + 1))) return 0;
        (*n_out)++;
        (*out)[i].n = len;
        if (get(r, (*out)[i].p, len) != NMZ_OK) return 0;
        (*out)[i].p[len] = 0;
        *left -= len;
    }
    return 1;
}

nmz_status nmz__bpe_recipe_read(nmz_bpe *b, nmz_reader *rd, nmz_status (*get)(nmz_reader *, void *, size_t), uint64_t len) {
    bpe_recipe *r = calloc(1, sizeof *r);
    uint32_t v = 0, dn = 0, lo = 0, hi = 0, size = 0, dg = 0, mr = 0, sa = 0;
    uint64_t left = len;
    if (!r) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    if (!b || left < 4 || nmz_read_u32(rd, &v) != NMZ_OK) goto bad;
    left -= 4;
    if (v != 1) { /* a later version's: passed over (the tokenizer is the same without it) */
        unsigned char buf[256];
        while (left > 0) {
            size_t k = left < sizeof buf ? (size_t)left : sizeof buf;
            if (get(rd, buf, k) != NMZ_OK) goto bad;
            left -= k;
        }
        recipe_free(r);
        return NMZ_OK;
    }
    if (left < 4 || nmz_read_u32(rd, &dn) != NMZ_OK) goto bad;
    left -= 4;
    if (dn > left || !(r->data = malloc((size_t)dn + 1)) || get(rd, r->data, dn) != NMZ_OK) goto bad;
    r->data[dn] = '\0';
    left -= dn;
    if (left < 32 + 6 * 4 || get(rd, r->sha, 32) != NMZ_OK) goto bad;
    left -= 32 + 6 * 4;
    nmz_read_u32(rd, &lo);
    nmz_read_u32(rd, &hi);
    nmz_read_u32(rd, &size);
    nmz_read_u32(rd, &dg);
    nmz_read_u32(rd, &mr);
    if (nmz_read_u32(rd, &sa) != NMZ_OK || dg > NMZ_BPE_DIGITS_RUNS || mr > (uint32_t)INT_MAX || sa > 1 ||
        size > (uint32_t)NMZ_MAX_VOCAB)
        goto bad;
    r->data_bytes = (uint64_t)hi << 32 | lo;
    r->size = (int)size;
    r->rules.digits = (int)dg;
    r->rules.max_repeat = (int)mr;
    r->rules.symbols_apart = (int)sa;
    if (!read_list(rd, get, &left, &r->req, &r->n_req) || !read_list(rd, get, &left, &r->rem, &r->n_rem)) goto bad;
    recipe_free(b->recipe);
    b->recipe = r;
    return NMZ_OK;
bad:
    recipe_free(r);
    if (rd->err != NMZ_OK) return rd->err;
    return nmz__fail(NMZ_ERR_FORMAT, "corrupt bpe_recipe section");
}
