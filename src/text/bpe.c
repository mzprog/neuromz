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
};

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

void nmz_bpe_free(nmz_bpe *b) {
    int i;
    if (!b) return;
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

int nmz_bpe_find(const nmz_bpe *b, const char *s) {
    size_t n;
    int i;
    if (!b || !s) return -1;
    n = strlen(s);
    for (i = 0; i < b->n; i++)
        if ((size_t)b->len[i] == n && !memcmp(b->tok[i], s, n)) return i;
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
            if (!heap_push(hp, p->count, w->sym[k], w->sym[k + 1])) return 0;
        }
    }
    return 1;
}

nmz_status nmz_bpe_train(nmz_bpe **out, const char *text, size_t n, int vocab_size, const char *const *specials,
                         int n_specials) {
    train_ctx c;
    pmap pm;
    heap hp;
    nmz_bpe *b = NULL;
    const unsigned char *s = (const unsigned char *)text;
    int i, n_merges = 0, max_merges;
    size_t pos = 0, k;
    nmz_status st = NMZ_OK;
    if (!out || (!text && n)) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    *out = NULL;
    if (n_specials < 0 || (n_specials && !specials)) return nmz__fail(NMZ_ERR_ARG, "n_specials must be >= 0, with specials set");
    /* token ids are floats in a model (exact below 2^24): the vocabulary's only bound besides memory */
    if ((long long)vocab_size < 256LL + n_specials || vocab_size > NMZ_MAX_VOCAB)
        return nmz__fail(NMZ_ERR_ARG, "a byte-level vocabulary needs 256 + %d special tokens at least (and at most %d), got %d",
                         n_specials, NMZ_MAX_VOCAB, vocab_size);
    for (i = 0; i < n_specials; i++)
        if (!specials[i] || !*specials[i]) return nmz__fail(NMZ_ERR_ARG, "an empty special token");
    memset(&c, 0, sizeof c);
    memset(&pm, 0, sizeof pm);
    memset(&hp, 0, sizeof hp);
    c.text = s;
    /* the pre-tokens of the text between special tokens, counted */
    while (pos < n && !c.failed) {
        size_t at = n, L = 0;
        for (k = pos; k < n && at == n; k++)
            for (i = 0; i < n_specials; i++) {
                size_t sl = strlen(specials[i]);
                if (k + sl <= n && !memcmp(s + k, specials[i], sl)) {
                    at = k;
                    L = sl;
                    break;
                }
            }
        if (at > pos && (st = pretokenize(s + pos, at - pos, NMZ_BPE_DIGITS_GROUPED, count_piece, &c)) != NMZ_OK) goto done;
        pos = at + L;
    }
    if (c.failed) {
        st = nmz__fail(NMZ_ERR_NOMEM, "out of memory (counting the words of %zu bytes)", n);
        goto done;
    }
    max_merges = vocab_size - 256 - n_specials;
    if ((st = bpe_alloc(&b, vocab_size, max_merges, n_specials)) != NMZ_OK) goto done;
    for (i = 0; i < 256; i++) {
        unsigned char byte = (unsigned char)i;
        if ((st = set_token(b, i, &byte, 1)) != NMZ_OK) goto done;
    }
    b->n = 256;
    for (k = 0; k < c.nw; k++)
        if (!word_pairs(&pm, &hp, &c.w[k], (int64_t)k, +1)) goto nomem;
    while (n_merges < max_merges && hp.n > 0) {
        hnode top = heap_pop(&hp);
        pent *p = pmap_get(&pm, pair_key(top.l, top.r), 0), *q;
        int id, l = top.l, r = top.r;
        int64_t w_i;
        unsigned char *cat;
        if (!p || p->count != top.count) continue; /* stale */
        if (p->count < 2) break;                   /* nothing left worth merging */
        id = b->n;
        if (!(cat = malloc((size_t)b->len[l] + (size_t)b->len[r]))) goto nomem;
        memcpy(cat, b->tok[l], (size_t)b->len[l]);
        memcpy(cat + b->len[l], b->tok[r], (size_t)b->len[r]);
        b->tok[id] = cat;
        b->len[id] = b->len[l] + b->len[r];
        b->n++;
        b->ml[n_merges] = l;
        b->mr[n_merges] = r;
        b->mres[n_merges] = id;
        /* every word that may hold the pair: its pairs out, the merge, its pairs in */
        for (w_i = 0; w_i < p->nw; w_i++) {
            int64_t wi = p->words[w_i], a, z;
            int has = 0;
            word *w = &c.w[wi];
            if (w->stamp == n_merges) continue;
            for (a = 0; a + 1 < w->n; a++)
                if (w->sym[a] == l && w->sym[a + 1] == r) has = 1;
            if (!has) continue;
            w->stamp = n_merges;
            if (!word_pairs(&pm, &hp, w, wi, -1)) goto nomem;
            for (a = 0, z = 0; a < w->n;) {
                if (a + 1 < w->n && w->sym[a] == l && w->sym[a + 1] == r) {
                    w->sym[z++] = id;
                    a += 2;
                } else {
                    w->sym[z++] = w->sym[a++];
                }
            }
            w->n = z;
            if (!word_pairs(&pm, &hp, w, wi, +1)) goto nomem;
            p = pmap_get(&pm, pair_key(l, r), 0); /* the map may have grown */
            if (!p) break;
        }
        q = pmap_get(&pm, pair_key(l, r), 0);
        if (q) q->count = 0;
        n_merges++;
    }
    b->n_merges = n_merges;
    for (i = 0; i < n_specials; i++) {
        if ((st = set_token(b, b->n, (const unsigned char *)specials[i], strlen(specials[i]))) != NMZ_OK) goto done;
        b->special[i] = b->n++;
    }
    b->n_special = n_specials;
    if ((st = finish(b)) != NMZ_OK) goto done;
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
