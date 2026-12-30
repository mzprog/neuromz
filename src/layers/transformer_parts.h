/* transformer_parts.h — private to the Transformer layers (posenc.c,
 * layernorm.c, ffn.c, transformer.c): the helpers they share
 * and the two layer structs another of them reads (the block reads its ffn,
 * the tied output the position encoding's length). */
#ifndef NMZ_TRANSFORMER_PARTS_H
#define NMZ_TRANSFORMER_PARTS_H

#include "internal.h"

static inline nmz_status shape_like(nmz_tensor *t, const nmz_tensor *ref) { return nmz_tensor_reshape(t, ref->rank, ref->shape); }

/* a product of sizes in a memory plan: INT64_MAX past int64_t (the plan then saturates, and its check refuses it) */
static inline int64_t plan_mul(int64_t a, int64_t b) {
    const int64_t p = nmz__mul64(a, b);
    return p < 0 ? INT64_MAX : p;
}

static inline nmz_status need_rank2(int in_rank, const char *what) {
    if (in_rank != 2)
        return nmz__fail(NMZ_ERR_SHAPE, "%s needs [steps, features] per sample (e.g. after an embedding), got rank %d",
                         what, in_rank);
    return NMZ_OK;
}

static inline void uniform(nmz_tensor *W, double limit, nmz_rng *rng) {
    float *w = nmz__hw(W);
    int64_t i;
    for (i = 0; i < W->size; i++) w[i] = (float)((2.0 * nmz_rng_uniform(rng) - 1.0) * limit);
}

/* a 1-row copy in the backend's memory */
static inline nmz_status copy_all(const nmz_backend *be, const nmz_tensor *src, nmz_tensor *dst) {
    const float *ps = nmz__r(be, src);
    float *pd = nmz__w(be, dst);
    if (!src->size) return NMZ_OK;
    if (!ps || !pd) return nmz__op_failed();
    return be->copy(be, 1, (size_t)src->size, ps, (size_t)src->size, pd, (size_t)src->size);
}

static inline nmz_param mkparam(const char *name, nmz_tensor *v, nmz_tensor *g) {
    nmz_param p;
    p.name = name;
    p.value = v;
    p.grad = g;
    return p;
}

typedef struct pos_layer {
    nmz_posenc kind;
    int64_t max_len, D;
    nmz_tensor P, dP;  /* learned: the parameter; sinusoidal: the fixed table */
    nmz_tensor state;  /* [B, 1] positions (nmz__pos_reshape): those already seen per stream (carry) */
    int64_t *off;      /* offsets of the last forward, one per row            */
    int64_t n_off;
    nmz_tensor tmp;
} pos_layer;

typedef struct ffn_layer {
    int64_t D, F, F_req;
    nmz_act act;
    nmz_tensor W1, b1, W2, b2, dW1, db1, dW2, db2;
    nmz_tensor z, a, dz; /* [B, T, F] */
} ffn_layer;

#endif
