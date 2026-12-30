/* tensor.c — contiguous row-major float tensor.
 *
 * `data` is always allocated in host memory (capacity ≥ size). A tensor a
 * device backend has computed on also has a device copy (dev, backend.c);
 * these functions keep the two consistent: reshape drops a device buffer
 * that became too small, zero and copy work where the newest data is. A
 * host-only tensor (dev == NULL) takes exactly the reference code paths. */
#include "internal.h"

#include <stdlib.h>
#include <string.h>

nmz_status nmz_tensor_reshape(nmz_tensor *t, int rank, const int64_t *shape) {
    int64_t n;
    nmz_status s;
    int i;
    if (!t) return nmz__fail(NMZ_ERR_ARG, "tensor is NULL");
    s = nmz__shape_size(rank, shape, &n);
    if (s != NMZ_OK) return s;
    if (nmz__measuring()) { /* only the bytes it would take: nothing is allocated */
        if (n > t->capacity) nmz__measure_add(nmz__mul_sat((size_t)(n - t->capacity), sizeof(float)));
        t->rank = rank;
        for (i = 0; i < NMZ_MAX_RANK; i++) t->shape[i] = i < rank ? shape[i] : 0;
        t->size = n;
        return NMZ_OK;
    }
    if (n > t->capacity) {
        float *p;
        size_t more = (size_t)(n - t->capacity) * sizeof *p; /* (nmz__shape_size: n floats' bytes fit a size_t) */
        if (nmz__mem_take(more))
            return nmz__fail(NMZ_ERR_NOMEM, "out of memory allocating %" PRId64 " floats (the library's memory limit)", n);
        if (t->dev && t->dev->where == NMZ__DEVICE) t->dev->where = NMZ__HOST; /* growing: contents unspecified */
        p = realloc(t->data, (size_t)n * sizeof *p);
        if (!p) {
            nmz__mem_give(more);
            return nmz__fail(NMZ_ERR_NOMEM, "out of memory allocating %" PRId64 " floats", n);
        }
        t->data = p;
        t->capacity = n;
    }
    if (t->dev && (size_t)n > t->dev->cap && t->dev->ptr) { /* the device buffer is reallocated when next needed */
        if (t->dev->where == NMZ__DEVICE) t->dev->where = NMZ__HOST;
        if (!t->dev->borrowed) nmz__dev_release(t->dev->be, t->dev->ptr, t->dev->cap * sizeof(float));
        t->dev->ptr = NULL;
        t->dev->cap = 0;
    }
    t->rank = rank;
    for (i = 0; i < NMZ_MAX_RANK; i++) t->shape[i] = i < rank ? shape[i] : 0;
    t->size = n;
    return NMZ_OK;
}

nmz_status nmz__tensor_reshape_growing(nmz_tensor *t, int rank, const int64_t *shape, int growing, const nmz_backend *be) {
    struct nmz_tensor_dev *d;
    int64_t n, room;
    nmz_status s;
    if (!growing || !t || (t->dev && t->dev->borrowed)) return nmz_tensor_reshape(t, rank, shape);
    if ((s = nmz__shape_size(rank, shape, &n)) != NMZ_OK) return s;
    d = be && !be->host_memory && t->dev && t->dev->be == be && t->dev->ptr ? t->dev : NULL; /* its copy on be */
    room = n + n / 2;
    if (room < n || (uint64_t)room > SIZE_MAX / sizeof(float)) room = n; /* (half as much again would not fit) */
    if (n > t->capacity && t->capacity) { /* outgrown: room to grow, and no copy (the contents are unspecified) */
        float *p;
        if (nmz__mem_take((size_t)(room - t->capacity) * sizeof *p))
            return nmz__fail(NMZ_ERR_NOMEM, "out of memory allocating %" PRId64 " floats (the library's memory limit)",
                             room);
        if (!(p = malloc((size_t)room * sizeof *p))) {
            nmz__mem_give((size_t)(room - t->capacity) * sizeof *p);
            return nmz__fail(NMZ_ERR_NOMEM, "out of memory allocating %" PRId64 " floats", room);
        }
        free(t->data);
        t->data = p;
        t->capacity = room;
        if (d) d->where = NMZ__DEVICE; /* be's copy is the one in use: nothing to upload */
    }
    if (d && (size_t)n > d->cap) { /* the same room on the device */
        float *p;
        nmz__dev_release(d->be, d->ptr, d->cap * sizeof(float));
        d->ptr = NULL;
        d->cap = 0;
        d->where = NMZ__HOST;
        if (!(p = nmz__dev_alloc(d->be, (size_t)room * sizeof(float)))) return nmz__op_failed();
        d->ptr = p;
        d->cap = (size_t)room;
        d->where = NMZ__DEVICE;
    }
    return nmz_tensor_reshape(t, rank, shape); /* within both capacities now: only the shape changes */
}

nmz_status nmz__tensor_extend(nmz_tensor *t, nmz_tensor *spare, int64_t B, int64_t n, int64_t C, const nmz_backend *be) {
    const int64_t R = t->rank == 3 && t->shape[0] == B && t->shape[2] == C ? t->shape[1] : 0;
    const struct nmz_tensor_dev *d = t->dev;
    int64_t shape[3];
    int64_t need;
    nmz_tensor tmp;
    nmz_status s;
    shape[0] = B;
    shape[1] = R + n;
    shape[2] = C;
    if ((s = nmz__shape_size(3, shape, &need)) != NMZ_OK) return s;
    if (B == 1 && R > 0 && need <= t->capacity &&
        (be->host_memory ? !d || d->where != NMZ__DEVICE : d && d->be == be && d->ptr && (size_t)need <= d->cap))
        return nmz_tensor_reshape(t, 3, shape); /* in place: the row ends where the storage has room */
    /* the rows move apart, or the storage is outgrown: a copy into spare, shaped with room, which becomes t */
    if ((s = nmz__tensor_reshape_growing(spare, 3, shape, 1, be)) != NMZ_OK) return s;
    if (R > 0) {
        const float *src = nmz__r(be, t);
        float *dst = nmz__w(be, spare);
        if (!src || !dst) return nmz__op_failed();
        if ((s = be->copy(be, (size_t)B, (size_t)(R * C), src, (size_t)(R * C), dst, (size_t)((R + n) * C))) != NMZ_OK)
            return s;
    }
    tmp = *t;
    *t = *spare;
    *spare = tmp;
    return NMZ_OK;
}

nmz_status nmz_tensor_init(nmz_tensor *t, int rank, const int64_t *shape) {
    nmz_status s;
    if (!t) return nmz__fail(NMZ_ERR_ARG, "tensor is NULL");
    memset(t, 0, sizeof *t);
    s = nmz_tensor_reshape(t, rank, shape);
    if (s == NMZ_OK) nmz_tensor_zero(t);
    return s;
}

nmz_status nmz__tensor_shape_only(nmz_tensor *t, int rank, const int64_t *shape) {
    int64_t n;
    nmz_status s;
    int i;
    if (!t) return nmz__fail(NMZ_ERR_ARG, "tensor is NULL");
    memset(t, 0, sizeof *t);
    if ((s = nmz__shape_size(rank, shape, &n)) != NMZ_OK) return s;
    t->rank = rank;
    for (i = 0; i < rank; i++) t->shape[i] = shape[i];
    t->size = n;
    return NMZ_OK;
}

nmz_status nmz__tensor_storage(nmz_tensor *t) {
    nmz_status s;
    if (nmz__tensor_stored(t)) return NMZ_OK;
    if ((s = nmz_tensor_reshape(t, t->rank, t->shape)) != NMZ_OK) return s; /* (more than its capacity: allocated) */
    memset(t->data, 0, (size_t)t->size * sizeof(float));
    return NMZ_OK;
}

void nmz__tensor_unstore(nmz_tensor *t) {
    int rank = t->rank, i;
    int64_t shape[NMZ_MAX_RANK];
    for (i = 0; i < NMZ_MAX_RANK; i++) shape[i] = t->shape[i];
    nmz_tensor_free(t);
    nmz__tensor_shape_only(t, rank, shape);
}

nmz_status nmz__pos_reshape(nmz_tensor *t, int rank, const int64_t *shape) {
    int64_t two[NMZ_MAX_RANK];
    int i;
    if (rank < 1 || rank > NMZ_MAX_RANK) return nmz__fail(NMZ_ERR_ARG, "positions of rank %d", rank);
    for (i = 0; i < rank; i++) two[i] = shape[i];
    if ((two[rank - 1] = nmz__mul64(2, shape[rank - 1])) < 0)
        return nmz__fail(NMZ_ERR_ARG, "%" PRId64 " positions in a row are too many", shape[rank - 1]);
    return nmz_tensor_reshape(t, rank, two);
}

nmz_status nmz__pos_view(nmz_tensor *pos, nmz_tensor *view, int rank, const int64_t *shape) {
    const int64_t *a;
    float *v;
    int64_t i;
    nmz_status s;
    if ((s = nmz_tensor_reshape(view, rank, shape)) != NMZ_OK) return s;
    if (2 * view->size != pos->size) return nmz__fail(NMZ_ERR_STATE, "positions of another shape");
    a = NMZ__CPOS(nmz__hr(pos));
    v = nmz__hw(view);
    if (!a || !v) return nmz__op_failed();
    for (i = 0; i < view->size; i++) v[i] = (float)a[i];
    return NMZ_OK;
}

nmz_status nmz_tensor_copy(nmz_tensor *dst, const nmz_tensor *src) {
    nmz_status s;
    if (!dst || !src) return nmz__fail(NMZ_ERR_ARG, "tensor is NULL");
    if (dst == src) return NMZ_OK;
    s = nmz_tensor_reshape(dst, src->rank, src->shape);
    if (s != NMZ_OK) return s;
    if (!src->size) return NMZ_OK;
    if (src->dev && dst->dev && src->dev->be == dst->dev->be && src->dev->where != NMZ__HOST) {
        /* both on the same device and the device copy of src is current */
        const nmz_backend *be = src->dev->be;
        const float *sp = nmz__r(be, src);
        float *dp = nmz__w(be, dst);
        if (!sp || !dp) return nmz__op_failed();
        return be->copy(be, 1, (size_t)src->size, sp, (size_t)src->size, dp, (size_t)src->size);
    }
    memcpy(nmz__hw(dst), nmz__hr(src), (size_t)src->size * sizeof(float));
    return NMZ_OK;
}

void nmz_tensor_zero(nmz_tensor *t) {
    if (!t || !t->size) return;
    if (t->dev && t->dev->ptr && t->dev->cap >= (size_t)t->size && t->dev->where != NMZ__HOST) {
        const nmz_backend *be = t->dev->be;
        if (be->fill(be, (size_t)t->size, 0.0f, t->dev->ptr) == NMZ_OK) {
            t->dev->where = NMZ__DEVICE;
            return;
        }
    }
    if (t->data) memset(nmz__hw(t), 0, (size_t)t->size * sizeof(float));
}

void nmz_tensor_free(nmz_tensor *t) {
    if (!t) return;
    if (t->dev) {
        if (t->dev->ptr && !t->dev->borrowed) nmz__dev_release(t->dev->be, t->dev->ptr, t->dev->cap * sizeof(float));
        free(t->dev);
    }
    free(t->data);
    nmz__mem_give((size_t)t->capacity * sizeof(float));
    memset(t, 0, sizeof *t);
}

int64_t nmz_tensor_cols(const nmz_tensor *t) {
    if (!t || t->rank == 0) return 1;
    return t->shape[t->rank - 1];
}

int64_t nmz_tensor_rows(const nmz_tensor *t) {
    int64_t c = nmz_tensor_cols(t);
    if (!t || c <= 0) return 0;
    return t->size / c;
}
