/* activation.c — activation functions, their derivatives, and the
 * Activation layer (a = f(z), element-wise; softmax over the last dim). */
#include "internal.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char *const k_act_names[NMZ_ACT_COUNT] = {
    "linear", "sigmoid", "tanh", "relu", "leaky_relu", "softmax", "gelu", "gelu_tanh"};

const char *nmz_act_name(nmz_act a) {
    if ((int)a < 0 || a >= NMZ_ACT_COUNT) return "?";
    return k_act_names[a];
}

nmz_status nmz_act_parse(const char *s, nmz_act *out) {
    int i;
    if (!s || !out) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    for (i = 0; i < NMZ_ACT_COUNT; i++)
        if (strcmp(s, k_act_names[i]) == 0) {
            *out = (nmz_act)i;
            return NMZ_OK;
        }
    if (strcmp(s, "lrelu") == 0 || strcmp(s, "leaky") == 0) { *out = NMZ_ACT_LEAKY_RELU; return NMZ_OK; }
    if (strcmp(s, "identity") == 0 || strcmp(s, "none") == 0) { *out = NMZ_ACT_LINEAR; return NMZ_OK; }
    return nmz__fail(NMZ_ERR_ARG,
                     "unknown activation '%s' (expected linear, sigmoid, tanh, relu, "
                     "leaky_relu, softmax, gelu, gelu_tanh)", s);
}

/* GELU (Hendrycks & Gimpel 2016), the exact form: x·Φ(x) with Φ the
 * standard normal CDF, Φ(x) = ½(1 + erf(x/√2)); derivative Φ(x) + x·φ(x).
 * (GPT-2 used a tanh approximation of the same curve.) */
static double gelu_cdf(double z) { return 0.5 * (1.0 + erf(z * 0.70710678118654752440)); }

/* GPT-2's tanh approximation (Hendrycks & Gimpel's eq. for fast GELU, the
 * "gelu_new" of Hugging Face): ½z(1 + tanh(u)), u = √(2/π)(z + 0.044715z³);
 * derivative ½(1 + tanh u) + ½z(1 − tanh²u)·√(2/π)(1 + 3·0.044715z²) */
#define NMZ_SQRT_2_OVER_PI 0.79788456080286535588
static double gelu_tanh_f(double z) { return 0.5 * z * (1.0 + tanh(NMZ_SQRT_2_OVER_PI * (z + 0.044715 * z * z * z))); }
static double gelu_tanh_d(double z) {
    double t = tanh(NMZ_SQRT_2_OVER_PI * (z + 0.044715 * z * z * z));
    return 0.5 * (1.0 + t) + 0.5 * z * (1.0 - t * t) * NMZ_SQRT_2_OVER_PI * (1.0 + 3.0 * 0.044715 * z * z);
}

/* Numerically stable logistic function. */
static double sigmoid_d(double z) {
    if (z >= 0) return 1.0 / (1.0 + exp(-z));
    {
        double e = exp(z);
        return e / (1.0 + e);
    }
}

float nmz_act_apply(nmz_act a, float z, float alpha) {
    switch (a) {
    case NMZ_ACT_LINEAR: return z;
    case NMZ_ACT_SIGMOID: return (float)sigmoid_d(z);
    case NMZ_ACT_TANH: return (float)tanh(z);
    case NMZ_ACT_RELU: return z > 0.0f ? z : 0.0f;
    case NMZ_ACT_LEAKY_RELU: return z > 0.0f ? z : alpha * z;
    case NMZ_ACT_GELU: return (float)(z * gelu_cdf(z));
    case NMZ_ACT_GELU_TANH: return (float)gelu_tanh_f(z);
    case NMZ_ACT_SOFTMAX:
    case NMZ_ACT_COUNT: break;
    }
    return z;
}

/* f'(z). For relu/leaky relu the (undefined) derivative at exactly 0 is taken
 * from the left: 0 resp. alpha. */
float nmz_act_derivative(nmz_act a, float z, float alpha) {
    switch (a) {
    case NMZ_ACT_LINEAR: return 1.0f;
    case NMZ_ACT_SIGMOID: {
        double s = sigmoid_d(z);
        return (float)(s * (1.0 - s));
    }
    case NMZ_ACT_TANH: {
        double t = tanh(z);
        return (float)(1.0 - t * t);
    }
    case NMZ_ACT_RELU: return z > 0.0f ? 1.0f : 0.0f;
    case NMZ_ACT_LEAKY_RELU: return z > 0.0f ? 1.0f : alpha;
    case NMZ_ACT_GELU: return (float)(gelu_cdf(z) + z * 0.39894228040143267794 * exp(-0.5 * (double)z * z));
    case NMZ_ACT_GELU_TANH: return (float)gelu_tanh_d(z);
    case NMZ_ACT_SOFTMAX:
    case NMZ_ACT_COUNT: break;
    }
    return 1.0f;
}

/* ------------------------------------------------------------ the layer */

typedef struct act_layer {
    nmz_act act;
    float alpha;
    nmz_tensor fprime; /* f'(z), filled only when tracing */
} act_layer;

nmz_act nmz__activation_layer_act(const nmz_layer *l) { return ((const act_layer *)l->self)->act; }
float nmz__activation_layer_alpha(const nmz_layer *l) { return ((const act_layer *)l->self)->alpha; }

static nmz_status act_setup(nmz_layer *l, int in_rank, const int64_t *in_shape, int *out_rank,
                            int64_t *out_shape) {
    int i;
    if (in_rank < 1) return nmz__fail(NMZ_ERR_SHAPE, "activation needs at least rank-1 input");
    (void)l;
    *out_rank = in_rank;
    for (i = 0; i < in_rank; i++) out_shape[i] = in_shape[i];
    return NMZ_OK;
}

static nmz_status act_init(nmz_layer *l, nmz_rng *rng, const nmz_layer *next) {
    (void)l; (void)rng; (void)next;
    return NMZ_OK;
}

/* The CPU kernels (the reference loops). */
nmz_status nmz__cpu_softmax_forward(const nmz_backend *be, size_t rows, int64_t cols, const float *z, float *p) {
    size_t r;
    int64_t k;
    (void)be;
    for (r = 0; r < rows; r++) {
        const float *zr = z + r * (size_t)cols;
        float *ar = p + r * (size_t)cols;
        double mx = zr[0], sum = 0.0;
        for (k = 1; k < cols; k++)
            if (zr[k] > mx) mx = zr[k];
        for (k = 0; k < cols; k++) sum += exp((double)zr[k] - mx); /* shift for stability */
        for (k = 0; k < cols; k++) ar[k] = (float)(exp((double)zr[k] - mx) / sum);
    }
    return NMZ_OK;
}

/* Jacobian-vector product: dz_i = a_i (g_i − Σ_j g_j a_j) */
nmz_status nmz__cpu_softmax_backward(const nmz_backend *be, size_t rows, int64_t cols, const float *p, const float *dy,
                                     float *dz) {
    size_t r;
    int64_t k;
    (void)be;
    for (r = 0; r < rows; r++) {
        const float *ar = p + r * (size_t)cols, *gr = dy + r * (size_t)cols;
        float *dr = dz + r * (size_t)cols;
        double dot = 0.0;
        for (k = 0; k < cols; k++) dot += (double)gr[k] * ar[k];
        for (k = 0; k < cols; k++) dr[k] = (float)(ar[k] * ((double)gr[k] - dot));
    }
    return NMZ_OK;
}

nmz_status nmz__cpu_act_forward(const nmz_backend *be, nmz_act act, float alpha, size_t n, const float *z, float *a) {
    size_t i;
    (void)be;
    for (i = 0; i < n; i++) a[i] = nmz_act_apply(act, z[i], alpha);
    return NMZ_OK;
}

nmz_status nmz__cpu_act_backward(const nmz_backend *be, nmz_act act, float alpha, size_t n, const float *z,
                                 const float *dy, float *dz, float *fprime) {
    size_t i;
    (void)be;
    for (i = 0; i < n; i++) {
        float d = nmz_act_derivative(act, z[i], alpha);
        if (fprime) fprime[i] = d;
        dz[i] = dy[i] * d;
    }
    return NMZ_OK;
}

static nmz_status act_forward(nmz_layer *l, const nmz_tensor *x, nmz_tensor *y,
                              const nmz_ctx *ctx) {
    act_layer *a = l->self;
    const nmz_backend *be = ctx->backend;
    const float *px = nmz__r(be, x);
    float *py = nmz__w(be, y);
    nmz_status s;
    if (!px || !py) return nmz__op_failed();
    if (a->act == NMZ_ACT_SOFTMAX)
        s = be->softmax_forward(be, (size_t)nmz_tensor_rows(x), nmz_tensor_cols(x), px, py);
    else
        s = be->act_forward(be, a->act, a->alpha, (size_t)x->size, px, py);
    if (s != NMZ_OK) return s;
    if (NMZ_TRACING(ctx)) {
        nmz_trace_item it[2] = {{"z", x}, {"a", y}};
        nmz_trace_emit(ctx, NMZ_TRACE_FORWARD, "activation", nmz_act_name(a->act), 0, NULL, 2, it);
    }
    return NMZ_OK;
}

static nmz_status act_backward(nmz_layer *l, const nmz_tensor *x, const nmz_tensor *y,
                               const nmz_tensor *dy, nmz_tensor *dx, const nmz_ctx *ctx) {
    act_layer *a = l->self;
    const nmz_backend *be = ctx->backend;
    int tracing = NMZ_TRACING(ctx);
    float *pdx, *pf = NULL;
    const float *pdy;
    nmz_status s;
    if (!dx) return NMZ_OK; /* no params, nothing else to do */
    pdy = nmz__r(be, dy);
    if (a->act == NMZ_ACT_SOFTMAX) {
        const float *py = nmz__r(be, y);
        pdx = nmz__w(be, dx);
        if (!py || !pdy || !pdx) return nmz__op_failed();
        if ((s = be->softmax_backward(be, (size_t)nmz_tensor_rows(y), nmz_tensor_cols(y), py, pdy, pdx)) != NMZ_OK)
            return s;
        if (tracing) {
            nmz_trace_item it[2] = {{"dL/da", dy}, {"dL/dz", dx}};
            nmz_trace_emit(ctx, NMZ_TRACE_BACKWARD, "activation", "softmax", 0, NULL, 2, it);
        }
        return NMZ_OK;
    }
    if (tracing) {
        s = nmz_tensor_reshape(&a->fprime, x->rank, x->shape);
        if (s != NMZ_OK) return s;
        if (!(pf = nmz__w(be, &a->fprime))) return nmz__op_failed();
    }
    {
        const float *px = nmz__r(be, x);
        pdx = nmz__w(be, dx);
        if (!px || !pdy || !pdx) return nmz__op_failed();
        if ((s = be->act_backward(be, a->act, a->alpha, (size_t)x->size, px, pdy, pdx, pf)) != NMZ_OK) return s;
    }
    if (tracing) {
        nmz_trace_item it[3] = {{"dL/da", dy}, {"f'(z)", &a->fprime}, {"dL/dz", dx}};
        nmz_trace_emit(ctx, NMZ_TRACE_BACKWARD, "activation", nmz_act_name(a->act), 0, NULL, 3, it);
    }
    return NMZ_OK;
}

static int act_param_count(const nmz_layer *l) {
    (void)l;
    return 0;
}

static nmz_param act_param(nmz_layer *l, int i) {
    nmz_param p = {NULL, NULL, NULL};
    (void)l; (void)i;
    return p;
}

static nmz_status act_save(const nmz_layer *l, nmz_writer *w) {
    const act_layer *a = l->self;
    nmz_write_u32(w, (uint32_t)a->act);
    return nmz_write_f32(w, a->alpha);
}

static nmz_status act_load(nmz_layer **out, nmz_reader *r) {
    uint32_t act = 0;
    float alpha = 0.0f;
    nmz_read_u32(r, &act);
    if (nmz_read_f32(r, &alpha) != NMZ_OK) return r->err;
    if (act >= NMZ_ACT_COUNT) return nmz__fail(NMZ_ERR_FORMAT, "unknown activation id %u", act);
    *out = nmz_layer_activation((nmz_act)act, alpha);
    return *out ? NMZ_OK : NMZ_ERR_NOMEM;
}

static void act_describe(const nmz_layer *l, char *buf, size_t n) {
    const act_layer *a = l->self;
    if (a->act == NMZ_ACT_LEAKY_RELU)
        snprintf(buf, n, "activation leaky_relu (alpha=%g)", (double)a->alpha);
    else
        snprintf(buf, n, "activation %s", nmz_act_name(a->act));
}

static void act_destroy(nmz_layer *l) {
    act_layer *a = l->self;
    if (a) nmz_tensor_free(&a->fprime);
    free(a);
}

static int act_buffers(nmz_layer *l, nmz_tensor **out, int max) {
    act_layer *a = l->self;
    nmz_tensor *all[] = {&a->fprime};
    return nmz__list(out, max, (int)(sizeof all / sizeof all[0]), all);
}

/* nothing of its own untraced; traced, its derivative and the events */
static void act_memory(nmz_layer *l, int64_t rows, int64_t T, int training, nmz_memory_plan *p) {
    act_layer *a = l->self;
    const char *name = nmz_act_name(a->act);
    nmz__plan_item it[3];
    (void)rows, (void)T;
    if (!nmz__plan_traced(p)) return;
    it[0] = nmz__plan_io(p, "z", NMZ__IO_X);
    it[1] = nmz__plan_io(p, "a", NMZ__IO_Y);
    nmz__plan_event(p, NMZ_TRACE_FORWARD, "activation", name, 0, 2, it);
    if (!training || !nmz__plan_has_dx(p)) return;
    it[0] = nmz__plan_io(p, "dL/da", NMZ__IO_DY);
    if (a->act == NMZ_ACT_SOFTMAX) {
        it[1] = nmz__plan_io(p, "dL/dz", NMZ__IO_DX);
        nmz__plan_event(p, NMZ_TRACE_BACKWARD, "activation", name, 0, 2, it);
        return;
    }
    it[1] = nmz__plan_it("f'(z)", &a->fprime, nmz__plan_io(p, "", NMZ__IO_X).n); /* shaped as z */
    it[2] = nmz__plan_io(p, "dL/dz", NMZ__IO_DX);
    nmz__plan_floats_of(p, &a->fprime, it[1].n);
    nmz__plan_event(p, NMZ_TRACE_BACKWARD, "activation", name, 0, 3, it);
}

const nmz_layer_ops nmz__activation_ops = {
    "activation", act_setup, act_init, act_forward, act_backward, act_param_count, act_param,
    act_save, act_load, act_describe, act_destroy, NULL, NMZ_LAYER_BACKEND, NULL, act_buffers, act_memory};

nmz_layer *nmz_layer_activation(nmz_act act, float alpha) {
    act_layer *a;
    nmz_layer *l;
    if ((int)act < 0 || act >= NMZ_ACT_COUNT) {
        nmz__fail(NMZ_ERR_ARG, "invalid activation %d", (int)act);
        return NULL;
    }
    if (!(alpha == alpha) || alpha < 0.0f || alpha >= 1.0f) {
        nmz__fail(NMZ_ERR_ARG, "leaky_relu alpha must be in [0, 1)");
        return NULL;
    }
    a = calloc(1, sizeof *a);
    if (!a) {
        nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        return NULL;
    }
    a->act = act;
    a->alpha = act == NMZ_ACT_LEAKY_RELU ? (alpha > 0.0f ? alpha : NMZ_LEAKY_DEFAULT) : 0.0f;
    l = nmz_layer_alloc(&nmz__activation_ops, a);
    if (!l) free(a);
    return l;
}
