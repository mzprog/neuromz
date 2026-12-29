/* loss_heads.c — the losses for forecasting:
 * Huber, the Gaussian negative log-likelihood and per-output "heads".
 *
 * The outputs of a row are y_0 … y_{C−1} (the last dimension of the net's
 * output); a head owns a range of them and reads its own target columns.
 * With R rows, every loss is a mean over rows and the total is weighted:
 *
 *   L = Σ_h w_h · L_h,      L_h = (1/R) Σ_r ℓ_h(row r)
 *
 *   mse    ℓ = Σ_k ½ e_k²                     ∂ℓ/∂y_k = e_k           (e = y − t)
 *   huber  ℓ = Σ_k h(e_k), h(e) = ½e² for |e| ≤ δ, δ(|e| − ½δ) beyond
 *                                             ∂ℓ/∂y_k = clamp(e_k, −δ, δ)
 *   bce    ℓ = Σ_k max(z,0) − z·t + log(1 + e^−|z|)   (= −t log p − (1−t) log(1−p),
 *                                             p = σ(z))  ∂ℓ/∂z_k = p_k − t_k
 *   ce     ℓ = −Σ_k t_k log p_k, p = softmax(z) over the head
 *                                             ∂ℓ/∂z_k = p_k·Σ_j t_j − t_k
 *   gauss  outputs μ_0 … μ_{K−1}, s_0 … s_{K−1} (s = log σ²), targets t_0 … t_{K−1}:
 *          ℓ = Σ_k ½(s_k + (t_k − μ_k)² e^−s_k)
 *          ∂ℓ/∂μ_k = (μ_k − t_k) e^−s_k     ∂ℓ/∂s_k = ½(1 − (t_k − μ_k)² e^−s_k)
 *          with s clamped to [NMZ_GAUSS_LOGVAR_MIN, NMZ_GAUSS_LOGVAR_MAX]; the
 *          gradient is the one at the clamped s, passed straight through to
 *          the raw output (so an output beyond the range is still pulled
 *          back, as in PyTorch's GaussianNLLLoss). The constant ½·log(2π)
 *          per target is not included.
 *
 * Every number is accumulated in double; ∂L/∂y = w_h·∂ℓ/∂y / R is rounded
 * to float once. Everything here runs on the host: on a device backend the
 * outputs are read back (nmz__hr) and the gradient is written to the host
 * copy, which the device fetches before the layer below reads it. */
#include "internal.h"

#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char *const k_head_names[NMZ_HEAD_COUNT] = {"mse", "huber", "bce", "ce", "gauss", "l1", "mse"};

const char *nmz_head_kind_name(nmz_head_kind k) {
    if ((int)k < 0 || k >= NMZ_HEAD_COUNT) return "?";
    return k_head_names[k];
}

/* ------------------------------------------------------------------ shapes */

int64_t nmz__net_out_cols(const nmz_net *net) {
    const nmz_layer *l;
    int64_t c;
    if (!net) return 0;
    if (net->n_layers == 0) {
        c = net->in_shape[net->in_rank - 1];
    } else {
        l = net->layers[net->n_layers - 1];
        c = l->out_rank > 0 ? l->out_shape[l->out_rank - 1] : 1;
    }
    return c > 0 ? c : 1;
}

static int64_t head_outputs(const nmz_loss_head *h, int64_t cols) { return h->count > 0 ? h->count : cols; }
static int64_t head_targets(const nmz_loss_head *h, int64_t cols) {
    int64_t c = head_outputs(h, cols);
    return h->kind == NMZ_HEAD_GAUSS ? c / 2 : c;
}

int64_t nmz__net_target_cols(const nmz_net *net) {
    int64_t cols = nmz__net_out_cols(net), n = 0;
    int i;
    if (!NMZ__HOST_LOSS(net->loss) || net->n_heads == 0) return cols;
    for (i = 0; i < net->n_heads; i++) n += head_targets(&net->heads[i], cols);
    return n;
}

int64_t nmz_net_target_size(const nmz_net *net) {
    int64_t cols, out;
    if (!net) return 0;
    out = nmz_net_output_size(net);
    if (!NMZ__HOST_LOSS(net->loss)) return out;
    cols = nmz__net_out_cols(net);
    return out / cols * nmz__net_target_cols(net);
}

/* ------------------------------------------------------------------ parse */

static int head_kind_parse(const char *s, nmz_head_kind *k) {
    static const struct {
        const char *name;
        nmz_head_kind kind;
    } names[] = {{"mse", NMZ_HEAD_MSE},
                 {"huber", NMZ_HEAD_HUBER},
                 {"bce", NMZ_HEAD_BCE},
                 {"binary_cross_entropy", NMZ_HEAD_BCE},
                 {"ce", NMZ_HEAD_CE},
                 {"cross_entropy", NMZ_HEAD_CE},
                 {"crossentropy", NMZ_HEAD_CE},
                 {"gauss", NMZ_HEAD_GAUSS},
                 {"gaussian_nll", NMZ_HEAD_GAUSS}};
    size_t i;
    for (i = 0; i < sizeof names / sizeof names[0]; i++)
        if (!strcmp(s, names[i].name)) {
            *k = names[i].kind;
            return 1;
        }
    return 0;
}

static int parse_index(const char *s, const char **end, int64_t *out) {
    int64_t v = 0;
    if (!isdigit((unsigned char)*s)) return 0;
    while (isdigit((unsigned char)*s)) {
        const int digit = *s++ - '0';
        if (v > (INT64_MAX - digit) / 10) return 0; /* (it does not fit in an int64_t) */
        v = v * 10 + digit;
    }
    *end = s;
    *out = v;
    return 1;
}

static int parse_number(const char *s, double *out) {
    char *end;
    double v;
    if (!*s) return 0;
    errno = 0;
    v = strtod(s, &end);
    if (*end || errno == ERANGE || !isfinite(v)) return 0;
    *out = v;
    return 1;
}

/* one head "KIND[:N[-M]][:w=W][:delta=D]" (text[0..len)); *ranged: a range was given */
static nmz_status parse_fields(char *buf, int no, nmz_loss_head *h, int *ranged);

static nmz_status parse_head(const char *text, size_t len, int no, nmz_loss_head *h, int *ranged) {
    char *buf;
    nmz_status s;
    if (len == 0) return nmz__fail(NMZ_ERR_ARG, "head %d is empty (two commas, or a comma at the end?)", no);
    if (!(buf = malloc(len + 1))) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    memcpy(buf, text, len);
    buf[len] = '\0';
    s = parse_fields(buf, no, h, ranged);
    free(buf);
    return s;
}

/* the head's fields, buf written over */
static nmz_status parse_fields(char *buf, int no, nmz_loss_head *h, int *ranged) {
    char *tok, *next;
    int field = 0, have_w = 0, have_d = 0;
    memset(h, 0, sizeof *h);
    h->weight = 1.0f;
    *ranged = 0;
    for (tok = buf; tok; tok = next, field++) {
        next = strchr(tok, ':');
        if (next) *next++ = '\0';
        if (field == 0) {
            if (!head_kind_parse(tok, &h->kind))
                return nmz__fail(NMZ_ERR_ARG,
                                 "unknown loss '%s' in head %d (a head is mse, huber, bce, ce or gauss)", tok,
                                 no);
            continue;
        }
        if (field == 1 && isdigit((unsigned char)tok[0])) { /* N or N-M, 0-based, inclusive */
            const char *e;
            int64_t a, b;
            if (!parse_index(tok, &e, &a)) return nmz__fail(NMZ_ERR_ARG, "bad output index in '%s'", buf);
            b = a;
            if (*e == '-' && !parse_index(e + 1, &e, &b))
                return nmz__fail(NMZ_ERR_ARG, "head %d: a range is N-M, e.g. 0-3 (got '%s')", no, tok);
            if (*e) return nmz__fail(NMZ_ERR_ARG, "head %d: a range is N or N-M, e.g. 4 or 0-3 (got '%s')", no, tok);
            if (b < a) return nmz__fail(NMZ_ERR_ARG, "head %d: the range %s ends before it starts", no, tok);
            h->first = a;
            h->count = b - a + 1;
            *ranged = 1;
            continue;
        }
        if (!strncmp(tok, "w=", 2) || !strncmp(tok, "weight=", 7)) {
            double w;
            if (have_w++ || !parse_number(strchr(tok, '=') + 1, &w) || !(w > 0) || w > 1e6)
                return nmz__fail(NMZ_ERR_ARG, "head %d: the weight must be a number > 0 (got '%s')", no, tok);
            h->weight = (float)w;
        } else if (!strncmp(tok, "delta=", 6)) {
            double d;
            if (h->kind != NMZ_HEAD_HUBER)
                return nmz__fail(NMZ_ERR_ARG, "head %d: delta= is huber's option, not %s's", no,
                                 nmz_head_kind_name(h->kind));
            if (have_d++ || !parse_number(tok + 6, &d) || !(d > 0) || d > 1e30)
                return nmz__fail(NMZ_ERR_ARG, "head %d: delta must be a number > 0 (got '%s')", no, tok);
            h->delta = (float)d;
        } else {
            return nmz__fail(NMZ_ERR_ARG,
                             "head %d: unknown option '%s' (a head is KIND:N[-M][:w=W], huber also :delta=D)",
                             no, tok);
        }
    }
    if (h->kind == NMZ_HEAD_HUBER && h->delta == 0.0f) h->delta = 1.0f;
    return NMZ_OK;
}

static nmz_status spec_parse(const char *spec, nmz_loss *kind, nmz_loss_head *heads, int max_heads, int *n_heads,
                             nmz_loss_head *local);

nmz_status nmz_loss_spec_parse(const char *spec, nmz_loss *kind, nmz_loss_head *heads, int max_heads, int *n_heads) {
    nmz_loss_head *local;
    size_t commas = 0;
    const char *p;
    nmz_status s;
    if (!spec || !kind) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    for (p = spec; *p; p++) commas += *p == ',';
    if (commas >= (size_t)INT_MAX || commas + 1 > SIZE_MAX / sizeof *local) /* (a head per comma, and one) */
        return nmz__fail(NMZ_ERR_ARG, "too many heads");
    if (!(local = malloc((commas + 1) * sizeof *local))) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    s = spec_parse(spec, kind, heads, max_heads, n_heads, local);
    free(local);
    return s;
}

static nmz_status spec_parse(const char *spec, nmz_loss *kind, nmz_loss_head *heads, int max_heads, int *n_heads,
                             nmz_loss_head *local) {
    const char *p;
    int n = 0, ranged = 0, any_unranged = 0, i;
    nmz_loss k;
    nmz_status s;
    if (n_heads) *n_heads = 0;
    if (!*spec) return nmz__fail(NMZ_ERR_ARG, "empty loss");
    /* the losses of one word: mse, cross_entropy (fused with a softmax layer) */
    if (!strcmp(spec, "mse")) {
        *kind = NMZ_LOSS_MSE;
        return NMZ_OK;
    }
    if (!strcmp(spec, "cross_entropy") || !strcmp(spec, "ce") || !strcmp(spec, "crossentropy")) {
        *kind = NMZ_LOSS_CROSS_ENTROPY;
        return NMZ_OK;
    }
    if (!strcmp(spec, "l1")) { /* an image output's: one head, never in a list */
        *kind = NMZ_LOSS_L1;
        if (heads && max_heads > 0) {
            memset(&heads[0], 0, sizeof heads[0]);
            heads[0].kind = NMZ_HEAD_L1;
            heads[0].weight = 1.0f;
        }
        if (n_heads) *n_heads = 1;
        return NMZ_OK;
    }
    if (!strchr(spec, ',') && !strchr(spec, ':')) {
        nmz_head_kind hk;
        if (!head_kind_parse(spec, &hk))
            return nmz__fail(NMZ_ERR_ARG, "unknown loss '%s' (expected mse, cross_entropy, huber[:delta=D], gaussian_nll, "
                                          "bce, l1, or heads such as mse:0-3,bce:4:w=0.5,ce:5-7,gauss:8-9)",
                             spec);
    }
    for (p = spec;;) {
        const char *c = strchr(p, ',');
        size_t len = c ? (size_t)(c - p) : strlen(p);
        int r = 0;
        while (len && *p == ' ') p++, len--;
        if ((s = parse_head(p, len, n + 1, &local[n], &r)) != NMZ_OK) return s;
        ranged += r;
        any_unranged |= !r;
        n++;
        if (!c) break;
        p = c + 1;
    }
    if (n == 1 && !ranged) { /* one loss over every output */
        if (local[0].weight != 1.0f)
            return nmz__fail(NMZ_ERR_ARG, "w= weighs a head in a list of heads (e.g. mse:0-3:w=2,bce:4)");
        k = local[0].kind == NMZ_HEAD_HUBER   ? NMZ_LOSS_HUBER
            : local[0].kind == NMZ_HEAD_GAUSS ? NMZ_LOSS_GAUSSIAN_NLL
                                              : NMZ_LOSS_HEADS; /* bce over every output */
        if (local[0].kind == NMZ_HEAD_MSE || local[0].kind == NMZ_HEAD_CE)
            return nmz__fail(NMZ_ERR_ARG, "'%s' takes no options without a range (mse, or mse:0-3:w=2 in a list)",
                             spec);
    } else {
        if (any_unranged)
            for (i = 0; i < n; i++)
                if (!local[i].count)
                    return nmz__fail(NMZ_ERR_ARG,
                                     "head %d (%s) needs a range of outputs, e.g. %s:0-3 (in a list every "
                                     "head names its outputs)",
                                     i + 1, nmz_head_kind_name(local[i].kind), nmz_head_kind_name(local[i].kind));
        k = NMZ_LOSS_HEADS;
    }
    *kind = k;
    if (heads)
        for (i = 0; i < n && i < max_heads; i++) heads[i] = local[i];
    if (n_heads) *n_heads = n;
    return NMZ_OK;
}

/* ------------------------------------------------------------------ set */

void nmz__loss_heads_free(nmz_net *net) {
    free(net->heads);
    net->heads = NULL;
    net->n_heads = 0;
}

static nmz_status set_heads(nmz_net *net, nmz_loss kind, int n, const nmz_loss_head *heads) {
    nmz_loss_head *copy, *old_heads = net->heads;
    nmz_loss old_kind = net->loss;
    int i, old_n = net->n_heads;
    nmz_status s;
    if (n < 1 || !heads) return nmz__fail(NMZ_ERR_ARG, "a loss has at least one head");
    if ((size_t)n > SIZE_MAX / sizeof *copy) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    if (!(copy = malloc((size_t)n * sizeof *copy))) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    for (i = 0; i < n; i++) {
        copy[i] = heads[i];
        copy[i].target_first = copy[i].target_count = 0;
        if (copy[i].kind == NMZ_HEAD_HUBER && copy[i].delta == 0.0f) copy[i].delta = 1.0f;
        if (copy[i].kind != NMZ_HEAD_HUBER) copy[i].delta = 0.0f;
    }
    net->heads = copy;
    net->n_heads = n;
    net->loss = kind;
    if (net->built && (s = nmz__loss_check(net)) != NMZ_OK) { /* keep the loss it had */
        free(copy);
        net->heads = old_heads;
        net->n_heads = old_n;
        net->loss = old_kind;
        return s;
    }
    free(old_heads);
    return NMZ_OK;
}

/* nmz_net_set_loss with huber (δ = 1), gaussian_nll or heads (net.c) */
nmz_status nmz__net_set_host_loss(nmz_net *net, nmz_loss loss) {
    nmz_loss_head h;
    memset(&h, 0, sizeof h);
    h.weight = 1.0f;
    if (loss == NMZ_LOSS_HUBER) {
        h.kind = NMZ_HEAD_HUBER;
        h.delta = 1.0f;
    } else if (loss == NMZ_LOSS_GAUSSIAN_NLL) {
        h.kind = NMZ_HEAD_GAUSS;
    } else if (loss == NMZ_LOSS_L1) {
        h.kind = NMZ_HEAD_L1;
    } else if (loss == NMZ_LOSS_IMAGE_MSE) {
        h.kind = NMZ_HEAD_IMAGE_MSE;
    } else {
        return nmz__fail(NMZ_ERR_ARG, "NMZ_LOSS_HEADS needs its heads: use nmz_net_set_loss_heads or nmz_net_set_loss_spec");
    }
    return set_heads(net, loss, 1, &h);
}

nmz_status nmz_net_set_loss_heads(nmz_net *net, int n, const nmz_loss_head *heads) {
    if (!net) return nmz__fail(NMZ_ERR_ARG, "net is NULL");
    return set_heads(net, NMZ_LOSS_HEADS, n, heads);
}

nmz_status nmz_net_set_loss_spec(nmz_net *net, const char *spec) {
    nmz_loss_head *heads;
    nmz_loss kind;
    int n = 0;
    nmz_status s;
    if (!net) return nmz__fail(NMZ_ERR_ARG, "net is NULL");
    if ((s = nmz_loss_spec_parse(spec, &kind, NULL, 0, &n)) != NMZ_OK) return s; /* how many heads */
    if (!NMZ__HOST_LOSS(kind)) return nmz_net_set_loss(net, kind);
    if (!(heads = malloc((size_t)(n > 0 ? n : 1) * sizeof *heads))) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    if ((s = nmz_loss_spec_parse(spec, &kind, heads, n, &n)) == NMZ_OK) s = set_heads(net, kind, n, heads);
    free(heads);
    return s;
}

/* ------------------------------------------------------------------ check */

/* bce and ce heads read logits and apply their own sigmoid/softmax; a sigmoid before them squeezes the logits
 * into 0..1, where the loss barely moves (it never learns). Refused at `new` and at training; a saved model of that
 * kind still loads (to predict with) */
nmz_status nmz__loss_check_links(const nmz_net *net) {
    int i;
    if (!NMZ__HOST_LOSS(net->loss) || net->n_layers < 1 ||
        nmz_layer_activation_kind(net->layers[net->n_layers - 1]) != NMZ_ACT_SIGMOID)
        return NMZ_OK;
    for (i = 0; i < net->n_heads; i++)
        if (net->heads[i].kind == NMZ_HEAD_BCE || net->heads[i].kind == NMZ_HEAD_CE)
            return nmz__fail(NMZ_ERR_ARG,
                             "a %s head reads the raw outputs (logits) and applies its own %s: a sigmoid output "
                             "before it keeps the loss from learning. End the net with a linear output (e.g. `1` or "
                             "`1:linear` instead of `1:sigmoid`); predict still gives probabilities",
                             nmz_head_kind_name(net->heads[i].kind),
                             net->heads[i].kind == NMZ_HEAD_BCE ? "sigmoid" : "softmax");
    return NMZ_OK;
}

nmz_status nmz__loss_check(nmz_net *net) {
    int64_t cols, o, tc = 0;
    int i, *owner;
    const char *what = nmz_loss_name(net->loss);
    if (!NMZ__HOST_LOSS(net->loss)) return NMZ_OK;
    if (net->n_heads < 1 || !net->heads) return nmz__fail(NMZ_ERR_STATE, "the loss %s has no heads", what);
    if (net->n_layers >= 1 && nmz_layer_activation_kind(net->layers[net->n_layers - 1]) == NMZ_ACT_SOFTMAX)
        return nmz__fail(NMZ_ERR_ARG,
                         "%s works on the raw outputs (bce and ce heads apply their own sigmoid/softmax, gauss reads "
                         "log-variances): end the net with a linear output layer, not softmax",
                         what);
    cols = nmz__net_out_cols(net);
    if (net->loss != NMZ_LOSS_HEADS && net->n_heads != 1)
        return nmz__fail(NMZ_ERR_STATE, "the loss %s has %d heads", what, net->n_heads);
    for (i = 0; i < net->n_heads; i++) {
        nmz_loss_head *h = &net->heads[i];
        if ((int)h->kind < 0 || h->kind >= NMZ_HEAD_COUNT) return nmz__fail(NMZ_ERR_ARG, "head %d: invalid kind", i + 1);
        if (h->count == 0) {
            if (net->n_heads > 1)
                return nmz__fail(NMZ_ERR_ARG, "head %d (%s) has no range: only a single head covers every output", i + 1,
                                 nmz_head_kind_name(h->kind));
            h->first = 0;
            h->count = cols;
        }
        if (h->first < 0 || h->count < 0 || h->first >= cols || h->count > cols - h->first) {
            char range[48];
            if (h->count == 1)
                snprintf(range, sizeof range, "%" PRId64, h->first);
            else
                snprintf(range, sizeof range, "%" PRId64 "-%" PRId64, h->first, h->first + h->count - 1);
            return nmz__fail(NMZ_ERR_SHAPE, "head %d (%s:%s) lies outside the %" PRId64 " outputs (0-%" PRId64 ")",
                             i + 1, nmz_head_kind_name(h->kind), range, cols, cols - 1);
        }
        if (h->kind == NMZ_HEAD_GAUSS && h->count % 2)
            return nmz__fail(NMZ_ERR_SHAPE,
                             "the gauss %s (outputs %" PRId64 "-%" PRId64 ") has an odd width %" PRId64 ": it needs K "
                             "means and then K log-variances (2K outputs for K targets)",
                             net->loss == NMZ_LOSS_HEADS ? "head" : "loss", h->first, h->first + h->count - 1,
                             h->count);
        if (h->kind == NMZ_HEAD_CE && h->count < 2)
            return nmz__fail(NMZ_ERR_ARG, "head %d: a ce head needs 2 or more outputs (use bce for one yes/no output)",
                             i + 1);
        if (!(h->weight > 0.0f) || !isfinite(h->weight))
            return nmz__fail(NMZ_ERR_ARG, "head %d: the weight must be > 0", i + 1);
        if (h->kind == NMZ_HEAD_HUBER && (!(h->delta > 0.0f) || !isfinite(h->delta)))
            return nmz__fail(NMZ_ERR_ARG, "head %d: huber's delta must be > 0", i + 1);
    }
    /* every output in exactly one head */
    if (!(owner = malloc((size_t)cols * sizeof *owner))) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    for (o = 0; o < cols; o++) owner[o] = -1;
    for (i = 0; i < net->n_heads; i++)
        for (o = net->heads[i].first; o < net->heads[i].first + net->heads[i].count; o++) {
            if (owner[o] >= 0) {
                int j = owner[o];
                free(owner);
                return nmz__fail(NMZ_ERR_ARG,
                                 "output %" PRId64 " is in head %d (%s) and in head %d (%s): heads must not overlap", o,
                                 j + 1, nmz_head_kind_name(net->heads[j].kind), i + 1,
                                 nmz_head_kind_name(net->heads[i].kind));
            }
            owner[o] = i;
        }
    for (o = 0; o < cols; o++)
        if (owner[o] < 0) {
            free(owner);
            return nmz__fail(NMZ_ERR_ARG,
                             "output %" PRId64 " of 0-%" PRId64 " is in no head: every output needs exactly one", o,
                             cols - 1);
        }
    /* the targets follow the outputs' order; a gauss head reads one per mean */
    for (o = 0; o < cols; o++) {
        nmz_loss_head *h = &net->heads[owner[o]];
        if (o != h->first) continue;
        h->target_first = tc;
        h->target_count = head_targets(h, cols);
        tc += h->target_count;
    }
    free(owner);
    return NMZ_OK;
}

/* ------------------------------------------------------------------ math */

static double sigmoid(double z) {
    if (z >= 0) return 1.0 / (1.0 + exp(-z));
    {
        double e = exp(z);
        return e / (1.0 + e);
    }
}

static double clamp_logvar(double s) {
    return s < NMZ_GAUSS_LOGVAR_MIN ? NMZ_GAUSS_LOGVAR_MIN : s > NMZ_GAUSS_LOGVAR_MAX ? NMZ_GAUSS_LOGVAR_MAX : s;
}

/* Σ over the head's part of one row; g (may be NULL) receives ∂ℓ/∂y·scale */
static double head_row(const nmz_loss_head *h, const float *y, const float *t, float *g, double scale) {
    int64_t k, c = h->count;
    const double cd = (double)c; /* (the divisions as before, in double) */
    double l = 0.0;
    switch (h->kind) {
    case NMZ_HEAD_MSE:
        for (k = 0; k < c; k++) {
            double e = (double)y[k] - t[k];
            l += 0.5 * e * e;
            if (g) g[k] = (float)(e * scale);
        }
        break;
    case NMZ_HEAD_HUBER: {
        double d = h->delta;
        for (k = 0; k < c; k++) {
            double e = (double)y[k] - t[k], a = fabs(e);
            l += a <= d ? 0.5 * e * e : d * (a - 0.5 * d);
            if (g) g[k] = (float)((e > d ? d : e < -d ? -d : e) * scale);
        }
        break;
    }
    case NMZ_HEAD_L1:
        for (k = 0; k < c; k++) {
            double e = (double)y[k] - t[k];
            l += fabs(e) / cd;
            if (g) g[k] = (float)((e > 0 ? 1.0 : e < 0 ? -1.0 : 0.0) / cd * scale);
        }
        break;
    case NMZ_HEAD_IMAGE_MSE:
        for (k = 0; k < c; k++) {
            double e = (double)y[k] - t[k];
            l += e * e / cd;
            if (g) g[k] = (float)(2.0 * e / cd * scale);
        }
        break;
    case NMZ_HEAD_BCE:
        for (k = 0; k < c; k++) {
            double z = y[k];
            l += (z > 0 ? z : 0.0) - z * t[k] + log1p(exp(-fabs(z)));
            if (g) g[k] = (float)((sigmoid(z) - t[k]) * scale);
        }
        break;
    case NMZ_HEAD_CE: {
        double mx = y[0], sum = 0.0, lse, tsum = 0.0;
        for (k = 1; k < c; k++)
            if (y[k] > mx) mx = y[k];
        for (k = 0; k < c; k++) sum += exp((double)y[k] - mx);
        lse = mx + log(sum);
        for (k = 0; k < c; k++) {
            if (t[k] != 0.0f) l -= t[k] * ((double)y[k] - lse);
            tsum += t[k];
        }
        if (g)
            for (k = 0; k < c; k++) g[k] = (float)((exp((double)y[k] - lse) * tsum - t[k]) * scale);
        break;
    }
    case NMZ_HEAD_GAUSS: {
        int64_t K = c / 2;
        for (k = 0; k < K; k++) {
            double s = clamp_logvar(y[K + k]), iv = exp(-s), e = (double)t[k] - y[k];
            l += 0.5 * (s + e * e * iv);
            if (g) {
                g[k] = (float)(-e * iv * scale);
                g[K + k] = (float)(0.5 * (1.0 - e * e * iv) * scale); /* at the clamped s, passed through */
            }
        }
        break;
    }
    default:
        break;
    }
    return l;
}

nmz_status nmz__heads_loss(const nmz_net *net, size_t rows, const float *y, const float *t, double *total,
                           double *per_head, float *g) {
    int64_t cols = nmz__net_out_cols(net), tcols = nmz__net_target_cols(net);
    int h;
    double inv, sum_all = 0.0;
    size_t r;
    if (!y || !t) return nmz__op_failed();
    if (rows == 0) return nmz__fail(NMZ_ERR_ARG, "loss of an empty batch");
    inv = 1.0 / (double)rows;
    for (h = 0; h < net->n_heads; h++) {
        const nmz_loss_head *hd = &net->heads[h];
        double sum = 0.0, w = hd->weight;
        for (r = 0; r < rows; r++)
            sum += head_row(hd, y + r * (size_t)cols + (size_t)hd->first,
                            t + r * (size_t)tcols + (size_t)hd->target_first,
                            g ? g + r * (size_t)cols + (size_t)hd->first : NULL, w * inv);
        if (per_head) per_head[h] = sum * inv;
        sum_all += w * (sum * inv);
    }
    *total = sum_all;
    return NMZ_OK;
}

int nmz__head_classifies(const nmz_net *net, int h) {
    return net->heads[h].kind == NMZ_HEAD_BCE || net->heads[h].kind == NMZ_HEAD_CE;
}

/* the decisions a row makes in head h: one per output of a bce head, one for a ce head */
int64_t nmz__head_decisions(const nmz_net *net, int h) {
    return net->heads[h].kind == NMZ_HEAD_BCE ? net->heads[h].count : 1;
}

int64_t nmz_net_output_accuracy(nmz_net *net, const nmz_dataset *ds, double *acc, int64_t max) {
    int64_t cols, tcols, k, first, chunk = 256;
    int h, n = 0;
    int64_t *right;
    float *x = NULL, *y = NULL;
    nmz_status s = NMZ_OK;
    if (!net || !ds || ds->n_samples < 1 || !NMZ__HOST_LOSS(net->loss)) return 0;
    if (nmz_net_build(net) != NMZ_OK) return 0;
    for (h = 0; h < net->n_heads; h++) n += net->heads[h].kind == NMZ_HEAD_BCE;
    if (!n) return 0;
    cols = nmz__net_out_cols(net);
    tcols = nmz__net_target_cols(net);
    if (ds->time_steps > 0 || ds->n_outputs != tcols || ds->n_inputs != nmz_net_input_size(net)) return 0;
    right = calloc((size_t)cols, sizeof *right);
    x = malloc((size_t)chunk * (size_t)ds->n_inputs * sizeof *x);
    y = malloc((size_t)chunk * (size_t)cols * sizeof *y);
    if (!right || !x || !y) {
        free(right);
        free(x);
        free(y);
        return 0;
    }
    for (first = 0; first < ds->n_samples && s == NMZ_OK; first += chunk) {
        int64_t b = ds->n_samples - first < chunk ? ds->n_samples - first : chunk, r;
        if ((s = nmz_dataset_inputs(ds, NULL, first, b, x)) != NMZ_OK || (s = nmz_net_predict_batch(net, x, b, y)) != NMZ_OK)
            break;
        for (r = 0; r < b; r++)
            for (h = 0; h < net->n_heads; h++) {
                const nmz_loss_head *hd = &net->heads[h];
                if (hd->kind != NMZ_HEAD_BCE) continue;
                for (k = 0; k < hd->count; k++)
                    right[hd->first + k] += (y[r * cols + hd->first + k] >= 0.5f) ==
                                            (ds->y[(first + r) * tcols + hd->target_first + k] >= 0.5f);
            }
    }
    for (k = 0; k < cols && k < max && acc; k++) acc[k] = NAN;
    for (h = 0; h < net->n_heads && s == NMZ_OK && acc; h++)
        if (net->heads[h].kind == NMZ_HEAD_BCE)
            for (k = 0; k < net->heads[h].count; k++)
                if (net->heads[h].first + k < max)
                    acc[net->heads[h].first + k] = (double)right[net->heads[h].first + k] / (double)ds->n_samples;
    free(right);
    free(x);
    free(y);
    return s == NMZ_OK ? cols : 0;
}

/* one output's scores and 0/1 labels */
typedef struct {
    float s;
    int pos;
} auc_pt;

static int cmp_auc_pt(const void *a, const void *b) {
    float x = ((const auc_pt *)a)->s, y = ((const auc_pt *)b)->s;
    return x < y ? -1 : x > y;
}

/* the Mann-Whitney U statistic over the ranks, ties sharing their mean rank; NaN with one class */
static double auc_of(auc_pt *p, size_t n) {
    size_t i = 0, npos = 0;
    double rank_sum = 0.0;
    qsort(p, n, sizeof *p, cmp_auc_pt);
    while (i < n) {
        size_t j = i, k, pos = 0;
        while (j < n && p[j].s == p[i].s) j++;
        for (k = i; k < j; k++) pos += p[k].pos != 0;
        rank_sum += (double)pos * ((double)(i + 1) + (double)j) / 2.0; /* ranks i+1 .. j, their mean */
        npos += pos;
        i = j;
    }
    if (npos == 0 || npos == n) return NAN;
    return (rank_sum - (double)npos * ((double)npos + 1.0) / 2.0) / ((double)npos * (double)(n - npos));
}

int64_t nmz__output_auc_ranges(nmz_net *net, const nmz_dataset *const *ds, const int64_t *first, const int64_t *count,
                               int n, int64_t chunk, double *auc, double *acc, int64_t max) {
    int64_t cols, tcols, k, nb = 0, *col = NULL, *tcol; /* bce output j: its column and its target's */
    int h, i;
    size_t rows = 0, at = 0;
    auc_pt *pts = NULL;
    float *x = NULL, *y = NULL;
    nmz_status s = NMZ_OK;
    if (!net || !NMZ__HOST_LOSS(net->loss) || nmz_net_build(net) != NMZ_OK) return 0;
    cols = nmz__net_out_cols(net);
    tcols = nmz__net_target_cols(net);
    for (h = 0; h < net->n_heads; h++)
        if (net->heads[h].kind == NMZ_HEAD_BCE) {
            if (net->heads[h].count > INT64_MAX / 2 - nb) return 0;
            nb += net->heads[h].count;
        }
    if (!nb) return 0;
    for (i = 0; i < n; i++) {
        if (!ds[i] || ds[i]->time_steps > 0 || ds[i]->y_index || ds[i]->n_outputs != tcols ||
            ds[i]->n_inputs != nmz_net_input_size(net) || first[i] < 0 || first[i] + count[i] > ds[i]->n_samples)
            return 0;
        rows += (size_t)(count[i] > 0 ? count[i] : 0);
    }
    if (!rows) return 0;
    if (chunk < 1 || chunk > 256) chunk = 256;
    col = malloc((size_t)nb * 2 * sizeof *col);
    tcol = col + nb;
    pts = malloc(nmz__mul_sat(nmz__mul_sat((size_t)nb, rows), sizeof *pts)); /* output j's rows at pts + j * rows */
    x = malloc((size_t)chunk * (size_t)nmz_net_input_size(net) * sizeof *x);
    y = malloc((size_t)chunk * (size_t)cols * sizeof *y);
    if (!col || !pts || !x || !y) goto out;
    for (h = 0, k = 0; h < net->n_heads; h++) { /* output j of the bce outputs: its column and its target's */
        int64_t o;
        if (net->heads[h].kind != NMZ_HEAD_BCE) continue;
        for (o = 0; o < net->heads[h].count; o++, k++) {
            col[k] = net->heads[h].first + o;
            tcol[k] = net->heads[h].target_first + o;
        }
    }
    for (i = 0; i < n && s == NMZ_OK; i++) {
        int64_t f;
        for (f = first[i]; f < first[i] + count[i] && s == NMZ_OK; f += chunk) {
            int64_t b = first[i] + count[i] - f < chunk ? first[i] + count[i] - f : chunk, r, j;
            if ((s = nmz_dataset_inputs(ds[i], NULL, f, b, x)) != NMZ_OK || (s = nmz_net_predict_batch(net, x, b, y)) != NMZ_OK)
                break;
            for (r = 0; r < b; r++, at++)
                for (j = 0; j < nb; j++) {
                    pts[(size_t)j * rows + at].s = y[r * cols + col[j]];
                    pts[(size_t)j * rows + at].pos = ds[i]->y[(f + r) * tcols + tcol[j]] >= 0.5f;
                }
        }
    }
    if (s == NMZ_OK) {
        int64_t j;
        for (k = 0; k < cols && k < max; k++) {
            if (auc) auc[k] = NAN;
            if (acc) acc[k] = NAN;
        }
        for (j = 0; j < nb; j++) {
            int64_t c = col[j];
            auc_pt *p = pts + (size_t)j * rows;
            size_t r, right = 0;
            for (r = 0; r < rows; r++) right += (p[r].s >= 0.5f) == p[r].pos; /* (predict's p, not the logit) */
            if (c < max && acc) acc[c] = (double)right / (double)rows;
            if (c < max && auc) auc[c] = auc_of(p, rows); /* (sorts p) */
        }
    }
out:
    free(col);
    free(pts);
    free(x);
    free(y);
    return s == NMZ_OK && pts && y ? cols : 0;
}

/* dead units, constant outputs and the largest pre-activation over one chunk of ds */
nmz_status nmz_net_health(nmz_net *net, const nmz_dataset *ds, int64_t rows, nmz_health *h) {
    float *x = NULL, *y = NULL;
    int64_t cols, n, o;
    int i;
    nmz_status s;
    if (!net || !ds || !h) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    memset(h, 0, sizeof *h);
    h->dead_layer = h->preact_layer = -1;
    if ((s = nmz_net_build(net)) != NMZ_OK) return s;
    n = rows < ds->n_samples ? rows : ds->n_samples;
    if (n < 1 || ds->n_inputs != nmz_net_input_size(net)) return nmz__fail(NMZ_ERR_ARG, "no rows that fit the net");
    cols = nmz_net_output_size(net);
    x = malloc((size_t)n * (size_t)ds->n_inputs * sizeof *x);
    y = malloc((size_t)n * (size_t)cols * sizeof *y);
    if (!x || !y) {
        free(x);
        free(y);
        return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    }
    if ((s = nmz_dataset_inputs(ds, NULL, 0, n, x)) != NMZ_OK || (s = nmz_net_predict_batch(net, x, n, y)) != NMZ_OK) goto out;
    /* the activations of that pass: acts[i] is layer i's input, acts[i + 1] its output */
    for (i = 0; i < net->n_layers; i++) {
        const nmz_layer *l = net->layers[i];
        const nmz_tensor *z = &net->acts[i], *a = &net->acts[i + 1];
        const float *pz, *pa;
        size_t total, per, r, k;
        nmz_act act;
        if (strcmp(l->ops->type, "activation")) continue;
        act = nmz__activation_layer_act(l);
        total = (size_t)a->size;
        if (!total || nmz_tensor_rows(a) == 0) continue;
        per = total / (size_t)nmz_tensor_rows(a); /* units per row (a sequence: per step) */
        if (!(pz = nmz__hr(z)) || !(pa = nmz__hr(a))) continue;
        for (k = 0; k < (size_t)z->size; k++)
            if (fabs(pz[k]) > h->max_preact) {
                h->max_preact = fabs(pz[k]);
                h->preact_layer = i - 1 >= 0 ? i - 1 : i;
            }
        if (act != NMZ_ACT_RELU) continue; /* a leaky_relu unit still passes alpha * z: never dead */
        for (k = 0; k < per; k++) {
            int alive = 0;
            for (r = 0; r < total / per && !alive; r++) alive = pz[r * per + k] > 0.0f;
            h->relu_units++;
            if (!alive) {
                h->dead_units++;
                if (h->dead_layer < 0) h->dead_layer = i;
            }
        }
    }
    h->outputs = cols;
    for (o = 0; o < cols && n >= 2; o++) {
        int64_t r;
        int same = 1;
        for (r = 1; r < n && same; r++) same = fabsf(y[r * cols + o] - y[o]) <= 1e-6f * (1.0f + fabsf(y[o]));
        h->const_outputs += same;
    }
out:
    free(x);
    free(y);
    return s;
}

int64_t nmz_net_output_auc(nmz_net *net, const nmz_dataset *ds, double *auc, int64_t max) {
    int64_t first = 0, count = ds ? ds->n_samples : 0;
    if (!ds || count < 1) return 0;
    return nmz__output_auc_ranges(net, &ds, &first, &count, 1, 256, auc, NULL, max);
}

void nmz__heads_correct(const nmz_net *net, size_t rows, const float *y, const float *t, int64_t *correct) {
    int64_t cols = nmz__net_out_cols(net), tcols = nmz__net_target_cols(net), k;
    int h;
    size_t r;
    for (h = 0; h < net->n_heads; h++) {
        const nmz_loss_head *hd = &net->heads[h];
        if (!nmz__head_classifies(net, h)) continue;
        for (r = 0; r < rows; r++) {
            const float *yr = y + r * (size_t)cols + (size_t)hd->first,
                        *tr = t + r * (size_t)tcols + (size_t)hd->target_first;
            if (hd->kind == NMZ_HEAD_BCE) { /* each output's own decision, z >= 0 <=> p >= 0.5; the caller divides
                                              * by rows x outputs (nmz__head_decisions) */
                for (k = 0; k < hd->count; k++) correct[h] += (yr[k] >= 0.0f) == (tr[k] >= 0.5f);
            } else {
                int64_t by = 0, bt = 0;
                for (k = 1; k < hd->count; k++) {
                    if (yr[k] > yr[by]) by = k;
                    if (tr[k] > tr[bt]) bt = k;
                }
                correct[h] += by == bt;
            }
        }
    }
}

/* ------------------------------------------------------------- the net's loss */

nmz_status nmz__host_loss_value(nmz_net *net, const nmz_tensor *t, double *loss) {
    const nmz_tensor *y = &net->acts[net->n_layers];
    return nmz__heads_loss(net, (size_t)nmz_tensor_rows(y), nmz__hr(y), nmz__hr(t), loss, NULL, NULL);
}

nmz_status nmz__host_loss_grad(nmz_net *net, const nmz_tensor *t, double *loss) {
    const nmz_tensor *y = &net->acts[net->n_layers];
    nmz_tensor *g = &net->dacts[net->n_layers];
    nmz_status s;
    float *pg;
    if ((s = nmz_tensor_reshape(g, y->rank, y->shape)) != NMZ_OK) return s;
    if (!(pg = nmz__hw(g))) return nmz__op_failed();
    return nmz__heads_loss(net, (size_t)nmz_tensor_rows(y), nmz__hr(y), nmz__hr(t), loss, NULL, pg);
}

/* ------------------------------------------------------------- predictions */

nmz_status nmz_net_output_links(const nmz_net *net, size_t rows, const float *raw, float *out) {
    int64_t cols, k;
    int h;
    size_t r;
    if (!net || (!raw && rows) || (!out && rows)) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    if (!net->built) return nmz__fail(NMZ_ERR_STATE, "the network is not built");
    cols = nmz__net_out_cols(net);
    if (out != raw && rows) memmove(out, raw, rows * (size_t)cols * sizeof *out);
    if (!NMZ__HOST_LOSS(net->loss)) return NMZ_OK;
    for (r = 0; r < rows; r++)
        for (h = 0; h < net->n_heads; h++) {
            const nmz_loss_head *hd = &net->heads[h];
            float *o = out + r * (size_t)cols + (size_t)hd->first;
            if (hd->kind == NMZ_HEAD_BCE) {
                for (k = 0; k < hd->count; k++) o[k] = (float)sigmoid(o[k]);
            } else if (hd->kind == NMZ_HEAD_CE) {
                double mx = o[0], sum = 0.0;
                for (k = 1; k < hd->count; k++)
                    if (o[k] > mx) mx = o[k];
                for (k = 0; k < hd->count; k++) sum += exp((double)o[k] - mx);
                for (k = 0; k < hd->count; k++) o[k] = (float)(exp((double)o[k] - mx) / sum);
            } else if (hd->kind == NMZ_HEAD_GAUSS) {
                int64_t K = hd->count / 2;
                for (k = 0; k < K; k++) o[K + k] = (float)exp(0.5 * clamp_logvar(o[K + k])); /* σ */
            }
        }
    return NMZ_OK;
}

/* ------------------------------------------------------------- inspection */

int nmz_net_loss_head_count(const nmz_net *net) { return net && NMZ__HOST_LOSS(net->loss) ? net->n_heads : 0; }

nmz_status nmz_net_loss_head(const nmz_net *net, int i, nmz_loss_head *out) {
    if (!net || !out) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    if (i < 0 || i >= nmz_net_loss_head_count(net))
        return nmz__fail(NMZ_ERR_ARG, "head %d out of range (the loss has %d)", i, nmz_net_loss_head_count(net));
    *out = net->heads[i];
    return NMZ_OK;
}

#define PUT(...)                                                                                                       \
    do {                                                                                                               \
        int w_ = snprintf(buf ? buf + (len < n ? len : n) : NULL, buf && len < n ? n - len : 0, __VA_ARGS__);         \
        if (w_ > 0) len += (size_t)w_;                                                                                 \
    } while (0)

int nmz_net_loss_spec(const nmz_net *net, char *buf, size_t n) {
    size_t len = 0;
    int i;
    if (buf && n) buf[0] = '\0';
    if (!net) return 0;
    if (!NMZ__HOST_LOSS(net->loss) || net->n_heads == 0) {
        PUT("%s", nmz_loss_name(net->loss));
        return (int)len;
    }
    if (net->loss == NMZ_LOSS_HUBER) {
        if (net->heads[0].delta != 1.0f)
            PUT("huber:delta=%g", (double)net->heads[0].delta);
        else
            PUT("huber");
        return (int)len;
    }
    if (net->loss == NMZ_LOSS_GAUSSIAN_NLL || net->loss == NMZ_LOSS_L1 || net->loss == NMZ_LOSS_IMAGE_MSE) {
        PUT("%s", nmz_loss_name(net->loss));
        return (int)len;
    }
    for (i = 0; i < net->n_heads; i++) {
        const nmz_loss_head *h = &net->heads[i];
        PUT("%s%s", i ? "," : "", nmz_head_kind_name(h->kind));
        if (h->count == 1)
            PUT(":%" PRId64, h->first);
        else if (h->count > 1)
            PUT(":%" PRId64 "-%" PRId64, h->first, h->first + h->count - 1);
        if (h->weight != 1.0f) PUT(":w=%g", (double)h->weight);
        if (h->kind == NMZ_HEAD_HUBER && h->delta != 1.0f) PUT(":delta=%g", (double)h->delta);
    }
    return (int)len;
}
#undef PUT

/* ------------------------------------------------------------- model files
 * "loss": u32 head count H, then per head u32 kind, first output and
 * output count as sizes (u32 in format 3, u64 in format 4: nmz_write_size),
 * f32 weight, f32 delta. Written only for huber, gaussian_nll and heads. */

nmz_status nmz__loss_section_write(const nmz_net *net, nmz_writer *w) {
    int i;
    nmz_status s = nmz_write_u32(w, (uint32_t)net->n_heads);
    for (i = 0; i < net->n_heads; i++) {
        const nmz_loss_head *h = &net->heads[i];
        nmz_write_u32(w, (uint32_t)h->kind);
        nmz_write_size(w, h->first);
        nmz_write_size(w, h->count);
        nmz_write_f32(w, h->weight);
        s = nmz_write_f32(w, h->delta);
    }
    return s;
}

nmz_status nmz__loss_section_read(nmz_net *net, nmz_reader *r) {
    uint32_t n = 0, i, kind = 0, cap = 0;
    int64_t first = 0, count = 0;
    nmz_loss_head *h = NULL;
    nmz_status s;
    if ((s = nmz_read_u32(r, &n)) != NMZ_OK) return s;
    if (n < 1 || n > INT_MAX) return nmz__fail(NMZ_ERR_FORMAT, "corrupt loss section (%u heads)", n);
    for (i = 0; i < n; i++) {
        if (i == cap) { /* grown as the heads are read: a corrupt count ends with the file, not in a huge allocation */
            uint32_t more = cap ? (cap > n - cap ? n - cap : cap) : (n < 64 ? n : 64);
            nmz_loss_head *g = (size_t)cap + more > SIZE_MAX / sizeof *h ? NULL : realloc(h, ((size_t)cap + more) * sizeof *h);
            if (!g) {
                s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
                break;
            }
            memset(g + cap, 0, (size_t)more * sizeof *g);
            h = g;
            cap += more;
        }
        nmz_read_u32(r, &kind);
        nmz_read_size(r, &first);
        nmz_read_size(r, &count);
        nmz_read_f32(r, &h[i].weight);
        if ((s = nmz_read_f32(r, &h[i].delta)) != NMZ_OK) break;
        if (kind >= NMZ_HEAD_COUNT) {
            s = nmz__fail(NMZ_ERR_FORMAT, "corrupt loss section (head %u: kind %u, outputs %" PRId64 " + %" PRId64 ")",
                          i + 1, kind, first, count);
            break;
        }
        h[i].kind = (nmz_head_kind)kind;
        h[i].first = first;
        h[i].count = count;
    }
    if (s != NMZ_OK) {
        free(h);
        return s;
    }
    nmz__loss_heads_free(net);
    net->heads = h;
    net->n_heads = (int)n;
    return NMZ_OK;
}

nmz_status nmz__loss_after_load(nmz_net *net, uint32_t kind) {
    nmz_status s;
    if (!NMZ__HOST_LOSS(kind)) {
        if (net->n_heads) return nmz__fail(NMZ_ERR_FORMAT, "corrupt model: a loss section, but the loss is %s",
                                           nmz_loss_name((nmz_loss)kind));
        return NMZ_OK;
    }
    if (!net->n_heads)
        return nmz__fail(NMZ_ERR_FORMAT, "corrupt model: the loss is %s but the file has no loss section",
                         nmz_loss_name((nmz_loss)kind));
    if (kind != NMZ_LOSS_HEADS &&
        (net->n_heads != 1 || net->heads[0].kind != (kind == NMZ_LOSS_HUBER  ? NMZ_HEAD_HUBER
                                                     : kind == NMZ_LOSS_L1  ? NMZ_HEAD_L1
                                                     : kind == NMZ_LOSS_IMAGE_MSE ? NMZ_HEAD_IMAGE_MSE
                                                                            : NMZ_HEAD_GAUSS)))
        return nmz__fail(NMZ_ERR_FORMAT, "corrupt loss section for the loss %s", nmz_loss_name((nmz_loss)kind));
    net->loss = (nmz_loss)kind;
    if ((s = nmz__loss_check(net)) != NMZ_OK) return nmz__fail(NMZ_ERR_FORMAT, "corrupt loss section: %s", nmz_last_error());
    return NMZ_OK;
}
