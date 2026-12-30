/* diffusion.c — text to image with a diffusion model (`new join( text LEN D:embed + image CxHxW D:patch:k=K )
 * LAYER... C:unpatch:k=K C:out --diffusion`): its settings, the noise schedule, the timestep's embedding, the rows
 * of its data as they are read, and DDIM sampling with classifier-free guidance.
 *
 * Training (Ho et al. 2020, the noise predicted): a row's image x0 (pixels 0..1, as 2·x0 − 1), a timestep t drawn
 * from 0..T−1 and noise ε ~ N(0, I) make the input x_t = √ᾱ_t·x0 + √(1 − ᾱ_t)·ε; the target is ε. The cosine
 * schedule (Nichol & Dhariwal 2021): ᾱ(s) = cos²((s + 0.008)/1.008·π/2), β_t = min(1 − ᾱ((t+1)/T)/ᾱ(t/T), 0.999),
 * ᾱ_t = Π_{i ≤ t} (1 − β_i). The timestep is one more position of the join: its sinusoidal embedding (made here,
 * with the row) and a dense layer to the width.
 * Classifier-free guidance (Ho & Salimans 2022): training replaces the text of a share of the rows (text_drop) by
 * the empty one (all ends); sampling mixes ε = ε(∅) + g·(ε(text) − ε(∅)), g = 1 the text's pass alone.
 * DDIM with η = 0 (Song et al. 2021): S timesteps τ_i = ⌊i·T/S⌋, from x ~ N(0, I) (image i's from (seed, i)) and
 * the last one down: x0̂ = (x − √(1 − ᾱ)·ε)/√ᾱ clipped to −1..1, x ← √ᾱ_prev·x0̂ + √(1 − ᾱ_prev)·ε (ᾱ_prev = 1
 * after τ_0); the image is the last x0̂ as (x0̂ + 1)/2. */
#include "internal.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define EVAL_STREAM 0x6576616c00000000ULL /* evaluation's draws: the row's own, never training's */

nmz_diffusion nmz_diffusion_defaults(void) {
    nmz_diffusion d;
    d.timesteps = 1000;
    d.schedule = NMZ_NOISE_COSINE;
    d.predicts = 0;
    d.text_drop = 0.1f;
    return d;
}

nmz_diffuse_opts nmz_diffuse_defaults(void) {
    nmz_diffuse_opts o;
    o.steps = 50;
    o.guidance = 3.0;
    o.seed = 1;
    return o;
}

static nmz_status check_settings(const nmz_diffusion *d) {
    if (d->timesteps < 2) return nmz__fail(NMZ_ERR_ARG, "a diffusion model has at least 2 timesteps");
    if ((int)d->schedule < 0 || d->schedule >= NMZ_NOISE_SCHEDULE_COUNT) return nmz__fail(NMZ_ERR_ARG, "unknown noise schedule");
    if (d->predicts != 0) return nmz__fail(NMZ_ERR_ARG, "a diffusion model predicts the noise");
    if (!(d->text_drop >= 0.0f && d->text_drop < 1.0f)) return nmz__fail(NMZ_ERR_ARG, "the text's drop share is 0 to below 1");
    return NMZ_OK;
}

/* ᾱ_0 .. ᾱ_{T−1} */
static void alpha_bars(const nmz_diffusion *d, double *ab) {
    const double s = 0.008, half_pi = 1.5707963267948966;
    double prod = 1.0;
    int t;
    for (t = 0; t < d->timesteps; t++) {
        double a0 = cos(((double)t / d->timesteps + s) / (1.0 + s) * half_pi),
               a1 = cos(((double)(t + 1) / d->timesteps + s) / (1.0 + s) * half_pi), beta = 1.0 - (a1 * a1) / (a0 * a0);
        prod *= 1.0 - (beta < 0.999 ? beta : 0.999);
        ab[t] = prod;
    }
}

double nmz_diffusion_alpha_bar(const nmz_diffusion *d, int t) {
    double *ab, v;
    if (!d || check_settings(d) != NMZ_OK || t < 0 || t >= d->timesteps || !(ab = malloc((size_t)d->timesteps * sizeof *ab)))
        return NAN;
    alpha_bars(d, ab);
    v = ab[t];
    free(ab);
    return v;
}

void nmz_timestep_embedding(double t, int64_t n, float *out) {
    int64_t i, h = n / 2;
    for (i = 0; i < h; i++) {
        double a = t * exp(-log(10000.0) * (double)i / (double)h);
        out[i] = (float)cos(a);
        out[h + i] = (float)sin(a);
    }
    if (n % 2) out[n - 1] = 0.0f;
}

/* ------------------------------------------------------ the model's layout */

typedef nmz__diff_layout layout;

nmz_status nmz__diffusion_layout(const nmz_net *net, nmz__diff_layout *ly) {
    const nmz_layer *j = net && net->n_layers ? net->layers[0] : NULL, *pos;
    int i, text = 0, img = 0, ts = 0;
    int64_t at = 0, c = 0, h = 0, w = 0;
    memset(ly, 0, sizeof *ly);
    if (!j || nmz_layer_join_count(j) != 3)
        return nmz__fail(NMZ_ERR_ARG, "a diffusion model reads a join of a text, an image and the timestep");
    for (i = 0; i < 3; i++) {
        const nmz_join_branch *b = nmz_layer_join_branch(j, i);
        if (b->rank == 1 && b->shape[0] == NMZ_ANY_LENGTH) {
            pos = nmz__join_text_layer(j, &nmz__posenc_ops);
            ly->text_at = at;
            ly->text_len = nmz__posenc_length(pos);
            at += ly->text_len;
            text++;
        } else if (b->rank == 3) {
            ly->img_at = at;
            ly->C = b->shape[0];
            ly->H = b->shape[1];
            ly->W = b->shape[2];
            ly->npx = ly->C * ly->H * ly->W;
            at += ly->npx;
            img++;
        } else if (b->rank == 2 && b->shape[0] == 1 && b->shape[1] == NMZ_TIMESTEP_FEATURES) {
            ly->t_at = at;
            at += NMZ_TIMESTEP_FEATURES;
            ts++;
        }
    }
    if (text != 1 || img != 1 || ts != 1 || ly->text_len < 2)
        return nmz__fail(NMZ_ERR_ARG, "a diffusion model reads a join of a text (with positions), an image and the "
                                      "timestep [1, %d]", NMZ_TIMESTEP_FEATURES);
    if (!nmz_net_image_output(net, &c, &h, &w) || c != ly->C || h != ly->H || w != ly->W)
        return nmz__fail(NMZ_ERR_ARG,
                         "a diffusion model's output is an image of its image's shape, %" PRId64 "x%" PRId64
                         "x%" PRId64,
                         ly->C, ly->H, ly->W);
    ly->end = net->bpe ? (nmz_bpe_special_count(net->bpe) > 0 ? nmz_bpe_special_id(net->bpe, 0) : -1)
              : net->vocab ? nmz_vocab_index(net->vocab, '\n')
                           : -1;
    if (ly->end < 0)
        return nmz__fail(NMZ_ERR_ARG, "a diffusion model's text ends with %s", net->bpe ? "<|endoftext|>" : "a newline");
    return NMZ_OK;
}

int nmz_net_diffusion(const nmz_net *net, nmz_diffusion *out) {
    if (!net || !net->diffusion) return 0;
    if (out) *out = net->diff;
    return 1;
}

nmz_status nmz_net_set_diffusion(nmz_net *net, const nmz_diffusion *d) {
    layout ly;
    nmz_status s;
    if (!net) return nmz__fail(NMZ_ERR_ARG, "net is NULL");
    if (!d) {
        net->diffusion = 0;
        return NMZ_OK;
    }
    if ((s = check_settings(d)) != NMZ_OK || (s = nmz_net_build(net)) != NMZ_OK || (s = nmz__diffusion_layout(net, &ly)) != NMZ_OK) return s;
    net->diff = *d;
    net->diffusion = 1;
    return NMZ_OK;
}

/* ------------------------------------------------------- the data's rows */

typedef struct diff_rows {
    nmz_diffusion d;
    layout ly;
    double *ab;
    uint64_t seed, drawn, stream; /* stream: training's draws, the part of a run the data is (nmz__dataset_set_part) */
} diff_rows;

static void rows_free(diff_rows *r) {
    if (r) free(r->ab);
    free(r);
}

nmz_status nmz__diffusion_attach(nmz_dataset *ds, const nmz_net *net, uint64_t seed) {
    diff_rows *r;
    nmz_status s;
    if (!nmz_net_diffusion(net, NULL)) return nmz__fail(NMZ_ERR_ARG, "the model is not a diffusion model");
    if (!(r = calloc(1, sizeof *r)) || !(r->ab = malloc((size_t)net->diff.timesteps * sizeof *r->ab))) {
        rows_free(r);
        return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    }
    if ((s = nmz__diffusion_layout(net, &r->ly)) != NMZ_OK) {
        rows_free(r);
        return s;
    }
    r->d = net->diff;
    alpha_bars(&r->d, r->ab);
    r->seed = seed;
    r->stream = 0;
    rows_free(ds->diffusion);
    ds->diffusion = r;
    return NMZ_OK;
}

nmz_status nmz__diffusion_copy(nmz_dataset *dst, const nmz_dataset *src) {
    const diff_rows *a = src->diffusion;
    diff_rows *r;
    if (!a) return NMZ_OK;
    if (!(r = malloc(sizeof *r)) || !(*r = *a, r->ab = malloc((size_t)a->d.timesteps * sizeof *r->ab))) {
        free(r);
        return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    }
    memcpy(r->ab, a->ab, (size_t)a->d.timesteps * sizeof *r->ab);
    r->drawn = 0;
    dst->diffusion = r;
    return NMZ_OK;
}

void nmz__diffusion_set_part(const nmz_dataset *ds, int part) {
    if (ds->diffusion) ((diff_rows *)ds->diffusion)->stream = NMZ__PART_STREAM(part);
}

void nmz__diffusion_free(nmz_dataset *ds) {
    rows_free(ds->diffusion);
    ds->diffusion = NULL;
}

/* two standard normal numbers (Box-Muller) */
static void normals(nmz_rng *r, double *a, double *b) {
    double u1 = ((double)nmz_rng_u32(r) + 1.0) / 4294967296.0, u2 = (double)nmz_rng_u32(r) / 4294967296.0;
    double m = sqrt(-2.0 * log(u1));
    *a = m * cos(6.283185307179586 * u2);
    *b = m * sin(6.283185307179586 * u2);
}

/* x_t = √ᾱ·(2·x0 − 1) + √(1 − ᾱ)·ε into x's image, ε into eps (both n values) */
static void noisy(nmz_rng *r, double ab, const float *x0, float *xt, float *eps, int64_t n) {
    const double a = sqrt(ab), b = sqrt(1.0 - ab);
    int64_t e;
    for (e = 0; e < n; e += 2) { /* (x0 and eps may be one buffer: each value read before it is written) */
        double g0, g1, v;
        normals(r, &g0, &g1);
        v = x0[e];
        xt[e] = (float)(a * (2.0 * v - 1.0) + b * g0);
        eps[e] = (float)g0;
        if (e + 1 < n) {
            v = x0[e + 1];
            xt[e + 1] = (float)(a * (2.0 * v - 1.0) + b * g1);
            eps[e + 1] = (float)g1;
        }
    }
}

/* rows x[0..n) (their clean inputs) and y (their images) become x_t with t, and ε; row i is sample idx[first + i]
 * (or first + i). Training: the (drawn + i)-th draw of the data's generator in its stream (the part of the run the data
 * is), whichever thread makes it, the text
 * dropped for a text_drop share; evaluation: the sample's own draw, the same every time */
nmz_status nmz__diffusion_rows(const nmz_dataset *ds, const int64_t *idx, int64_t first, int64_t n, float *x, float *y,
                               int train) {
    diff_rows *dr = ds->diffusion;
    const size_t ni = (size_t)ds->n_inputs, no = (size_t)ds->n_outputs;
    const layout *ly = &dr->ly;
    const uint64_t base = dr->drawn;
    int64_t i;
    if (no != (size_t)ly->npx) return nmz__fail(NMZ_ERR_SHAPE, "a diffusion model's data has the image as its targets");
    if (train) dr->drawn += (uint64_t)n;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nmz_threads()) if ((double)n * (double)ni > 1e5)
#endif
    for (i = 0; i < n; i++) {
        float *xr = x + (size_t)i * ni, *yr = y + (size_t)i * no;
        nmz_rng r;
        int64_t k;
        int t;
        nmz_rng_seed(&r, dr->seed,
                     train ? dr->stream + base + (uint64_t)i : EVAL_STREAM + (uint64_t)(idx ? idx[first + i] : first + i));
        t = (int)(nmz_rng_u32(&r) % (uint32_t)dr->d.timesteps);
        if (train && nmz_rng_uniform(&r) < dr->d.text_drop)
            for (k = 0; k < ly->text_len; k++) xr[ly->text_at + k] = (float)ly->end;
        noisy(&r, dr->ab[t], yr, xr + ly->img_at, yr, ly->npx);
        nmz_timestep_embedding(t, NMZ_TIMESTEP_FEATURES, xr + ly->t_at);
    }
    return NMZ_OK;
}

/* ---------------------------------------------------------------- sampling */

/* the text's row part: its end, its ids, its end, the ends to the model's text length (empty: ends alone) */
static nmz_status text_ids(const nmz_net *net, const layout *ly, const char *text, float *out) {
    int *ids = NULL;
    int64_t n = 0, k;
    uint32_t bad = 0;
    nmz_status s = NMZ_OK;
    for (k = 0; k < ly->text_len; k++) out[k] = (float)ly->end;
    if (!text || !*text) return NMZ_OK;
    if ((s = nmz_net_encode(net, text, strlen(text), &ids, &n, &bad)) != NMZ_OK) return s;
    if (n + 2 > ly->text_len)
        s = nmz__fail(NMZ_ERR_ARG,
                      "the text is %" PRId64 " %s with its start and end, longer than the model's text length of "
                      "%" PRId64, n + 2, net->bpe ? "tokens" : "characters", ly->text_len);
    for (k = 0; s == NMZ_OK && k < n; k++) out[1 + k] = (float)ids[k];
    free(ids);
    return s;
}

enum { DIFFUSE_CHUNK = 16 }; /* the images of one pass (twice the rows with guidance) */

nmz_status nmz_net_diffuse(nmz_net *net, const char *text, int64_t count, const nmz_diffuse_opts *opts, float *out) {
    nmz_diffuse_opts o = opts ? *opts : nmz_diffuse_defaults();
    nmz_tensor xb = NMZ_TENSOR_EMPTY;
    const nmz_tensor *y;
    layout ly;
    double *ab = NULL;
    float *x = NULL, *cond = NULL;
    int guided, step, carry = net ? net->carry : 0;
    int64_t n, c0, W, i, k, shape[2];
    size_t e;
    nmz_status s;
    if (!net || !out || count < 1) return nmz__fail(NMZ_ERR_ARG, "nmz_net_diffuse: a net, at least one image and room for them");
    if (!nmz_net_diffusion(net, NULL)) return nmz__fail(NMZ_ERR_STATE, "the model is not a diffusion model");
    if ((s = nmz_net_build(net)) != NMZ_OK || (s = nmz__diffusion_layout(net, &ly)) != NMZ_OK) return s;
    if (o.steps < 1 || o.steps > net->diff.timesteps)
        return nmz__fail(NMZ_ERR_ARG, "steps: 1 to the model's %d timesteps, got %d", net->diff.timesteps, o.steps);
    if (!(o.guidance >= 0.0 && isfinite(o.guidance))) /* (no top: 2.3.0; 100 before) */
        return nmz__fail(NMZ_ERR_ARG, "guidance: 0 or more (1: none), got %g", o.guidance);
    guided = o.guidance != 1.0;
    W = ly.text_len + ly.npx + NMZ_TIMESTEP_FEATURES;
    n = count < DIFFUSE_CHUNK ? count : DIFFUSE_CHUNK;
    if (!(ab = malloc((size_t)net->diff.timesteps * sizeof *ab)) || !(x = malloc((size_t)(n * ly.npx) * sizeof *x)) ||
        !(cond = malloc((size_t)ly.text_len * sizeof *cond))) {
        s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        goto done;
    }
    alpha_bars(&net->diff, ab);
    if ((s = text_ids(net, &ly, text, cond)) != NMZ_OK) goto done;
    nmz__net_backend(net);
    net->carry = 0;
    nmz_net_reset_state(net);
    for (c0 = 0; c0 < count; c0 += n) { /* DIFFUSE_CHUNK images at a time: a pass's memory stays that of a few rows */
        if (n > count - c0) n = count - c0;
        shape[0] = n * (guided ? 2 : 1);
        shape[1] = W;
        if ((s = nmz_tensor_reshape(&xb, 2, shape)) != NMZ_OK) goto done;
        for (i = 0; i < n; i++) { /* image c0+i's starting noise, from (seed, c0+i) */
            nmz_rng r;
            nmz_rng_seed(&r, o.seed, (uint64_t)(c0 + i));
            for (e = 0; e < (size_t)ly.npx; e += 2) {
                double g0, g1;
                normals(&r, &g0, &g1);
                x[(size_t)(i * ly.npx) + e] = (float)g0;
                if (e + 1 < (size_t)ly.npx) x[(size_t)(i * ly.npx) + e + 1] = (float)g1;
            }
        }
        for (step = o.steps - 1; step >= 0; step--) {
            const int t = (int)((long long)step * net->diff.timesteps / o.steps);
            const double a = ab[t], a_prev = step ? ab[(int)((long long)(step - 1) * net->diff.timesteps / o.steps)] : 1.0;
            float *px = nmz__hw(&xb);
            const float *pe;
            for (k = 0; k < shape[0]; k++) { /* the text (or the empty one: the second half), the image so far, t */
                float *row = px + k * W;
                if (k < n) memcpy(row + ly.text_at, cond, (size_t)ly.text_len * sizeof *row);
                else
                    for (i = 0; i < ly.text_len; i++) row[ly.text_at + i] = (float)ly.end;
                memcpy(row + ly.img_at, x + (k % n) * ly.npx, (size_t)ly.npx * sizeof *row);
                nmz_timestep_embedding(t, NMZ_TIMESTEP_FEATURES, row + ly.t_at);
            }
            if ((s = nmz__net_forward(net, &xb, 0, &y)) != NMZ_OK) goto done;
            pe = nmz__hr(y);
            for (k = 0; k < n; k++) {
                float *xi = x + k * ly.npx, *oi = out + (c0 + k) * ly.npx;
                const float *ec = pe + k * ly.npx, *eu = guided ? pe + (n + k) * ly.npx : ec;
                for (e = 0; e < (size_t)ly.npx; e++) {
                    double eps = eu[e] + o.guidance * ((double)ec[e] - eu[e]);
                    double x0 = (xi[e] - sqrt(1.0 - a) * eps) / sqrt(a);
                    x0 = x0 < -1.0 ? -1.0 : x0 > 1.0 ? 1.0 : x0;
                    xi[e] = (float)(sqrt(a_prev) * x0 + sqrt(1.0 - a_prev) * eps);
                    if (!step) oi[e] = (float)((x0 + 1.0) / 2.0);
                }
            }
        }
    }
done:
    net->carry = carry;
    nmz_net_reset_state(net);
    nmz_tensor_free(&xb);
    free(ab);
    free(x);
    free(cond);
    return s;
}
