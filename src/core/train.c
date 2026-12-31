/* train.c — mini-batch training loop and evaluation.
 *
 * One epoch = shuffle (optional) → for each mini-batch: forward, backward
 * (all gradients), clip (optional), update → loss over the WHOLE training
 * split (and the validation split, if any). Training stops when the training
 * loss <= target_loss (converged) or after max_epochs.
 *
 * Sequence datasets (time_steps > 0) store token ids; targets are expanded
 * to one-hot rows only for the batch being processed. With carry_state the
 * batches are cut into B parallel streams so that row r of batch k+1 is the
 * text right after row r of batch k, and recurrent layers keep their hidden
 * state between batches (truncated BPTT).
 *
 * On a device backend the data set is copied to the device once per run
 * (`resident`) and every batch is gathered there, so nothing but the
 * shuffled order crosses to the device during an epoch, and only the
 * batch loss and the epoch's metrics come back. If it does not fit, the
 * batches are gathered on the host and copied one by one. A lazy dataset's
 * windows are cut on the device from its series, copied once
 * with each window's scale, when the backend has the op. On a device with
 * graphs, a training step, an evaluation's chunks and a prediction's chunks
 * run as recorded graphs (see "graphs of a step" and "graphs of a pass"). */
#include "internal.h"

#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

nmz_status nmz__train_opts_validate(const nmz_train_opts *o) {
    if (o->max_epochs < 1) return nmz__fail(NMZ_ERR_ARG, "epochs must be >= 1");
    if (o->batch_size < 1) return nmz__fail(NMZ_ERR_ARG, "batch size must be >= 1");
    if (!(o->learning_rate > 0.0f) || !isfinite(o->learning_rate))
        return nmz__fail(NMZ_ERR_ARG, "learning rate must be > 0");
    if (!(o->momentum >= 0.0f && o->momentum < 1.0f))
        return nmz__fail(NMZ_ERR_ARG, "momentum must be in [0, 1)");
    if (!(o->target_loss >= 0.0) || !isfinite(o->target_loss))
        return nmz__fail(NMZ_ERR_ARG, "target loss must be >= 0");
    if ((int)o->optimizer < 0 || o->optimizer >= NMZ_OPT_COUNT) return nmz__fail(NMZ_ERR_ARG, "invalid optimizer");
    if (!(o->beta1 >= 0.0f && o->beta1 < 1.0f && o->beta2 >= 0.0f && o->beta2 < 1.0f))
        return nmz__fail(NMZ_ERR_ARG, "Adam betas must be in [0, 1)");
    if (!(o->epsilon > 0.0f) || !isfinite(o->epsilon)) return nmz__fail(NMZ_ERR_ARG, "epsilon must be > 0");
    if ((int)o->schedule < 0 || o->schedule >= NMZ_SCHED_COUNT) return nmz__fail(NMZ_ERR_ARG, "invalid schedule");
    if (o->schedule == NMZ_SCHED_STEP && (o->step_size < 1 || !(o->gamma > 0.0f && o->gamma <= 1.0f)))
        return nmz__fail(NMZ_ERR_ARG, "step schedule needs step size >= 1 and 0 < gamma <= 1");
    if (!(o->min_lr_fraction >= 0.0f && o->min_lr_fraction <= 1.0f) ||
        !(o->warmup_fraction >= 0.0f && o->warmup_fraction <= 1.0f))
        return nmz__fail(NMZ_ERR_ARG, "the end rate and the warm-up as fractions of the run are in [0, 1]");
    if ((o->schedule == NMZ_SCHED_COSINE || o->schedule == NMZ_SCHED_WARMUP_COSINE) && !(o->min_lr_fraction > 0.0f) &&
        !(o->min_lr >= 0.0f && o->min_lr <= o->learning_rate))
        return nmz__fail(NMZ_ERR_ARG, "cosine schedule needs 0 <= min lr <= lr");
    if (o->warmup_steps < 0) return nmz__fail(NMZ_ERR_ARG, "warm-up steps must be >= 0");
    if (!(o->weight_decay >= 0.0f && o->weight_decay < 10.0f))
        return nmz__fail(NMZ_ERR_ARG, "weight decay must be in [0, 10)");
    if (!(o->val_fraction >= 0.0f && o->val_fraction < 1.0f))
        return nmz__fail(NMZ_ERR_ARG, "validation fraction must be in [0, 1)");
    if (!(o->clip_norm >= 0.0f) || !isfinite(o->clip_norm)) return nmz__fail(NMZ_ERR_ARG, "clip norm must be >= 0");
    if (o->seq_len < 0) return nmz__fail(NMZ_ERR_ARG, "sequence length must be >= 0");
    if (o->patience < 0) return nmz__fail(NMZ_ERR_ARG, "patience must be >= 0");
    if (o->accumulate < 0) return nmz__fail(NMZ_ERR_ARG, "accumulate must be >= 0");
    if (!(o->schedule_from >= 0.0f && o->schedule_from < 1.0f && o->schedule_span >= 0.0f &&
          o->schedule_span <= 1.0f && o->schedule_from + o->schedule_span <= 1.0f + 1e-6f))
        return nmz__fail(NMZ_ERR_ARG, "a run's share of a schedule is within [0, 1]");
    if (o->resume_epoch < 0 || o->resume_epoch > o->max_epochs || o->resume_batch < 0)
        return nmz__fail(NMZ_ERR_ARG, "a run resumes in one of its epochs, after its batches done (>= 0)");
    if (o->schedule == NMZ_SCHED_STEPS) {
        int64_t i;
        if (o->n_lr_steps < 1 || !o->lr_steps || !o->lr_step_epochs) /* (any number: 2.3.0; 1..16 before) */
            return nmz__fail(NMZ_ERR_ARG, "the steps schedule needs at least one step (--lr-steps)");
        for (i = 0; i < o->n_lr_steps; i++)
            if (!(o->lr_steps[i] > 0.0f) || !isfinite(o->lr_steps[i]) || o->lr_step_epochs[i] < 0)
                return nmz__fail(NMZ_ERR_ARG,
                                 "step %" PRId64 " of the steps schedule: the rate must be > 0 and the epochs >= 0", i + 1);
    }
    return NMZ_OK;
}

static int64_t steps_of(const nmz_dataset *ds) { return ds->time_steps > 0 ? ds->time_steps : 1; }

nmz_status nmz__net_check_dataset(const nmz_net *net, const nmz_dataset *ds) {
    int64_t T;
    if (!ds || (!ds->x && !ds->lazy) || !ds->y || ds->n_samples < 1) return nmz__fail(NMZ_ERR_ARG, "dataset is empty");
    if (ds->class_names && ds->n_classes > 0 && net->n_classes > 0) { /* labels: in the model's order, never by place */
        int k; /* (data read before a later file gave the model more classes has the first of them) */
        for (k = 0; k < ds->n_classes && k < net->n_classes && !strcmp(ds->class_names[k], net->class_names[k]); k++) {}
        if (k < ds->n_classes)
            return nmz__fail(NMZ_ERR_SHAPE, "the data's class %d is '%s', the model's '%s': nmz_dataset_match_classes puts "
                             "the data's classes in the model's order", k + 1, k < ds->n_classes ? ds->class_names[k] : "-",
                             k < net->n_classes ? net->class_names[k] : "-");
    }
    T = steps_of(ds);
    if (nmz_net_is_sequence(net) != (ds->time_steps > 0))
        return nmz__fail(NMZ_ERR_SHAPE, nmz_net_is_sequence(net)
                                            ? "this is a sequence network: train it on text (sequence) data"
                                            : "sequence (text) data needs a sequence network (input shape any-length)");
    if (ds->n_inputs != nmz_net_input_size(net) * nmz__layer_in_steps(net->layers[0], T)) {
        if (net->layers[0]->ops == &nmz__join_ops)
            return nmz__fail(NMZ_ERR_SHAPE,
                             "the data's rows hold %" PRId64 " values for %" PRId64 " positions; the model "
                             "reads %" PRId64 " (its images and the text)", ds->n_inputs, T,
                             nmz__layer_in_steps(net->layers[0], T));
        return nmz__fail(NMZ_ERR_SHAPE, "dataset has %" PRId64 " input column(s) but the network expects %" PRId64,
                         ds->n_inputs / T, nmz_net_input_size(net));
    }
    if (NMZ__HOST_LOSS(net->loss)) { /* the loss reads nmz_net_target_size targets */
        if (ds->y_index)
            return nmz__fail(NMZ_ERR_SHAPE, "text (class id) data trains with cross_entropy, not %s",
                             nmz_loss_name(net->loss));
        if (ds->n_outputs != nmz_net_target_size(net))
            return nmz__fail(NMZ_ERR_SHAPE,
                             "dataset has %" PRId64 " target value(s) per row but the loss %s reads %" PRId64
                             " (the network has %" PRId64 " output(s))",
                             ds->n_outputs, nmz_loss_name(net->loss), nmz_net_target_size(net), nmz_net_output_size(net));
        return NMZ_OK;
    }
    if (ds->n_outputs != nmz_net_output_size(net))
        return nmz__fail(NMZ_ERR_SHAPE, "dataset has %" PRId64 " target value(s) per %s but the network has %" PRId64
                                        " output(s)",
                         ds->n_outputs, ds->time_steps ? "step" : "row", nmz_net_output_size(net));
    return NMZ_OK;
}

/* ids: tb holds the class ids [b, T] instead of one-hot rows */
static nmz_status batch_shapes(const nmz_net *net, const nmz_dataset *ds, int64_t b, int ids, nmz_tensor *xb,
                               nmz_tensor *tb) {
    int64_t shape[NMZ_MAX_RANK], T = steps_of(ds);
    int i;
    nmz_status s;
    const nmz_layer *last = net->layers[net->n_layers - 1];
    shape[0] = b;
    for (i = 0; i < net->in_rank; i++) /* a sequence's input positions (a join's: its images' values and the text) */
        shape[i + 1] = net->in_shape[i] == NMZ_ANY_LENGTH ? nmz__layer_in_steps(net->layers[0], T) : net->in_shape[i];
    if ((s = nmz_tensor_reshape(xb, net->in_rank + 1, shape)) != NMZ_OK) return s;
    if (ids) {
        shape[1] = T;
        return nmz_tensor_reshape(tb, 2, shape);
    }
    for (i = 0; i < last->out_rank; i++) shape[i + 1] = last->out_shape[i] == NMZ_ANY_LENGTH ? T : last->out_shape[i];
    if (NMZ__HOST_LOSS(net->loss)) shape[last->out_rank] = nmz__net_target_cols(net); /* targets per row */
    return nmz_tensor_reshape(tb, last->out_rank + 1, shape);
}

/* train: a training batch (a diffusion model's rows drawn anew, nmz__diffusion_rows), else an evaluation's */
static nmz_status gather(const nmz_dataset *ds, const int64_t *idx, int64_t start, int64_t b, nmz_tensor *xb,
                         nmz_tensor *tb, int train) {
    int64_t r, t, T = steps_of(ds);
    float *xd = nmz__hw(xb), *td;
    nmz_status s;
    if (ds->y_index) nmz_tensor_zero(tb);
    td = nmz__hu(tb);
    /* the inputs: copied, or a lazy dataset's windows cut now, the same values */
    if ((s = nmz__dataset_rows(ds, idx, start, b, xd)) != NMZ_OK) return s;
    for (r = 0; r < b; r++) {
        int64_t k = idx ? idx[start + r] : start + r;
        if (!ds->y_index) {
            memcpy(td + (size_t)r * ds->n_outputs, ds->y + (size_t)k * ds->n_outputs,
                   (size_t)ds->n_outputs * sizeof(float));
            continue;
        }
        for (t = 0; t < T; t++) { /* class id → one-hot row */
            float id = ds->y[(size_t)k * T + t];
            if (id < 0.0f && ds->masked) continue; /* not counted: a row of zeros */
            if (!(id >= 0.0f && id < (float)ds->n_outputs))
                return nmz__fail(NMZ_ERR_FORMAT, "target id %g out of range 0..%" PRId64, (double)id,
                                 ds->n_outputs - 1);
            td[((size_t)r * T + t) * ds->n_outputs + (size_t)id] = 1.0f;
        }
    }
    return ds->diffusion ? nmz__diffusion_rows(ds, idx, start, b, xd, td, train) : NMZ_OK;
}

/* the counted targets of samples idx[start ...] (or start ...) of a masked data set */
static double counted_targets(const nmz_dataset *ds, const int64_t *idx, int64_t start, int64_t b) {
    int64_t r, t, T = steps_of(ds);
    double n = 0.0;
    for (r = 0; r < b; r++) {
        const float *y = ds->y + (size_t)(idx ? idx[start + r] : start + r) * T;
        for (t = 0; t < T; t++) n += y[t] >= 0.0f;
    }
    return n;
}

/* ------------------------------------------------- data on the device */

typedef struct resident {
    const nmz_backend *be;
    float *x, *y;   /* every sample's inputs [n, n_inputs], targets [n, n_outputs] (or ids [n, T]) */
    int64_t *idx;   /* the epoch's order, n                                                  */
    nmz_tensor ids; /* target ids of a batch [b, T]                                          */
    nmz_window_src win; /* a lazy dataset (lazy = 1): x holds its series and scales, not windows */
    int lazy;
    int ident;      /* idx holds the identity order (a pass's chunk graphs read it), not an epoch's */
    int64_t n;
    size_t bx, by, bidx; /* their bytes (the thread's device memory) */
} resident;

static size_t y_width(const nmz_dataset *ds) { return ds->y_index ? (size_t)steps_of(ds) : (size_t)ds->n_outputs; }

static void resident_free(resident *r) {
    if (r->be) {
        if (r->x) nmz__dev_release(r->be, r->x, r->bx);
        if (r->y) nmz__dev_release(r->be, r->y, r->by);
        if (r->idx) nmz__dev_release(r->be, r->idx, r->bidx);
    }
    nmz_tensor_free(&r->ids);
    memset(r, 0, sizeof *r);
}

#define ALIGN8(n) (((n) + 7) & ~(size_t)7)

/* each window's scale into om (offsets, then factors), by the threads: every window's is its own, computed the
 * same whichever thread does it (nmz__wsrc_scale: the same doubles as the host's cut) */
static void window_scales(const nmz__wsrc *w, double *om) {
    int64_t k;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nmz_threads()) if (w->n_win > 1 && (double)w->n_win * w->window * w->ns > 1e5)
#endif
    for (k = 0; k < w->n_win; k++) nmz__wsrc_scale(w, w->starts[k], &om[k], &om[(size_t)w->n_win + k]);
}

nmz_status nmz_dataset_window_scales(nmz_dataset *ds) {
    nmz__wsrc *w;
    if (!ds) return nmz__fail(NMZ_ERR_ARG, "no dataset");
    w = ds->lazy;
    if (!w || w->scales || w->perm || !w->owned) return NMZ_OK; /* not lazy, done, or a view's */
    if (!(w->scales = malloc(2 * (size_t)w->n_win * sizeof *w->scales + 1)))
        return nmz__fail(NMZ_ERR_NOMEM, "out of memory for the scales of %" PRId64 " windows", w->n_win);
    window_scales(w, w->scales);
    return NMZ_OK;
}

/* A lazy dataset's windows on the device: the series columns its inputs read and each window's
 * scale (kept with the dataset by nmz_dataset_window_scales, or computed here) go into one block,
 * r->x, and window_rows cuts each batch from them, the same floats as nmz__wsrc_fill. 0 = cut them on the host
 * (no such op, NMZ_LAZY_DEVICE=0, a view of permutation importance, or it does not fit). */
static int resident_windows(const nmz_dataset *ds, resident *r) {
    const nmz_backend *be = r->be;
    const nmz__wsrc *w = ds->lazy;
    const char *e = getenv("NMZ_LAZY_DEVICE");
    size_t rows = (size_t)w->rows, nf = 0, nd = 0, at_d, at_om, at_in, at_f, at_mode, at_st, total;
    int64_t *pos = NULL, *in = NULL, j, k;
    int *mode = NULL, ok = 0;
    double *om = NULL;
    char *base;
    if (!be->window_rows || w->perm || (e && e[0] == '0') || w->n_win != ds->n_samples ||
        (size_t)w->window * (size_t)w->ni != (size_t)ds->n_inputs)
        return 0;
    pos = malloc((size_t)w->ncol * sizeof *pos + 1);
    mode = malloc((size_t)w->ni * sizeof *mode + 1);
    in = malloc((size_t)w->ni * sizeof *in + 1);
    if (!w->scales) om = malloc(2 * (size_t)w->n_win * sizeof *om + 1);
    if (!pos || !mode || !in || (!w->scales && !om)) goto done;
    for (k = 0; k < w->ncol; k++) pos[k] = -1;
    for (j = 0; j < w->ni; j++) { /* the columns the inputs read, each once: floats, then doubles */
        int64_t c = w->ic[j];
        if (pos[c] < 0) pos[c] = (int64_t)(w->cd[c] ? nd++ : nf++);
        in[j] = w->cd[c] ? -1 - pos[c] * (int64_t)rows : pos[c] * (int64_t)rows;
        mode[j] = w->in_mode[j];
    }
    if (om) window_scales(w, om); /* (else kept) */
    /* the block: doubles first, then int64, floats, ints and int64 (the starts), each part 8-byte aligned */
    at_d = 0;
    at_om = at_d + nd * rows * sizeof(double);
    at_in = at_om + 2 * (size_t)w->n_win * sizeof(double);
    at_f = at_in + (size_t)w->ni * sizeof(int64_t);
    at_mode = at_f + ALIGN8(nf * rows * sizeof(float));
    at_st = at_mode + ALIGN8((size_t)w->ni * sizeof(int));
    total = at_st + ALIGN8((size_t)w->n_win * sizeof(int64_t));
    if (!(r->x = nmz__dev_alloc(be, total))) goto done;
    r->bx = total;
    base = (char *)r->x;
    for (k = 0; k < w->ncol; k++) {
        if (pos[k] < 0) continue;
        if (w->cd[k] ? be->upload(be, (float *)(base + at_d + (size_t)pos[k] * rows * sizeof(double)), w->cd[k],
                                  rows * sizeof(double)) != NMZ_OK
                     : be->upload(be, (float *)(base + at_f + (size_t)pos[k] * rows * sizeof(float)), w->cf[k],
                                  rows * sizeof(float)) != NMZ_OK)
            goto done;
    }
    if (be->upload(be, (float *)(base + at_om), om ? om : w->scales, 2 * (size_t)w->n_win * sizeof(double)) != NMZ_OK ||
        be->upload(be, (float *)(base + at_in), in, (size_t)w->ni * sizeof(int64_t)) != NMZ_OK ||
        be->upload(be, (float *)(base + at_mode), mode, (size_t)w->ni * sizeof(int)) != NMZ_OK ||
        be->upload(be, (float *)(base + at_st), w->starts, (size_t)w->n_win * sizeof(int64_t)) != NMZ_OK ||
        be->sync(be) != NMZ_OK) /* the host's copies are freed below */
        goto done;
    r->win.window = w->window;
    r->win.inputs = w->ni;
    r->win.scaled = w->scale != NMZ_WSCALE_NONE;
    r->win.add = w->add;
    r->win.f = (const float *)(base + at_f);
    r->win.d = (const double *)(base + at_d);
    r->win.in = (const int64_t *)(base + at_in);
    r->win.mode = (const int *)(base + at_mode);
    r->win.starts = (const int64_t *)(base + at_st);
    r->win.off = (const double *)(base + at_om);
    r->win.mul = r->win.off + w->n_win;
    r->lazy = 1;
    ok = 1;
done:
    free(pos);
    free(mode);
    free(in);
    free(om);
    if (!ok && r->x) {
        nmz__dev_release(be, r->x, r->bx);
        r->x = NULL;
        r->bx = 0;
    }
    return ok;
}
#undef ALIGN8

/* class ids as the cross-entropy targets of a data set on the device: no [rows, classes]
 * one-hot batch, and a padded position's negative id masks it there. NMZ_CE_IDS=0 keeps the one-hot rows (the
 * same numbers, for comparisons; a masked set's are then gathered on the host) */
int nmz__class_ids(const nmz_net *net, const nmz_dataset *ds) {
    const char *e;
    if (!ds->y_index || !nmz__ce_ids_ok(net->be) || !nmz__net_fused_ce(net) || net->trace) return 0;
    e = getenv("NMZ_CE_IDS");
    return !(e && e[0] == '0');
}

/* Copy a data set to the device: 1 = done, 0 = keep it on the host (a host
 * backend, or it does not fit: then batches are copied one at a time). A masked set
 * (padded positions) goes there with class ids, which carry its mask; with one-hot rows each batch's
 * counted targets scale its loss, so those batches are gathered on the host, where they are known. */
/* the data set to the device for the whole run when it fits there and leaves `reserve` bytes free (what the run
 * still makes there: its activations, buffers and state); else it stays on the host, each batch gathered there */
static int resident_fits(resident *r, size_t reserve) {
    int device = 0;
    if (!reserve || nmz__memory_room(&device) >= reserve) return 1;
    resident_free(r);
    return 0;
}

static int resident_load(nmz_net *net, const nmz_dataset *ds, resident *r, size_t reserve, nmz_status *s) {
    const nmz_backend *be = net->be;
    size_t nx = (size_t)ds->n_samples * (size_t)ds->n_inputs, ny = (size_t)ds->n_samples * y_width(ds);
    memset(r, 0, sizeof *r);
    *s = NMZ_OK;
    if (be->host_memory || ds->noise || ds->diffusion) return 0; /* (noise: added on the host as the rows are read) */
    if (ds->masked && !nmz__class_ids(net, ds)) return 0;
    if (ds->lazy) { /* the windows cut on the device, or on the host and uploaded per batch */
        if (net->layers[0]->ops->flags & NMZ_LAYER_DISCRETE_INPUT) return 0; /* ids checked on the host */
        r->be = be;
        r->n = ds->n_samples;
        r->by = ny * sizeof(float);
        r->bidx = (size_t)ds->n_samples * sizeof(int64_t);
        if (!resident_windows(ds, r)) {
            resident_free(r);
            return 0;
        }
        r->y = nmz__dev_alloc(be, r->by);
        r->idx = r->y ? nmz__dev_alloc(be, r->bidx) : NULL;
        if (!r->idx || be->upload(be, r->y, ds->y, ny * sizeof(float)) != NMZ_OK) {
            resident_free(r);
            return 0;
        }
        return resident_fits(r, reserve);
    }
    /* ids are checked once here: a device kernel cannot report a bad one */
    if ((net->layers[0]->ops->flags & NMZ_LAYER_DISCRETE_INPUT) &&
        (*s = nmz__input_check_ids(net->layers[0], ds->x, (size_t)ds->n_samples, (size_t)ds->n_inputs)) != NMZ_OK)
        return 0;
    r->be = be;
    r->n = ds->n_samples;
    r->bx = nx * sizeof(float);
    r->by = ny * sizeof(float);
    r->bidx = (size_t)ds->n_samples * sizeof(int64_t);
    r->x = nmz__dev_alloc(be, r->bx);
    r->y = r->x ? nmz__dev_alloc(be, r->by) : NULL;
    r->idx = r->y ? nmz__dev_alloc(be, r->bidx) : NULL;
    if (!r->idx || be->upload(be, r->x, ds->x, nx * sizeof(float)) != NMZ_OK ||
        be->upload(be, r->y, ds->y, ny * sizeof(float)) != NMZ_OK) {
        resident_free(r); /* too big for the device: gather on the host */
        return 0;
    }
    return resident_fits(r, reserve);
}

/* the epoch's order to the device */
static nmz_status resident_order(resident *r, const int64_t *perm, int64_t n) {
    nmz_status s;
    r->ident = 0;
    s = r->be->upload(r->be, r->idx, perm, (size_t)n * sizeof *perm);
    if (s == NMZ_OK) s = r->be->sync(r->be); /* (the caller's perm may change after this) */
    return s;
}

/* the identity order 0 … n − 1 in r->idx, made here when there is none: where the chunk graphs of a pass read
 * their rows. NMZ_OK, or anything else: no chunk graphs (the pass runs op by op) */
static nmz_status resident_identity(resident *r) {
    int64_t *f, i;
    nmz_status s;
    if (r->ident) return NMZ_OK;
    if (!r->idx) {
        if (!(r->idx = nmz__dev_alloc(r->be, (size_t)r->n * sizeof *r->idx))) return NMZ_ERR_NOMEM;
        r->bidx = (size_t)r->n * sizeof *r->idx;
    }
    if (!(f = malloc((size_t)r->n * sizeof *f + 1))) return NMZ_ERR_NOMEM;
    for (i = 0; i < r->n; i++) f[i] = i;
    s = r->be->upload(r->be, r->idx, f, (size_t)r->n * sizeof *f);
    if (s == NMZ_OK) s = r->be->sync(r->be); /* f is freed below */
    free(f);
    if (s == NMZ_OK) r->ident = 1;
    return s;
}

/* the indices of rows start … start + rows − 1 of the order into t (positions), where a recorded gather reads them:
 * *pidx (the same place every time t keeps its size) */
static nmz_status rows_copy(const nmz_backend *be, const resident *rd, nmz_tensor *t, int64_t start, int64_t rows,
                            int64_t **pidx) {
    float *p;
    nmz_status s;
    *pidx = NULL;
    if ((s = nmz__pos_reshape(t, 1, &rows)) != NMZ_OK) return s;
    if (!(p = nmz__w(be, t))) return nmz__op_failed();
    *pidx = NMZ__POS(p);
    return be->copy(be, 1, 2 * (size_t)rows, (const float *)(const void *)(rd->idx + start), 2 * (size_t)rows, p,
                    2 * (size_t)rows); /* (the indices' bytes, as they are) */
}

/* samples idx[start …] (in order) or start … (perm = 0) into xb, tb; idx (not NULL): the b indices to
 * read, wherever they are (a recorded step reads them from one place) */
static nmz_status resident_gather_idx(const nmz_dataset *ds, resident *r, const int64_t *idx, int ordered,
                                      int64_t start, int64_t b, int ids, nmz_tensor *xb, nmz_tensor *tb) {
    const nmz_backend *be = r->be;
    float *px = nmz__w(be, xb), *pt = nmz__w(be, tb), *py;
    size_t yw = y_width(ds);
    nmz_status s;
    if (!px || !pt) return nmz__op_failed();
    if (ds->y_index && !ids) { /* the ids, then their one-hot rows into tb */
        int64_t shape[2];
        shape[0] = b;
        shape[1] = (int64_t)yw;
        if ((s = nmz_tensor_reshape(&r->ids, 2, shape)) != NMZ_OK) return s;
        if (!(py = nmz__w(be, &r->ids))) return nmz__op_failed();
    } else {
        py = pt;
    }
    if (ordered) {
        if (!idx) idx = r->idx + start;
        if ((s = r->lazy ? be->window_rows(be, &r->win, b, idx, 0, px)
                         : be->gather_rows(be, b, (size_t)ds->n_inputs, idx, r->x, px)) != NMZ_OK ||
            (s = be->gather_rows(be, b, yw, idx, r->y, py)) != NMZ_OK)
            return s;
    } else if (r->lazy) { /* windows start ... start + b - 1, cut on the device */
        if ((s = be->window_rows(be, &r->win, b, NULL, start, px)) != NMZ_OK ||
            (s = be->copy(be, 1, (size_t)b * yw, r->y + (size_t)start * yw, (size_t)b * yw, py, (size_t)b * yw)) != NMZ_OK)
            return s;
    } else {
        const size_t ni = (size_t)ds->n_inputs;
        if ((s = be->copy(be, 1, (size_t)b * ni, r->x + (size_t)start * ni, (size_t)b * ni, px, (size_t)b * ni)) !=
                NMZ_OK ||
            (s = be->copy(be, 1, (size_t)b * yw, r->y + (size_t)start * yw, (size_t)b * yw, py, (size_t)b * yw)) != NMZ_OK)
            return s;
    }
    return ds->y_index && !ids ? be->onehot(be, (size_t)b * yw, ds->n_outputs, py, pt) : NMZ_OK;
}

static nmz_status resident_gather(const nmz_dataset *ds, resident *r, int ordered, int64_t start, int64_t b, int ids,
                                  nmz_tensor *xb, nmz_tensor *tb) {
    return resident_gather_idx(ds, r, NULL, ordered, start, b, ids, xb, tb);
}

/* class ids as the targets of a data set on the device (see nmz__class_ids) */
static int ids_targets(const nmz_net *net, const nmz_dataset *ds, const resident *r) {
    return r && r->x && nmz__class_ids(net, ds);
}

static int64_t argmax(const float *v, int64_t n) {
    int64_t i, best = 0;
    for (i = 1; i < n; i++)
        if (v[i] > v[best]) best = i;
    return best;
}

/* 1 = argmax (softmax / class ids), 2 = threshold 0.5 (binary targets), 0 = n/a */
static int accuracy_mode(const nmz_net *net, const nmz_dataset *ds) {
    size_t i, n;
    if (ds->y_index) return ds->n_outputs > 1 ? 1 : 0;
    if (nmz__net_fused_ce_possible(net) && ds->n_outputs > 1) return 1;
    n = (size_t)ds->n_samples * (size_t)ds->n_outputs;
    for (i = 0; i < n; i++)
        if (ds->y[i] != 0.0f && ds->y[i] != 1.0f) return 0;
    return 2;
}

/* ------------------------------------------- graphs of a pass
 *
 * A pass over a data set on the device (the loss and accuracy after an epoch,
 * an evaluation, a prediction) is chunks of one size, each a gather, a
 * forward pass and what is kept of it: the loss and the count of right
 * answers queued for the host, or the outputs copied into a block. Launched
 * op by op, a small net's chunk costs the host more than the device needs.
 * So, as for a training step, the first full chunk of a pass runs as usual
 * (it sizes every buffer); the next run of full chunks (EVAL_GRAPH of an
 * evaluation, a block of a prediction) is recorded as one graph whose gathers
 * read their rows from one block of indices; and the graph runs for every
 * later run of as many full chunks, the block filled beforehand from the
 * identity order (r->idx). An evaluation's losses and counts stay on the
 * device (keep), every chunk's in order, and come to the host once, at the
 * end, where they are summed as before: no run waits for the one before. The
 * rest runs op by op. The ops and their arguments are the recorded ones, so
 * the numbers are the same bit for bit. Not where a layer computes on the
 * host; the backend discards a recording that used the host after all, and
 * the pass goes on op by op. */
enum { EVAL_GRAPH = NMZ__EVAL_GRAPH };
typedef struct chunk_graph {
    void *g;        /* the recorded chunks                                   */
    nmz_tensor idx; /* their rows' indices, where the recorded gathers read them (positions: nmz__pos_reshape) */
    int on;         /* 0: op by op                                           */
} chunk_graph;

static int chunk_graphs_ok(const nmz_net *net, const resident *rd) {
    const nmz_backend *be = net->be;
    int i;
    if (!nmz_cuda_graphs_get() || !rd || !rd->x || !be || be->host_memory || !be->graph_begin || !be->graph_end ||
        !be->graph_run || !be->graph_free)
        return 0;
    for (i = 0; i < net->n_layers; i++)
        if (!(net->layers[i]->ops->flags & NMZ_LAYER_BACKEND)) return 0;
    return 1;
}

static void chunk_graph_free(const nmz_backend *be, chunk_graph *cg) {
    if (cg->g && be && be->graph_free) be->graph_free(be, cg->g);
    cg->g = NULL;
    nmz_tensor_free(&cg->idx);
}

/* the indices of rows start … start + rows − 1 into the graph's block */
static nmz_status chunk_rows(const nmz_backend *be, const resident *rd, chunk_graph *cg, int64_t start, int64_t rows,
                             int64_t **pidx) {
    return rows_copy(be, rd, &cg->idx, start, rows, pidx);
}

/* one chunk of an evaluation on the device (rows start …, b of them; idx: their indices there, or NULL: in order):
 * its count of right answers and its loss queued for q[1], q[0], or kept on the device (kp) */
static nmz_status eval_chunk(nmz_net *net, const nmz_dataset *ds, resident *rd, const int64_t *idx, int64_t start,
                             int64_t b, int ids, int mode, int kp, nmz_tensor *xb, nmz_tensor *tb, double *q) {
    const nmz_backend *be = rd->be;
    const nmz_tensor *z = nmz__net_fused_ce(net) ? &net->acts[net->n_layers - 1] : NULL, *y;
    const float *py, *pt;
    int64_t T = steps_of(ds);
    nmz_status s;
    if ((s = idx ? resident_gather_idx(ds, rd, idx, 1, start, b, ids, xb, tb) : resident_gather(ds, rd, 0, start, b, ids, xb, tb)) !=
            NMZ_OK ||
        (s = nmz__net_forward(net, xb, 0, &y)) != NMZ_OK)
        return s;
    py = nmz__r(be, y);
    pt = nmz__r(be, tb);
    if (!py || !pt) return nmz__op_failed();
    if (mode && ((s = ids ? be->ce_ids_correct(be, (size_t)(b * T), ds->n_outputs, py, pt, &q[1])
                          : be->count_correct(be, mode, (size_t)(b * T), ds->n_outputs, py, pt, &q[1])) != NMZ_OK ||
                 (kp && (s = be->keep(be, &q[1])) != NMZ_OK)))
        return s;
    if ((s = ids ? nmz__ce_ids_value_queued(be, y, tb, z, &q[0]) : nmz__loss_value_queued(be, net->loss, y, tb, z, &q[0])) !=
            NMZ_OK ||
        (kp && (s = be->keep(be, &q[0])) != NMZ_OK))
        return s;
    return NMZ_OK;
}

/* chunks c … c + EVAL_GRAPH − 1 of an evaluation (rows start …, `chunk` each) as the graph, recorded first when
 * there is none; their results kept on the device. NMZ_ERR_UNSUPPORTED: the recording failed and nothing ran (the
 * caller goes on op by op) */
static nmz_status eval_graph(nmz_net *net, const nmz_dataset *ds, resident *rd, chunk_graph *cg, int64_t c,
                             int64_t start, int64_t chunk, int ids, int mode, nmz_tensor *xb, nmz_tensor *tb,
                             double *q) {
    const nmz_backend *be = net->be;
    int64_t *pidx = NULL;
    nmz_status s;
    int j;
    if ((s = chunk_rows(be, rd, cg, start, EVAL_GRAPH * chunk, &pidx)) != NMZ_OK) return s;
    if (!cg->g) {
        nmz_status r = NMZ_OK;
        if (be->graph_begin(be) != NMZ_OK) return NMZ_ERR_UNSUPPORTED;
        for (j = 0; j < EVAL_GRAPH && r == NMZ_OK; j++)
            r = eval_chunk(net, ds, rd, pidx + (size_t)j * (size_t)chunk, start + j * chunk, chunk, ids, mode, 1, xb,
                           tb, &q[2 * (c + j)]);
        if (be->graph_end(be, &cg->g) != NMZ_OK || r != NMZ_OK) {
            if (cg->g) be->graph_free(be, cg->g);
            cg->g = NULL;
            return NMZ_ERR_UNSUPPORTED;
        }
    }
    return be->graph_run(be, cg->g, NULL, 0);
}

/* loss/accuracy over samples [first, first+count). Stateless (every sample
 * from a zero state) unless `carry`: then the samples are read in order as
 * one stream, one at a time, with the recurrent state carried — the way a
 * model trained with carry_state is meant to run. `rd` (may be NULL): the
 * data set on the device. */
/* a training run's measuring passes (nmz_train_opts.on_phase): a pass starts (done 0 of total), its samples
 * measured so far (the current range's done, past the earlier ranges'), a range ends. 1 = the callback asked to
 * stop: the pass ends, the run with it */
static int phase_note(nmz_net *net, int64_t done) {
    nmz__phase *ph = net->phase;
    if (!ph || ph->stop) return ph ? ph->stop : 0;
    ph->info.done = ph->base + done;
    if (ph->fn(&ph->info, ph->user)) ph->stop = 1;
    return ph->stop;
}

static int phase_begin(nmz_net *net, int epoch, nmz_train_phase phase, int64_t total) {
    nmz__phase *ph = net->phase;
    if (!ph) return 0;
    ph->info.epoch = epoch;
    ph->info.phase = phase;
    ph->info.total = total;
    ph->base = 0;
    return phase_note(net, 0);
}

static void phase_range_done(nmz_net *net, int64_t count) {
    if (net->phase) net->phase->base += count;
}

static int phase_end(nmz_net *net) {
    return net->phase ? phase_note(net, net->phase->info.total - net->phase->base) : 0;
}

/* rows > 0: at most that many samples a pass (nmz_net_evaluate_batch); 0: as the backend suits */
/* the PSNR (dB) of values 0..1 from their summed squared error over n values */
static double psnr_of(double se, double n) { return n > 0 ? (se > 0 ? 10.0 * log10(n / se) : INFINITY) : NAN; }

/* an image output's squared errors of the chunk: its outputs clipped to 0..1 (*se), and the inputs (*in_se) when
 * they are as many as the targets */
static void image_errors(const nmz_tensor *x, const nmz_tensor *y, const nmz_tensor *t, double *se, double *in_se) {
    const float *py = nmz__hr(y), *pt = nmz__hr(t), *px = nmz__hr(x);
    size_t i, n = (size_t)t->size;
    double a = 0.0, b = 0.0;
    for (i = 0; i < n; i++) {
        double v = py[i] < 0.0f ? 0.0 : py[i] > 1.0f ? 1.0 : py[i], e = v - pt[i];
        a += e * e;
    }
    if ((size_t)x->size == n)
        for (i = 0; i < n; i++) b += ((double)px[i] - pt[i]) * ((double)px[i] - pt[i]);
    *se += a;
    *in_se += b;
}

/* psnr (may be NULL): an image output's PSNR of its outputs, then of its inputs (NaN when they differ in size).
 * h_sum, h_right, h_per: room for a value per loss head, zeroed (evaluate_range_ex's) */
static nmz_status evaluate_range_in(nmz_net *net, const nmz_dataset *ds, resident *rd, int64_t first, int64_t count,
                                    int carry, int64_t rows, double *loss, double *accuracy, double *head_loss,
                                    double *head_acc, double *psnr, double *h_sum, int64_t *h_right, double *h_per) {
    nmz_tensor xb = NMZ_TENSOR_EMPTY, tb = NMZ_TENSOR_EMPTY;
    nmz_trace_fn saved_fn = net->trace;
    int saved_carry = net->carry;
    nmz_status s = NMZ_OK;
    double total = 0.0, *q = NULL; /* device: each chunk's loss and count, read at the end */
    double counted = 0.0;          /* a masked data set: the counted targets */
    int64_t correct = 0;
    double se = 0.0, in_se = 0.0; /* an image output's squared errors */
    int host = NMZ__HOST_LOSS(net->loss), image = nmz_net_image_output(net, NULL, NULL, NULL) && !net->diffusion;
    int mode = accuracy_mode(net, ds), ids, kp = 0;
    int64_t start, T = steps_of(ds), c = 0;
    int64_t chunk = carry ? 1 : ds->time_steps > 0 ? 64 : 256;
    chunk_graph cg;
    /* on a device no larger than the training batch, whose activations fit (the
     * CPU keeps the reference chunks: they decide the order the losses are summed in) */
    if ((rd && rd->x) || net->be == &nmz__cpu_fast_backend) { /* the fast CPU kernels too: the
                                                                    training batch's buffers serve, none 8× larger */
        /* this run's, or the stored one */
        int64_t bsz = net->train_batch > 0 ? net->train_batch : net->train.batch_size;
        if (bsz > 0 && chunk > bsz) chunk = bsz;
    }
    if (rows > 0 && !carry) chunk = rows; /* the caller's: a pass's memory grows with it */
    else if (!carry) chunk = nmz_net_fitting_rows(net, count > 0 && count < chunk ? count : chunk, T); /* else as many as fit */
    memset(&cg, 0, sizeof cg);
    if (rd && rd->x && !host && !(q = calloc((size_t)(count / chunk + 2) * 2, sizeof *q)))
        return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    /* on the device the chunks' results kept there, in order, and read once (then: the chunk graphs) */
    if (q && rd->be->keep_begin && rd->be->keep && rd->be->keep_end &&
        rd->be->keep_begin(rd->be, (size_t)(count / chunk + 2) * 2) == NMZ_OK)
        kp = 1;
    cg.on = kp && !carry && count / chunk > EVAL_GRAPH && chunk_graphs_ok(net, rd) && resident_identity(rd) == NMZ_OK;
    net->trace = NULL; /* evaluation is not part of the traced math */
    net->carry = carry != 0;
    nmz_net_reset_state(net);
    ids = ids_targets(net, ds, rd);
    for (start = first; start < first + count; start += chunk) {
        int64_t b = first + count - start < chunk ? first + count - start : chunk, r, k;
        const nmz_tensor *y;
        double L, right = 0.0;
        if (phase_note(net, start - first)) break; /* asked to stop: the pass ends here (its sums are not used) */
        if ((s = batch_shapes(net, ds, b, ids, &xb, &tb)) != NMZ_OK) break;
        if (host) { /* the losses computed on the host (loss_heads.c), on any backend */
            const float *py, *pt;
            int h;
            if ((s = rd && rd->x ? resident_gather(ds, rd, 0, start, b, 0, &xb, &tb) : gather(ds, NULL, start, b, &xb, &tb, 0)) !=
                NMZ_OK)
                break;
            if ((s = nmz__net_forward(net, &xb, 0, &y)) != NMZ_OK) break;
            py = nmz__hr(y);
            pt = nmz__hr(&tb);
            if ((s = nmz__heads_loss(net, (size_t)nmz_tensor_rows(y), py, pt, &L, h_per, NULL)) != NMZ_OK) break;
            total += L * (double)b;
            for (h = 0; h < net->n_heads; h++) h_sum[h] += h_per[h] * (double)b;
            nmz__heads_correct(net, (size_t)nmz_tensor_rows(y), py, pt, h_right);
            if (image) image_errors(&xb, y, &tb, &se, &in_se);
            continue;
        }
        if (rd && rd->x) { /* nothing waits for the device until the end (or a full result queue) */
            (void)right;
            if (cg.on && c >= 1 && first + count - start >= EVAL_GRAPH * chunk) { /* the next chunks as the graph */
                s = eval_graph(net, ds, rd, &cg, c, start, chunk, ids, mode, &xb, &tb, q);
                if (s == NMZ_OK) {
                    c += EVAL_GRAPH;
                    start += (EVAL_GRAPH - 1) * chunk; /* (the loop adds the last chunk) */
                    continue;
                }
                if (s != NMZ_ERR_UNSUPPORTED) break;
                cg.on = 0; /* op by op from here */
                s = NMZ_OK;
            }
            if ((s = eval_chunk(net, ds, rd, NULL, start, b, ids, mode, kp, &xb, &tb, &q[2 * c])) != NMZ_OK) break;
            c++;
            continue;
        }
        if ((s = gather(ds, NULL, start, b, &xb, &tb, 0)) != NMZ_OK) break;
        if ((s = nmz__net_forward(net, &xb, 0, &y)) != NMZ_OK) break;
        if ((s = nmz_net_compute_loss(net, &tb, &L)) != NMZ_OK) break;
        if (ds->masked) { /* the loss is a mean over all rows, a row of zeros adding nothing */
            total += L * (double)b * (double)T;
            counted += counted_targets(ds, NULL, start, b);
        } else {
            total += L * (double)b; /* the loss is a mean over rows; every sample has T rows */
        }
        {
            const float *yd = nmz__hr(y), *td = nmz__hr(&tb);
            for (r = 0; r < b * T; r++) {
                const float *yr = yd + (size_t)r * ds->n_outputs, *tr = td + (size_t)r * ds->n_outputs;
                if (ds->masked && ds->y[(size_t)start * T + r] < 0.0f) continue; /* not counted */
                if (mode == 1) {
                    correct += argmax(yr, ds->n_outputs) == argmax(tr, ds->n_outputs);
                } else if (mode == 2) {
                    int ok = 1;
                    for (k = 0; k < ds->n_outputs; k++) ok &= (yr[k] >= 0.5f) == (tr[k] >= 0.5f);
                    correct += ok;
                }
            }
        }
    }
    if (q) { /* the queued results: the mean over rows, × the chunk's samples */
        int64_t k;
        if (s == NMZ_OK && kp) { /* the kept ones, in order: each chunk's count (with an accuracy), then its loss */
            int per = mode ? 2 : 1;
            double *kq = malloc((size_t)c * (size_t)per * sizeof *kq + 1);
            if (!kq) s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
            else if ((s = rd->be->keep_end(rd->be, kq, (size_t)c * (size_t)per)) == NMZ_OK)
                for (k = 0; k < c; k++) {
                    if (mode) q[2 * k + 1] = kq[2 * k];
                    q[2 * k] = kq[k * per + per - 1];
                }
            free(kq);
        } else if (s == NMZ_OK) {
            s = rd->be->sync(rd->be);
        } else if (cg.g) {
            (void)rd->be->sync(rd->be); /* nothing of the graph runs after its release */
        }
        chunk_graph_free(rd->be, &cg);
        for (k = 0; k < c && s == NMZ_OK; k++) {
            int64_t at = first + k * chunk, b = first + count - at < chunk ? first + count - at : chunk;
            if (ds->masked) { /* class ids: the mean over the chunk's counted targets */
                double n = counted_targets(ds, NULL, at, b);
                total += q[2 * k] * n;
                counted += n;
            } else {
                total += q[2 * k] * (double)b;
            }
            correct += (int64_t)q[2 * k + 1];
        }
        free(q);
    }
    net->trace = saved_fn;
    net->carry = saved_carry;
    nmz_net_reset_state(net);
    nmz_tensor_free(&xb);
    nmz_tensor_free(&tb);
    if (s != NMZ_OK) return s;
    if (psnr) {
        double n = image ? (double)count * (double)nmz_net_output_size(net) : 0.0;
        psnr[0] = psnr_of(se, n);
        psnr[1] = image && ds->n_inputs == ds->n_outputs ? psnr_of(in_se, n) : NAN;
    }
    if (loss) *loss = ds->masked ? (counted > 0 ? total / counted : NAN) : total / (double)count;
    if (host) { /* accuracy: the mean of the bce and ce heads' (NaN without one) */
        double acc_sum = 0.0;
        int h, n_cls = 0;
        for (h = 0; h < net->n_heads; h++) {
            double a = nmz__head_classifies(net, h) ? (double)h_right[h] / ((double)count * (double)T *
                                                                            (double)nmz__head_decisions(net, h))
                                                    : NAN; /* a bce head's outputs each decide */
            if (head_loss) head_loss[h] = h_sum[h] / (double)count;
            if (head_acc) head_acc[h] = a;
            if (nmz__head_classifies(net, h)) {
                acc_sum += a;
                n_cls++;
            }
        }
        if (accuracy) *accuracy = n_cls ? acc_sum / n_cls : NAN;
        return NMZ_OK;
    }
    if (accuracy)
        *accuracy = !mode                ? NAN
                    : ds->masked        ? (counted > 0 ? (double)correct / counted : NAN)
                                        : (double)correct / ((double)count * (double)T);
    return NMZ_OK;
}

/* huber, gaussian_nll, heads: each head's loss × samples (h_sum), its rows right (h_right) and a chunk's losses (per),
 * as many as the loss has heads */
static nmz_status evaluate_range_ex(nmz_net *net, const nmz_dataset *ds, resident *rd, int64_t first, int64_t count,
                                    int carry, int64_t rows, double *loss, double *accuracy, double *head_loss,
                                    double *head_acc, double *psnr) {
    size_t nh = net->n_heads > 0 ? (size_t)net->n_heads : 1;
    double *h_sum = nh <= SIZE_MAX / (2 * sizeof *h_sum) ? calloc(2 * nh, sizeof *h_sum) : NULL;
    int64_t *h_right = calloc(nh, sizeof *h_right);
    nmz_status s = h_sum && h_right ? evaluate_range_in(net, ds, rd, first, count, carry, rows, loss, accuracy, head_loss,
                                                        head_acc, psnr, h_sum, h_right, h_sum + nh)
                                    : nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    free(h_sum);
    free(h_right);
    return s;
}

static nmz_status evaluate_range(nmz_net *net, const nmz_dataset *ds, resident *rd, int64_t first, int64_t count,
                                 int carry, double *loss, double *accuracy, double *psnr) {
    return evaluate_range_ex(net, ds, rd, first, count, carry, 0, loss, accuracy, NULL, NULL, psnr);
}

/* a validation set joined from parts (nmz_train_opts.val_part_rows): each part's range evaluated once, in order,
 * and the whole set's loss, accuracy and PSNR made of theirs, weighted as one pass weighs them (rows, or the counted
 * targets of a masked set) */
static nmz_status evaluate_val_parts(nmz_net *net, const nmz_dataset *ds, resident *rd, const int64_t *rows, int np,
                                     int carry, double *loss, double *accuracy, double *psnr, double *part_loss,
                                     double *part_acc) {
    double tl = 0.0, tw = 0.0, ta = 0.0, taw = 0.0, se = 0.0, sen = 0.0, ise = 0.0;
    int64_t first = 0, outs = nmz_net_output_size(net);
    int q, acc_nan = 0, psnr_nan = 0, ipsnr_nan = 0;
    for (q = 0; q < np; q++) {
        double l = NAN, a = NAN, p[2] = {NAN, NAN}, w, wa;
        nmz_status s;
        int64_t count = rows[q];
        part_loss[q] = part_acc[q] = NAN;
        if (count <= 0) continue;
        if ((s = evaluate_range(net, ds, rd, first, count, carry, &l, &a, p)) != NMZ_OK) return s;
        part_loss[q] = l;
        part_acc[q] = a;
        w = ds->masked ? counted_targets(ds, NULL, first, count) : (double)count;
        wa = w;
        if (w > 0) {
            tl += l * w;
            tw += w;
        }
        if (isnan(a)) acc_nan = 1;
        else if (wa > 0) {
            ta += a * wa;
            taw += wa;
        }
        { /* an image output's squared errors back from the PSNR: se = n / 10^(psnr / 10) */
            double n = (double)count * (double)outs;
            if (isnan(p[0])) psnr_nan = 1;
            else se += isinf(p[0]) ? 0.0 : n / pow(10.0, p[0] / 10.0);
            if (isnan(p[1])) ipsnr_nan = 1;
            else ise += isinf(p[1]) ? 0.0 : n / pow(10.0, p[1] / 10.0);
            sen += n;
        }
        first += count;
    }
    if (loss) *loss = tw > 0 ? tl / tw : NAN;
    if (accuracy) *accuracy = acc_nan || taw <= 0 ? NAN : ta / taw;
    if (psnr) {
        psnr[0] = psnr_nan ? NAN : psnr_of(se, sen);
        psnr[1] = ipsnr_nan ? NAN : psnr_of(ise, sen);
    }
    return NMZ_OK;
}

nmz_status nmz_net_evaluate(nmz_net *net, const nmz_dataset *ds, double *loss, double *accuracy) {
    return nmz_net_evaluate_batch(net, ds, 0, loss, accuracy, NULL, NULL);
}

nmz_status nmz_net_evaluate_heads(nmz_net *net, const nmz_dataset *ds, double *loss, double *accuracy,
                                  double *head_loss, double *head_accuracy) {
    return nmz_net_evaluate_batch(net, ds, 0, loss, accuracy, head_loss, head_accuracy);
}

static nmz_status evaluate_all(nmz_net *net, const nmz_dataset *ds, int64_t batch, double *loss, double *accuracy,
                               double *head_loss, double *head_accuracy, double *psnr) {
    resident rd;
    nmz_status s;
    if (!net) return nmz__fail(NMZ_ERR_ARG, "net is NULL");
    if (batch < 0) return nmz__fail(NMZ_ERR_ARG, "batch must be >= 0");
    if ((s = nmz_net_build(net)) != NMZ_OK) return s;
    if ((s = nmz__net_check_dataset(net, ds)) != NMZ_OK) return s;
    nmz__net_backend(net);
    resident_load(net, ds, &rd, 0, &s); /* (each pass checks its own memory) */
    if (s != NMZ_OK) return s;
    s = evaluate_range_ex(net, ds, &rd, 0, ds->n_samples, net->train.carry_state && ds->time_steps > 0, batch, loss,
                          accuracy, head_loss, head_accuracy, psnr);
    resident_free(&rd);
    if (s == NMZ_ERR_NOMEM) nmz__net_drop_buffers(net);
    return s;
}

nmz_status nmz_net_evaluate_batch(nmz_net *net, const nmz_dataset *ds, int64_t batch, double *loss, double *accuracy,
                                  double *head_loss, double *head_accuracy) {
    return evaluate_all(net, ds, batch, loss, accuracy, head_loss, head_accuracy, NULL);
}

nmz_status nmz_net_evaluate_image(nmz_net *net, const nmz_dataset *ds, int64_t batch, double *loss, double *psnr,
                                  double *input_psnr) {
    double p[2] = {NAN, NAN};
    nmz_status s;
    if (net && !nmz_net_image_output(net, NULL, NULL, NULL))
        return nmz__fail(NMZ_ERR_ARG, "nmz_net_evaluate_image: the model's output is not an image");
    s = evaluate_all(net, ds, batch, loss, NULL, NULL, NULL, p);
    if (psnr) *psnr = p[0];
    if (input_psnr) *input_psnr = p[1];
    return s;
}

/* a full block of a prediction (rows at …, per chunks of `chunk`) as the graph, recorded first when there is none:
 * each chunk's outputs into the block ob, as op by op. NMZ_ERR_UNSUPPORTED: the recording failed and nothing ran */
static nmz_status predict_graph(nmz_net *net, resident *rd, chunk_graph *cg, int64_t at, int64_t chunk, int per,
                                nmz_tensor *xb, float *ob) {
    const nmz_backend *be = net->be;
    const size_t n_in = (size_t)nmz_net_input_size(net), n_out = (size_t)nmz_net_output_size(net);
    int64_t shape[NMZ_MAX_RANK + 1];
    int j, i;
    int64_t *pidx = NULL;
    float *px;
    nmz_status s;
    if ((s = chunk_rows(be, rd, cg, at, per * chunk, &pidx)) != NMZ_OK) return s;
    if (!cg->g) {
        nmz_status r;
        shape[0] = chunk;
        for (i = 0; i < net->in_rank; i++) shape[i + 1] = net->in_shape[i];
        if ((s = nmz_tensor_reshape(xb, net->in_rank + 1, shape)) != NMZ_OK) return s;
        if (!(px = nmz__w(be, xb))) return nmz__op_failed();
        if (be->graph_begin(be) != NMZ_OK) return NMZ_ERR_UNSUPPORTED;
        for (j = 0, r = NMZ_OK; j < per && r == NMZ_OK; j++) {
            const nmz_tensor *out;
            const float *po;
            const int64_t *ij = pidx + (size_t)j * (size_t)chunk;
            if ((r = rd->lazy ? be->window_rows(be, &rd->win, chunk, ij, 0, px)
                              : be->gather_rows(be, chunk, n_in, ij, rd->x, px)) != NMZ_OK ||
                (r = nmz__net_forward(net, xb, 0, &out)) != NMZ_OK)
                break;
            if (!(po = nmz__r(be, out))) {
                r = nmz__op_failed();
                break;
            }
            r = be->copy(be, 1, (size_t)chunk * n_out, po, (size_t)chunk * n_out,
                         ob + (size_t)j * (size_t)chunk * n_out, (size_t)chunk * n_out);
        }
        if (be->graph_end(be, &cg->g) != NMZ_OK || r != NMZ_OK) {
            if (cg->g) be->graph_free(be, cg->g);
            cg->g = NULL;
            return NMZ_ERR_UNSUPPORTED;
        }
    }
    return be->graph_run(be, cg->g, NULL, 0);
}

/* Every sample's outputs. The rows go through the net in the chunks nmz_net_predict_batch uses (256), so the
 * numbers are its numbers; on a device the inputs stay there: a lazy dataset's windows are cut on the device from
 * its series (resident_windows, the floats of the host's cut), another dataset's inputs are uploaded once, and
 * each chunk's outputs are copied into a block on the device. The device is waited for once a block (64 chunks),
 * when the block's outputs come to the host for the output links, not once a chunk; a block after the first runs
 * as one graph (see "graphs of a pass"). */
nmz_status nmz_net_predict_dataset(nmz_net *net, const nmz_dataset *ds, float *y, nmz_rows_fn on_rows, void *user,
                                   int64_t *done) {
    enum { CHUNK = 256, BLOCK = 256 * 64 };
    resident rd;
    nmz_tensor xb = NMZ_TENSOR_EMPTY;
    const nmz_backend *be;
    float *xh = NULL, *raw = NULL, *ob = NULL;
    int64_t n_in, n_out, at, shape[NMZ_MAX_RANK + 1];
    int dev = 0, i;
    size_t bob = 0;
    nmz_status s = NMZ_OK;
    chunk_graph cg;
    memset(&cg, 0, sizeof cg);
    if (done) *done = 0;
    if (!net || !ds || !y) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    if ((s = nmz_net_build(net)) != NMZ_OK) return s;
    if (nmz_net_is_sequence(net))
        return nmz__fail(NMZ_ERR_UNSUPPORTED, "batch prediction takes fixed-size samples; a text model generates");
    n_in = nmz_net_input_size(net);
    n_out = nmz_net_output_size(net);
    if (ds->n_inputs != n_in)
        return nmz__fail(NMZ_ERR_SHAPE, "the dataset has %" PRId64 " inputs per sample, the net takes %" PRId64,
                         ds->n_inputs, n_in);
    nmz__net_backend(net);
    be = net->be;
    memset(&rd, 0, sizeof rd);
    if (!be->host_memory && !(net->layers[0]->ops->flags & NMZ_LAYER_DISCRETE_INPUT) && ds->n_samples > 0 && !ds->noise &&
        !ds->diffusion) {
        rd.be = be;
        rd.n = ds->n_samples;
        if (ds->lazy) {
            dev = resident_windows(ds, &rd);
        } else {
            rd.bx = (size_t)ds->n_samples * (size_t)n_in * sizeof(float);
            dev = (rd.x = nmz__dev_alloc(be, rd.bx)) != NULL && be->upload(be, rd.x, ds->x, rd.bx) == NMZ_OK;
        }
        bob = (size_t)BLOCK * (size_t)n_out * sizeof(float);
        if (dev && !(ob = nmz__dev_alloc(be, bob))) dev = 0;
        if (!dev) { /* it does not fit, or no such op: the inputs go up chunk by chunk, as before */
            if (ob) nmz__dev_release(be, ob, bob);
            ob = NULL;
            resident_free(&rd);
        }
        cg.on = dev && ds->n_samples >= 2 * BLOCK && chunk_graphs_ok(net, &rd) && resident_identity(&rd) == NMZ_OK;
    }
    if (dev ? !(raw = malloc((size_t)BLOCK * (size_t)n_out * sizeof *raw + 1))
            : !(xh = malloc((size_t)BLOCK * (size_t)n_in * sizeof *xh + 1))) {
        s = nmz__fail(NMZ_ERR_NOMEM, "out of memory for a block of %d rows", BLOCK);
        goto out;
    }
    for (at = 0; at < ds->n_samples && s == NMZ_OK; at += BLOCK) {
        int64_t nb = ds->n_samples - at < BLOCK ? ds->n_samples - at : BLOCK, start;
        if (!dev) { /* the host's way: the block's inputs (copied, or cut now from a lazy series) */
            if ((s = nmz_dataset_inputs(ds, NULL, at, nb, xh)) != NMZ_OK ||
                (s = nmz_net_predict_batch(net, xh, nb, y + (size_t)at * (size_t)n_out)) != NMZ_OK)
                break;
        } else {
            int ran = 0;
            if (cg.on && at > 0 && nb == BLOCK) { /* a block after the first: the graph */
                s = predict_graph(net, &rd, &cg, at, CHUNK, BLOCK / CHUNK, &xb, ob);
                if (s == NMZ_ERR_UNSUPPORTED) {
                    cg.on = 0; /* op by op from here */
                    s = NMZ_OK;
                } else if (s != NMZ_OK) {
                    break;
                } else {
                    ran = 1;
                }
            }
            for (start = at; !ran && start < at + nb && s == NMZ_OK; start += CHUNK) {
                int64_t b = at + nb - start < CHUNK ? at + nb - start : CHUNK;
                const nmz_tensor *out;
                float *px;
                shape[0] = b;
                for (i = 0; i < net->in_rank; i++) shape[i + 1] = net->in_shape[i];
                if ((s = nmz_tensor_reshape(&xb, net->in_rank + 1, shape)) != NMZ_OK) break;
                if (!(px = nmz__w(be, &xb))) {
                    s = nmz__op_failed();
                    break;
                }
                if ((s = rd.lazy ? be->window_rows(be, &rd.win, b, NULL, start, px)
                                 : be->copy(be, 1, (size_t)(b * n_in), rd.x + (size_t)(start * n_in),
                                            (size_t)(b * n_in), px, (size_t)(b * n_in))) != NMZ_OK ||
                    (s = nmz__net_forward(net, &xb, 0, &out)) != NMZ_OK)
                    break;
                if (!nmz__r(be, out)) {
                    s = nmz__op_failed();
                    break;
                }
                s = be->copy(be, 1, (size_t)(b * n_out), nmz__r(be, out), (size_t)(b * n_out),
                             ob + (size_t)((start - at) * n_out), (size_t)(b * n_out));
            }
            /* the block's outputs to the host (the one wait), then the loss's links on every row of them, as
             * nmz_net_predict_batch */
            if (s != NMZ_OK || (s = be->download(be, raw, ob, (size_t)(nb * n_out) * sizeof *raw)) != NMZ_OK ||
                (s = nmz_net_output_links(net, (size_t)(nb * n_out / nmz__net_out_cols(net)), raw,
                                          y + (size_t)(at * n_out))) != NMZ_OK)
                break;
        }
        if (done) *done = at + nb;
        if (on_rows && on_rows(at + nb, ds->n_samples, user)) break;
    }
out:
    if (cg.g && s != NMZ_OK) be->sync(be); /* nothing of the graph runs after its release */
    chunk_graph_free(be, &cg);
    if (ob) nmz__dev_release(be, ob, bob);
    resident_free(&rd);
    nmz_tensor_free(&xb);
    free(xh);
    free(raw);
    if (s == NMZ_ERR_NOMEM) nmz__net_drop_buffers(net);
    return s;
}

/* the running statistics of every layer (batchnorm), to and from one host
 * buffer: early stopping keeps them with the best weights */
static nmz_status stats_copy(nmz_net *net, float **buf, size_t *len, int to_buf) {
    nmz_tensor *stack[64], **t;
    size_t off = 0;
    int l, k, n;
    for (l = 0; l < net->n_layers; l++) {
        if (!(t = nmz__tensors_of(nmz__layer_stat_tensors, net->layers[l], stack, 64, &n)))
            return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        for (k = 0; k < n; k++) {
            if (to_buf) {
                const size_t n_k = (size_t)t[k]->size;
                float *q = off + n_k + 1 > SIZE_MAX / sizeof *q ? NULL : realloc(*buf, (off + n_k + 1) * sizeof *q);
                if (!q) {
                    if (t != stack) free(t);
                    return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
                }
                *buf = q;
                memcpy(q + off, nmz__hr(t[k]), n_k * sizeof *q);
            } else if (off + (size_t)t[k]->size <= *len) {
                memcpy(nmz__hw(t[k]), *buf + off, (size_t)t[k]->size * sizeof **buf);
            }
            off += (size_t)t[k]->size;
        }
        if (t != stack) free(t);
    }
    if (to_buf) *len = off;
    return NMZ_OK;
}

/* copy all parameters to/from one flat buffer in be's memory (early stopping) */
static nmz_status params_copy(nmz_net *net, nmz_tensor *buf, int to_buf) {
    const nmz_backend *be = net->be;
    float *b = to_buf ? nmz__u(be, buf) : (float *)nmz__r(be, buf);
    nmz_status s = NMZ_OK;
    int k;
    size_t off = 0;
    if (!b) return nmz__op_failed();
    for (k = 0; k < net->n_params && s == NMZ_OK; k++) {
        nmz_tensor *w = nmz__param(net->layers[net->param_refs[k].layer], net->param_refs[k].index).value;
        float *pw = to_buf ? (float *)nmz__r(be, w) : nmz__w(be, w);
        const size_t n = (size_t)w->size;
        if (!pw) return nmz__op_failed();
        if (to_buf)
            s = be->copy(be, 1, n, pw, n, b + off, n);
        else
            s = be->copy(be, 1, n, b + off, n, pw, n);
        off += n;
    }
    return s;
}

nmz_status nmz_net_train(nmz_net *net, const nmz_dataset *ds, const nmz_train_opts *opts,
                         nmz_train_result *result) {
    return nmz_net_train_parts(net, &ds, 1, NULL, opts, NULL, result);
}

nmz_status nmz_net_train_val(nmz_net *net, const nmz_dataset *ds, const nmz_dataset *val, const nmz_train_opts *opts,
                             nmz_train_result *result) {
    return nmz_net_train_parts(net, &ds, 1, val, opts, NULL, result);
}

/* one data set of a run: its first n samples train, the n_val after them validate */
typedef struct part {
    const nmz_dataset *ds;
    nmz_dataset *own; /* items: a copy whose rows are in a random order, so the last n_val are a random pick */
    int64_t n, n_val;
    int64_t bs, used, n_batches;
    resident rd;
} part;

/* --------------------------------------- graphs of a step
 *
 * A full mini-batch of a resident data set is one forward and backward pass
 * and one optimizer step whose ops, launched one by one, cost the host more
 * than the device needs for a small net. Per epoch and part, the first full
 * batch runs as usual (it sizes every buffer); the second is recorded as two
 * graphs (the pass, the optimizer: the loss is checked between them, so a
 * step whose loss is not finite is never applied, as before) and run; the
 * epoch's other full batches run the graphs, with the batch's indices copied
 * where the recorded gather reads them and the optimizer's step numbers
 * (learning rate, Adam's bias corrections) given to the run. The ops and their
 * arguments are the recorded ones, so the numbers are the same bit for bit.
 * The host state the skipped calls would have changed is changed here
 * (the net's step, the optimizer's t). Not for a step that depends on the
 * host between ops (see graphable), and the backend discards a recording
 * that used the host after all (an upload, a download, a sync, the PRNG):
 * the step then runs op by op, and so does the rest of the run.
 *
 * Steps that do not wait. Where the backend checks a step's loss itself
 * (step_check, ABI 7), the pass's graph keeps the loss on the device: there a
 * loss that is not finite stops that step's update and everything later
 * steps would change for good (their updates, the running statistics), and
 * the epoch's other full batches are queued without waiting, the host reading
 * each step's loss one step later, while the device computes the next. A loss
 * that is not finite is seen one step late, but nothing it stopped was
 * changed: the run ends there with the message it always gave, the net as it
 * was after that step's pass (the net's step and the optimizer's t put back:
 * a step whose loss is not finite is no step, as op by op).
 * The batch callbacks come in order, one step late; one that asks to stop
 * ends the run after the step queued behind it (applied, as it has run; no
 * callback). NMZ_STEP_QUEUE=0 waits for every step, as before (the same
 * numbers). */
typedef struct step_graphs {
    void *fb, *opt; /* the forward + backward pass; the optimizer step */
    nmz_tensor idx; /* the batch's indices, where the recorded gather reads them (positions: nmz__pos_reshape) */
    int warm;       /* full batches since the graphs were dropped */
    int failed;     /* a recording failed: op by op for the rest of the run */
} step_graphs;

static void graphs_drop(const nmz_backend *be, step_graphs *g) {
    if (be && be->graph_free) {
        if (g->fb) be->graph_free(be, g->fb);
        if (g->opt) be->graph_free(be, g->opt);
    }
    g->fb = g->opt = NULL;
    g->warm = 0;
}

/* A run of one epoch, measured as it trains (since 2.3.0). The epoch's loss and accuracy are those of its
 * mini-batches as they trained, not a second pass over the training data after it: the loss the mean of the
 * mini-batches' losses (each weighted by its samples, by its counted targets when the targets are masked), the
 * accuracy their right answers over their rows, counted as an evaluation counts them (on a device by the same ops,
 * kept there: net->right_mode, read once after the epoch). With one epoch the best epoch is the only one, so no copy
 * of its weights is made either. Not for the losses computed on the host (huber, gaussian_nll, heads) nor an image
 * output (its PSNR), nor where no mini-batch trained (resumed at the epoch's end): those epochs are measured by the
 * pass, as with more epochs. NMZ_EPOCH_PASS=1 makes the pass and the copy as before (the same weights: the pass
 * changes nothing). */
typedef struct measured {
    int on;               /* the epoch is measured as it trains                          */
    int device;           /* its counts are kept on the device (keep), kept of them      */
    int64_t kept;
    double sum, weight;   /* the mini-batches' losses × their weights, the weights        */
    double right, rows;   /* right answers (the host's), the rows they are of            */
} measured;

/* the evaluation's pass and the best epoch's copy, even in a run of one epoch (as before 2.3.0) */
static int epoch_pass_forced(void) {
    const char *e = getenv("NMZ_EPOCH_PASS");
    return e && e[0] == '1';
}

/* the run's one epoch measured as it trains (above) */
static int measure_while_training(const nmz_net *net, int run_epochs) {
    const nmz_backend *be = net->be;
    if (run_epochs != 1 || epoch_pass_forced() || NMZ__HOST_LOSS(net->loss)) return 0;
    if (nmz_net_image_output(net, NULL, NULL, NULL) && !net->diffusion) return 0; /* its PSNR: the pass's */
    return be->host_memory || (be->keep_begin && be->keep && be->keep_end);
}

int nmz__train_measures(nmz_net *net, const nmz_train_opts *o, const nmz_dataset *const *parts, int n_parts) {
    int k;
    nmz__net_backend(net);
    /* a run's epochs as planned, resumed or not (2.3.0): a run of two resumed in its second measures that epoch
     * with the pass, as it would have without the stop */
    if (!measure_while_training(net, o->max_epochs)) return 0;
    for (k = 0; k < n_parts && !net->be->host_memory; k++) /* masked rows: the device counts them as class ids */
        if (parts[k]->masked && !nmz__class_ids(net, parts[k])) return 0;
    return 1;
}

/* a mini-batch's weight in the epoch's loss: its samples, or its counted targets */
static double batch_weight(const nmz_dataset *ds, const int64_t *perm, int64_t start, int64_t b) {
    return ds->masked ? counted_targets(ds, perm, start, b) : (double)b;
}

/* the rows a mini-batch's right answers are of (mode 0: none are counted) */
static double batch_rows(const nmz_dataset *ds, int mode, double w, int64_t b) {
    return !mode ? 0.0 : ds->masked ? w : (double)b * (double)steps_of(ds);
}

/* a trained mini-batch on the host: its right answers counted from its outputs, as evaluate_range_ex counts them */
static void host_right(const nmz_net *net, const nmz_dataset *ds, const int64_t *perm, int64_t start, int64_t b,
                       int mode, const nmz_tensor *tb, measured *ms) {
    const float *yd = nmz__hr(&net->acts[net->n_layers]), *td = nmz__hr(tb);
    int64_t r, k, T = steps_of(ds);
    if (!mode || !yd || !td) return;
    for (r = 0; r < b * T; r++) {
        const float *yr = yd + (size_t)r * ds->n_outputs, *tr = td + (size_t)r * ds->n_outputs;
        if (ds->masked && ds->y[(perm ? perm[start + r / T] : start + r / T) * T + r % T] < 0.0f) continue;
        if (mode == 1) {
            ms->right += argmax(yr, ds->n_outputs) == argmax(tr, ds->n_outputs);
        } else {
            int ok = 1; /* (a host-right one) */
            for (k = 0; k < ds->n_outputs; k++) ok &= (yr[k] >= 0.5f) == (tr[k] >= 0.5f);
            ms->right += ok;
        }
    }
}

/* the steps queued on the device whose losses the host has not read */
typedef struct queued {
    int64_t batch;       /* its number in the epoch (the callback's)             */
    float lr;            /* its learning rate                                     */
    int64_t step0, opt0; /* the net's step and the optimizer's t before it        */
    double w;         /* its weight in the epoch's loss (measured as it trains) */
} queued;
typedef struct step_queue {
    int on;          /* this part's steps are queued (the backend checks the losses) */
    int used;        /* some part's were: the backend's stop is reset at the end      */
    int64_t next, done; /* checks queued since the backend's step_reset; read         */
    queued q[NMZ_STEP_RING];
} step_queue;

static int steps_queue_ok(const nmz_net *net, const nmz_train_opts *o) {
    const nmz_backend *be = net->be;
    const char *e = getenv("NMZ_STEP_QUEUE");
    if (e && e[0] == '0') return 0;
    if (!be->step_check || !be->step_reset || !be->step_mark || !be->step_wait) return 0;
    return o->optimizer != NMZ_OPT_SGD || be->sgd_update != NULL; /* SGD's update one op, under the stop */
}

/* the losses of the queued steps up to check `upto` (excluded), in order: their callbacks (until one asks to stop:
 * *stopped), and a loss that is not finite: NMZ_ERR_NUMERIC, the net put back as it was after that step's pass (its
 * update and every later step's were stopped on the device), the steps behind it waited for; after a stop, the
 * same without the error (the run stops before that step) */
static nmz_status steps_read(nmz_net *net, step_queue *q, int64_t upto, const nmz_train_opts *o, int epoch,
                             int64_t n_batches, int *stopped, measured *ms) {
    const nmz_backend *be = net->be;
    while (q->done < upto) {
        const queued *e = &q->q[q->done % NMZ_STEP_RING];
        double L = NAN;
        nmz_status s = be->step_wait(be, q->done, &L);
        if (s != NMZ_OK) return s;
        q->done++;
        if (!isfinite(L)) {
            net->step = e->step0; /* a step whose loss is not finite is no step (net_backward) */
            net->opt_t = e->opt0;
            net->have_forward = net->have_grads = 1;
            if ((s = be->sync(be)) != NMZ_OK) return s; /* the steps behind it have run, changing nothing */
            q->done = q->next;
            if (*stopped) return NMZ_OK;
            return nmz__fail(NMZ_ERR_NUMERIC, "loss became NaN/Inf in epoch %d — the learning rate (%g) is probably too high",
                             epoch, (double)o->learning_rate);
        }
        if (ms->on) {
            ms->sum += L * e->w;
            ms->weight += e->w;
        }
        if (o->on_batch && !*stopped) {
            nmz_batch_info bi;
            bi.epoch = epoch;
            bi.batch = e->batch;
            bi.n_batches = n_batches;
            bi.loss = L;
            bi.grad_norm = NAN;
            bi.clipped = 0;
            bi.learning_rate = e->lr;
            if (o->on_batch(&bi, o->user)) *stopped = 1;
        }
    }
    return NMZ_OK;
}

static int graphable(const nmz_net *net, const nmz_train_opts *o, const part *p) {
    const nmz_backend *be = net->be;
    int i;
    if (!nmz_cuda_graphs_get() || !be || be->host_memory || !be->graph_begin || !be->graph_end || !be->graph_run ||
        !be->graph_free || !p->rd.x)
        return 0;
    if (o->clip_norm > 0.0f || o->carry_state || o->accumulate > 1 || net->trace || NMZ__HOST_LOSS(net->loss))
        return 0; /* (a graph's step updates the weights: accumulating, the updates come every few steps) */
    for (i = 0; i < net->n_layers; i++) /* dropout draws every step; a host layer moves data */
        if (net->layers[i]->ops == &nmz__dropout_ops || !(net->layers[i]->ops->flags & NMZ_LAYER_BACKEND)) return 0;
    return 1;
}

/* the optimizer's numbers for its next step, as optimize() computes them: [lr, 1 − β1^t, 1 − β2^t] */
static void step_numbers(const nmz_net *net, const nmz_train_opts *o, float lr, float sc[3]) {
    int64_t t = net->opt_t + 1;
    sc[0] = lr;
    sc[1] = (float)(1.0 - pow(o->beta1, (double)t));
    sc[2] = (float)(1.0 - pow(o->beta2, (double)t));
}

/* one full batch (start, b) as the graphs, recording them first when there are none; *bl its loss.
 * NMZ_ERR_UNSUPPORTED: the recording failed before anything ran; the caller runs the batch op by op */
static nmz_status graph_step(nmz_net *net, const nmz_train_opts *o, float lr, const nmz_dataset *ds, resident *rd,
                             int64_t start, int64_t b, int ids, step_graphs *g, nmz_tensor *xb, nmz_tensor *tb,
                             double *bl, step_queue *q) {
    const nmz_backend *be = net->be;
    int64_t step0 = net->step;
    nmz_rng rng0 = net->rng;
    float sc[3];
    int64_t *gi = NULL;
    nmz_status s;
    if ((s = rows_copy(be, rd, &g->idx, start, b, &gi)) != NMZ_OK) return s;
    if (!g->fb) { /* record the pass */
        nmz_status r;
        if (be->graph_begin(be) != NMZ_OK) return NMZ_ERR_UNSUPPORTED;
        net->recording = 1;
        r = resident_gather_idx(ds, rd, gi, 1, start, b, ids, xb, tb);
        if (r == NMZ_OK) r = nmz__net_forward(net, xb, 1, NULL);
        if (r == NMZ_OK) r = ids ? nmz__net_backward_ids(net, tb, NULL) : nmz_net_backward(net, tb, NULL);
        if (r == NMZ_OK && q->on) r = be->step_check(be, &net->loss_pending); /* the loss checked on the device */
        net->recording = 0;
        if (be->graph_end(be, &g->fb) != NMZ_OK || r != NMZ_OK) {
            graphs_drop(be, g);
            net->step = step0; /* what the recording's calls changed on the host */
            net->rng = rng0;
            return NMZ_ERR_UNSUPPORTED;
        }
    } else {
        net->step++; /* as nmz_net_backward does */
        net->have_forward = 1;
    }
    if ((s = be->graph_run(be, g->fb, NULL, 0)) != NMZ_OK) return s;
    if (q->on) { /* the check's place in the ring, read now: this step waits, as the recording's does */
        if ((s = be->step_mark(be, q->next)) != NMZ_OK || (s = be->step_wait(be, q->next, bl)) != NMZ_OK) return s;
        q->done = ++q->next;
    } else {
        if ((s = be->sync(be)) != NMZ_OK) return s;
        *bl = net->loss_pending;
    }
    net->have_grads = 1;
    if (!isfinite(*bl)) {
        net->step = step0; /* no step (net_backward) */
        return nmz__fail(NMZ_ERR_NUMERIC, "loss became %g (try a smaller learning rate)", *bl);
    }
    step_numbers(net, o, lr, sc);
    if (!g->opt) { /* record the optimizer step (its host part runs now: the optimizer's t) */
        int64_t t0 = net->opt_t;
        if (be->graph_begin(be) != NMZ_OK) {
            g->failed = 1;
            return nmz_net_optimizer_step(net, o, lr);
        }
        net->recording = 1; /* SGD's velocity and weights in one op */
        s = nmz_net_optimizer_step(net, o, lr);
        net->recording = 0;
        if (be->graph_end(be, &g->opt) != NMZ_OK || s != NMZ_OK) {
            if (g->opt) be->graph_free(be, g->opt);
            g->opt = NULL;
            g->failed = 1; /* this step's update op by op, then the rest of the run */
            net->opt_t = t0;
            return s != NMZ_OK ? s : nmz_net_optimizer_step(net, o, lr);
        }
    } else { /* as optimize() does on the host */
        if (o->optimizer != NMZ_OPT_SGD) net->opt_t++;
        net->have_forward = 0;
    }
    return be->graph_run(be, g->opt, sc, 3);
}

/* one full batch (start, b) as the recorded graphs, queued: nothing waits for it; its loss is read later
 * (steps_read) */
static nmz_status graph_step_queue(nmz_net *net, const nmz_train_opts *o, float lr, resident *rd, int64_t start,
                                   int64_t b, step_graphs *g, step_queue *q, int64_t batch, double w) {
    const nmz_backend *be = net->be;
    queued *e = &q->q[q->next % NMZ_STEP_RING];
    float sc[3];
    int64_t *gi = NULL;
    nmz_status s;
    if ((s = rows_copy(be, rd, &g->idx, start, b, &gi)) != NMZ_OK) return s;
    e->batch = batch;
    e->lr = lr;
    e->w = w;
    e->step0 = net->step;
    e->opt0 = net->opt_t;
    net->step++; /* as nmz_net_backward does */
    net->have_forward = 1;
    if ((s = be->graph_run(be, g->fb, NULL, 0)) != NMZ_OK) return s;
    net->have_grads = 1;
    step_numbers(net, o, lr, sc);
    if (o->optimizer != NMZ_OPT_SGD) net->opt_t++; /* as optimize() does on the host */
    net->have_forward = 0;
    if ((s = be->graph_run(be, g->opt, sc, 3)) != NMZ_OK || (s = be->step_mark(be, q->next)) != NMZ_OK) return s;
    q->next++;
    return NMZ_OK;
}

/* a mini-batch that trained, in the epoch measured as it trains: its loss (L; queued: read later, steps_read) and
 * the rows of its right answers, counted on the host from its outputs, or on the device (kept there) */
static void measure_step(measured *ms, const nmz_net *net, const nmz_dataset *ds, const int64_t *perm, int64_t start,
                         int64_t b, int mode, const double *L, const nmz_tensor *tb) {
    double w;
    if (!ms->on) return;
    w = batch_weight(ds, perm, start, b);
    if (L) {
        ms->sum += *L * w;
        ms->weight += w;
    }
    ms->rows += batch_rows(ds, mode, w, b);
    if (ms->device) ms->kept += mode > 0;
    else host_right(net, ds, perm, start, b, mode, tb, ms);
}

/* a checkpoint inside an epoch (2.3.0), asked for with nmz_train_checkpoint_request: at an update's end, with no
 * step queued (the weights hold the epoch's first `batch` mini-batches), what a resume needs in net->ckpt (the
 * file's "resume" section) while on_checkpoint saves the net. *stopped: it asked to stop */
static nmz_status checkpoint_now(nmz_net *net, const nmz_train_opts *o, int epoch, int64_t batch, int64_t n_batches,
                                 int at_part, const nmz_rng *rng0, const measured *ms, int64_t clipped, int *stopped) {
    nmz__resume_state *c = &net->ckpt;
    nmz_checkpoint_info ci;
    double right = ms->right;
    net->ckpt_request = 0;
    if (ms->on && ms->device && ms->kept > 0) { /* the device's counts so far (read, not ended: they go on) */
        double *kq = malloc((size_t)ms->kept * sizeof *kq);
        int64_t k;
        nmz_status s;
        if (!kq) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        if ((s = net->be->keep_end(net->be, kq, (size_t)ms->kept)) != NMZ_OK) {
            free(kq);
            return s;
        }
        for (k = 0; k < ms->kept; k++) right += kq[k];
        free(kq);
    }
    memset(c, 0, sizeof *c);
    c->valid = 1;
    c->epoch = epoch;
    c->batch = batch;
    c->part = at_part;
    c->rng0 = *rng0;
    c->measured = ms->on;
    c->sum = ms->sum;
    c->weight = ms->weight;
    c->right = right;
    c->rows = ms->rows;
    c->clipped = clipped;
    memset(&ci, 0, sizeof ci);
    ci.epoch = epoch;
    ci.batch = batch;
    ci.n_batches = n_batches;
    if (o->on_checkpoint(&ci, net, o->user)) *stopped = 1;
    c->valid = 0;
    return NMZ_OK;
}

/* the epoch's loss and accuracy as it trained (the device's counts read now) */
static nmz_status measured_result(nmz_net *net, measured *ms, nmz_train_result *res) {
    if (ms->device && ms->kept > 0) {
        double *kq = malloc((size_t)ms->kept * sizeof *kq);
        int64_t k;
        nmz_status s;
        if (!kq) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        if ((s = net->be->keep_end(net->be, kq, (size_t)ms->kept)) != NMZ_OK) {
            free(kq);
            return s;
        }
        for (k = 0; k < ms->kept; k++) ms->right += kq[k];
        free(kq);
    }
    res->loss = ms->sum / ms->weight;
    res->accuracy = ms->rows > 0.0 ? ms->right / ms->rows : NAN;
    res->psnr = NAN; /* (not an image output) */
    res->measured_in_training = 1;
    return NMZ_OK;
}

/* the loss and accuracy over the parts' training (val 0) or validation (1)
 * samples, weighted by their counts; one part is evaluate_range itself */
/* psnr: an image output's (the parts' mean squared error) */
static nmz_status evaluate_parts(nmz_net *net, part *pt, int np, int val, int carry, double *loss, double *accuracy,
                                 double *psnr) {
    double lt = 0.0, at = 0.0, cnt = 0.0, mse = 0.0, p[2];
    int k, nan_acc = 0;
    if (np == 1) {
        nmz_status s = evaluate_range(net, pt[0].ds, &pt[0].rd, val ? pt[0].n : 0, val ? pt[0].n_val : pt[0].n, carry,
                                      loss, accuracy, p);
        *psnr = p[0];
        return s;
    }
    for (k = 0; k < np; k++) {
        int64_t count = val ? pt[k].n_val : pt[k].n;
        double L = 0.0, A = NAN;
        nmz_status s;
        if (count < 1) continue;
        if ((s = evaluate_range(net, pt[k].ds, &pt[k].rd, val ? pt[k].n : 0, count, carry, &L, &A, p)) != NMZ_OK)
            return s;
        mse += pow(10.0, -p[0] / 10.0) * (double)count;
        phase_range_done(net, count);
        if (net->phase && net->phase->stop) return NMZ_OK; /* stopped: the sums are not used */
        lt += L * (double)count;
        if (isnan(A)) nan_acc = 1;
        else at += A * (double)count;
        cnt += (double)count;
    }
    if (loss) *loss = cnt > 0 ? lt / cnt : NAN;
    if (accuracy) *accuracy = nan_acc || cnt <= 0 ? NAN : at / cnt;
    *psnr = cnt > 0 ? -10.0 * log10(mse / cnt) : NAN; /* (NaN stays NaN: not an image output) */
    return NMZ_OK;
}

/* items: a copy of the data set with its rows in a random order, so that the last n_val rows,
 * which validate, are a random pick and not the end of the file. The order comes from the net's generator,
 * read from a copy: the run's own random numbers (the epochs' orders) are the same as without it */
static nmz_status shuffled_copy(const nmz_net *net, const nmz_dataset *ds, nmz_dataset **out) {
    nmz_rng c = net->rng, r;
    nmz_dataset *d;
    int64_t *order, i, T = steps_of(ds);
    uint64_t seed = (uint64_t)nmz_rng_u32(&c) << 32;
    seed |= nmz_rng_u32(&c); /* two statements: the order of two calls in one expression is the compiler's */
    *out = NULL;
    if (!(d = malloc(sizeof *d))) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    *d = *ds; /* shares everything but x and y */
    d->x = malloc((size_t)ds->n_samples * (size_t)ds->n_inputs * sizeof(float));
    d->y = malloc((size_t)ds->n_samples * y_width(ds) * sizeof(float));
    order = malloc((size_t)ds->n_samples * sizeof *order);
    if (!d->x || !d->y || !order) {
        free(d->x);
        free(d->y);
        free(d);
        free(order);
        return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    }
    nmz_rng_seed(&r, seed, 0x76616cULL /* "val" */);
    for (i = 0; i < ds->n_samples; i++) order[i] = i;
    for (i = ds->n_samples - 1; i > 0; i--) {
        int64_t j = nmz__rng_index(&r, i + 1), t = order[i];
        order[i] = order[j];
        order[j] = t;
    }
    for (i = 0; i < ds->n_samples; i++) {
        const size_t ni = (size_t)ds->n_inputs;
        memcpy(d->x + (size_t)i * ni, ds->x + (size_t)order[i] * ni, ni * sizeof(float));
        memcpy(d->y + (size_t)i * T, ds->y + (size_t)order[i] * T, (size_t)T * sizeof(float));
    }
    free(order);
    *out = d;
    return NMZ_OK;
}

static void own_free(nmz_dataset *d) {
    if (!d) return;
    free(d->x);
    free(d->y);
    free(d);
}

/* a data set with missing values (NaN: an empty or nan cell) cannot train; the first one is named */
static nmz_status missing_values(const nmz_dataset *ds, int which, int n_parts) {
    size_t i, n, count = 0, first = (size_t)-1, w = 0;
    int in_x = 1;
    char where[48] = "";
    if (!ds->lazy && ds->x) {
        n = (size_t)ds->n_samples * (size_t)ds->n_inputs;
        for (i = 0; i < n; i++)
            if (ds->x[i] != ds->x[i]) {
                if (!count++) first = i;
            }
        w = (size_t)ds->n_inputs;
    }
    if (!count && !ds->y_index) {
        n = (size_t)ds->n_samples * (size_t)ds->n_outputs;
        for (i = 0; i < n; i++)
            if (ds->y[i] != ds->y[i]) {
                if (!count++) first = i;
            }
        in_x = 0;
        w = (size_t)ds->n_outputs;
    }
    if (!count) return NMZ_OK;
    if (which >= 0 && n_parts > 1) snprintf(where, sizeof where, "part %d of %d: ", which + 1, n_parts);
    else if (which < 0) snprintf(where, sizeof where, "the validation data: ");
    return nmz__fail(NMZ_ERR_FORMAT,
                     "%s%zu missing value(s) (an empty or nan cell), the first in sample %zu, %s %zu: training needs "
                     "every value; fill them or leave those rows out (predict reads them, as NaN)",
                     where, count, first / w + 1, in_x ? "input" : "target", first % w + 1);
}

/* the batches of an epoch over n training samples: batches of *bs (the whole set when it is smaller); with a
 * carried state batch j, row r is sample r·nb + j (B parallel streams) and a remainder that does not fill a batch
 * is left out of the epoch (*used: the samples an epoch sees) */
static int64_t part_batches(const nmz_train_opts *o, int64_t n, int64_t *bs, int64_t *used) {
    *bs = o->batch_size < n ? o->batch_size : n;
    if (*bs < 1) *bs = 1;
    *used = o->carry_state ? (n / *bs) * *bs : n;
    return (*used + *bs - 1) / *bs;
}

int64_t nmz_train_batches(const nmz_train_opts *o, const nmz_dataset *const *parts, int n_parts,
                          const nmz_dataset *val) {
    int64_t total = 0, bs, used;
    int k;
    if (!o || !parts) return 0;
    for (k = 0; k < n_parts; k++) {
        int64_t n = parts[k] ? parts[k]->n_samples : 0;
        if (!val && o->val_fraction > 0.0f) n -= (int64_t)((double)n * o->val_fraction); /* as the run holds out */
        if (n > 0) total += part_batches(o, n, &bs, &used);
    }
    return total;
}

void nmz__schedule_shares(nmz_schedule schedule, int is_text, int has_blocks, float *min_lr_fraction,
                          float *warmup_fraction) {
    int wc = schedule == NMZ_SCHED_WARMUP_COSINE;
    *min_lr_fraction = wc && has_blocks ? 0.1f : 0.0f;
    *warmup_fraction = wc && is_text ? 0.05f : 0.0f;
}

/* A run's warm-up or end rate set by the caller wins over the share stored with the model: options copied from the
 * stored configuration with warmup_steps (or min_lr) changed and warmup_fraction (or min_lr_fraction) left as stored
 * set the share aside for this run. A program written before the shares existed sets the absolute values alone. */
static void explicit_values_win(const nmz_train_opts *stored, nmz_train_opts *o) {
    if (o->warmup_fraction > 0.0f && o->warmup_fraction == stored->warmup_fraction &&
        o->warmup_steps != stored->warmup_steps)
        o->warmup_fraction = 0.0f;
    if (o->min_lr_fraction > 0.0f && o->min_lr_fraction == stored->min_lr_fraction && o->min_lr != stored->min_lr)
        o->min_lr_fraction = 0.0f;
}

void nmz_train_resolve(nmz_train_opts *o, int64_t updates) {
    if (!o) return;
    if (o->min_lr_fraction > 0.0f) o->min_lr = o->learning_rate * o->min_lr_fraction;
    if (o->warmup_fraction > 0.0f) {
        int64_t w = (int64_t)floor((double)o->warmup_fraction * (double)updates + 0.5);
        if (w < 10) w = 10;
        if (w > updates) w = updates;
        o->warmup_steps = w > 0 ? w : 0;
    }
    o->min_lr_fraction = o->warmup_fraction = 0.0f;
}

/* x rounded to the nearest whole number, halfway cases away from 0, as lround (whose long is 32 bits on Windows) */
static int64_t round_to_int64(double x) {
    if (!(x < 9.2e18)) return INT64_MAX; /* (and NaN) */
    if (x <= -9.2e18) return -INT64_MAX;
    return (int64_t)llround(x);
}

/* "part K of N: " before a message about one of several parts */
static nmz_status part_fail(nmz_status s, int k, int np) {
    if (np < 2) return s;
    return nmz__fail(s, "part %d of %d: %s", k + 1, np, nmz_last_error());
}

/* where a run's updates are in its schedule: the whole of it, or a share of a plan's (schedule_from, schedule_span).
 * The plan's updates are counted in this run's: its updates over its share */
typedef struct {
    nmz_train_opts o; /* the options the rates come from: the plan's epochs (cosine by epoch) */
    int64_t per_epoch;   /* updates an epoch of this run */
    int64_t from, total; /* the updates of the schedule before this run, and all of them */
    int epochs;       /* the schedule's epochs */
} sched_place;

int64_t nmz_train_schedule_updates(const nmz_train_opts *o, int64_t batches_per_epoch) {
    int64_t acc, run, total;
    if (!o || batches_per_epoch < 1) return 0;
    acc = o->accumulate > 1 ? o->accumulate : 1;
    run = batches_per_epoch / acc + (batches_per_epoch % acc != 0); /* (no sum that could overflow) */
    run = o->max_epochs > 0 && run > INT64_MAX / o->max_epochs ? INT64_MAX : run * o->max_epochs;
    total = o->schedule_span > 0.0f ? round_to_int64((double)run / o->schedule_span) : run;
    return total > run ? total : run;
}

/* per_epoch: the run's updates an epoch */
static sched_place schedule_place(const nmz_train_opts *o, int64_t per_epoch) {
    sched_place p;
    int64_t run = o->max_epochs > 0 && per_epoch > INT64_MAX / o->max_epochs ? INT64_MAX : per_epoch * o->max_epochs;
    memset(&p, 0, sizeof p);
    p.per_epoch = per_epoch > 0 ? per_epoch : 1;
    p.total = run;
    p.epochs = o->max_epochs;
    if (o->schedule_span > 0.0f) {
        p.total = round_to_int64((double)run / o->schedule_span);
        if (p.total < run) p.total = run;
        p.from = round_to_int64((double)o->schedule_from * (double)p.total);
        if (p.from > p.total - run) p.from = p.total - run;
        { /* (a tiny share: a plan of more epochs than an int holds counts INT_MAX, the most nmz_schedule_lr takes) */
            int64_t e = round_to_int64((double)o->max_epochs / o->schedule_span);
            p.epochs = e > INT_MAX ? INT_MAX : (int)e;
        }
        if (p.epochs < o->max_epochs) p.epochs = o->max_epochs;
    }
    return p;
}

/* the rate of the run's update u (1-based) */
static float place_lr(const sched_place *p, int64_t u) {
    return nmz_schedule_lr_step(&p->o, p->from + u, p->total, p->per_epoch);
}

/* a run's start, before anything is made: its options (*o: opts as the net's own settings complete them) checked, its
 * data sets checked against the net, the net on the selected backend; *most: the most samples a pass sees */
static nmz_status train_begin(nmz_net *net, const nmz_dataset *const *parts, int n_parts, const nmz_dataset *val,
                              const nmz_train_opts *opts, nmz_train_opts *o, int64_t *most) {
    nmz_status s;
    int k;
    *most = 0;
    if (!net) return nmz__fail(NMZ_ERR_ARG, "net is NULL");
    if (net->inference_only) return nmz__fail(NMZ_ERR_STATE, NMZ__INFERENCE_ONLY);
    if (!parts || n_parts < 1) return nmz__fail(NMZ_ERR_ARG, "no training data");
    *o = opts ? *opts : net->train;
    explicit_values_win(&net->train, o);
    if ((s = nmz__train_opts_validate(o)) != NMZ_OK) return s;
    if ((s = nmz_net_build(net)) != NMZ_OK) return s;
    if ((s = nmz__loss_check_links(net)) != NMZ_OK) return s; /* no sigmoid before a bce or ce head */
    for (k = 0; k < n_parts; k++) /* missing values (empty or nan cells) are read as NaN; training cannot use them */
        if ((s = missing_values(parts[k], k, n_parts)) != NMZ_OK) return s;
    if (val && (s = missing_values(val, -1, 1)) != NMZ_OK) return s;
    for (k = 0; k < n_parts; k++)
        if ((s = nmz__net_check_dataset(net, parts[k])) != NMZ_OK) return part_fail(s, k, n_parts);
    for (k = 0; k < n_parts; k++) nmz__dataset_set_part(parts[k], k); /* each file its own draws */
    nmz__net_backend(net);
    for (k = 0; k < n_parts; k++) /* the most samples a pass sees */
        if (parts[k]->n_samples > *most) *most = parts[k]->n_samples;
    if (val && val->n_samples > *most) *most = val->n_samples;
    return NMZ_OK;
}

/* what a run of these parts needs, by part (o: as train_begin gave it; device: 1 the device's memory, 0 the host's,
 * -1 where the net computes, as the room says) */
static void train_memory_parts(nmz_net *net, const nmz_dataset *const *parts, int n_parts, const nmz_dataset *val,
                               const nmz_train_opts *o, int64_t most, int device, nmz_train_memory *m) {
    nmz__run_shape rs;
    int k, run_epochs = o->max_epochs - (o->resume_epoch > 0 ? o->resume_epoch : 1) + 1, copy_best, passes;
    memset(&rs, 0, sizeof rs);
    if (device < 0) nmz__memory_room(&device);
    copy_best = (val || o->val_fraction > 0.0f) && (run_epochs > 1 || epoch_pass_forced()); /* (as the run) */
    rs.measured = nmz__train_measures(net, o, parts, n_parts);
    rs.validates = val || o->val_fraction > 0.0f;
    rs.evaluates = !rs.measured;
    passes = rs.evaluates || rs.validates;
    rs.batches = nmz_train_batches(o, parts, n_parts, val);
    for (k = 0; k < n_parts; k++) {
        if (parts[k]->n_samples > rs.train_rows) rs.train_rows = parts[k]->n_samples;
        if (!val && o->val_fraction > 0.0f) rs.val_rows += (int64_t)((double)parts[k]->n_samples * o->val_fraction);
    }
    if (val) rs.val_rows = val->n_samples;
    nmz__train_parts(net, o, parts[0], most, copy_best, passes, device, &rs, m);
    m->epochs = run_epochs;
    m->measured = rs.measured;
    m->passes = passes;
    m->copy_best = copy_best;
}

nmz_status nmz_net_train_check(nmz_net *net, const nmz_dataset *const *parts, int n_parts, const nmz_dataset *val,
                               const nmz_train_opts *opts, nmz_train_memory *out) {
    nmz_train_opts o;
    nmz_train_memory m;
    nmz_status s;
    int64_t most = 0;
    memset(&m, 0, sizeof m);
    if (out) memset(out, 0, sizeof *out);
    if ((s = train_begin(net, parts, n_parts, val, opts, &o, &most)) != NMZ_OK) return s;
    train_memory_parts(net, parts, n_parts, val, &o, most, -1, &m);
    s = nmz__train_parts_check(&m);
    if (out) *out = m;
    return s;
}

nmz_status nmz_net_train_parts(nmz_net *net, const nmz_dataset *const *parts, int n_parts, const nmz_dataset *val,
                               const nmz_train_opts *opts, const nmz_parts_opts *po, nmz_train_result *result) {
    nmz_train_opts o;
    nmz_train_result res;
    nmz_tensor xb = NMZ_TENSOR_EMPTY, tb = NMZ_TENSOR_EMPTY, best = NMZ_TENSOR_EMPTY;
    part *pt = NULL;
    int64_t *perm = NULL, *counts = NULL, e, max_n = 0, n_val_total = 0, n_total = 0, most = 0, n_batches = 0;
    int *order = NULL, epoch, i, k;
    double *val_auc = NULL, *val_acc = NULL; /* each epoch's AUC and accuracy per output */
    double *vp_loss = NULL, *vp_acc = NULL;  /* each validation part's loss and accuracy (val_part_rows) */
    int best_epoch = 0, keep_best = 0, has_val, shuffle_parts = po && po->shuffle_parts && n_parts > 1;
    int mid_epoch = 0; /* stopped inside an epoch: the weights are past the last measured epoch's */
    int run_epochs, copy_best; /* the epochs this run trains; the best epoch's weights copied (more than one) */
    int measures;              /* its one epoch measured as it trains */
    measured ms;               /* a run of one epoch: the epoch measured as it trains */
    nmz_train_memory mem;      /* what it needs, by part */
    int64_t acc;       /* mini-batches an update (accumulate) */
    sched_place sched; /* where the run's updates are in its schedule */
    size_t reserve = 0; /* on a device: the run's own memory there, kept free of resident data */
    double bl = 0.0, best_val = HUGE_VAL, best_loss = NAN, best_acc = NAN, best_val_acc = NAN, best_psnr[2] = {NAN, NAN};
    nmz__phase ph;
    float *best_stats = NULL; /* batchnorm running statistics of the best epoch */
    size_t best_stats_len = 0;
    resident rv;
    nmz_rng prng;
    nmz__resume_state rs; /* the checkpoint this run goes on from (resuming) */
    nmz_rng rng_ckpt;     /* the net's generator as the checkpoint left it */
    int resuming;
    nmz_status s;
    step_graphs sg; /* graphs of a training step */
    step_queue sq;  /* their steps queued without waiting */
    memset(&sg, 0, sizeof sg); /* (NMZ_TENSOR_EMPTY is all zeros) */
    memset(&sq, 0, sizeof sq);
    memset(&rv, 0, sizeof rv);
    memset(&res, 0, sizeof res);
    memset(&ph, 0, sizeof ph);
    memset(&ms, 0, sizeof ms);
    res.loss = res.accuracy = res.val_loss = res.val_accuracy = res.psnr = res.val_psnr = NAN;
    if ((s = train_begin(net, parts, n_parts, val, opts, &o, &most)) != NMZ_OK) return s;
    run_epochs = o.max_epochs - (o.resume_epoch > 0 ? o.resume_epoch : 1) + 1;
    copy_best = (val || o.val_fraction > 0.0f) && (run_epochs > 1 || epoch_pass_forced()); /* one: it is the best */
    measures = nmz__train_measures(net, &o, parts, n_parts);
    train_memory_parts(net, parts, n_parts, val, &o, most, -1, &mem);
    if ((s = nmz__train_parts_check(&mem)) != NMZ_OK)
        return s; /* before anything is made (nmz_net_train_check makes the same check) */
    /* the gradients and the optimizer's state, made before the first batch (a model file's state of this optimizer
     * read back: training resumes where it stopped) */
    if ((s = nmz__net_grads(net)) != NMZ_OK ||
        (s = nmz__net_moments(net, (int)o.optimizer, net->opt_kind == (int)o.optimizer)) != NMZ_OK)
        return s;
    if (val) { /* a separate validation set: all of every part trains, val_fraction is ignored */
        if ((s = nmz__net_check_dataset(net, val)) != NMZ_OK) return s;
        if (val->n_samples < 1) return nmz__fail(NMZ_ERR_ARG, "the validation data set is empty");
    }
    if (o.n_val_parts > 0) { /* (round 6a) a validation set joined from parts: each part's loss too */
        int64_t sum = 0;
        if (!val || !o.val_part_rows)
            return nmz__fail(NMZ_ERR_ARG, "The rows of the validation parts are given, but no validation set to cut "
                             "into them.");
        for (i = 0; i < o.n_val_parts; i++) {
            if (o.val_part_rows[i] < 0) return nmz__fail(NMZ_ERR_ARG, "A validation part has a negative number of rows.");
            sum += o.val_part_rows[i];
        }
        if (sum != val->n_samples)
            return nmz__fail(NMZ_ERR_ARG, "The validation parts have %" PRId64 " row%s together, but the validation set "
                             "has %" PRId64 ".", sum, sum == 1 ? "" : "s", val->n_samples);
        vp_loss = malloc((size_t)o.n_val_parts * sizeof *vp_loss);
        vp_acc = malloc((size_t)o.n_val_parts * sizeof *vp_acc);
        if (!vp_loss || !vp_acc) {
            free(vp_loss);
            free(vp_acc);
            return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        }
    }
    pt = calloc((size_t)n_parts, sizeof *pt);
    order = malloc((size_t)n_parts * sizeof *order);
    counts = malloc((size_t)n_parts * sizeof *counts);
    if (!pt || !order || !counts) {
        s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        goto done;
    }
    for (k = 0; k < n_parts; k++) {
        const nmz_dataset *ds = parts[k];
        int64_t n_val = 0;
        if (!val && o.val_fraction > 0.0f) { /* the LAST n_val samples of each part validate */
            n_val = (int64_t)((double)ds->n_samples * o.val_fraction);
            if (n_val < 1 || n_val >= ds->n_samples) {
                s = part_fail(nmz__fail(NMZ_ERR_ARG, "a validation fraction of %g leaves no training or no validation "
                                                     "samples (%" PRId64 " samples)", (double)o.val_fraction,
                                        ds->n_samples),
                              k, n_parts);
                goto done;
            }
        }
        /* a model with classes checked each part's against its own (nmz__net_check_dataset); without, the parts agree */
        if (k > 0 && net->n_classes == 0 && ds->n_classes != parts[0]->n_classes) {
            s = part_fail(nmz__fail(NMZ_ERR_SHAPE, "%d classes, but the first part has %d", ds->n_classes,
                                    parts[0]->n_classes), k, n_parts);
            goto done;
        }
        for (i = 0; k > 0 && net->n_classes == 0 && i < ds->n_classes; i++)
            if (strcmp(ds->class_names[i], parts[0]->class_names[i])) {
                s = part_fail(nmz__fail(NMZ_ERR_SHAPE, "class %d is '%s', but '%s' in the first part", i + 1,
                                        ds->class_names[i], parts[0]->class_names[i]), k, n_parts);
                goto done;
            }
        pt[k].ds = ds;
        if (n_val > 0 && ds->items && ds->y_index && ds->x && !ds->lazy) { /* random validation rows */
            if ((s = shuffled_copy(net, ds, &pt[k].own)) != NMZ_OK) goto done;
            pt[k].ds = pt[k].own;
            res.val_random = 1;
        }
        pt[k].n_val = n_val;
        pt[k].n = ds->n_samples - n_val;
        counts[k] = pt[k].n;
        order[k] = k;
        n_val_total += n_val;
        n_total += pt[k].n;
        if (pt[k].n > max_n) max_n = pt[k].n;
    }
    has_val = val != NULL || n_val_total > 0;
    res.n_train = n_total;
    res.n_val = val ? val->n_samples : n_val_total;
    if (net->norm != NMZ_NORM_NONE && !net->norm_fitted) { /* fitted once, on the training samples of the run */
        if ((s = nmz_net_fit_normalization_parts(net, parts, counts, n_parts)) != NMZ_OK) goto done;
        res.norm_fit_rows = n_total;
    }
    {
        const nmz_dataset *ds = parts[0];
        if (ds->n_classes == ds->n_outputs && ds->n_classes > 0 && net->n_classes == 0)
            if ((s = nmz_net_set_class_names(net, ds->n_classes, (const char *const *)ds->class_names)) != NMZ_OK)
                goto done;
        if (ds->vocab && !net->vocab && (s = nmz_net_set_vocab(net, ds->vocab)) != NMZ_OK) goto done;
    }
    for (k = 0; k < n_parts; k++) {
        part *p = &pt[k];
        p->n_batches = part_batches(&o, p->n, &p->bs, &p->used);
        n_batches += p->n_batches;
    }
    acc = o.accumulate > 1 ? o.accumulate : 1;
    sched = schedule_place(&o, n_batches / acc + (n_batches % acc != 0));
    nmz_train_resolve(&o, sched.total); /* the schedule's fractions: of this run, or of the plan it is a share of */
    sched.o = o;
    sched.o.max_epochs = sched.epochs;
    perm = malloc((size_t)max_n * sizeof *perm);
    if (!perm) {
        s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        goto done;
    }
    keep_best = has_val; /* the best validation epoch's weights are what the run leaves (patience or not) */
    copy_best = copy_best && has_val;
    if (copy_best) { /* ... a copy of them, unless the run has one epoch: its weights are those */
        int64_t total = nmz_net_param_count(net) + 1;
        if ((s = nmz_tensor_reshape(&best, 1, &total)) != NMZ_OK) goto done;
    }
    /* on a device: the data sets live there for the whole run, as far as they leave the run's own memory free (the
     * check above counted the device's free memory for the run, not for them) */
    if (!net->be->host_memory) { /* (the gradients and the state are there now: the rest) */
        train_memory_parts(net, parts, n_parts, val, &o, most, 1, &mem);
        reserve = mem.need;
    }
    for (k = 0; k < n_parts && s == NMZ_OK; k++) resident_load(net, pt[k].ds, &pt[k].rd, reserve, &s);
    if (s == NMZ_OK && val) resident_load(net, val, &rv, reserve, &s);
    if (s != NMZ_OK) goto done;
    ms.on = measures; /* (as the memory check counted it) */
    for (k = 0; k < n_parts && ms.on && !net->be->host_memory; k++) /* masked rows on the host: the pass counts them */
        if (pt[k].ds->masked && !ids_targets(net, pt[k].ds, &pt[k].rd)) ms.on = 0; /* (not resident: the pass) */
    if (ms.on && !net->be->host_memory) { /* the counts kept on the device, one a mini-batch */
        ms.device = 1;
        if ((s = net->be->keep_begin(net->be, (size_t)n_batches + 1)) != NMZ_OK) goto done;
    }
    if (shuffle_parts) nmz_rng_seed(&prng, po->seed, 0x9a27u); /* its own stream: the net's is untouched */
    if (shuffle_parts) /* resumed (2.3.0): the parts' order as the epochs before it drew it */
        for (epoch = 1; epoch < o.resume_epoch; epoch++)
            if (epoch >= po->shuffle_from)
                for (i = n_parts - 1; i > 0; i--) {
                    int j = (int)nmz_rng_below(&prng, (uint32_t)i + 1u), t = order[i];
                    order[i] = order[j];
                    order[j] = t;
                }
    /* a checkpoint's position (2.3.0): resumed there, the epoch's order is drawn again as it was, then the
     * generator goes on from the checkpoint's state; its measured sums and clipped count go on too */
    rs = net->resumed;
    rng_ckpt = net->rng;
    resuming = rs.valid && o.resume_epoch == rs.epoch && o.resume_batch == rs.batch;
    net->resumed.valid = 0;
    net->ckpt_request = 0;
    net->ckpt.valid = 0;
    if (o.on_phase) { /* the measuring passes reported (evaluate_range_ex) */
        ph.fn = o.on_phase;
        ph.user = o.user;
        net->phase = &ph;
    }

    for (epoch = o.resume_epoch > 0 ? o.resume_epoch : 1; epoch <= o.max_epochs; epoch++) {
        int64_t batch = 0, clipped = 0, in_group = 0, got = 0;
        int kk, use_graphs = 0, ids = 0;
        int64_t seen = 0, update = 0, skip = epoch == o.resume_epoch ? o.resume_batch : 0;
        float lr = place_lr(&sched, (int64_t)(epoch - 1) * sched.per_epoch + 1);
        nmz_epoch_info info;
        nmz_rng part_rng0; /* the net's generator before the part's shuffle (a checkpoint's) */
        if (resuming && epoch == rs.epoch) {
            clipped = rs.clipped;
            if (rs.measured && ms.on) {
                ms.sum = rs.sum;
                ms.weight = rs.weight;
                ms.right = rs.right; /* (the device's counts so far among them) */
                ms.rows = rs.rows;
            }
        }
        if (shuffle_parts && epoch >= po->shuffle_from) /* before shuffle_from: the listed order */
            for (i = n_parts - 1; i > 0; i--) { /* Fisher–Yates over the parts */
                int j = (int)nmz_rng_below(&prng, (uint32_t)i + 1u), t = order[i];
                order[i] = order[j];
                order[j] = t;
            }
        for (kk = 0; kk < n_parts; kk++) {
            part *p = &pt[order[kk]];
            const nmz_dataset *ds = p->ds;
            int64_t n = p->n, bs = p->bs, used = p->used, start;
            int mode = ms.on ? accuracy_mode(net, ds) : 0;
            const int at_ckpt = resuming && epoch == rs.epoch && kk == rs.part; /* the checkpoint's part */
            if (at_ckpt && !o.carry_state) net->rng = rs.rng0; /* its order drawn again, as it was */
            part_rng0 = net->rng;
            if (o.carry_state) {
                int64_t nb = used / bs, j, r;
                for (j = 0; j < nb; j++)
                    for (r = 0; r < bs; r++) perm[j * bs + r] = r * nb + j;
                nmz_net_reset_state(net);
            } else {
                /* each epoch's order depends only on the PRNG state, so training for
                 * 5 + 5 epochs (even across save/load) equals training for 10 */
                for (e = 0; e < n; e++) perm[e] = e;
                if (o.shuffle)
                    for (e = n - 1; e > 0; e--) { /* Fisher–Yates */
                        int64_t j = nmz__rng_index(&net->rng, e + 1), t = perm[e];
                        perm[e] = perm[j];
                        perm[j] = t;
                    }
            }
            if (at_ckpt) net->rng = rng_ckpt; /* then on as the checkpoint left it */
            if (p->rd.x && (s = resident_order(&p->rd, perm, used)) != NMZ_OK) goto done;
            net->training = 1;
            net->carry = o.carry_state != 0;
            net->train_batch = bs;
            graphs_drop(net->be, &sg); /* a part's graphs are recorded in each epoch */
            use_graphs = !sg.failed && graphable(net, &o, p);
            ids = ids_targets(net, ds, &p->rd);
            net->right_mode = ms.device ? mode : 0; /* (before the step's graphs are recorded) */
            sq.next = sq.done = 0; /* (the last part's steps were all read) */
            sq.on = use_graphs && steps_queue_ok(net, &o) && net->be->step_reset(net->be) == NMZ_OK;
            sq.used |= sq.on;
            for (start = 0; start < used; start += bs) {
                int64_t b = used - start < bs ? used - start : bs;
                int ran = 0, last;
                double gnorm = NAN, scale = 1.0;
                seen++; /* the epoch's mini-batches, this one counted */
                if (!in_group++) /* an update's first mini-batch: its rate */
                    lr = place_lr(&sched, (int64_t)(epoch - 1) * sched.per_epoch + ++update);
                last = in_group == acc || seen == n_batches; /* the update's last mini-batch */
                if (last) in_group = 0;
                if (seen <= skip) { /* resumed: done before the checkpoint */
                    batch++;
                    if (last) got = 0;
                    continue;
                }
                if (use_graphs && sq.on && !sg.failed && sg.fb && sg.opt && b == bs) { /* queued */
                    if ((s = graph_step_queue(net, &o, lr, &p->rd, start, b, &sg, &sq, ++batch,
                                              ms.on ? batch_weight(ds, perm, start, b) : 0.0)) != NMZ_OK ||
                        (s = steps_read(net, &sq, sq.next - 1, &o, epoch, n_batches, &res.stopped, &ms)) != NMZ_OK)
                        goto done;
                    measure_step(&ms, net, ds, perm, start, b, mode, NULL, NULL); /* (its loss: steps_read) */
                    sg.warm++;
                    if (res.stopped) { /* the step queued behind has run: read without its callback */
                        if ((s = steps_read(net, &sq, sq.next, &o, epoch, n_batches, &res.stopped, &ms)) != NMZ_OK) goto done;
                        goto stopped;
                    }
                    if (net->ckpt_request && o.on_checkpoint && seen < n_batches) { /* the queue read first: */
                        if ((s = steps_read(net, &sq, sq.next, &o, epoch, n_batches, &res.stopped, &ms)) != NMZ_OK)
                            goto done; /* the weights hold this batch's step, and no later one */
                        if (res.stopped) goto stopped;
                        if ((s = checkpoint_now(net, &o, epoch, batch, n_batches, kk, &part_rng0, &ms, clipped,
                                                &res.stopped)) != NMZ_OK)
                            goto done;
                        if (res.stopped) goto stopped;
                    }
                    continue;
                }
                if (sq.next > sq.done) { /* a step that waits: the queued ones' losses first, in order */
                    if ((s = steps_read(net, &sq, sq.next, &o, epoch, n_batches, &res.stopped, &ms)) != NMZ_OK) goto done;
                    if (res.stopped) goto stopped;
                }
                if ((s = batch_shapes(net, ds, b, ids, &xb, &tb)) != NMZ_OK) goto done;
                if (use_graphs && !sg.failed && b == bs && sg.warm >= 1) { /* the graphs */
                    s = graph_step(net, &o, lr, ds, &p->rd, start, b, ids, &sg, &xb, &tb, &bl, &sq);
                    if (s == NMZ_ERR_UNSUPPORTED) {
                        sg.failed = 1; /* this batch, and the rest of the run, op by op */
                    } else if (s != NMZ_OK) {
                        if (s == NMZ_ERR_NUMERIC)
                            nmz__fail(s, "loss became NaN/Inf in epoch %d — the learning rate (%g) is probably too high",
                                      epoch, (double)o.learning_rate);
                        goto done;
                    } else {
                        ran = 1;
                        measure_step(&ms, net, ds, perm, start, b, mode, &bl, NULL);
                    }
                }
                if (use_graphs && b == bs) sg.warm++;
                if (!ran) {
                if (p->rd.x)
                    s = resident_gather(ds, &p->rd, 1, start, b, ids, &xb, &tb);
                else
                    s = gather(ds, perm, start, b, &xb, &tb, 1);
                if (s != NMZ_OK) goto done;
                if ((s = nmz__net_forward(net, &xb, 1, NULL)) != NMZ_OK) goto done;
                if (ds->masked && !ids) { /* one-hot rows: the batch's counted targets (class ids count their own) */
                    net->loss_count = counted_targets(ds, perm, start, b);
                    if (net->loss_count <= 0.0) net->loss_count = 1.0; /* nothing counted: zero, not NaN */
                }
                net->keep_grads = got > 0; /* accumulating: added to the update's mini-batches before */
                s = ids ? nmz__net_backward_ids(net, &tb, &bl) : nmz_net_backward(net, &tb, &bl);
                net->keep_grads = 0;
                net->loss_count = 0.0;
                if (s != NMZ_OK) {
                    if (s == NMZ_ERR_NUMERIC)
                        nmz__fail(s, "loss became NaN/Inf in epoch %d — the learning rate (%g) is probably too high",
                                  epoch, (double)o.learning_rate);
                    goto done;
                }
                got++;
                measure_step(&ms, net, ds, perm, start, b, mode, &bl, &tb);
                if (last) { /* the update: the mean gradient of its mini-batches */
                    if (got > 1 && (s = nmz__net_scale_grads(net, 1.0 / (double)got)) != NMZ_OK) goto done;
                    got = 0;
                    if (o.clip_norm > 0.0f) {
                        if ((s = nmz_net_clip_gradients(net, o.clip_norm, &gnorm, &scale)) != NMZ_OK) goto done;
                        clipped += scale < 1.0;
                    }
                    if ((s = nmz_net_optimizer_step(net, &o, lr)) != NMZ_OK) goto done;
                }
                }
                ++batch;
                if (o.on_batch) {
                    nmz_batch_info bi;
                    bi.epoch = epoch;
                    bi.batch = batch;
                    bi.n_batches = n_batches;
                    bi.loss = bl;
                    bi.grad_norm = gnorm;
                    bi.clipped = scale < 1.0;
                    bi.learning_rate = lr;
                    if (o.on_batch(&bi, o.user)) {
                        res.stopped = 1;
                        goto stopped;
                    }
                }
                if (last && net->ckpt_request && o.on_checkpoint && seen < n_batches) { /* at the update's end */
                    if ((s = checkpoint_now(net, &o, epoch, batch, n_batches, kk, &part_rng0, &ms, clipped,
                                            &res.stopped)) != NMZ_OK)
                        goto done;
                    if (res.stopped) goto stopped;
                }
            }
            if (sq.next > sq.done) { /* the part's last queued steps */
                if ((s = steps_read(net, &sq, sq.next, &o, epoch, n_batches, &res.stopped, &ms)) != NMZ_OK) goto done;
                if (res.stopped) goto stopped;
            }
        }
        net->training = 0;
        net->carry = 0;
        net->right_mode = 0;
        net->ckpt_request = 0; /* asked for in its last update: on_epoch comes now */
        nmz_net_reset_state(net);
        /* the epoch measured: its loss over the training data, then over the validation data (on_phase sees both);
         * a run of one epoch: as it trained (measured_result), the validation the same */
        if (ms.on && ms.weight > 0.0) {
            if ((s = measured_result(net, &ms, &res)) != NMZ_OK) goto done;
        } else {
            if (phase_begin(net, epoch, NMZ_PHASE_EVALUATING, n_total)) goto stop_measuring;
            if ((s = evaluate_parts(net, pt, n_parts, 0, o.carry_state, &res.loss, &res.accuracy, &res.psnr)) != NMZ_OK)
                goto done;
            if (phase_end(net)) goto stop_measuring;
        }
        if (has_val && phase_begin(net, epoch, NMZ_PHASE_VALIDATING, res.n_val)) goto stop_measuring;
        if (val) {
            double p[2];
            if ((s = vp_loss ? evaluate_val_parts(net, val, &rv, o.val_part_rows, o.n_val_parts, o.carry_state,
                                                  &res.val_loss, &res.val_accuracy, p, vp_loss, vp_acc)
                             : evaluate_range(net, val, &rv, 0, val->n_samples, o.carry_state, &res.val_loss,
                                              &res.val_accuracy, p)) != NMZ_OK)
                goto done;
            res.val_psnr = p[0];
        } else if (n_val_total &&
                   (s = evaluate_parts(net, pt, n_parts, 1, o.carry_state, &res.val_loss, &res.val_accuracy,
                                       &res.val_psnr)) != NMZ_OK) {
            goto done;
        }
        if (has_val && phase_end(net)) goto stop_measuring;
        info.val_auc = info.val_output_accuracy = NULL;
        info.n_val_auc = 0;
        if (o.output_metrics && has_val && NMZ__HOST_LOSS(net->loss)) { /* the bce outputs' AUC */
            int64_t cols = nmz__net_out_cols(net);
            int nr = val ? 1 : n_parts, q;
            const nmz_dataset **vd = malloc((size_t)nr * sizeof *vd);
            int64_t *vf = malloc((size_t)nr * sizeof *vf), *vc = malloc((size_t)nr * sizeof *vc);
            double *a = realloc(val_auc, (size_t)cols * sizeof *a), *c = realloc(val_acc, (size_t)cols * sizeof *c);
            if (a) val_auc = a;
            if (c) val_acc = c;
            if (vd && vf && vc && a && c) {
                for (q = 0; q < nr; q++) {
                    vd[q] = val ? val : pt[q].ds;
                    vf[q] = val ? 0 : pt[q].n;
                    vc[q] = val ? val->n_samples : pt[q].n_val;
                }
                if (nmz__output_auc_ranges(net, vd, vf, vc, nr, o.batch_size, val_auc, val_acc, cols) > 0) {
                    info.val_auc = val_auc;
                    info.val_output_accuracy = val_acc;
                    info.n_val_auc = cols;
                }
            }
            free(vd);
            free(vf);
            free(vc);
        }
        res.epochs = epoch;
        if (!isfinite(res.loss)) {
            s = nmz__fail(NMZ_ERR_NUMERIC, "loss became NaN/Inf in epoch %d — the learning rate (%g) is probably too high",
                          epoch, (double)o.learning_rate);
            goto done;
        }
        info.epoch = epoch;
        info.learning_rate = lr;
        info.loss = res.loss;
        info.accuracy = res.accuracy;
        info.val_loss = res.val_loss;
        info.val_accuracy = res.val_accuracy;
        info.psnr = res.psnr;
        info.val_psnr = res.val_psnr;
        info.clipped_batches = clipped;
        info.measured_in_training = res.measured_in_training;
        info.val_part_loss = vp_loss;
        info.val_part_accuracy = vp_acc;
        info.n_val_parts = vp_loss ? o.n_val_parts : 0;
        info.improved = has_val && res.val_loss < best_val;
        if (info.improved) {
            best_val = res.val_loss;
            best_epoch = epoch;
            best_loss = res.loss; /* the epoch as measured: the same weights give these again */
            best_acc = res.accuracy;
            best_val_acc = res.val_accuracy;
            best_psnr[0] = res.psnr;
            best_psnr[1] = res.val_psnr;
            if (copy_best && ((s = params_copy(net, &best, 1)) != NMZ_OK ||
                              (s = stats_copy(net, &best_stats, &best_stats_len, 1)) != NMZ_OK))
                goto done;
        }
        /* huber, gaussian_nll, heads: 0 = no target (a Gaussian NLL goes below 0) */
        if (res.loss <= o.target_loss && !(NMZ__HOST_LOSS(net->loss) && o.target_loss == 0)) res.converged = 1;
        if (o.on_epoch && o.on_epoch(&info, o.user)) res.stopped = 1;
        if (res.converged || res.stopped) break;
        if (keep_best && o.patience > 0 && epoch - best_epoch >= o.patience) { /* early stopping */
            res.early_stopped = epoch < o.max_epochs;
            break;
        }
    }
    goto stopped;
stop_measuring: /* on_phase asked to stop while an epoch was measured: it is not counted */
    res.stopped = 1;
    res.epochs = epoch - 1;
stopped: /* the run ends (all its epochs, a target, a stop, early stopping): with a validation set, at the best epoch */
    mid_epoch = res.stopped && res.epochs < epoch && epoch <= o.max_epochs;
    if (copy_best && best_epoch > 0 && (mid_epoch || best_epoch != res.epochs)) { /* go back to the best weights */
        if ((s = params_copy(net, &best, 0)) != NMZ_OK) goto done;
        if ((s = stats_copy(net, &best_stats, &best_stats_len, 0)) != NMZ_OK) goto done;
        res.loss = best_loss; /* as measured at that epoch: no pass again */
        res.accuracy = best_acc;
        res.val_loss = best_val;
        res.val_accuracy = best_val_acc;
        res.psnr = best_psnr[0];
        res.val_psnr = best_psnr[1];
    }
    if (keep_best) res.best_epoch = best_epoch;
    s = NMZ_OK;
done:
    if (sq.next > sq.done) (void)net->be->sync(net->be); /* (an error) nothing queued runs after the return */
    nmz__fast_pool_release(); /* the run's work space goes back (another run's in use stays) */
    if (sq.used) (void)net->be->step_reset(net->be);   /* the backend's stop off */
    net->training = 0;
    net->carry = 0;
    net->right_mode = 0;
    net->phase = NULL;
    nmz_net_reset_state(net);
    graphs_drop(net->be, &sg);
    nmz_tensor_free(&sg.idx);
    for (k = 0; pt && k < n_parts; k++) {
        resident_free(&pt[k].rd);
        own_free(pt[k].own);
    }
    resident_free(&rv);
    if (s == NMZ_ERR_NOMEM) nmz__net_drop_buffers(net); /* a retry with a smaller batch starts from nothing */
    free(perm);
    free(pt);
    free(order);
    free(counts);
    free(best_stats);
    free(val_auc);
    free(vp_loss);
    free(vp_acc);
    free(val_acc);
    nmz_tensor_free(&best);
    nmz_tensor_free(&xb);
    nmz_tensor_free(&tb);
    if (result) *result = res;
    return s;
}
