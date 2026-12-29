/* test_checkpoint.c — checkpoints inside an epoch (since 2.3.0): asked for with nmz_train_checkpoint_request, taken
 * at an update's end and given to on_checkpoint, whose file holds the position and what a resume needs. A run that
 * stops at a checkpoint and goes on from its file (resume_epoch, resume_batch at nmz_net_checkpoint_position) ends
 * with the same file, byte for byte, and the same result as the run without the stop: with dropout (the generator
 * goes on as it was), a shuffled epoch (its order drawn again), accumulated updates (the checkpoint at the update's
 * end), several epochs, parts in a shuffled order, and a run of one epoch measured as it trains (its sums go on).
 * The program's own text (nmz_net_set_app_data) is kept in the file, read by a structure load too. */
#include "test.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* three classes of four inputs (class = the largest of x0 + x1, x2, x3), one-hot targets */
static nmz_dataset *class_data(int n, unsigned seed) {
    nmz_dataset *d = NULL;
    float *x = malloc((size_t)n * 4 * sizeof *x), *y = calloc((size_t)n * 3, sizeof *y);
    nmz_rng r;
    int i, k;
    if (!x || !y) {
        free(x);
        free(y);
        return NULL;
    }
    nmz_rng_seed(&r, seed, 7);
    for (i = 0; i < n; i++) {
        float s[3];
        for (k = 0; k < 4; k++) x[4 * i + k] = (float)nmz_rng_uniform(&r) * 2.0f - 1.0f;
        s[0] = x[4 * i] + x[4 * i + 1];
        s[1] = x[4 * i + 2];
        s[2] = x[4 * i + 3];
        y[3 * i + (s[0] >= s[1] && s[0] >= s[2] ? 0 : s[1] >= s[2] ? 1 : 2)] = 1.0f;
    }
    if (nmz_dataset_create(&d, n, 4, 3, x, y) != NMZ_OK) d = NULL;
    free(x);
    free(y);
    return d;
}

/* 4 -> 32 relu -> dropout 0.25 -> 3 softmax: the dropout draws from the net's generator every mini-batch */
static nmz_net *drop_net(void) {
    nmz_net *net = NULL;
    const int64_t in = 4;
    if (nmz_net_create(&net, 1, &in, 11) != NMZ_OK) return NULL;
    if (nmz_net_add_dense(net, 32, NMZ_ACT_RELU, NMZ_INIT_HE) != NMZ_OK || nmz_net_add(net, nmz_layer_dropout(0.25f)) ||
        nmz_net_add_dense(net, 3, NMZ_ACT_SOFTMAX, NMZ_INIT_XAVIER) != NMZ_OK ||
        nmz_net_set_loss(net, NMZ_LOSS_CROSS_ENTROPY) != NMZ_OK || nmz_net_build(net) != NMZ_OK) {
        nmz_net_free(net);
        return NULL;
    }
    return net;
}

static nmz_train_opts opts_of(int epochs, int accumulate) {
    nmz_train_opts o = nmz_train_defaults();
    o.max_epochs = epochs;
    o.batch_size = 8;
    o.learning_rate = 0.02f;
    o.optimizer = NMZ_OPT_ADAM;
    o.shuffle = 1;
    o.patience = 0;
    o.target_loss = 0.0;
    o.accumulate = accumulate;
    return o;
}

static int same_file(const char *a, const char *b) {
    FILE *fa = fopen(a, "rb"), *fb = fopen(b, "rb");
    int same = fa && fb, ca, cb;
    while (same) {
        ca = fgetc(fa);
        cb = fgetc(fb);
        if (ca != cb) same = 0;
        if (ca == EOF || cb == EOF) break;
    }
    if (fa) fclose(fa);
    if (fb) fclose(fb);
    return same;
}

/* the run asked for a checkpoint at mini-batch `at` of epoch `epoch`; on_checkpoint writes its file and (stop) ends
 * the run there, as a server stopped right after the checkpoint */
typedef struct asker {
    nmz_net *net;
    int epoch;
    int64_t at;
    int stop;
    const char *path;
    int taken;              /* on_checkpoint calls */
    nmz_checkpoint_info got; /* the last one's position */
    nmz_status saved;
} asker;

static int ask_batch(const nmz_batch_info *bi, void *user) {
    asker *a = (asker *)user;
    if (bi->epoch == a->epoch && bi->batch == a->at) nmz_train_checkpoint_request(a->net);
    return 0;
}

static int take_checkpoint(const nmz_checkpoint_info *ci, nmz_net *net, void *user) {
    asker *a = (asker *)user;
    a->taken++;
    a->got = *ci;
    if (a->path) a->saved = nmz_net_save(net, a->path);
    return a->stop;
}

/* the run without a stop (ref) against one stopped at a checkpoint and gone on from its file: the same final file
 * and result. parts: n_parts data sets (1: nmz_net_train_val with no validation); want: the position expected */
static void stop_and_go_on(const char *what, nmz_train_opts o, const nmz_dataset *const *parts, int n_parts, int epoch,
                           int64_t at, int64_t want) {
    const char *pr = test_path("t_ckpt_ref.nmz"), *pc = test_path("t_ckpt_mid.nmz"), *pf = test_path("t_ckpt_end.nmz");
    nmz_parts_opts po;
    nmz_net *ref = drop_net(), *run = drop_net(), *back = NULL;
    nmz_train_result rr, rs, rb;
    asker a;
    int e = 0;
    int64_t b = 0;
    memset(&po, 0, sizeof po);
    po.shuffle_parts = n_parts > 1;
    po.seed = 5;
    memset(&a, 0, sizeof a);
    CHECK(ref && run);
    if (!ref || !run) goto done;
    CHECK_OK(nmz_net_train_parts(ref, parts, n_parts, NULL, &o, &po, &rr));
    CHECK_OK(nmz_net_save(ref, pr));
    a.net = run;
    a.epoch = epoch;
    a.at = at;
    a.stop = 1;
    a.path = pc;
    o.on_batch = ask_batch;
    o.on_checkpoint = take_checkpoint;
    o.user = &a;
    CHECK_OK(nmz_net_train_parts(run, parts, n_parts, NULL, &o, &po, &rs));
    CHECK_MSG(a.taken == 1 && a.saved == NMZ_OK && rs.stopped && a.got.epoch == epoch && a.got.batch == want,
              "%s: %d checkpoint(s), at epoch %d batch %" PRId64 " (asked at %" PRId64 ", expected %" PRId64
              "), stopped %d", what, a.taken,
              a.got.epoch, a.got.batch, at, want, rs.stopped);
    CHECK_OK(nmz_net_load(&back, pc));
    if (!back) goto done;
    CHECK_MSG(nmz_net_checkpoint_position(back, &e, &b) && e == epoch && b == want,
              "%s: the file's position %d, %" PRId64, what, e, b);
    o.on_batch = NULL;
    o.on_checkpoint = NULL;
    o.user = NULL;
    o.resume_epoch = e;
    o.resume_batch = b;
    CHECK_OK(nmz_net_train_parts(back, parts, n_parts, NULL, &o, &po, &rb));
    CHECK_OK(nmz_net_save(back, pf));
    CHECK_MSG(same_file(pr, pf), "%s: gone on from the checkpoint, the same file as the run without a stop", what);
    CHECK_MSG(rb.loss == rr.loss && (rb.accuracy == rr.accuracy || (isnan(rb.accuracy) && isnan(rr.accuracy))) &&
                  rb.epochs == rr.epochs && rb.measured_in_training == rr.measured_in_training,
              "%s: loss %.17g against %.17g, accuracy %.17g against %.17g, epochs %d %d", what, rb.loss, rr.loss,
              rb.accuracy, rr.accuracy, rb.epochs, rr.epochs);
done:
    remove(pr);
    remove(pc);
    remove(pf);
    nmz_net_free(ref);
    nmz_net_free(run);
    nmz_net_free(back);
}

/* one epoch, measured as it trains: its loss and accuracy go on from the checkpoint's sums */
static void test_one_epoch(void) {
    nmz_dataset *d = class_data(100, 1); /* 13 mini-batches of 8 (the last of 4) */
    CHECK(d);
    if (d) stop_and_go_on("one epoch", opts_of(1, 1), (const nmz_dataset *const *)&d, 1, 1, 5, 5);
    nmz_dataset_free(d);
}

/* three epochs, the checkpoint in the second */
static void test_epochs(void) {
    nmz_dataset *d = class_data(100, 2);
    CHECK(d);
    if (d) stop_and_go_on("three epochs", opts_of(3, 1), (const nmz_dataset *const *)&d, 1, 2, 9, 9);
    nmz_dataset_free(d);
}

/* updates of 3 mini-batches: asked at the 4th, the checkpoint comes at the update's end, the 6th */
static void test_accumulate(void) {
    nmz_dataset *d = class_data(100, 3);
    CHECK(d);
    if (d) stop_and_go_on("accumulate 3", opts_of(2, 3), (const nmz_dataset *const *)&d, 1, 2, 4, 6);
    nmz_dataset_free(d);
}

/* three parts in a new order each epoch: in the second epoch, inside its second part */
static void test_parts(void) {
    nmz_dataset *d[3] = {class_data(32, 4), class_data(40, 5), class_data(24, 6)}; /* 4 + 5 + 3 mini-batches */
    CHECK(d[0] && d[1] && d[2]);
    if (d[0] && d[1] && d[2]) stop_and_go_on("shuffled parts", opts_of(3, 1), (const nmz_dataset *const *)d, 3, 2, 6, 6);
    nmz_dataset_free(d[0]);
    nmz_dataset_free(d[1]);
    nmz_dataset_free(d[2]);
}

/* asked in an epoch's last update: none (on_epoch comes then); asked with no on_checkpoint: none; either way the
 * run is the one without a request. A file saved outside a checkpoint has no position */
static void test_no_checkpoint(void) {
    nmz_dataset *d = class_data(100, 7);
    nmz_net *ref = drop_net(), *a = drop_net(), *b = drop_net(), *back = NULL;
    const char *pr = test_path("t_ckpt_nr.nmz"), *pa = test_path("t_ckpt_na.nmz"), *pb = test_path("t_ckpt_nb.nmz");
    nmz_train_opts o = opts_of(2, 1);
    nmz_train_result r;
    asker k;
    int e = -1;
    int64_t bt = -1;
    CHECK(d && ref && a && b);
    if (!d || !ref || !a || !b) goto done;
    CHECK_OK(nmz_net_train_val(ref, d, NULL, &o, &r));
    CHECK_OK(nmz_net_save(ref, pr));
    memset(&k, 0, sizeof k);
    k.net = a;
    k.epoch = 1;
    k.at = 13; /* the epoch's last */
    o.on_batch = ask_batch;
    o.on_checkpoint = take_checkpoint;
    o.user = &k;
    CHECK_OK(nmz_net_train_val(a, d, NULL, &o, &r));
    CHECK_MSG(k.taken == 0, "asked in the epoch's last update: %d checkpoint(s)", k.taken);
    CHECK_OK(nmz_net_save(a, pa));
    CHECK(same_file(pr, pa));
    k.net = b;
    k.at = 4;
    o.on_checkpoint = NULL;
    CHECK_OK(nmz_net_train_val(b, d, NULL, &o, &r));
    CHECK_OK(nmz_net_save(b, pb));
    CHECK_MSG(same_file(pr, pb), "asked with no on_checkpoint: the run as without");
    CHECK_OK(nmz_net_load(&back, pb));
    CHECK_MSG(back && !nmz_net_checkpoint_position(back, &e, &bt) && e == -1, "no position in an ordinary file");
done:
    remove(pr);
    remove(pa);
    remove(pb);
    nmz_net_free(ref);
    nmz_net_free(a);
    nmz_net_free(b);
    nmz_net_free(back);
    nmz_dataset_free(d);
}

/* the program's text: kept in the file, read back whole and as a structure; cleared, the file has none */
static void test_app_data(void) {
    nmz_net *net = drop_net(), *back = NULL, *st = NULL;
    const char *p = test_path("t_app_data.nmz"), *ps = test_path("t_app_data_s.nmz");
    char big[4098];
    CHECK(net);
    if (!net) return;
    CHECK(nmz_net_app_data(net) == NULL);
    CHECK_OK(nmz_net_set_app_data(net, "{\"job\":\"j12\",\"done\":true}"));
    CHECK_OK(nmz_net_save(net, p));
    CHECK_OK(nmz_net_save_ex(net, ps, NMZ_SAVE_STRUCTURE));
    CHECK_OK(nmz_net_load(&back, p));
    CHECK_OK(nmz_net_load_structure(&st, ps));
    CHECK(back && nmz_net_app_data(back) && !strcmp(nmz_net_app_data(back), "{\"job\":\"j12\",\"done\":true}"));
    CHECK(st && nmz_net_app_data(st) && !strcmp(nmz_net_app_data(st), "{\"job\":\"j12\",\"done\":true}"));
    nmz_net_free(back);
    back = NULL;
    memset(big, 'x', sizeof big - 1);
    big[sizeof big - 1] = '\0';
    CHECK_OK(nmz_net_set_app_data(net, big)); /* any length (it was at most 4096 bytes) */
    CHECK_OK(nmz_net_save(net, p));
    CHECK_OK(nmz_net_load(&back, p));
    CHECK(back && nmz_net_app_data(back) && !strcmp(nmz_net_app_data(back), big));
    nmz_net_free(back);
    back = NULL;
    CHECK_OK(nmz_net_set_app_data(net, ""));
    CHECK(nmz_net_app_data(net) == NULL);
    CHECK_OK(nmz_net_save(net, p));
    CHECK_OK(nmz_net_load(&back, p));
    CHECK(back && nmz_net_app_data(back) == NULL);
    remove(p);
    remove(ps);
    nmz_net_free(net);
    nmz_net_free(back);
    nmz_net_free(st);
}

const test_case checkpoint_tests[] = {{"checkpoint/one_epoch", test_one_epoch},
                                      {"checkpoint/epochs", test_epochs},
                                      {"checkpoint/accumulate", test_accumulate},
                                      {"checkpoint/parts", test_parts},
                                      {"checkpoint/none", test_no_checkpoint},
                                      {"checkpoint/app_data", test_app_data},
                                      {NULL, NULL}};
