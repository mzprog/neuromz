/* train_settings.c — a net's training settings by name: what `show` lists and `set NAME VALUE` changes. They
 * are the stored training configuration (the one `train` starts from; a run's own options do not change it)
 * and the loss. Each value is written as `set` takes it; the parsing is nmz_train_option's. */
#include "model_internal.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef enum { V_OPTION, V_ONOFF, V_LOSS } setting_kind;

typedef struct setting {
    const char *name;
    setting_kind kind;
    int main; /* one of the few `show` lists without --full */
} setting;

static const setting k_settings[] = {
    {"optimizer", V_OPTION, 1}, {"lr", V_OPTION, 1},           {"schedule", V_OPTION, 1},  {"batch", V_OPTION, 1},
    {"epochs", V_OPTION, 1},    {"loss", V_LOSS, 1},           {"momentum", V_OPTION, 0},  {"beta1", V_OPTION, 0},
    {"beta2", V_OPTION, 0},     {"eps", V_OPTION, 0},          {"weight-decay", V_OPTION, 0}, {"decay-all", V_ONOFF, 0},
    {"warmup", V_OPTION, 0},    {"step-size", V_OPTION, 0},    {"gamma", V_OPTION, 0},     {"min-lr", V_OPTION, 0},
    {"lr-steps", V_OPTION, 0},  {"target-loss", V_OPTION, 0},  {"shuffle", V_ONOFF, 0},    {"val", V_OPTION, 0},
    {"patience", V_OPTION, 0},  {"clip", V_OPTION, 0},         {"seq-len", V_OPTION, 0},   {"carry", V_ONOFF, 0},
};
#define N_SETTINGS ((int)(sizeof k_settings / sizeof k_settings[0]))

int nmz_train_setting_count(void) { return N_SETTINGS; }

const char *nmz_train_setting_name(int i) { return i >= 0 && i < N_SETTINGS ? k_settings[i].name : NULL; }

int nmz_train_setting_main(int i) { return i >= 0 && i < N_SETTINGS && k_settings[i].main; }

int nmz_train_setting_index(const char *name) {
    int i;
    for (i = 0; name && i < N_SETTINGS; i++)
        if (!strcmp(name, k_settings[i].name)) return i;
    return -1;
}

static void lr_steps_text(const nmz_train_opts *o, char *buf, size_t n) {
    size_t w = 0;
    int64_t k;
    buf[0] = '\0';
    if (o->schedule != NMZ_SCHED_STEPS || o->n_lr_steps < 1 || !o->lr_steps || !o->lr_step_epochs) {
        snprintf(buf, n, "none");
        return;
    }
    for (k = 0; k < o->n_lr_steps && w < n; k++) {
        int m = o->lr_step_epochs[k] > 0
                    ? snprintf(buf + w, n - w, "%s%gx%d", k ? "," : "", (double)o->lr_steps[k], o->lr_step_epochs[k])
                    : snprintf(buf + w, n - w, "%s%g", k ? "," : "", (double)o->lr_steps[k]);
        if (m < 0) break;
        w += (size_t)m;
    }
}

nmz_status nmz_net_train_setting(const nmz_net *net, int i, char *buf, size_t n) {
    const nmz_train_opts *o;
    const char *name = nmz_train_setting_name(i);
    if (!net || !buf || !n) return nmz__fail(NMZ_ERR_ARG, "nmz_net_train_setting: net or buf is NULL");
    if (!name) return nmz__fail(NMZ_ERR_ARG, "no training setting %d", i);
    o = &net->train;
    buf[0] = '\0';
    if (!strcmp(name, "optimizer")) snprintf(buf, n, "%s", nmz_optimizer_name(o->optimizer));
    else if (!strcmp(name, "lr")) snprintf(buf, n, "%g", (double)o->learning_rate);
    else if (!strcmp(name, "schedule")) snprintf(buf, n, "%s", nmz_schedule_name(o->schedule));
    else if (!strcmp(name, "batch")) snprintf(buf, n, "%" PRId64, o->batch_size);
    else if (!strcmp(name, "epochs")) snprintf(buf, n, "%d", o->max_epochs);
    else if (!strcmp(name, "loss")) nmz_net_loss_spec(net, buf, n);
    else if (!strcmp(name, "momentum")) snprintf(buf, n, "%g", (double)o->momentum);
    else if (!strcmp(name, "beta1")) snprintf(buf, n, "%g", (double)o->beta1);
    else if (!strcmp(name, "beta2")) snprintf(buf, n, "%g", (double)o->beta2);
    else if (!strcmp(name, "eps")) snprintf(buf, n, "%g", (double)o->epsilon);
    else if (!strcmp(name, "weight-decay")) snprintf(buf, n, "%g", (double)o->weight_decay);
    else if (!strcmp(name, "decay-all")) snprintf(buf, n, "%s", o->decay_all ? "on" : "off");
    else if (!strcmp(name, "warmup") && o->warmup_fraction > 0.0f) /* a share of the run's updates */
        snprintf(buf, n, "%g%%", 100.0 * o->warmup_fraction);
    else if (!strcmp(name, "warmup")) snprintf(buf, n, "%" PRId64, o->warmup_steps);
    else if (!strcmp(name, "step-size")) snprintf(buf, n, "%d", o->step_size);
    else if (!strcmp(name, "gamma")) snprintf(buf, n, "%g", (double)o->gamma);
    else if (!strcmp(name, "min-lr") && o->min_lr_fraction > 0.0f) /* a share of the run's rate */
        snprintf(buf, n, "%g%%", 100.0 * o->min_lr_fraction);
    else if (!strcmp(name, "min-lr")) snprintf(buf, n, "%g", (double)o->min_lr);
    else if (!strcmp(name, "lr-steps")) lr_steps_text(o, buf, n);
    else if (!strcmp(name, "target-loss")) snprintf(buf, n, "%g", o->target_loss);
    else if (!strcmp(name, "shuffle")) snprintf(buf, n, "%s", o->shuffle ? "on" : "off");
    else if (!strcmp(name, "val")) snprintf(buf, n, "%g", (double)o->val_fraction);
    else if (!strcmp(name, "patience")) snprintf(buf, n, "%d", o->patience);
    else if (!strcmp(name, "clip")) snprintf(buf, n, "%g", (double)o->clip_norm);
    else if (!strcmp(name, "seq-len")) snprintf(buf, n, "%" PRId64, o->seq_len);
    else snprintf(buf, n, "%s", o->carry_state ? "on" : "off"); /* carry */
    return NMZ_OK;
}

size_t nmz_net_train_setting_size(const nmz_net *net, int i) {
    size_t n = 64;
    if (!net || !nmz_train_setting_name(i)) return 0;
    for (;;) { /* (written into larger buffers until one holds it with room to spare: whole) */
        char *b = malloc(n);
        size_t len;
        if (!b) return 0;
        if (nmz_net_train_setting(net, i, b, n) != NMZ_OK) b[0] = '\0';
        len = strlen(b);
        free(b);
        if (len + 1 < n || n > SIZE_MAX / 2) return len + 1;
        n *= 2;
    }
}

/* the names, for a message: "optimizer lr ..." (in b: its oom set when there is no memory) */
static void names_text(nmz__sb *b) {
    int i;
    for (i = 0; i < N_SETTINGS; i++) nmz__sb_add(b, "%s%s", i ? " " : "", k_settings[i].name);
}

nmz_status nmz_net_set_train_setting(nmz_net *net, const char *name, const char *value) {
    int i = nmz_train_setting_index(name);
    nmz_train_opts o;
    unsigned mask = 0;
    if (!net || !value) return nmz__fail(NMZ_ERR_ARG, "nmz_net_set_train_setting: net or value is NULL");
    if (i < 0) {
        nmz__sb names = {NULL, 0, 0, 0};
        nmz_status s;
        names_text(&names);
        s = nmz__fail(NMZ_ERR_ARG, "'%s' is not a training setting (they are: %s)", name ? name : "",
                      names.oom ? "see nmz_train_setting_name" : nmz__sb_str(&names));
        nmz__sb_free(&names);
        return s;
    }
    o = net->train;
    if (!nmz__steps_of(&o, net))
        o.lr_steps_own = NULL; /* (a program's lists written into the configuration: theirs, never given back here) */
    if (k_settings[i].kind == V_ONOFF) {
        int on = !strcmp(value, "on");
        if (!on && strcmp(value, "off")) return nmz__fail(NMZ_ERR_ARG, "%s is on or off, got '%s'", name, value);
        if (!strcmp(name, "shuffle")) o.shuffle = on;
        else if (!strcmp(name, "carry")) o.carry_state = on;
        else o.decay_all = on;
    } else if (k_settings[i].kind == V_LOSS) {
        int k = nmz_net_loss_spec(net, NULL, 0);
        char *old = k >= 0 ? malloc((size_t)k + 1) : NULL, *msg; /* the spec as it was, whole: it is set back */
        nmz_status s;
        if (!old) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        nmz_net_loss_spec(net, old, (size_t)k + 1);
        if ((s = nmz_net_set_loss_spec(net, value)) != NMZ_OK || (s = nmz__loss_check_links(net)) == NMZ_OK) {
            free(old);
            return s;
        }
        msg = nmz__strdup(nmz_last_error()); /* (setting the old spec back may say something of its own) */
        nmz_net_set_loss_spec(net, old); /* as it was */
        free(old);
        if (!msg) return nmz__fail(s, "out of memory (the loss was refused and set back)");
        nmz__fail(s, "%s", msg);
        free(msg);
        return s;
    } else {
        char opt[32];
        char *argv[2];
        int at = 0, r;
        snprintf(opt, sizeof opt, "--%s", name);
        argv[0] = opt;
        argv[1] = (char *)value;
        r = nmz_train_option(2, argv, &at, &o, &mask);
        if (r < 0) { /* the option's message, said with the setting's name (formatted before it is replaced) */
            const char *m = nmz_last_error();
            nmz_train_opts_free(&o); /* (a refusal allocated nothing; o's lists are still the net's) */
            return nmz__fail(NMZ_ERR_ARG, "%s%s", !strncmp(m, opt, strlen(opt)) ? name : "",
                             !strncmp(m, opt, strlen(opt)) ? m + strlen(opt) : m);
        }
    }
    { /* the net's copy of the steps (lr-steps: o's own, given back after; else the net's, left alone) */
        nmz_status s = nmz__net_set_train(net, &o);
        nmz_train_opts_free(&o);
        return s;
    }
}
