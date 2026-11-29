/* model.c — models described in words (DESIGN §8, decision 159): the
 * layer grammar, the presets and the explained defaults of `neuromz new`,
 * moved here from the command-line program so that every program that
 * builds a model from a description (the program, neuromz-server) builds
 * the same model and explains it with the same lines.
 *
 *   input:   N  |  CxHxW  |  HxW (= 1xHxW)
 *   dense:   N[:ACT][:INIT]            or dense:N[:ACT][:INIT]
 *   conv:    conv:FILTERS:K[:ACT][:INIT][:stride=S][:pad=P|same]   K = 3 or 3x5
 *   pool:    pool:K[:stride=S]          (also maxpool:K)
 *   other:   flatten | dropout:RATE
 *   text:    input `text` (+ --data FILE for the vocabulary), embed:D[:INIT],
 *            rnn:H[:INIT], lstm:H[:INIT][:forget_bias=F], gru:H[:INIT]
 *            (INIT: auto = orthogonal, orthogonal, xavier, he), and
 *            `vocab[:ACT]` = a dense output with one unit per character
 *            (applied at every time step); recurrent layers can be stacked,
 *            with dropout:RATE between them
 *   transformer (text input):
 *            pos:learned:CTX | pos:sin:CTX      position encoding, context CTX
 *            block[:heads=H][:head_dim=K][:ff=F][:gelu|gelu_tanh|relu][:dropout=R]
 *                                               pre-LN Transformer block
 *            attn[:heads=H][:head_dim=K]  ffn[:F][:gelu|gelu_tanh|relu]  ln
 *                                               the block's parts on their own
 *            vocab:tied                         output = embedding matrix, transposed
 *   time series and convolutions (decisions 181-189, parse_layer_ext):
 *            input STEPSxFEATURES (e.g. 500x4) = a numeric sequence [T, F]
 *            when the net has a sequence layer (rnn, lstm, gru, proj, pos,
 *            block, attn, ffn, ln, last, tmean) and no conv/pool layer
 *            pool:KxL | maxpool:KxL | avgpool:K[xL] | pool:K[xL]:avg|max,
 *            [:stride=S|SxT]          (pool:K[:stride=S] is maxpool2d, as before)
 *            bn | batchnorm[:momentum=M][:eps=E]
 *            res(SPEC,SPEC,...)       y = x + f(x), f = the specs in order
 *            proj:D[:ACT][:INIT]      a dense layer on the last dimension
 *            last | tmean             [T, H] -> [H]: the last step, the mean
 * A flatten is inserted automatically before a dense layer that follows
 * conv/pool layers. The last layer must be dense (the output).
 *
 * The library never prints: every line of the explanation goes to the
 * caller's callback, every error to nmz_last_error (the program prints it
 * after "error: ", which gives the same output as before the move). */
#include "internal.h"

#include <errno.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* ------------------------------------------------------------- helpers */

static int parse_int(const char *s, long lo, long hi, long *out) {
    char *end;
    long v;
    if (!s || !*s) return 0;
    errno = 0;
    v = strtol(s, &end, 10);
    if (*end || errno || v < lo || v > hi) return 0;
    *out = v;
    return 1;
}

static int parse_u64(const char *s, uint64_t *out) {
    char *end;
    unsigned long long v;
    if (!s || !*s || *s == '-') return 0;
    errno = 0;
    v = strtoull(s, &end, 10);
    if (*end || errno) return 0;
    *out = (uint64_t)v;
    return 1;
}

static int parse_double(const char *s, double *out) {
    char *end;
    double v;
    if (!s || !*s) return 0;
    errno = 0;
    v = strtod(s, &end);
    if (*end || errno == ERANGE || !isfinite(v)) return 0;
    *out = v;
    return 1;
}

static int is_option(const char *s) { return s[0] == '-' && s[1] == '-'; }

/* record "fmt" with one string argument as the error; returns 1 (as the
 * program's cli_fail did, so `return -fail1(...)` reads the same) */
static int fail1(const char *fmt, const char *arg) {
    char msg[600];
    snprintf(msg, sizeof msg, fmt, arg ? arg : "");
    nmz__fail(NMZ_ERR_ARG, "%s", msg);
    return 1;
}

/* "WHAT: <the library's message>" */
static int lib_fail(const char *what) {
    char msg[512];
    nmz_status s = nmz__last_status();
    snprintf(msg, sizeof msg, "%s", nmz_last_error());
    nmz__fail(s, "%s: %s", what, msg);
    return 1;
}

static const char *opt_value(int argc, char *const *argv, int *i) {
    if (*i + 1 >= argc) {
        fail1("option %s needs a value", argv[*i]);
        return NULL;
    }
    return argv[++*i];
}

static const char *act_reason(nmz_act a) {
    switch (a) {
    case NMZ_ACT_LINEAR: return "no squashing: outputs any real number (regression)";
    case NMZ_ACT_SIGMOID: return "squashes into (0,1)";
    case NMZ_ACT_TANH: return "squashes into (-1,1), zero-centred";
    case NMZ_ACT_RELU: return "max(0,z): cheap and does not saturate for z > 0 (units can die)";
    case NMZ_ACT_LEAKY_RELU: return "like relu with a small slope for z < 0, so units cannot die";
    case NMZ_ACT_SOFTMAX: return "probabilities over classes that sum to 1";
    case NMZ_ACT_GELU: return "x*Phi(x): a smooth relu (lets small negative values through), used in Transformers";
    case NMZ_ACT_GELU_TANH: return "GPT-2's tanh approximation of x*Phi(x) (within 0.001 of it)";
    case NMZ_ACT_COUNT: break;
    }
    return "";
}

static const char *init_reason(int init) {
    if (init == NMZ_INIT_HE) return "He: Var(W) = 2/fan_in, makes up for relu zeroing half of the signal";
    if (init == NMZ_INIT_ORTHOGONAL)
        return "recurrent W_h orthogonal (all singular values 1: repeated steps neither shrink nor blow up h), "
               "input W_x Glorot";
    return "Glorot/Xavier: Var(W) = 2/(fan_in+fan_out), keeps tanh/sigmoid layers in their useful range";
}

static void say(const nmz_model_env *env, const char *fmt, ...)
#if defined(__GNUC__)
    __attribute__((format(printf, 2, 3)))
#endif
    ;
static void say(const nmz_model_env *env, const char *fmt, ...) {
    char line[1024];
    va_list ap;
    size_t n;
    if (!env || !env->print) return;
    va_start(ap, fmt);
    vsnprintf(line, sizeof line, fmt, ap);
    va_end(ap);
    n = strlen(line);
    if (n && line[n - 1] == '\n') line[n - 1] = '\0';
    env->print(line, env->user);
}

#define DEFAULT_SEED 42u

typedef enum {
    LS_DENSE, LS_CONV, LS_POOL, LS_FLATTEN, LS_DROPOUT, LS_EMBED, LS_RNN, LS_LSTM, LS_GRU,
    LS_POS, LS_BLOCK, LS_ATTN, LS_FFN, LS_LN,
    LS_BN, LS_RES, LS_PROJ, LS_LAST, LS_TMEAN /* decisions 181-189 */
} ls_kind;
#define IS_RECURRENT(k) ((k) == LS_RNN || (k) == LS_LSTM || (k) == LS_GRU)
#define IS_TF(k) ((k) >= LS_POS && (k) <= LS_LN)
#define VOCAB_UNITS (-1) /* dense size = vocabulary size */

typedef struct lspec {
    ls_kind kind;
    int n; /* units, filters or pool size */
    int kh, kw, stride, pad;
    float rate, alpha, forget_bias;
    int fb_set;
    nmz_act act;
    int act_set;
    nmz_init init;
    int init_set;
    int heads, head_dim, ff, tied; /* transformer: block/attn/ffn sizes; vocab:tied */
    nmz_posenc posk;
    const char *why; /* preset explanation */
    /* decisions 181-189: pool2d, batchnorm, res(...) */
    int pool_avg, sh, sw; /* average pooling; strides (0 = the window) */
    float momentum, eps;  /* batchnorm (0 = the defaults) */
    int n_sub;            /* res: the parts of f */
    struct lspec *sub;
} lspec;

/* ------------------------------------------------------------- presets */

typedef struct preset {
    const char *name, *summary, *input, *why_input;
    const char *layers[16][2]; /* spec, why */
    nmz_norm norm;
    const char *why_norm;
    nmz_optimizer opt;
    float lr;
    const char *why_opt, *why_lr;
    int batch;
    const char *why_batch;
    int epochs;
    const char *why_epochs;
    nmz_schedule sched;
    const char *why_sched;
    double target;
    const char *why_target;
    /* text presets */
    const char *data;     /* default --data file for the vocabulary */
    int items, seq_len, carry, patience;
    float val, clip;
    const char *why_seq;
} preset;

static const preset k_presets[] = {
    {"mnist-cnn", "small convolutional network for MNIST digits", "1x28x28",
     "MNIST digits: 1 channel (grey levels 0..255), 28x28 pixels",
     {{"conv:8:3:relu", "8 filters of 3x3: small kernels find strokes and edges; relu + He init"},
      {"pool:2", "2x2 max-pool keeps the strongest response and halves the map (26 -> 13)"},
      {"conv:16:3:relu", "16 filters combine edges into parts of digits (13 -> 11)"},
      {"pool:2", "halves again (11 -> 5): 16x5x5 = 400 features"},
      {"64:relu", "64 hidden units combine the 400 features (flatten is inserted automatically)"},
      {"10:softmax", "10 digits -> class probabilities"},
      {NULL, NULL}},
     NMZ_NORM_ZSCORE, "pixels 0..255 -> mean 0, std 1 (fitted on the training set, stored in the model)",
     NMZ_OPT_ADAM, 0.001f, "Adam adapts the step per weight: conv and dense weights get very different gradients",
     "0.001 is Adam's standard step size", 32, "32 images per update: ~1900 updates per epoch", 3,
     "3 passes: ~30 s each on one laptop core (im2col convolution), enough for > 98%", NMZ_SCHED_COSINE,
     "cosine: large steps first, a smooth decay to 0 by the last epoch for fine-tuning", 0.0,
     "0 = always run all epochs (test accuracy, not training loss, is the goal)", NULL, 0, 0, 0, 0, 0.0f, 0.0f,
     NULL},
    {"mnist-mlp", "fully connected baseline for MNIST", "784", "MNIST digits as 784 numbers (28x28 pixels, row by row)",
     {{"128:relu", "128 hidden units with relu (He init): a classic MLP baseline"},
      {"10:softmax", "10 digits -> class probabilities"},
      {NULL, NULL}},
     NMZ_NORM_ZSCORE, "pixels 0..255 -> mean 0, std 1 per pixel position (fitted on the training set)", NMZ_OPT_ADAM,
     0.001f, "Adam converges in a few epochs without tuning", "0.001 is Adam's standard step size", 32,
     "32 images per update", 5, "5 passes, ~20 s each on one laptop core", NMZ_SCHED_COSINE, "cosine decay to 0 over the 5 epochs",
     0.0, "0 = always run all epochs", NULL, 0, 0, 0, 0, 0.0f, 0.0f, NULL},
    {"cifar10-cnn", "the mnist-cnn preset for CIFAR-10's colour images", "3x32x32",
     "CIFAR-10 images: 3 channels (red, green, blue, 0..255), 32x32 pixels",
     {{"conv:8:3:relu", "8 filters of 3x3 over the three colour planes: edges and colour blobs; relu + He init"},
      {"pool:2", "2x2 max-pool keeps the strongest response and halves the map (30 -> 15)"},
      {"conv:16:3:relu", "16 filters combine them into textures and parts (15 -> 13)"},
      {"pool:2", "halves again (13 -> 6): 16x6x6 = 576 features"},
      {"64:relu", "64 hidden units combine the 576 features (flatten is inserted automatically)"},
      {"10:softmax", "10 classes (airplane ... truck) -> probabilities"},
      {NULL, NULL}},
     NMZ_NORM_ZSCORE, "pixels 0..255 -> mean 0, std 1 per colour channel (fitted on the training set)", NMZ_OPT_ADAM,
     0.001f, "Adam adapts the step per weight, as for MNIST", "0.001 is Adam's standard step size", 32,
     "32 images per update: ~1560 updates per epoch", 10,
     "10 passes: colour photos are much harder than digits; this small net ends near 65%", NMZ_SCHED_COSINE,
     "cosine: large steps first, a smooth decay to 0 by the last epoch", 0.0, "0 = always run all epochs", NULL, 0, 0,
     0, 0, 0.0f, 0.0f, NULL},
    {"cifar10-vgg", "a VGG-style network for CIFAR-10: three stages of two 3x3 convolutions", "3x32x32",
     "CIFAR-10 images: 3 channels (red, green, blue, 0..255), 32x32 pixels",
     {{"conv:64:3:relu:pad=same", "64 filters of 3x3, padded: the map stays 32x32 (VGG's rule: small kernels, deep)"},
      {"conv:64:3:relu:pad=same", "a second 3x3 on top sees 5x5 of the image with fewer weights than one 5x5"},
      {"pool:2", "halves the map (32 -> 16)"},
      {"conv:128:3:relu:pad=same", "twice the channels once the map is halved: about the same work per stage"},
      {"conv:128:3:relu:pad=same", "second 3x3 of the stage"},
      {"pool:2", "16 -> 8"},
      {"conv:256:3:relu:pad=same", "third stage: 256 channels at 8x8"},
      {"conv:256:3:relu:pad=same", "second 3x3 of the stage"},
      {"pool:2", "8 -> 4: 256x4x4 = 4096 features"},
      {"256:relu", "256 hidden units"},
      {"dropout:0.5", "drops half of them in training: a network this size overfits 50 000 images quickly"},
      {"10:softmax", "10 classes -> probabilities"},
      {NULL, NULL}},
     NMZ_NORM_ZSCORE, "pixels 0..255 -> mean 0, std 1 per colour channel (fitted on the training set)", NMZ_OPT_ADAM,
     0.001f, "Adam: no batch normalisation here, and Adam copes with the different scales of the stages",
     "0.001 is Adam's standard step size", 64, "64 images per update: ~780 updates per epoch", 15,
     "15 passes: minutes per pass on a GPU, much longer on a CPU", NMZ_SCHED_COSINE,
     "cosine: large steps first, a smooth decay to 0 by the last epoch", 0.0, "0 = always run all epochs", NULL, 0, 0,
     0, 0, 0.0f, 0.0f, NULL},
    {"names", "character RNN that invents names (one name per line)", "text",
     "characters (Unicode code points) of a list of names; one per line, newline = end of a name",
     {{"embed:16", "each of the V characters gets a learned 16-number vector (instead of a V-long one-hot)"},
      {"rnn:128", "128 hidden units carry what was written so far: h_t = tanh(x_t W_xh + h_{t-1} W_hh + b)"},
      {"vocab:softmax", "at every step: probabilities for the next character (incl. end of name)"},
      {NULL, NULL}},
     NMZ_NORM_NONE, "token ids are not scaled", NMZ_OPT_ADAM, 0.003f,
     "Adam copes well with the very different gradient sizes of embedding, recurrent and output weights",
     "0.003: a little above Adam's usual 0.001, fine for a small RNN with clipping", 32,
     "32 sequences of 16 characters per update", 40,
     "at most 40 passes (~2 s each on the English names); early stopping usually ends sooner",
     NMZ_SCHED_CONSTANT, "constant: early stopping decides when to stop", 0.0,
     "0 = no loss target; the validation loss decides (patience)", "examples/names_en.txt", 1, 16, 0, 3, 0.1f, 5.0f,
     "16 steps cover two or three names: enough context for one name, cheap to train"},
    {"char-rnn", "character RNN for running text (writes text in the style of a book)", "text",
     "characters (Unicode code points) of a long text",
     {{"embed:32", "each character gets a learned 32-number vector"},
      {"rnn:128", "128 hidden units: the network's memory of the text so far"},
      {"vocab:softmax", "at every step: probabilities for the next character"},
      {NULL, NULL}},
     NMZ_NORM_NONE, "token ids are not scaled", NMZ_OPT_ADAM, 0.004f,
     "Adam: per-weight step sizes; robust for recurrent nets", "0.004 with clipping trains quickly on CPU", 16,
     "16 streams of 64 characters per update: more updates per epoch than 32", 20,
     "at most 20 passes over the book (~10 s each); early stopping may end sooner", NMZ_SCHED_CONSTANT,
     "constant: early stopping decides when to stop", 0.0, "0 = no loss target; the validation loss decides",
     "data/alice.txt", 0, 64, 1, 3, 0.1f, 5.0f,
     "64 steps of backpropagation through time per update; the hidden state is carried across batches"},
    {"names-lstm", "LSTM that invents names: the `names` preset with gates instead of a plain tanh RNN", "text",
     "characters (Unicode code points) of a list of names; one per line, newline = end of a name",
     {{"embed:16", "each of the V characters gets a learned 16-number vector"},
      {"lstm:64", "64 LSTM cells = about the same number of weights as rnn:128 (4 gates per cell): a fair comparison"},
      {"vocab:softmax", "at every step: probabilities for the next character (incl. end of name)"},
      {NULL, NULL}},
     NMZ_NORM_NONE, "token ids are not scaled", NMZ_OPT_ADAM, 0.01f,
     "Adam copes well with the very different gradient sizes of embedding, gate and output weights",
     "0.01: best of 0.005 and 0.01 on the English names (validation 2.038 vs 2.028)", 32,
     "32 sequences of 16 characters per update", 40,
     "at most 40 passes (~2 s each on the English names); early stopping usually ends sooner",
     NMZ_SCHED_CONSTANT, "constant: early stopping decides when to stop", 0.0,
     "0 = no loss target; the validation loss decides (patience)", "examples/names_en.txt", 1, 16, 0, 3, 0.1f, 5.0f,
     "16 steps cover two or three names: enough context for one name, cheap to train"},
    {"char-lstm", "LSTM for running text: the `char-rnn` preset with gates (same number of weights)", "text",
     "characters (Unicode code points) of a long text",
     {{"embed:32", "each character gets a learned 32-number vector"},
      {"lstm:64", "64 LSTM cells ~ the weights of rnn:128; the cell state c can carry information far back"},
      {"vocab:softmax", "at every step: probabilities for the next character"},
      {NULL, NULL}},
     NMZ_NORM_NONE, "token ids are not scaled", NMZ_OPT_ADAM, 0.01f,
     "Adam: per-weight step sizes; robust for recurrent nets",
     "0.01: best of 0.004/0.006/0.01 on Alice (validation 1.648/1.639/1.621 after 20 epochs)", 16,
     "16 streams of 64 characters per update", 30,
     "at most 30 passes (~10 s each on Alice): an LSTM learns more slowly than the RNN at first",
     NMZ_SCHED_CONSTANT, "constant: early stopping decides when to stop", 0.0,
     "0 = no loss target; the validation loss decides", "data/alice.txt", 0, 64, 1, 3, 0.1f, 5.0f,
     "64 steps of backpropagation through time per update; h and c are carried across batches"},
    {"arabic-text", "two stacked LSTMs for Arabic prose (Kalila wa-Dimna, `cmake --build build --target data-text`)", "text",
     "characters (Unicode code points) of an Arabic text: letters, hamza forms, the few vowel marks, punctuation",
     {{"embed:32", "each character (letter, mark, punctuation) gets a learned 32-number vector"},
      {"lstm:96", "first LSTM: 96 cells read the characters (spelling, word pieces)"},
      {"dropout:0.1", "between the LSTMs, 10% of the values are zeroed in training: less overfitting"},
      {"lstm:96", "second LSTM on top of the first: more abstract, slower-changing features (words, phrases)"},
      {"vocab:softmax", "at every step: probabilities for the next character"},
      {NULL, NULL}},
     NMZ_NORM_NONE, "token ids are not scaled", NMZ_OPT_ADAM, 0.005f,
     "Adam: per-weight step sizes; robust for stacked recurrent nets",
     "0.005: half the 0.01 that suits one 64-cell LSTM, for a stack with 4x the weights", 16,
     "16 streams of 64 characters per update", 15,
     "at most 15 passes over the book (~1 min each); early stopping may end sooner", NMZ_SCHED_CONSTANT,
     "constant: early stopping decides when to stop", 0.0, "0 = no loss target; the validation loss decides",
     "data/kalila.txt", 0, 64, 1, 3, 0.1f, 5.0f,
     "64 characters (~12 words) of backpropagation through time; h and c are carried across batches"},
    {"names-gpt", "small Transformer that invents names: the `names-lstm` comparison with attention instead of a state",
     "text", "characters (Unicode code points) of a list of names; one per line, newline = end of a name",
     {{"embed:32", "each character gets a learned 32-number vector (also the output matrix: vocab:tied)"},
      {"pos:learned:32", "context 32 characters: a learned vector per position, so attention knows where things are"},
      {"block:heads=4:ff=96:dropout=0.1", "4 heads of 8 look back over the name so far; feed-forward 96; 10% dropout"},
      {"block:heads=4:ff=96:dropout=0.1", "a second block combines what the first found (~24k weights in all = names-lstm)"},
      {"ln", "a final LayerNorm, as in GPT-2 (pre-LN blocks leave the last output unnormalised)"},
      {"vocab:tied", "next-character scores = h * E^T: the embedding matrix read backwards"},
      {NULL, NULL}},
     NMZ_NORM_NONE, "token ids are not scaled", NMZ_OPT_ADAMW, 0.01f,
     "AdamW: Adam's per-weight steps plus decoupled weight decay (0.1) on the weight matrices",
     "0.01 peak: best of 0.003-0.02 on the English names (validation 2.11 at 0.01 vs 2.17 at 0.003)", 16,
     "16 windows of 32 characters per update (better than 32: more updates)", 40,
     "at most 40 passes (~1.5 s each on the English names); early stopping usually ends sooner",
     NMZ_SCHED_WARMUP_COSINE, "warm-up (5% of the updates), then a cosine down to a tenth of the rate, per batch", 0.0,
     "0 = no loss target; the validation loss decides (patience)", "examples/names_en.txt", 1, 32, 0, 3, 0.1f, 1.0f,
     "32 characters = the context window: every position of a window is one prediction"},
    {"char-gpt", "small Transformer for running text: the `char-lstm` comparison (same number of weights)", "text",
     "characters (Unicode code points) of a long text",
     {{"embed:32", "each character gets a learned 32-number vector (also the output matrix: vocab:tied)"},
      {"pos:learned:128", "context 128 characters (~25 words): attention can look back that far in one step"},
      {"block:heads=4", "4 heads of 8: each can follow a different relation (previous letter, word start, ...)"},
      {"block:heads=4", "a second block: 32k weights in all, the same as char-lstm (lstm:64)"},
      {"ln", "a final LayerNorm, as in GPT-2"},
      {"vocab:tied", "next-character scores = h * E^T: the embedding matrix read backwards"},
      {NULL, NULL}},
     NMZ_NORM_NONE, "token ids are not scaled", NMZ_OPT_ADAMW, 0.01f,
     "AdamW: Adam's per-weight steps plus decoupled weight decay (0.1) on the weight matrices",
     "0.01 peak: on Alice 0.001/0.002/0.003/0.005/0.01 gave 2.30/2.02/1.82/1.72/1.67 (tiny models want large steps)", 8,
     "8 windows of 128 characters per update: twice the updates of 16 (1.633 vs 1.666 on Alice)", 30,
     "at most 30 passes over the book (~9 s each); early stopping may end sooner",
     NMZ_SCHED_WARMUP_COSINE, "warm-up (5% of the updates), then a cosine down to a tenth of the rate, per batch", 0.0,
     "0 = no loss target; the validation loss decides", "data/alice.txt", 0, 128, 0, 3, 0.1f, 1.0f,
     "128 characters = the context window: every position of a window is one prediction"},
    {"arabic-gpt", "Transformer for Arabic prose (Kalila wa-Dimna, `cmake --build build --target data-text`): 3 blocks of 64", "text",
     "characters (Unicode code points) of an Arabic text: letters, hamza forms, the few vowel marks, punctuation",
     {{"embed:64", "each character gets a learned 64-number vector (also the output matrix: vocab:tied)"},
      {"pos:learned:128", "context 128 characters (~25 Arabic words)"},
      {"block:heads=4:dropout=0.1", "4 heads of 16; 10% dropout on the residual branches against overfitting"},
      {"block:heads=4:dropout=0.1", "second block"},
      {"block:heads=4:dropout=0.1", "third block: ~160k weights in all, like arabic-text (two lstm:96)"},
      {"ln", "a final LayerNorm, as in GPT-2"},
      {"vocab:tied", "next-character scores = h * E^T: the embedding matrix read backwards"},
      {NULL, NULL}},
     NMZ_NORM_NONE, "token ids are not scaled", NMZ_OPT_ADAMW, 0.005f,
     "AdamW: Adam's per-weight steps plus decoupled weight decay (0.1) on the weight matrices",
     "0.005 peak: half of char-gpt's 0.01 for a net 5x larger (validation 1.883 on Kalila)", 8,
     "8 windows of 128 characters per update (more updates per epoch, as for char-gpt)", 20,
     "at most 20 passes over the book (~50 s each); early stopping may end sooner", NMZ_SCHED_WARMUP_COSINE,
     "warm-up (5% of the updates), then a cosine down to a tenth of the rate, per batch", 0.0,
     "0 = no loss target; the validation loss decides", "data/kalila.txt", 0, 128, 0, 3, 0.1f, 1.0f,
     "128 characters = the context window: every position of a window is one prediction"},
};

static const preset *find_preset(const char *name) {
    size_t i;
    for (i = 0; i < sizeof k_presets / sizeof k_presets[0]; i++)
        if (!strcmp(k_presets[i].name, name)) return &k_presets[i];
    return NULL;
}

/* -------------------------------------------------------------- parsing */

static int parse_input(const char *s, int *rank, int *shape) {
    long a, b, c;
    char *copy = nmz__strdup(s), *p1, *p2;
    int ok = 0;
    if (!copy) return 0;
    p1 = strchr(copy, 'x');
    if (p1) *p1++ = '\0';
    p2 = p1 ? strchr(p1, 'x') : NULL;
    if (p2) *p2++ = '\0';
    if (!parse_int(copy, 1, 1000000, &a)) goto out;
    if (!p1) {
        *rank = 1;
        shape[0] = (int)a;
    } else if (!parse_int(p1, 1, 100000, &b)) {
        goto out;
    } else if (!p2) {
        *rank = 3; /* HxW = 1 channel */
        shape[0] = 1;
        shape[1] = (int)a;
        shape[2] = (int)b;
    } else if (!parse_int(p2, 1, 100000, &c)) {
        goto out;
    } else {
        *rank = 3;
        shape[0] = (int)a;
        shape[1] = (int)b;
        shape[2] = (int)c;
    }
    ok = 1;
out:
    free(copy);
    return ok;
}

/* ------------------------------ layers for time series and convolutions
 * (decisions 181-189): pool with any window, stride and kind; batchnorm;
 * res(SPEC,...); proj:D; last; tmean. Their own functions, so the grammar
 * of the older layers above and below is untouched. */

static int parse_layer(const char *s, lspec *sp);

static void free_spec_parts(lspec *sp) {
    int i;
    if (!sp || !sp->sub) return;
    for (i = 0; i < sp->n_sub; i++) free_spec_parts(&sp->sub[i]);
    free(sp->sub);
    sp->sub = NULL;
    sp->n_sub = 0;
}

/* 1 parsed, 0 error (message set), -1 not one of these layers */
static int parse_layer_ext(char **tok, int nt, const char *s, lspec *sp, int *first) {
    long n;
    if (!strcmp(tok[0], "pool") || !strcmp(tok[0], "maxpool") || !strcmp(tok[0], "avgpool")) {
        long a = 0, b = 0; /* set by parse_int when ok (MSVC C4701 cannot see that) */
        char buf[32], *x;
        int ok = nt >= 2 && strlen(tok[1]) < sizeof buf;
        if (ok) {
            strcpy(buf, tok[1]);
            x = strchr(buf, 'x');
            if (x) *x++ = '\0';
            ok = parse_int(buf, 1, 1000, &a) && (!x || parse_int(x, 1, 1000, &b));
            if (ok && !x) b = a;
        }
        if (!ok)
            return fail1("pool needs a window size: pool:K (e.g. pool:2) or pool:KxL (e.g. pool:2x1), got '%s'", s), 0;
        sp->kind = LS_POOL;
        sp->n = (int)a;
        sp->kh = (int)a;
        sp->kw = (int)b;
        sp->pool_avg = tok[0][0] == 'a';
        *first = 2;
        return 1;
    }
    if (!strcmp(tok[0], "bn") || !strcmp(tok[0], "batchnorm")) {
        sp->kind = LS_BN;
        *first = 1;
        return 1;
    }
    if (!strcmp(tok[0], "last") || !strcmp(tok[0], "tmean")) {
        sp->kind = tok[0][0] == 'l' ? LS_LAST : LS_TMEAN;
        *first = 1;
        return 1;
    }
    if (!strcmp(tok[0], "proj")) {
        if (nt < 2 || !parse_int(tok[1], 1, 1000000, &n))
            return fail1("proj needs a size: proj:D (a dense layer on every step, e.g. proj:32), got '%s'", s), 0;
        sp->kind = LS_PROJ;
        sp->n = (int)n;
        *first = 2;
        return 1;
    }
    return -1;
}

/* the modifiers of the layers above: 1 ok, 0 error, -1 not theirs */
static int parse_modifier_ext(const char *tok, lspec *sp, const char *whole) {
    char buf[64], *eq;
    double d;
    long a = 0, b = 0; /* set by parse_int when ok (MSVC C4701 cannot see that) */
    if (sp->kind != LS_POOL && sp->kind != LS_BN && sp->kind != LS_PROJ && sp->kind != LS_LAST && sp->kind != LS_TMEAN)
        return -1;
    strcpy(buf, tok); /* the caller checked the length */
    eq = strchr(buf, '=');
    if (eq) *eq++ = '\0';
    if (sp->kind == LS_POOL) {
        if (eq && !strcmp(buf, "stride")) {
            char *x = strchr(eq, 'x');
            if (x) *x++ = '\0';
            if (!parse_int(eq, 1, 1000, &a) || (x && !parse_int(x, 1, 1000, &b)))
                return fail1("stride must be a positive integer, or SxT for rows x columns, in '%s'", whole), 0;
            if (!x) b = a;
            sp->sh = (int)a;
            sp->sw = (int)b;
            sp->stride = a == b ? (int)a : 0;
            return 1;
        }
        if (!eq && (!strcmp(buf, "avg") || !strcmp(buf, "max"))) {
            sp->pool_avg = buf[0] == 'a';
            return 1;
        }
        return fail1("'%s': pool takes stride=S or stride=SxT, and max or avg (e.g. pool:2x2:stride=1x2:avg)", whole), 0;
    }
    if (sp->kind == LS_BN) {
        if (eq && !strcmp(buf, "momentum")) {
            if (!parse_double(eq, &d) || !(d > 0 && d <= 1))
                return fail1("batchnorm momentum must be in (0, 1] (0.1 is usual): '%s'", whole), 0;
            sp->momentum = (float)d;
            sp->act_set = 1; /* the tag says [yours] */
            return 1;
        }
        if (eq && (!strcmp(buf, "eps") || !strcmp(buf, "epsilon"))) {
            if (!parse_double(eq, &d) || !(d > 0 && d < 1))
                return fail1("batchnorm eps must be in (0, 1) (1e-5 is usual): '%s'", whole), 0;
            sp->eps = (float)d;
            sp->act_set = 1;
            return 1;
        }
        return fail1("'%s': batchnorm takes momentum=M and eps=E (e.g. bn:momentum=0.1:eps=1e-5)", whole), 0;
    }
    if (sp->kind == LS_PROJ) {
        nmz_act act;
        nmz_init in;
        if (nmz_act_parse(buf, &act) == NMZ_OK && act != NMZ_ACT_SOFTMAX) {
            sp->act = act;
            sp->act_set = 1;
            if (eq) {
                if (act != NMZ_ACT_LEAKY_RELU || !parse_double(eq, &d) || d <= 0 || d >= 1)
                    return fail1("only leaky_relu takes a parameter, in (0,1): '%s'", whole), 0;
                sp->alpha = (float)d;
            }
            return 1;
        }
        if (!eq && nmz_init_parse(buf, &in) == NMZ_OK && in != NMZ_INIT_ORTHOGONAL) {
            sp->init = in;
            sp->init_set = in != NMZ_INIT_AUTO;
            return 1;
        }
        return fail1("'%s': proj takes an activation (linear tanh relu ...) and an init (auto xavier he)", whole), 0;
    }
    return fail1("'%s': last and tmean take no options", whole), 0;
}

static void free_parts(lspec *parts, int n) {
    int i;
    for (i = 0; i < n; i++) free_spec_parts(&parts[i]);
    free(parts);
}

/* res(SPEC,SPEC,...): the parts split at the commas outside parentheses */
static int parse_res(const char *s, lspec *sp) {
    size_t len = strlen(s), i, start = 4;
    int depth = 0, n = 0, cap = 0;
    lspec *parts = NULL;
    memset(sp, 0, sizeof *sp);
    for (i = 3; i < len; i++) { /* "res(" ... ")" with balanced parentheses, nothing after */
        if (s[i] == '(') depth++;
        if (s[i] == ')' && (--depth < 0 || (depth == 0 && i != len - 1))) break;
    }
    if (i != len || depth != 0 || len < 6)
        return fail1(len < 6 && depth == 0 ? "res(...) needs its layers between the parentheses, e.g. res(16:relu,16), "
                                             "got '%s'"
                                           : "res(...): unbalanced parentheses or text after the closing one in '%s'",
                     s),
               0;
    for (i = 4, depth = 0; i < len; i++) {
        char c = s[i];
        if (c == '(') depth++;
        if (c == ')' && i != len - 1) depth--;
        if ((c == ',' && depth == 0) || i == len - 1) {
            char part[512];
            size_t m = i - start;
            if (m == 0 || m >= sizeof part) {
                free_parts(parts, n);
                return fail1(m ? "res(...): a part is too long in '%s'"
                               : "res(...): an empty part in '%s' (separate the parts with single commas)",
                             s),
                       0;
            }
            if (n == 64) {
                free_parts(parts, n);
                return fail1("res(...) takes at most 64 parts: '%s'", s), 0;
            }
            if (n == cap) {
                lspec *p2 = realloc(parts, (size_t)(cap = cap ? 2 * cap : 4) * sizeof *p2);
                if (!p2) {
                    free_parts(parts, n);
                    return fail1("out of memory%s", NULL), 0;
                }
                parts = p2;
            }
            memcpy(part, s + start, m);
            part[m] = '\0';
            if (!parse_layer(part, &parts[n])) {
                char msg[600];
                nmz_status st = nmz__last_status();
                snprintf(msg, sizeof msg, "%s", nmz_last_error());
                free_parts(parts, n);
                nmz__fail(st, "in %s: %s", s, msg);
                return 0;
            }
            n++;
            start = i + 1;
        }
    }
    sp->kind = LS_RES;
    sp->sub = parts;
    sp->n_sub = n;
    return 1;
}

/* act[=alpha] | init | key=value modifiers after the fixed fields */
static int parse_modifier(const char *tok, lspec *sp, const char *whole) {
    char buf[64], *eq;
    double d;
    long n;
    if (strlen(tok) >= sizeof buf) return fail1("layer spec part too long: '%s'", tok), 0;
    {
        int r = parse_modifier_ext(tok, sp, whole);
        if (r >= 0) return r;
    }
    strcpy(buf, tok);
    eq = strchr(buf, '=');
    if (eq) *eq++ = '\0';
    if (!strcmp(buf, "stride") && eq) {
        if (sp->kind != LS_CONV && sp->kind != LS_POOL) return fail1("stride= only applies to conv/pool: '%s'", whole), 0;
        if (!parse_int(eq, 1, 1000, &n)) return fail1("stride must be a positive integer in '%s'", whole), 0;
        sp->stride = (int)n;
        return 1;
    }
    if (!strcmp(buf, "pad") && eq) {
        if (sp->kind != LS_CONV) return fail1("pad= only applies to conv layers: '%s'", whole), 0;
        if (!strcmp(eq, "same")) sp->pad = NMZ_PAD_SAME;
        else if (parse_int(eq, 0, 1000, &n)) sp->pad = (int)n;
        else return fail1("pad must be a number >= 0 or 'same' in '%s'", whole), 0;
        return 1;
    }
    if (IS_TF(sp->kind)) {
        nmz_act a;
        if (eq && (sp->kind == LS_BLOCK || sp->kind == LS_ATTN) && !strcmp(buf, "heads")) {
            if (!parse_int(eq, 1, 1024, &n)) return fail1("heads needs a positive integer in '%s'", whole), 0;
            sp->heads = (int)n;
            return 1;
        }
        if (eq && (sp->kind == LS_BLOCK || sp->kind == LS_ATTN) && (!strcmp(buf, "head_dim") || !strcmp(buf, "hd"))) {
            if (!parse_int(eq, 1, 100000, &n)) return fail1("head_dim needs a positive integer in '%s'", whole), 0;
            sp->head_dim = (int)n;
            return 1;
        }
        if (eq && sp->kind == LS_BLOCK && !strcmp(buf, "ff")) {
            if (!parse_int(eq, 1, 1000000, &n)) return fail1("ff needs a positive integer in '%s'", whole), 0;
            sp->ff = (int)n;
            return 1;
        }
        if (eq && sp->kind == LS_BLOCK && !strcmp(buf, "dropout")) {
            if (!parse_double(eq, &d) || d < 0 || d >= 1) return fail1("dropout needs a rate in [0, 1) in '%s'", whole), 0;
            sp->rate = (float)d;
            return 1;
        }
        if (!eq && (sp->kind == LS_BLOCK || sp->kind == LS_FFN) && nmz_act_parse(buf, &a) == NMZ_OK &&
            (a == NMZ_ACT_GELU || a == NMZ_ACT_GELU_TANH || a == NMZ_ACT_RELU)) {
            sp->act = a;
            sp->act_set = 1;
            return 1;
        }
        return fail1("'%s': see `help new` (block:heads=H:head_dim=K:ff=F:gelu|gelu_tanh|relu:dropout=R, attn:heads=H, "
                        "ffn:F:gelu|gelu_tanh|relu, pos:learned|sin:CTX, ln)", whole), 0;
    }
    if (sp->kind == LS_DENSE && sp->n == VOCAB_UNITS && !eq && !strcmp(buf, "tied")) {
        sp->tied = 1;
        return 1;
    }
    if (sp->kind == LS_DENSE && sp->tied && !eq && !strcmp(buf, "nobias")) { /* GPT-2's head: z = x*E^T */
        sp->tied = 2;
        return 1;
    }
    if (sp->kind == LS_EMBED || IS_RECURRENT(sp->kind)) {
        nmz_init in;
        if (sp->kind == LS_RNN && !strcmp(buf, "tanh") && !eq) return 1; /* the only RNN activation */
        if (sp->kind == LS_LSTM && eq && (!strcmp(buf, "forget_bias") || !strcmp(buf, "forget-bias"))) {
            if (!parse_double(eq, &d) || d < -100 || d > 100)
                return fail1("forget_bias needs a number (e.g. lstm:64:forget_bias=1), got '%s'", whole), 0;
            sp->forget_bias = (float)d;
            sp->fb_set = 1;
            return 1;
        }
        if (!eq && nmz_init_parse(buf, &in) == NMZ_OK) {
            if (sp->kind == LS_EMBED && in == NMZ_INIT_ORTHOGONAL)
                return fail1("'%s': orthogonal init is for recurrent layers (embed: auto xavier he)", whole), 0;
            sp->init = in;
            sp->init_set = in != NMZ_INIT_AUTO;
            return 1;
        }
        if (sp->kind == LS_EMBED) return fail1("'%s': embed takes only an init (auto xavier he)", whole), 0;
        nmz__fail(NMZ_ERR_ARG, "'%s': %s takes an init (auto orthogonal xavier he)%s", whole,
                  sp->kind == LS_LSTM ? "lstm" : sp->kind == LS_GRU ? "gru" : "rnn",
                  sp->kind == LS_LSTM ? " and forget_bias=F" : sp->kind == LS_RNN ? "; rnn always uses tanh" : "");
        return 0;
    }
    if (sp->kind == LS_DENSE || sp->kind == LS_CONV) {
        nmz_act a;
        nmz_init in;
        if (nmz_act_parse(buf, &a) == NMZ_OK) {
            sp->act = a;
            sp->act_set = 1;
            if (eq) {
                if (a != NMZ_ACT_LEAKY_RELU || !parse_double(eq, &d) || d <= 0 || d >= 1)
                    return fail1("only leaky_relu takes a parameter, in (0,1): '%s'", whole), 0;
                sp->alpha = (float)d;
            }
            return 1;
        }
        if (!eq && nmz_init_parse(buf, &in) == NMZ_OK) {
            sp->init = in;
            sp->init_set = in != NMZ_INIT_AUTO;
            return 1;
        }
        if (sp->kind == LS_CONV && sp->act_set)
            return fail1("unknown init or option in '%s' (inits: auto xavier he; options: stride= pad=)", whole), 0;
        nmz__fail(NMZ_ERR_ARG, "'%s' in '%s' is not an activation, init or option\n"
                               "       (activations: linear sigmoid tanh relu leaky_relu softmax; inits: auto xavier he)",
                  tok, whole);
        return 0;
    }
    return fail1("unexpected '%s' (see `help new`)", whole), 0;
}

static int parse_kernel(const char *s, int *kh, int *kw) {
    long a, b;
    char buf[32], *x;
    if (strlen(s) >= sizeof buf) return 0;
    strcpy(buf, s);
    x = strchr(buf, 'x');
    if (x) *x++ = '\0';
    if (!parse_int(buf, 1, 1000, &a)) return 0;
    b = a;
    if (x && !parse_int(x, 1, 1000, &b)) return 0;
    *kh = (int)a;
    *kw = (int)b;
    return 1;
}

/* embed:D[:init], rnn|lstm|gru:H[:init][:forget_bias=F], vocab[:act][:init] */
static int parse_text_layer(char **tok, int nt, const char *s, lspec *sp, int *first) {
    long n;
    if (!strcmp(tok[0], "embed") || !strcmp(tok[0], "embedding")) {
        if (nt < 2 || !parse_int(tok[1], 1, 100000, &n))
            return fail1("embed needs a vector size: embed:32, got '%s'", s), 0;
        sp->kind = LS_EMBED;
        sp->n = (int)n;
        *first = 2;
        return 1;
    }
    if (!strcmp(tok[0], "rnn") || !strcmp(tok[0], "lstm") || !strcmp(tok[0], "gru")) {
        if (nt < 2 || !parse_int(tok[1], 1, 100000, &n))
            return nmz__fail(NMZ_ERR_ARG, "%s needs a number of hidden units: %s:64, got '%s'", tok[0], tok[0], s), 0;
        sp->kind = !strcmp(tok[0], "rnn") ? LS_RNN : !strcmp(tok[0], "lstm") ? LS_LSTM : LS_GRU;
        sp->n = (int)n;
        *first = 2;
        return 1;
    }
    if (!strcmp(tok[0], "vocab")) {
        sp->kind = LS_DENSE;
        sp->n = VOCAB_UNITS;
        *first = 1;
        return 1;
    }
    if (!strcmp(tok[0], "pos")) {
        if (nt < 3 || !parse_int(tok[2], 1, 100000, &n) ||
            (strcmp(tok[1], "learned") && strcmp(tok[1], "sin") && strcmp(tok[1], "sinusoidal")))
            return fail1("pos needs a kind and a context length: pos:learned:128 or pos:sin:128, got '%s'", s), 0;
        sp->kind = LS_POS;
        sp->posk = strcmp(tok[1], "learned") ? NMZ_POS_SINUSOIDAL : NMZ_POS_LEARNED;
        sp->n = (int)n;
        *first = 3;
        return 1;
    }
    if (!strcmp(tok[0], "block") || !strcmp(tok[0], "attn") || !strcmp(tok[0], "attention")) {
        sp->kind = tok[0][0] == 'b' ? LS_BLOCK : LS_ATTN;
        sp->heads = 4;
        sp->act = NMZ_ACT_GELU;
        *first = 1;
        return 1;
    }
    if (!strcmp(tok[0], "ffn")) {
        sp->kind = LS_FFN;
        sp->act = NMZ_ACT_GELU;
        *first = 1;
        if (nt >= 2 && parse_int(tok[1], 1, 1000000, &n)) {
            sp->ff = (int)n;
            *first = 2;
        }
        return 1;
    }
    if (!strcmp(tok[0], "ln") || !strcmp(tok[0], "layernorm")) {
        sp->kind = LS_LN;
        *first = 1;
        return 1;
    }
    return -1;
}

static int parse_layer(const char *s, lspec *sp) {
    char *copy = nmz__strdup(s), *tok[16];
    int nt = 0, i, first = 1, ok = 0;
    long n;
    double d;
    memset(sp, 0, sizeof *sp);
    sp->stride = 0;
    if (!strncmp(s, "res(", 4)) { /* before the split at ':': the parts have their own */
        free(copy);
        return parse_res(s, sp);
    }
    if (!copy) return fail1("out of memory%s", NULL), 0;
    tok[nt++] = copy;
    for (i = 0; copy[i] && nt < 16; i++)
        if (copy[i] == ':') {
            copy[i] = '\0';
            tok[nt++] = copy + i + 1;
        }
    {
        int r = parse_layer_ext(tok, nt, s, sp, &first);
        if (r < 0) r = parse_text_layer(tok, nt, s, sp, &first);
        if (r == 0) goto out;
        if (r == 1) goto modifiers;
    }
    if (parse_int(tok[0], 1, 1000000, &n)) { /* N[:act][:init] */
        sp->kind = LS_DENSE;
        sp->n = (int)n;
    } else if (!strcmp(tok[0], "dense")) {
        if (nt < 2 || !parse_int(tok[1], 1, 1000000, &n)) {
            fail1("dense needs a size: dense:N, got '%s'", s);
            goto out;
        }
        sp->kind = LS_DENSE;
        sp->n = (int)n;
        first = 2;
    } else if (!strcmp(tok[0], "conv")) {
        if (nt < 3 || !parse_int(tok[1], 1, 100000, &n) || !parse_kernel(tok[2], &sp->kh, &sp->kw)) {
            fail1("conv needs filters and a kernel size: conv:FILTERS:K (e.g. conv:8:3 or conv:8:3x5), got '%s'", s);
            goto out;
        }
        sp->kind = LS_CONV;
        sp->n = (int)n;
        sp->stride = 1;
        first = 3;
    } else if (!strcmp(tok[0], "flatten")) { /* (pool, maxpool, avgpool: parse_layer_ext) */
        sp->kind = LS_FLATTEN;
    } else if (!strcmp(tok[0], "dropout")) {
        if (nt < 2 || !parse_double(tok[1], &d) || d < 0 || d >= 1) {
            fail1("dropout needs a rate in [0, 1): dropout:0.25, got '%s'", s);
            goto out;
        }
        sp->kind = LS_DROPOUT;
        sp->rate = (float)d;
        first = 2;
    } else {
        nmz__fail(NMZ_ERR_ARG, "layer spec must be a positive integer size (e.g. 64:relu) or start with dense:, conv:, pool:, "
                               "flatten, dropout:, embed:, rnn:, lstm:, gru:, pos:, block, attn, ffn, ln or vocab — got '%s'"
                               " (also: avgpool:, bn, res(...), proj:, last, tmean)", s);
        goto out;
    }
modifiers:
    for (i = first; i < nt; i++) {
        if (!*tok[i]) continue;
        if (!parse_modifier(tok[i], sp, s)) goto out;
    }
    ok = 1;
out:
    free(copy);
    return ok;
}

/* ----------------------------------------------------------- explaining */

void nmz_model_format(char *buf, size_t n, const char *what, const char *value, const char *tag, const char *why) {
    if (buf && n) snprintf(buf, n, "  %-24s %-15s %-9s %s", what, value, tag, why ? why : "");
}

static void explain(const nmz_model_env *env, const char *what, const char *value, const char *tag, const char *why) {
    char line[1024];
    nmz_model_format(line, sizeof line, what, value, tag, why);
    if (env && env->print) env->print(line, env->user);
}

static const char *tag_of(int set, int from_preset) { return set ? "[yours]" : from_preset ? "[preset]" : "[default]"; }

static void shape_str(char *b, size_t n, const nmz_layer *l, int out) {
    int r = out ? l->out_rank : l->in_rank, i, w = 0;
    const int *s = out ? l->out_shape : l->in_shape;
    for (i = 0; i < r && w >= 0 && (size_t)w < n; i++) {
        if (s[i] == NMZ_ANY_LENGTH) /* the time dimension of a sequence net */
            w += snprintf(b + w, n - (size_t)w, i ? "xT" : "T");
        else
            w += snprintf(b + w, n - (size_t)w, i ? "x%d" : "%d", s[i]);
    }
}

/* ----------------------------------------------------------- vocabulary */

/* Build the vocabulary from a text file. items < 0: auto-detect "one item
 * per line" (>= 20 lines, 90% of them <= 40 characters, none > 80). */
static int text_vocab(const char *path, int items, unsigned tnorm, nmz_vocab **out, int *items_used, size_t *n_chars,
                      size_t *bad, size_t *removed) {
    nmz_text_opts to = nmz_text_defaults();
    nmz_dataset *ds = NULL;
    to.seq_len = 1;
    to.items = items > 0;
    to.normalize = tnorm;
    if (nmz_dataset_load_text(&ds, path, &to) != NMZ_OK) return lib_fail("cannot read the text for the vocabulary");
    if (items < 0) {
        int nl = nmz_vocab_index(ds->vocab, '\n'), lines = 0, short_lines = 0, longest = 0, len = 0, i;
        for (i = 0; i <= ds->n_samples; i++) { /* seq_len 1: x[i] is character i (y holds the last) */
            int id = i < ds->n_samples ? (int)ds->x[i] : (int)ds->y[i - 1];
            if (id == nl) {
                if (len > 0) {
                    lines++;
                    short_lines += len <= 40;
                    if (len > longest) longest = len;
                }
                len = 0;
            } else {
                len++;
            }
        }
        if (len > 0) {
            lines++;
            short_lines += len <= 40;
            if (len > longest) longest = len;
        }
        items = lines >= 20 && short_lines * 10 >= lines * 9 && longest <= 80;
        if (items) {
            nmz_dataset_free(ds);
            ds = NULL;
            to.items = 1;
            if (nmz_dataset_load_text(&ds, path, &to) != NMZ_OK) return lib_fail("cannot read the text");
        }
    }
    *items_used = items > 0;
    *n_chars = ds->n_tokens;
    *bad = ds->invalid_utf8;
    *removed = ds->n_removed;
    if (nmz_vocab_copy(out, ds->vocab) != NMZ_OK) {
        nmz_dataset_free(ds);
        return lib_fail("vocabulary");
    }
    (*out)->items = *items_used;
    nmz_dataset_free(ds);
    return 0;
}

/* ------------------------------------------- losses for forecasting
 * (decisions 190-195): huber, gaussian_nll and heads read the raw outputs */

/* the output layer for these losses: linear unless you chose, and no text
 * model; the heads are checked against the output's size before anything
 * is built or explained */
static int forecast_loss_layers(int is_text, lspec *out, const char *spec) {
    nmz_net *probe = NULL;
    int one = 1, bad;
    if (is_text)
        return fail1("a text model predicts the next character with cross-entropy; huber, gauss and heads are for "
                     "tables of numbers%s", NULL);
    if (out->act_set && out->act == NMZ_ACT_SOFTMAX)
        return fail1("huber, gauss and heads read the raw outputs: end with a linear output (e.g. 3 instead of "
                     "3:softmax; a ce head has its own softmax)%s", NULL);
    if (!out->act_set) out->act = NMZ_ACT_LINEAR;
    bad = nmz_net_create(&probe, 1, &one, 0) != NMZ_OK || nmz_net_add(probe, nmz_layer_dense(out->n, NMZ_INIT_AUTO)) != NMZ_OK ||
          nmz_net_set_loss_spec(probe, spec) != NMZ_OK || nmz__loss_check(probe) != NMZ_OK;
    nmz_net_free(probe);
    return bad ? lib_fail("--loss") : 0;
}

/* the loss lines of `new` for huber, gaussian_nll and heads */
static void explain_forecast_loss(const nmz_model_env *env, const nmz_net *net) {
    char spec[160], why[300], what[64], val[64];
    int i, n = nmz_net_loss_head_count(net);
    nmz_loss kind = nmz_net_loss_kind(net);
    nmz_loss_head h;
    nmz_net_loss_spec(net, spec, sizeof spec);
    if (kind == NMZ_LOSS_HUBER) {
        nmz_net_loss_head(net, 0, &h);
        snprintf(why, sizeof why, "1/2 e^2 while |y-t| <= %g, then %g*(|e| - %g): a far-off target pulls with at most %g",
                 (double)h.delta, (double)h.delta, 0.5 * h.delta, (double)h.delta);
        explain(env, "loss", spec, "[yours]", why);
        return;
    }
    if (kind == NMZ_LOSS_GAUSSIAN_NLL) {
        nmz_net_loss_head(net, 0, &h);
        snprintf(why, sizeof why, "%d mean(s), then %d log-variance(s) s; L = 1/2 (s + (t-mu)^2 e^-s) per target "
                                  "(without 1/2 log 2pi)",
                 h.count / 2, h.count / 2);
        explain(env, "loss", spec, "[yours]", why);
        snprintf(val, sizeof val, "[%g, %g]", (double)NMZ_GAUSS_LOGVAR_MIN, (double)NMZ_GAUSS_LOGVAR_MAX);
        explain(env, "  log-variance s", val, "[default]",
                "clamped for stability; predict gives the means and sigma = e^(s/2)");
        snprintf(val, sizeof val, "%d per row", nmz_net_target_size(net));
        explain(env, "  targets", val, "[auto]", "one per mean: the data has half as many target columns as outputs");
        return;
    }
    snprintf(val, sizeof val, "%d head%s", n, n == 1 ? "" : "s");
    explain(env, "loss", val, "[yours]", "L = sum over heads of w * (the head's mean over rows); every output in one head");
    for (i = 0; i < n; i++) {
        int a, b;
        nmz_net_loss_head(net, i, &h);
        a = h.first;
        b = h.first + h.count - 1;
        snprintf(what, sizeof what, "  head %d: %s", i + 1, nmz_head_kind_name(h.kind));
        if (a == b)
            snprintf(val, sizeof val, "%d", a);
        else
            snprintf(val, sizeof val, "%d-%d", a, b);
        if (h.weight != 1.0f) snprintf(val + strlen(val), sizeof val - strlen(val), " w=%g", (double)h.weight);
        switch (h.kind) {
        case NMZ_HEAD_MSE: snprintf(why, sizeof why, "1/2 (y-t)^2 per output"); break;
        case NMZ_HEAD_HUBER:
            snprintf(why, sizeof why, "1/2 e^2 while |e| <= %g, linear beyond (an outlier pulls with at most %g)",
                     (double)h.delta, (double)h.delta);
            break;
        case NMZ_HEAD_BCE:
            snprintf(why, sizeof why, "yes/no from a logit: p = sigmoid(z) inside, -t log p - (1-t) log(1-p); predict gives p");
            break;
        case NMZ_HEAD_CE:
            snprintf(why, sizeof why, "one of %d classes: softmax inside, -sum t log p, gradient p - t; predict gives p",
                     h.count);
            break;
        default:
            snprintf(why, sizeof why, "%d mean(s), then %d log-variance(s) for %d target(s); predict gives mean and sigma",
                     h.count / 2, h.count / 2, h.count / 2);
            break;
        }
        explain(env, what, val, "[yours]", why);
    }
    snprintf(val, sizeof val, "%d per row", nmz_net_target_size(net));
    explain(env, "  targets", val, "[auto]",
            "in the order of the outputs; a gauss head reads one per mean, a ce head one-hot rows");
}

/* ------------- building and explaining the layers of decisions 181-189 */

#define IS_SEQ_LAYER(k) \
    (IS_RECURRENT(k) || IS_TF(k) || (k) == LS_PROJ || (k) == LS_LAST || (k) == LS_TMEAN)

/* what a list of specs holds, the parts of res(...) included */
typedef struct spec_scan {
    int conv, seq, rnn, tf, attn;
} spec_scan;

static void scan_specs(const lspec *sp, int n, spec_scan *f) {
    int i;
    for (i = 0; i < n; i++) {
        f->conv |= sp[i].kind == LS_CONV || sp[i].kind == LS_POOL;
        f->seq |= IS_SEQ_LAYER(sp[i].kind);
        f->rnn |= IS_RECURRENT(sp[i].kind);
        f->tf |= IS_TF(sp[i].kind);
        f->attn |= sp[i].kind == LS_BLOCK || sp[i].kind == LS_ATTN;
        if (sp[i].kind == LS_RES) scan_specs(sp[i].sub, sp[i].n_sub, f);
    }
}

/* STEPSxFEATURES is a numeric sequence [T, F] when the net has a sequence
 * layer and no conv/pool layer; otherwise HxW stays a 1-channel image
 * (decision 187). parse_input read it as [1, T, F]. */
static int numeric_sequence(const char *input, const lspec *specs, int n, int *rank, int *shape) {
    spec_scan f;
    const char *x = strchr(input, 'x');
    memset(&f, 0, sizeof f);
    scan_specs(specs, n, &f);
    if (!x || strchr(x + 1, 'x') || *rank != 3 || !f.seq || f.conv) return 0;
    *rank = 2;
    shape[0] = shape[1];
    shape[1] = shape[2];
    return 1;
}

/* Checks of the new layers and of the parts of res(...), and the parts'
 * default activations: a dense or conv part relu, the last part of f
 * linear (f(x) may need negative values). 0 = fine, 1 = error set. */
static int check_specs_ext(lspec *sp, int n, int inside, int is_text, int is_seq, int steps) {
    int i;
    for (i = 0; i < n; i++) {
        lspec *p = &sp[i];
        if (inside && (p->kind == LS_EMBED || (p->kind == LS_DENSE && (p->n == VOCAB_UNITS || p->tied))))
            return fail1("embed and vocab cannot be parts of res(...): f(x) is added to x, so it keeps x's shape%s",
                         NULL);
        if (inside && !is_text && !is_seq && IS_SEQ_LAYER(p->kind))
            return fail1("a sequence layer inside res(...) needs a sequence input: the `text` input, or numbers as "
                         "STEPSxFEATURES (e.g. new 64x4 lstm:32 res(lstm:32) last 1)%s",
                         NULL);
        if ((p->kind == LS_LAST || p->kind == LS_TMEAN) && !is_seq)
            return fail1(is_text ? "last and tmean need a numeric sequence input like 64x4: a text model predicts "
                                   "the next token at every step%s"
                                 : "last and tmean need a sequence input given as STEPSxFEATURES (e.g. new 64x4 "
                                   "lstm:32 last 1)%s",
                         NULL);
        if (p->kind == LS_PROJ && !is_seq && !is_text)
            return fail1("proj:D is a dense layer on every step of a sequence: it needs an input given as "
                         "STEPSxFEATURES (e.g. new 64x4 proj:32 pos:learned:64 block last 1)%s",
                         NULL);
        if (p->kind == LS_POS && is_seq && p->n < steps) {
            nmz__fail(NMZ_ERR_ARG, "pos:...:%d: the context window must hold the %d steps of the input (pos:%s:%d)",
                      p->n, steps, p->posk == NMZ_POS_LEARNED ? "learned" : "sin", steps);
            return 1;
        }
        if (inside && !p->act_set && (p->kind == LS_DENSE || p->kind == LS_CONV))
            p->act = i == n - 1 ? NMZ_ACT_LINEAR : NMZ_ACT_RELU;
        if (p->kind == LS_RES && check_specs_ext(p->sub, p->n_sub, 1, is_text, is_seq, steps)) return 1;
    }
    return 0;
}

static int pool_is_2d(const lspec *sp) {
    return sp->pool_avg || sp->kh != sp->kw || (sp->sh && sp->sh != sp->sw);
}

/* pool:K (square max, square stride) is the older maxpool2d layer */
static nmz_layer *make_pool(const lspec *sp) {
    if (!pool_is_2d(sp)) return nmz_layer_maxpool2d(sp->n, sp->stride);
    return nmz_layer_pool2d(sp->pool_avg ? NMZ_POOL_AVG : NMZ_POOL_MAX, sp->kh, sp->kw, sp->sh, sp->sw);
}

static nmz_layer *make_ext_layer(const lspec *sp, int V);

/* one part of res(...): the layer, and its activation after it (or NULL) */
static nmz_layer *make_part(const lspec *sp, int V, nmz_layer **act) {
    nmz_layer *l = NULL;
    *act = NULL;
    switch (sp->kind) {
    case LS_DENSE: l = nmz_layer_dense(sp->n, sp->init); break;
    case LS_CONV: l = nmz_layer_conv2d(sp->n, sp->kh, sp->kw, sp->stride, sp->pad, sp->init); break;
    case LS_POOL: l = make_pool(sp); break;
    case LS_FLATTEN: l = nmz_layer_flatten(); break;
    case LS_DROPOUT: l = nmz_layer_dropout(sp->rate); break;
    case LS_RNN: l = nmz_layer_rnn(sp->n, sp->init); break;
    case LS_LSTM: l = nmz_layer_lstm(sp->n, sp->init, sp->fb_set ? sp->forget_bias : NMZ_LSTM_FORGET_BIAS); break;
    case LS_GRU: l = nmz_layer_gru(sp->n, sp->init); break;
    case LS_POS: l = nmz_layer_posenc(sp->posk, sp->n); break;
    case LS_BLOCK: l = nmz_layer_block(sp->heads, sp->head_dim, sp->ff, sp->act, sp->rate); break;
    case LS_ATTN: l = nmz_layer_attention(sp->heads, sp->head_dim); break;
    case LS_FFN: l = nmz_layer_ffn(sp->ff, sp->act); break;
    case LS_LN: l = nmz_layer_layernorm(); break;
    case LS_EMBED: fail1("embed cannot be a part of res(...)%s", NULL); return NULL;
    default: l = make_ext_layer(sp, V); break;
    }
    if (l && (sp->kind == LS_DENSE || sp->kind == LS_CONV || sp->kind == LS_PROJ) && sp->act != NMZ_ACT_LINEAR &&
        !(*act = nmz_layer_activation(sp->act, sp->alpha))) {
        nmz_layer_free(l);
        return NULL;
    }
    return l;
}

/* the layers of decisions 181-189 (pool: make_pool) */
static nmz_layer *make_ext_layer(const lspec *sp, int V) {
    switch (sp->kind) {
    case LS_BN: return nmz_layer_batchnorm(sp->momentum, sp->eps);
    case LS_PROJ: return nmz_layer_dense(sp->n, sp->init);
    case LS_LAST: return nmz_layer_last_step();
    case LS_TMEAN: return nmz_layer_time_mean();
    case LS_POOL: return make_pool(sp);
    case LS_RES: {
        nmz_layer *parts[128];
        int i, k = 0;
        for (i = 0; i < sp->n_sub; i++) {
            nmz_layer *act = NULL, *l = make_part(&sp->sub[i], V, &act);
            if (!l || k + 2 > 128) {
                nmz_layer_free(l);
                while (k--) nmz_layer_free(parts[k]);
                if (l) fail1("res(...) has too many layers%s", NULL);
                return NULL;
            }
            parts[k++] = l;
            if (act) parts[k++] = act;
        }
        return nmz_layer_residual(k, parts);
    }
    default: break;
    }
    fail1("unknown layer spec%s", NULL);
    return NULL;
}

/* the explanation line of a new layer: what, value, why */
static void explain_ext(const lspec *sp, const nmz_layer *l, const char *in, const char *outs, char *what, size_t wn,
                        char *val, size_t vn, const char **why) {
    switch (sp->kind) {
    case LS_POOL:
        snprintf(what, wn, "%s %s->%s", sp->pool_avg ? "avgpool" : "maxpool", in, outs);
        if (sp->sh && (sp->sh != sp->kh || sp->sw != sp->kw))
            snprintf(val, vn, "%dx%d s%dx%d", sp->kh, sp->kw, sp->sh, sp->sw);
        else
            snprintf(val, vn, "%dx%d", sp->kh, sp->kw);
        if (!*why)
            *why = sp->pool_avg ? "keeps the mean of each window: smooths, and every input gets its share of the "
                                  "gradient"
                                : "keeps the largest value of each window; the gradient goes to the winner";
        break;
    case LS_BN:
        snprintf(what, wn, "batchnorm %s", in);
        snprintf(val, vn, "m %g eps %g", sp->momentum ? (double)sp->momentum : (double)NMZ_BATCHNORM_MOMENTUM,
                 sp->eps ? (double)sp->eps : (double)NMZ_BATCHNORM_EPS);
        if (!*why)
            *why = l->in_rank == 3 ? "each channel -> mean 0, variance 1 over the batch and every position, then a "
                                     "learned gain and bias; evaluation uses running averages"
                   : l->in_rank == 2 ? "each feature -> mean 0, variance 1 over the batch and every step, then a "
                                       "learned gain and bias; evaluation uses running averages"
                                     : "each feature -> mean 0, variance 1 over the batch, then a learned gain and "
                                       "bias; evaluation uses running averages";
        break;
    case LS_RES:
        snprintf(what, wn, "res %s->%s", in, outs);
        snprintf(val, vn, "%d part%s", nmz_layer_residual_count(l), nmz_layer_residual_count(l) == 1 ? "" : "s");
        if (!*why) *why = "y = x + f(x): the shortcut carries x, and the gradient, past f unchanged";
        break;
    case LS_PROJ:
        snprintf(what, wn, "proj %s->%s", in, outs);
        snprintf(val, vn, "%s", nmz_act_name(sp->act));
        if (!*why) *why = "a dense layer applied to every step on its own: each step's numbers -> a vector of D";
        break;
    case LS_LAST:
        snprintf(what, wn, "last %s->%s", in, outs);
        val[0] = '\0';
        if (!*why) *why = "keeps the last step's vector: after a recurrent layer it has seen the whole sequence";
        break;
    case LS_TMEAN:
        snprintf(what, wn, "tmean %s->%s", in, outs);
        val[0] = '\0';
        if (!*why) *why = "the mean of the steps' vectors: every step counts the same";
        break;
    default:
        snprintf(what, wn, "%s", nmz_layer_type(l));
        val[0] = '\0';
        break;
    }
}

/* one line per part of a res(...) (recursively), after its own line */
static void explain_res_parts(const nmz_model_env *env, const nmz_layer *l, int depth) {
    int i;
    for (i = 0; i < nmz_layer_residual_count(l); i++) {
        const nmz_layer *p = nmz_layer_residual_part(l, i);
        char what[64], d[160];
        snprintf(what, sizeof what, "%*sf%d", 2 * depth, "", i);
        nmz_layer_describe(p, d, sizeof d);
        explain(env, what, nmz_layer_type(p), "[part]", d);
        if (nmz_layer_residual_count(p)) explain_res_parts(env, p, depth + 1);
    }
}

/* the inits used inside res(...), after the net is built */
static void explain_res_inits(const nmz_model_env *env, const nmz_layer *l, const char *prefix,
                              const char *(*reason)(int)) {
    int i;
    for (i = 0; i < nmz_layer_residual_count(l); i++) {
        const nmz_layer *p = nmz_layer_residual_part(l, i);
        char what[96];
        int init = nmz_layer_init_used(p);
        snprintf(what, sizeof what, "%s.f%d", prefix, i);
        if (nmz_layer_residual_count(p)) explain_res_inits(env, p, what, reason);
        if (init < 0) continue;
        {
            char w2[128];
            snprintf(w2, sizeof w2, "%s (%s)", what, nmz_layer_type(p));
            explain(env, w2, nmz_init_name((nmz_init)init), "[auto]", reason(init));
        }
    }
}

/* the training settings of a numeric-sequence net that the text block
 * explains for text models */
static void explain_seq_settings(const nmz_model_env *env, const nmz_train_opts *o, unsigned mask) {
    char buf[32];
    snprintf(buf, sizeof buf, "%g", (double)o->clip_norm);
    explain(env, "clip norm", buf, (mask & NMZ_SET_CLIP) ? "[yours]" : "[default]",
            o->clip_norm > 0 ? "if the gradient's global L2 norm exceeds this, scale it down (exploding gradients)"
                             : "no gradient clipping");
}

/* ------------------------------------------------------------------ new */

nmz_status nmz_model_new(int argc, char *const *argv, const nmz_model_env *env, nmz_net **result) {
    lspec *specs = NULL;
    int n_specs = 0, i, rank = 0, shape[NMZ_MAX_RANK], loss_set = 0, rc = 1, has_conv = 0, last_dense = -1;
    int norm_set = 0, seed_set = 0, n_dense = 0, *dense_sizes = NULL;
    uint64_t seed = DEFAULT_SEED;
    unsigned mask = 0;
    nmz_loss loss = NMZ_LOSS_MSE;
    const char *loss_spec = NULL; /* huber, gaussian_nll, heads: the spec (decision 190) */
    nmz_norm norm = NMZ_NORM_NONE;
    nmz_quick q, qt;
    nmz_train_opts o, user;
    nmz_net *net = NULL;
    const preset *pre = NULL;
    const char *input_text = NULL;
    char buf[160], what[200];
    const nmz_layer *prev;
    int is_text = 0, items = -1, items_set = 0, has_rnn = 0, V = 0, items_used = 0, has_tf = 0, ctx_len = 0, n_blocks = 0;
    int has_attn = 0, tied = 0;
    int is_seq = 0, seq_linear = 0; /* a numeric sequence STEPSxFEATURES; its linear output (decisions 187-188) */
    const char *data = NULL;
    nmz_vocab *vocab = NULL;
    nmz_bpe *bpe = NULL;
    int bpe_size = 0;
    const char *tok_path = NULL;
    size_t n_chars = 0, n_bad = 0, n_removed = 0, bpe_bytes = 0;
    unsigned tnorm = 0;
    char data_file[1024];

    if (!result) return nmz__fail(NMZ_ERR_ARG, "nmz_model_new: result is NULL");
    *result = NULL;
    nmz__fail(NMZ_ERR_ARG, "%s", ""); /* the error of this call, if any, starts empty */

    specs = calloc((size_t)argc + 16, sizeof *specs);
    dense_sizes = calloc((size_t)argc + 16, sizeof *dense_sizes);
    if (!specs || !dense_sizes) {
        fail1("out of memory%s", NULL);
        goto out;
    }
    memset(&user, 0, sizeof user);
    user = nmz_train_defaults();
    for (i = 0; i < argc; i++) {
        const char *a = argv[i];
        if (is_option(a)) {
            int r = nmz_train_option(argc, argv, &i, &user, &mask);
            const char *v;
            if (r < 0) goto out;
            if (r) continue;
            if (!strcmp(a, "--preset")) {
                if (!(v = opt_value(argc, argv, &i))) goto out;
                if (!(pre = find_preset(v))) {
                    fail1("unknown preset '%s' (available: mnist-cnn, mnist-mlp, cifar10-cnn, cifar10-vgg, names, char-rnn, "
                             "names-lstm, char-lstm, arabic-text, names-gpt, char-gpt, arabic-gpt)", v);
                    goto out;
                }
            } else if (!strcmp(a, "--data")) {
                if (!(data = opt_value(argc, argv, &i))) goto out;
            } else if (!strcmp(a, "--bpe")) { /* a byte-level BPE tokenizer of N tokens, trained on --data */
                if (!(v = opt_value(argc, argv, &i))) goto out;
                bpe_size = atoi(v);
                if (bpe_size < 257 || bpe_size > 1000000) {
                    fail1("--bpe N: a byte-level tokenizer has 257 .. 1000000 tokens (256 bytes, merges, <|endoftext|>), got '%s'",
                          v);
                    goto out;
                }
            } else if (!strcmp(a, "--tokenizer")) { /* GPT-2's vocab.json + merges.txt (a directory), or a model's */
                if (!(tok_path = opt_value(argc, argv, &i))) goto out;
            } else if (!strcmp(a, "--strip-diacritics")) {
                tnorm |= NMZ_TEXT_STRIP_DIACRITICS;
            } else if (!strcmp(a, "--unify-alef")) {
                tnorm |= NMZ_TEXT_UNIFY_ALEF;
            } else if (!strcmp(a, "--items") || !strcmp(a, "--no-items")) {
                items = !strcmp(a, "--items");
                items_set = 1;
            } else if (!strcmp(a, "--loss")) {
                if (!(v = opt_value(argc, argv, &i))) goto out;
                if (nmz_loss_spec_parse(v, &loss, NULL, 0, NULL) != NMZ_OK) {
                    lib_fail("--loss");
                    goto out;
                }
                loss_spec = v;
                loss_set = 1;
            } else if (!strcmp(a, "--normalize")) {
                if (!(v = opt_value(argc, argv, &i))) goto out;
                if (nmz_norm_parse(v, &norm) != NMZ_OK) {
                    lib_fail("--normalize");
                    goto out;
                }
                norm_set = 1;
            } else if (!strcmp(a, "--seed")) {
                if (!(v = opt_value(argc, argv, &i))) goto out;
                if (!parse_u64(v, &seed)) {
                    fail1("--seed needs a non-negative integer, got '%s'", v);
                    goto out;
                }
                seed_set = 1;
            } else {
                fail1("unknown option '%s' for new (see `help new`)", a);
                goto out;
            }
        } else if (!input_text) {
            input_text = a;
        } else {
            if (!parse_layer(a, &specs[n_specs])) goto out;
            n_specs++;
        }
    }
    if (env && env->ready && env->ready(env->user)) { /* e.g. the program's --device: it reports its own error */
        nmz__fail(NMZ_ERR_STATE, "%s", "");
        goto out;
    }
    if (pre) {
        if (input_text) {
            fail1("--preset defines the layers; do not also give sizes (got '%s')", input_text);
            goto out;
        }
        input_text = pre->input;
        for (i = 0; pre->layers[i][0]; i++) {
            if (!parse_layer(pre->layers[i][0], &specs[n_specs])) goto out;
            specs[n_specs].why = pre->layers[i][1];
            specs[n_specs].act_set = specs[n_specs].init_set = 0;
            n_specs++;
        }
    }
    if (!input_text || n_specs == 0) {
        fail1("usage: new INPUT LAYER... [options]   e.g. `new 2 4 1`, `new 1x28x28 conv:8:3 pool:2 10:softmax`, "
                 "or `new --preset mnist-cnn` (see `help new`)%s", NULL);
        goto out;
    }
    is_text = !strcmp(input_text, "text");
    if (is_text) {
        rank = 1;
        shape[0] = NMZ_ANY_LENGTH;
        if (!data && pre) data = pre->data;
        if (!items_set && pre && pre->data && data == pre->data) items = pre->items;
        if (tok_path || bpe_size) { /* byte-level BPE instead of characters (decision 174) */
            if (tok_path && bpe_size) {
                fail1("give --bpe N (train a tokenizer on --data) or --tokenizer PATH (use one), not both%s", NULL);
                goto out;
            }
            if (bpe_size && !data) {
                fail1("--bpe N trains the tokenizer on --data FILE%s", NULL);
                goto out;
            }
            if (items_set && items) {
                fail1("--items: a BPE model reads running text (separate items with <|endoftext|>)%s", NULL);
                goto out;
            }
            if (tok_path) {
                if (nmz__load_tokenizer(tok_path, &bpe) != NMZ_OK) goto out;
            } else {
                static const char *const specials[1] = {"<|endoftext|>"};
                snprintf(data_file, sizeof data_file, "%s", data);
                if (env && env->data_path) {
                    char err[400] = "";
                    if (env->data_path(data, data_file, sizeof data_file, err, sizeof err, env->user)) {
                        nmz__fail(NMZ_ERR_IO, "%s", err[0] ? err : "the data set for the tokenizer is not available");
                        goto out;
                    }
                }
                if (nmz_bpe_train_file(&bpe, data_file, bpe_size, specials, 1, &bpe_bytes) != NMZ_OK) goto out;
            }
            V = nmz_bpe_size(bpe);
            items_used = 0;
            rank = 1;
            shape[0] = NMZ_ANY_LENGTH;
            goto text_ready;
        }
        if (!data) {
            fail1("a text model needs --data FILE to build its character vocabulary (or --bpe N, --tokenizer PATH)%s",
                  NULL);
            goto out;
        }
        snprintf(data_file, sizeof data_file, "%s", data);
        if (env && env->data_path) {
            char err[400] = "";
            if (env->data_path(data, data_file, sizeof data_file, err, sizeof err, env->user)) {
                nmz__fail(NMZ_ERR_IO, "%s", err[0] ? err : "the data set for the vocabulary is not available");
                goto out;
            }
        }
        if (text_vocab(data_file, items, tnorm, &vocab, &items_used, &n_chars, &n_bad, &n_removed)) {
            if (pre && data == pre->data && !strncmp(data, "data/", 5)) {
                char msg[600];
                nmz_status ls = nmz__last_status();
                snprintf(msg, sizeof msg, "%s", nmz_last_error());
                nmz__fail(ls, "%s\n       (the %s preset uses %s: run `cmake --build build --target data-text`, or pass --data FILE)",
                          msg, pre->name, data);
            }
            goto out;
        }
        V = vocab->size;
    text_ready:;
    } else if (!parse_input(input_text, &rank, shape)) {
        fail1("the input must be a size like 784, a shape like 1x28x28, or `text`, got '%s'", input_text);
        goto out;
    }
    if (tnorm && !is_text) {
        fail1("--strip-diacritics/--unify-alef apply to text models only%s", NULL);
        goto out;
    }
    if (!is_text) is_seq = numeric_sequence(input_text, specs, n_specs, &rank, shape);
    for (i = 0; i < n_specs; i++) {
        if (IS_TF(specs[i].kind) || (specs[i].kind == LS_DENSE && specs[i].tied)) {
            if (!is_text && (!is_seq || specs[i].tied)) {
                fail1("Transformer layers (pos, block, attn, ffn, ln, vocab:tied) need the `text` input (e.g. new text "
                         "embed:64 pos:learned:128 block block ln vocab:tied --data FILE)%s",
                         specs[i].tied ? "" : "; numbers given as STEPSxFEATURES are a sequence too (e.g. new 64x4 "
                                              "proj:32 pos:learned:64 block last 1)");
                goto out;
            }
            has_tf = 1;
            has_attn |= specs[i].kind == LS_BLOCK || specs[i].kind == LS_ATTN;
            n_blocks += specs[i].kind == LS_BLOCK;
            tied |= specs[i].tied;
            if (specs[i].kind == LS_POS && (ctx_len == 0 || specs[i].n < ctx_len)) ctx_len = specs[i].n;
        }
        if (specs[i].kind == LS_EMBED || IS_RECURRENT(specs[i].kind)) {
            if (!is_text && (!is_seq || specs[i].kind == LS_EMBED)) {
                fail1("embed/rnn/lstm/gru layers need the `text` input (e.g. new text embed:32 lstm:64 vocab --data "
                         "FILE)%s",
                         specs[i].kind == LS_EMBED ? "" : "; numbers given as STEPSxFEATURES are a sequence too (e.g. "
                                                          "new 64x4 lstm:32 last 1)");
                goto out;
            }
            has_rnn |= IS_RECURRENT(specs[i].kind);
        }
        if (specs[i].kind == LS_DENSE && specs[i].n == VOCAB_UNITS) {
            if (!is_text) {
                fail1("`vocab` (one output per character) needs the `text` input%s", NULL);
                goto out;
            }
            specs[i].n = V;
            if (!specs[i].act_set) specs[i].act = NMZ_ACT_SOFTMAX;
        }
    }
    if (is_text && specs[0].kind != LS_EMBED) {
        fail1("a text model starts with an embedding layer (e.g. embed:32): characters arrive as ids%s", NULL);
        goto out;
    }
    if (check_specs_ext(specs, n_specs, 0, is_text, is_seq, is_seq ? shape[0] : 0)) goto out;
    { /* what the parts of res(...) hold counts like the layers outside it */
        spec_scan f;
        memset(&f, 0, sizeof f);
        scan_specs(specs, n_specs, &f);
        has_rnn |= f.rnn && (is_text || is_seq);
        if (f.conv) has_conv = 1;
        if (is_text) {
            has_tf |= f.tf;
            has_attn |= f.attn;
        }
    }
    for (i = 0; i < n_specs; i++) {
        if (specs[i].kind == LS_CONV || specs[i].kind == LS_POOL) has_conv = 1;
        if (specs[i].kind == LS_DENSE) {
            last_dense = i;
            dense_sizes[++n_dense] = specs[i].n;
        }
    }
    if (last_dense != n_specs - 1) {
        fail1("the last layer must be a dense layer (the output), e.g. 10:softmax%s", NULL);
        goto out;
    }
    if (has_conv && rank != 3) {
        fail1("conv/pool layers need an image input shape like 1x28x28 (got '%s')", input_text);
        goto out;
    }

    /* defaults */
    dense_sizes[0] = 1;
    for (i = 0; i < rank; i++) dense_sizes[0] *= shape[i] ? shape[i] : V;
    if (nmz_quick_defaults(n_dense + 1, dense_sizes, &q) != NMZ_OK) {
        lib_fail("new");
        goto out;
    }
    for (i = 0; i < n_specs; i++) {
        if (specs[i].act_set) continue;
        if (i == last_dense && is_seq && q.output_act == NMZ_ACT_SIGMOID) seq_linear = 1; /* a forecast */
        if (specs[i].kind == LS_CONV) specs[i].act = NMZ_ACT_RELU;
        if (specs[i].kind == LS_DENSE)
            specs[i].act = i == last_dense ? (seq_linear ? NMZ_ACT_LINEAR : q.output_act)
                                           : (has_conv || has_rnn || is_seq ? NMZ_ACT_RELU : q.hidden_act);
    }
    if (!loss_set) loss = specs[last_dense].act == NMZ_ACT_SOFTMAX ? NMZ_LOSS_CROSS_ENTROPY : NMZ_LOSS_MSE;
    if (NMZ__HOST_LOSS(loss) && forecast_loss_layers(is_text, &specs[last_dense], loss_spec)) goto out;
    nmz_quick_train_defaults(loss, &qt);
    o = qt.train;
    if (pre) {
        o.optimizer = pre->opt;
        o.learning_rate = pre->lr;
        o.batch_size = pre->batch;
        o.max_epochs = pre->epochs;
        o.schedule = pre->sched;
        o.min_lr = 0.0f;
        o.target_loss = pre->target;
        if (!norm_set) norm = pre->norm;
    } else if (has_conv) {
        o.optimizer = NMZ_OPT_ADAM;
        o.learning_rate = 0.001f;
        o.max_epochs = 10;
        if (!norm_set) norm = NMZ_NORM_ZSCORE;
    } else if (is_text) {
        o.optimizer = NMZ_OPT_ADAM;
        o.learning_rate = 0.003f;
        o.max_epochs = 30;
        o.target_loss = 0;
    } else if (is_seq) { /* numeric sequences (decision 188) */
        o.optimizer = NMZ_OPT_ADAM;
        o.learning_rate = 0.001f;
        o.max_epochs = 50;
        o.clip_norm = has_rnn ? 5.0f : 1.0f;
    }
    if (is_text) { /* recurrent defaults: clipping, validation, early stopping */
        o.seq_len = pre && pre->seq_len ? pre->seq_len : items_used ? 16 : 64;
        o.carry_state = pre && pre->data ? pre->carry : !items_used;
        o.val_fraction = 0.1f;
        o.clip_norm = has_rnn ? 5.0f : 0.0f;
        o.patience = 3;
        o.shuffle = !o.carry_state;
    }
    if (is_text && has_tf) { /* Transformer defaults (DESIGN decisions 94-97) */
        if (!pre) {
            o.optimizer = NMZ_OPT_ADAMW;
            o.learning_rate = 0.001f;
            o.max_epochs = 20;
            o.schedule = NMZ_SCHED_WARMUP_COSINE;
            o.batch_size = 32;
            if (ctx_len) o.seq_len = ctx_len;
        }
        o.carry_state = 0; /* attention sees its whole window; nothing to carry between batches */
        o.shuffle = 1;
        o.clip_norm = 1.0f;
        o.weight_decay = 0.1f;
        o.decay_all = 0;
    }
    if ((mask & NMZ_SET_CARRY) && user.carry_state && has_attn) {
        fail1("--carry does not apply to attention: a Transformer sees its whole context window in every sequence "
                 "(the KV cache is only used when generating)%s", NULL);
        goto out;
    }
    if (mask & NMZ_SET_VAL) o.val_fraction = user.val_fraction;
    if (mask & NMZ_SET_CLIP) o.clip_norm = user.clip_norm;
    if (mask & NMZ_SET_CARRY) {
        o.carry_state = user.carry_state;
        if (!(mask & NMZ_SET_SHUFFLE)) o.shuffle = !o.carry_state;
    }
    if (mask & NMZ_SET_PATIENCE) o.patience = user.patience;
    if (mask & NMZ_SET_SEQLEN) o.seq_len = user.seq_len;
    if (mask & NMZ_SET_LR) o.learning_rate = user.learning_rate;
    if (mask & NMZ_SET_MOMENTUM) o.momentum = user.momentum;
    if (mask & NMZ_SET_BATCH) o.batch_size = user.batch_size;
    if (mask & NMZ_SET_EPOCHS) o.max_epochs = user.max_epochs;
    if (mask & NMZ_SET_TARGET) o.target_loss = user.target_loss;
    if (mask & NMZ_SET_SHUFFLE) o.shuffle = user.shuffle;
    if (mask & NMZ_SET_OPTIMIZER) {
        o.optimizer = user.optimizer;
        if (!(mask & NMZ_SET_LR))
            o.learning_rate = o.optimizer == NMZ_OPT_SGD ? qt.train.learning_rate : 0.001f;
        /* AdamW chosen by hand: decay 0.01, the usual default (decision 112) */
        if (o.optimizer == NMZ_OPT_ADAMW && o.weight_decay == 0.0f && !(mask & NMZ_SET_DECAY)) o.weight_decay = 0.01f;
    }
    if (mask & NMZ_SET_BETAS) {
        o.beta1 = user.beta1;
        o.beta2 = user.beta2;
        o.epsilon = user.epsilon;
    }
    if (mask & NMZ_SET_SCHEDULE) {
        o.schedule = user.schedule;
        o.step_size = user.step_size;
        o.gamma = user.gamma;
        o.min_lr = user.min_lr;
    }
    if (mask & NMZ_SET_DECAY) {
        o.weight_decay = user.weight_decay;
        o.decay_all = user.decay_all;
    }
    if (has_tf && o.schedule == NMZ_SCHED_WARMUP_COSINE && !(mask & NMZ_SET_SCHEDULE)) o.min_lr = o.learning_rate / 10;
    if (ctx_len && o.seq_len > ctx_len) {
        nmz__fail(NMZ_ERR_ARG, "sequence length %d is longer than the context window (pos:...:%d)", o.seq_len, ctx_len);
        goto out;
    }
    if (mask & NMZ_SET_WARMUP) {
        o.warmup_steps = user.warmup_steps;
    } else if (o.schedule == NMZ_SCHED_WARMUP_COSINE && is_text) {
        /* about 5% of all updates (at least 10): batches per epoch from the text's size */
        double seqs = (double)n_chars / (o.seq_len > 0 ? o.seq_len : 64) * (1.0 - o.val_fraction);
        double total = ceil(seqs / o.batch_size) * o.max_epochs;
        o.warmup_steps = (int)(total / 20 > 10 ? total / 20 : 10);
    }

    /* build, explaining as we go */
    if (nmz_net_create(&net, rank, shape, seed) != NMZ_OK) {
        lib_fail("new");
        goto out;
    }
    if (pre) say(env, "Preset %s: %s\n", pre->name, pre->summary);
    if (pre)
        say(env, "Input %s   %s\n", input_text, pre->why_input);
    else if (is_text)
        say(env, "Input text   %s as ids 0..%d\n", bpe ? "byte-level BPE tokens" : "characters (Unicode code points)", V - 1);
    else if (rank == 3)
        say(env, "Input %s   %d channel(s) of %dx%d per sample\n", input_text, shape[0], shape[1], shape[2]);
    else if (is_seq)
        say(env, "Input %s   %d steps of %d number%s per sample (a numeric sequence, not token ids)\n", input_text,
            shape[0], shape[1], shape[1] == 1 ? "" : "s");
    else
        say(env, "Input %s   %d value(s) per sample\n", input_text, shape[0]);
    for (i = 0; i < n_specs; i++) {
        lspec *sp = &specs[i];
        nmz_layer *l = NULL;
        int is_out = i == last_dense, before = nmz_net_layer_count(net);
        prev = before ? nmz_net_layer(net, before - 1) : NULL;
        if (sp->kind == LS_DENSE && prev && prev->out_rank > 1 && !is_text) {
            if (nmz_net_add(net, nmz_layer_flatten()) != NMZ_OK) goto libfail;
            prev = nmz_net_layer(net, nmz_net_layer_count(net) - 1);
            shape_str(buf, sizeof buf, prev, 0);
            snprintf(what, sizeof what, "flatten %s->%d", buf, prev->out_shape[0]);
            explain(env, what, "", "[auto]",
                    is_seq ? "a dense layer after [steps, features] gets all steps in one row (last or tmean give one "
                             "vector per sequence)"
                           : "dense layers need a flat vector: the maps are laid out in one row");
        }
        switch (sp->kind) {
        case LS_DENSE:
            l = sp->tied == 2 ? nmz_layer_tied_output_nobias(sp->n)
                : sp->tied    ? nmz_layer_tied_output(sp->n)
                              : nmz_layer_dense(sp->n, sp->init);
            break;
        case LS_POS: l = nmz_layer_posenc(sp->posk, sp->n); break;
        case LS_BLOCK: l = nmz_layer_block(sp->heads, sp->head_dim, sp->ff, sp->act, sp->rate); break;
        case LS_ATTN: l = nmz_layer_attention(sp->heads, sp->head_dim); break;
        case LS_FFN: l = nmz_layer_ffn(sp->ff, sp->act); break;
        case LS_LN: l = nmz_layer_layernorm(); break;
        case LS_CONV: l = nmz_layer_conv2d(sp->n, sp->kh, sp->kw, sp->stride, sp->pad, sp->init); break;
        case LS_POOL: l = make_pool(sp); break;
        case LS_FLATTEN: l = nmz_layer_flatten(); break;
        case LS_DROPOUT: l = nmz_layer_dropout(sp->rate); break;
        case LS_EMBED: l = nmz_layer_embedding(V, sp->n, sp->init); break;
        case LS_RNN: l = nmz_layer_rnn(sp->n, sp->init); break;
        case LS_LSTM: l = nmz_layer_lstm(sp->n, sp->init, sp->fb_set ? sp->forget_bias : NMZ_LSTM_FORGET_BIAS); break;
        case LS_GRU: l = nmz_layer_gru(sp->n, sp->init); break;
        default: /* decisions 181-189 */
            if (!(l = make_ext_layer(sp, V))) {
                lib_fail("new"); /* the factory's own message (res: which part, and why) */
                goto out;
            }
            break;
        }
        if (nmz_net_add(net, l) != NMZ_OK) goto libfail;
        l = nmz_net_layer(net, nmz_net_layer_count(net) - 1);
        if (sp->kind != LS_FLATTEN && sp->kind != LS_DROPOUT && sp->kind != LS_POOL && sp->kind != LS_EMBED &&
            !IS_RECURRENT(sp->kind) && !IS_TF(sp->kind) && sp->act != NMZ_ACT_LINEAR &&
            nmz_net_add(net, nmz_layer_activation(sp->act, sp->alpha)) != NMZ_OK)
            goto libfail;
        {
            char in[48], outs[48], val[64];
            const char *why = sp->why;
            shape_str(in, sizeof in, l, 0);
            shape_str(outs, sizeof outs, l, 1);
            switch (sp->kind) {
            case LS_DENSE:
                snprintf(what, sizeof what, "%s %s->%s", is_out ? "output" : "dense", in, outs);
                snprintf(val, sizeof val, "%s%s", sp->tied ? "tied " : "", nmz_act_name(sp->act));
                if (!why && sp->tied)
                    why = sp->tied == 2 ? "z = h*E^T (no bias, GPT-2's head) reuses the embedding matrix E: one table in and out"
                          : bpe         ? "z = h*E^T + b reuses the embedding matrix E: one table for tokens in and out"
                                        : "z = h*E^T + b reuses the embedding matrix E: one table for characters in and out";
                if (!why && is_out && is_text && sp->act == NMZ_ACT_SOFTMAX)
                    why = bpe ? "applied at every time step: probabilities for the next token"
                              : "applied at every time step: probabilities for the next character";
                if (!why && is_out && !sp->act_set && NMZ__HOST_LOSS(loss))
                    why = "linear: the loss reads the raw outputs (its sigmoid, softmax and variances are inside it)";
                if (!why) why = sp->act_set ? act_reason(sp->act)
                                            : (is_out ? (seq_linear ? "linear: a forecast can be any real number "
                                                                      "(give :sigmoid for 0/1 targets)"
                                                                    : q.why_output_act)
                                                      : (has_conv  ? "relu, like the conv layers (He init)"
                                                         : is_seq    ? "relu: the usual hidden layer of a dense head"
                                                                     : q.why_hidden_act));
                break;
            case LS_CONV:
                snprintf(what, sizeof what, "conv %s->%s", in, outs);
                snprintf(val, sizeof val, "%dx %dx%d %s", sp->n, sp->kh, sp->kw, nmz_act_name(sp->act));
                if (!why) why = sp->act_set ? act_reason(sp->act)
                                            : "relu after a convolution is the standard choice; pairs with He init";
                break;
            case LS_POOL:
                if (pool_is_2d(sp)) {
                    explain_ext(sp, l, in, outs, what, sizeof what, val, sizeof val, &why);
                    break;
                }
                snprintf(what, sizeof what, "maxpool %s->%s", in, outs);
                snprintf(val, sizeof val, "%dx%d", sp->n, sp->n);
                if (!why) why = "keeps the largest value of each window; halves the map for a 2x2 window";
                break;
            case LS_FLATTEN:
                snprintf(what, sizeof what, "flatten %s->%s", in, outs);
                val[0] = '\0';
                if (!why) why = "lay the maps out as one vector";
                break;
            case LS_DROPOUT:
                snprintf(what, sizeof what, "dropout");
                snprintf(val, sizeof val, "%g", (double)sp->rate);
                if (!why) why = "randomly zero this fraction during training: discourages co-adapted units";
                break;
            case LS_EMBED:
                snprintf(what, sizeof what, "embed %d %s->%d", V, bpe ? "tokens" : "chars", sp->n);
                val[0] = '\0';
                if (!why)
                    why = bpe ? "a learned vector per token (row id of a V x D table)"
                              : "a learned vector per character (row id of a V x D table)";
                break;
            case LS_RNN:
                snprintf(what, sizeof what, "rnn %s->%s", in, outs);
                snprintf(val, sizeof val, "tanh");
                if (!why) why = "h_t = tanh(x_t W_xh + h_{t-1} W_hh + b): the time loop and BPTT run inside the layer";
                break;
            case LS_LSTM:
                snprintf(what, sizeof what, "lstm %s->%s", in, outs);
                snprintf(val, sizeof val, "i f g o");
                if (!why)
                    why = "c_t = f*c_{t-1} + i*g, h_t = o*tanh(c_t): gates decide what to forget, write and show";
                break;
            case LS_GRU:
                snprintf(what, sizeof what, "gru %s->%s", in, outs);
                snprintf(val, sizeof val, "z r h~");
                if (!why) why = "h_t = z*h_{t-1} + (1-z)*h~: an update gate mixes the old state and a candidate";
                break;
            case LS_POS:
                snprintf(what, sizeof what, "pos %s->%s", in, outs);
                snprintf(val, sizeof val, "%s %d", sp->posk == NMZ_POS_LEARNED ? "learned" : "sin", sp->n);
                if (!why)
                    why = sp->posk == NMZ_POS_LEARNED
                              ? "a learned vector per position 0..CTX-1 is added: attention alone cannot tell order"
                              : "fixed sin/cos waves of many frequencies are added: attention alone cannot tell order";
                break;
            case LS_BLOCK:
            case LS_ATTN: {
                int hd = 0, heads = 0;
                nmz_layer *at = sp->kind == LS_BLOCK ? NULL : l;
                if (!at) { /* the attention inside the block: read its resolved head size */
                    char d[160];
                    nmz_layer_describe(l, d, sizeof d);
                    sscanf(d, "block %*d (%d heads x %d", &heads, &hd);
                } else {
                    char d[160];
                    nmz_layer_describe(l, d, sizeof d);
                    sscanf(d, "attention %*d->%*d (%d heads x %d", &heads, &hd);
                }
                snprintf(what, sizeof what, "%s %s->%s", sp->kind == LS_BLOCK ? "block" : "attention", in, outs);
                snprintf(val, sizeof val, "%d heads x %d", heads, hd);
                if (!why)
                    why = sp->kind == LS_BLOCK ? "h = x + attn(LN(x)), y = h + ffn(LN(h)): pre-LayerNorm with residual "
                                                 "connections"
                                               : "softmax(q k^T / sqrt(d)) v over earlier positions only (causal mask)";
                break;
            }
            case LS_FFN:
                snprintf(what, sizeof what, "ffn %s->%s", in, outs);
                snprintf(val, sizeof val, "%d %s", sp->ff ? sp->ff : 4 * l->in_shape[1], nmz_act_name(sp->act));
                if (!why) why = "act(x W1 + b1) W2 + b2 at every position on its own";
                break;
            case LS_LN:
                snprintf(what, sizeof what, "layernorm %s", in);
                val[0] = '\0';
                if (!why) why = "each position's vector -> mean 0, variance 1, then a learned gain and bias";
                break;
            default: explain_ext(sp, l, in, outs, what, sizeof what, val, sizeof val, &why); break;
            }
            explain(env, what, val, tag_of(sp->act_set, sp->why != NULL), why);
            if (sp->kind == LS_RES) explain_res_parts(env, l, 1);
            if (sp->kind == LS_BLOCK) {
                char fwhy[200];
                size_t pc = 0;
                int p;
                for (p = 0; p < nmz_layer_param_count(l); p++) pc += nmz_layer_param_value(l, p)->size;
                snprintf(val, sizeof val, "%d %s", sp->ff ? sp->ff : 4 * l->in_shape[1], nmz_act_name(sp->act));
                snprintf(fwhy, sizeof fwhy, "%s; %zu weights in this block%s",
                         sp->act == NMZ_ACT_GELU ? "feed-forward x*Phi(x) (a smooth relu); hidden size 4D by default"
                                                 : "feed-forward with relu; hidden size 4D by default",
                         pc, sp->rate > 0 ? "; dropout on both residual branches" : "");
                explain(env, "  feed-forward", val, sp->ff || sp->act_set ? "[yours]" : "[default]", fwhy);
            }
            if (sp->kind == LS_LSTM) {
                double fb = sp->fb_set ? sp->forget_bias : NMZ_LSTM_FORGET_BIAS;
                char fwhy[160];
                snprintf(val, sizeof val, "%g", fb);
                snprintf(fwhy, sizeof fwhy, "f = sigmoid(... + bias) starts near sigmoid(%g) = %.2f: %s", fb,
                         1.0 / (1.0 + exp(-fb)),
                         fb > 0 ? "the cell keeps most of c at first (it can learn to forget)"
                                : "the cell forgets half or more of c at every step at first");
                explain(env, "  forget-gate bias", val, sp->fb_set ? "[yours]" : "[default]", fwhy);
            }
        }
    }
    if ((NMZ__HOST_LOSS(loss) ? nmz_net_set_loss_spec(net, loss_spec) : nmz_net_set_loss(net, loss)) != NMZ_OK ||
        nmz_net_set_normalization(net, norm) != NMZ_OK ||
        nmz_net_build(net) != NMZ_OK)
        goto libfail;
    *nmz_net_train_config(net) = o;
    if (vocab && nmz_net_set_vocab(net, vocab) != NMZ_OK) goto libfail;
    if (bpe && nmz_net_set_tokenizer(net, bpe) != NMZ_OK) goto libfail;
    {
        /* report the inits that were actually used */
        int li;
        for (li = 0; li < nmz_net_layer_count(net); li++) {
            nmz_layer *l = nmz_net_layer(net, li);
            int init = nmz_layer_init_used(l);
            if (init < 0) continue;
            snprintf(what, sizeof what, "  init layer %d (%s)", li, nmz_layer_type(l));
            explain(env, what, nmz_init_name((nmz_init)init), "[auto]", init_reason(init));
        }
        for (li = 0; li < nmz_net_layer_count(net); li++) /* the parts of res(...) */
            if (nmz_layer_residual_count(nmz_net_layer(net, li))) {
                snprintf(what, sizeof what, "  init %d", li);
                explain_res_inits(env, nmz_net_layer(net, li), what, init_reason);
            }
    }
    if (has_tf)
        explain(env, "  init (transformer)", "glorot", "[auto]",
                "q/k/v/output and feed-forward matrices Glorot uniform (He before relu); LayerNorm g = 1, b = 0; "
                "learned positions N(0, 0.02^2)");
    if (NMZ__HOST_LOSS(loss))
        explain_forecast_loss(env, net);
    else
        explain(env, "loss", nmz_loss_name(loss), tag_of(loss_set, 0),
                loss_set ? (loss == NMZ_LOSS_MSE ? "L = 1/2 sum (y-t)^2, averaged over the batch"
                                                 : "L = -sum t*log(p), fused with softmax: delta = p - t")
                         : loss == q.loss && !seq_linear ? q.why_loss
                         : (loss == NMZ_LOSS_CROSS_ENTROPY ? "softmax output: cross-entropy, gradient p - t"
                                                           : "the output is not softmax, so squared error"));
    explain(env, "normalize", nmz_norm_name(norm), tag_of(norm_set, pre != NULL),
            pre && !norm_set ? pre->why_norm
                             : norm == NMZ_NORM_ZSCORE ? "inputs -> mean 0, std 1 (fitted at the first train, stored in the model)"
                             : norm == NMZ_NORM_MINMAX ? "inputs -> [0, 1] (fitted at the first train, stored in the model)"
                                                       : "inputs are used as they are");
    explain(env, "optimizer", nmz_optimizer_name(o.optimizer), tag_of(mask & NMZ_SET_OPTIMIZER, pre != NULL),
            pre && !(mask & NMZ_SET_OPTIMIZER) ? pre->why_opt
            : o.optimizer == NMZ_OPT_ADAMW
                ? "AdamW: Adam plus weight decay that is not mixed into the adaptive step (decoupled)"
            : o.optimizer == NMZ_OPT_ADAM
                ? (has_conv ? "Adam: per-weight step sizes, robust for conv nets"
                   : is_text ? "Adam: per-weight step sizes; robust for embedding + recurrent weights"
                   : is_seq  ? "Adam: per-weight step sizes; robust for recurrent and attention weights on sequences"
                             : "Adam: per-weight step sizes from running gradient averages")
                : "gradient descent with momentum: the textbook method");
    snprintf(buf, sizeof buf, "%g", (double)o.learning_rate);
    explain(env, "learning rate", buf, tag_of(mask & NMZ_SET_LR, pre != NULL),
            (mask & NMZ_SET_LR) ? "your step size: each update moves the weights by the rate times the gradient"
            : pre ? pre->why_lr
            : has_tf && !is_seq ? "0.001: the usual peak rate for small Transformers (reached after the warm-up)"
            : o.optimizer == NMZ_OPT_ADAM
                ? (is_text && o.learning_rate > 0.0015f ? "a bit above Adam's usual 0.001: fine for a small RNN with clipping"
                                                       : "0.001 is Adam's standard step size")
                : qt.why_learning_rate);
    if (o.optimizer == NMZ_OPT_ADAMW) {
        snprintf(buf, sizeof buf, "%g", (double)o.weight_decay);
        explain(env, "weight decay", buf, tag_of(mask & NMZ_SET_DECAY, 0),
                o.decay_all ? "w <- w - lr*lambda*w for every parameter (--decay-all)"
                            : "w <- w - lr*lambda*w for weight matrices only; not biases, LayerNorm, embeddings, positions");
    }
    if (o.optimizer == NMZ_OPT_SGD) {
        snprintf(buf, sizeof buf, "%g", (double)o.momentum);
        explain(env, "momentum", buf, tag_of(mask & NMZ_SET_MOMENTUM, 0),
                (mask & NMZ_SET_MOMENTUM) ? "your share of the previous step kept in each update (0 = plain gradient descent)"
                                          : qt.why_momentum);
    } else {
        snprintf(buf, sizeof buf, "%g/%g/%g", (double)o.beta1, (double)o.beta2, (double)o.epsilon);
        explain(env, "beta1/beta2/eps", buf, tag_of(mask & NMZ_SET_BETAS, 0),
                "averaging rates of the gradient (m) and squared gradient (v), and a guard against /0");
    }
    snprintf(buf, sizeof buf, "%s", nmz_schedule_name(o.schedule));
    explain(env, "schedule", buf, tag_of(mask & NMZ_SET_SCHEDULE, pre != NULL),
            pre && !(mask & NMZ_SET_SCHEDULE) ? pre->why_sched
            : o.schedule == NMZ_SCHED_COSINE ? "cosine decay of the learning rate over the epochs"
            : o.schedule == NMZ_SCHED_WARMUP_COSINE
                ? "per batch: rise linearly to the rate, then a cosine down to rate/10 (Transformers need the warm-up)"
            : o.schedule == NMZ_SCHED_STEP   ? "multiply the learning rate by gamma every step-size epochs"
                                             : "the same learning rate in every epoch");
    if (o.schedule == NMZ_SCHED_WARMUP_COSINE) {
        snprintf(buf, sizeof buf, "%d", o.warmup_steps);
        explain(env, "  warm-up batches", buf, tag_of(mask & NMZ_SET_WARMUP, 0),
                "about 5% of all updates: early Adam steps are noisy, and big early updates can stall attention");
    }
    snprintf(buf, sizeof buf, "%d", o.batch_size);
    snprintf(what, sizeof what, "mini-batches of %d (the whole set when it is smaller): one update per batch", o.batch_size);
    explain(env, "batch size", buf, tag_of(mask & NMZ_SET_BATCH, pre != NULL),
            (mask & NMZ_SET_BATCH) ? what : pre ? pre->why_batch : qt.why_batch);
    snprintf(buf, sizeof buf, "%d", o.max_epochs);
    snprintf(what, sizeof what, "at most %d passes over the data", o.max_epochs);
    explain(env, "max epochs", buf, tag_of(mask & NMZ_SET_EPOCHS, pre != NULL),
            (mask & NMZ_SET_EPOCHS) ? what
            : pre ? pre->why_epochs
            : has_conv ? "at most 10 passes; use --limit while experimenting"
            : is_text  ? (has_tf ? "at most 20 passes; early stopping usually ends sooner"
                                 : "at most 30 passes; early stopping usually ends sooner")
            : is_seq   ? "at most 50 passes over the sequences (or until the target loss)"
                       : qt.why_epochs);
    snprintf(buf, sizeof buf, "%g", o.target_loss);
    if (o.target_loss <= 0)
        snprintf(what, sizeof what, "0 = no loss target: training runs its epochs (or early stopping ends it sooner)");
    else
        snprintf(what, sizeof what, "stop when the average %s <= %g",
                 NMZ__HOST_LOSS(loss) ? "loss" : loss == NMZ_LOSS_MSE ? "1/2*error^2" : "cross-entropy", o.target_loss);
    explain(env, "target loss", buf, tag_of(mask & NMZ_SET_TARGET, pre != NULL),
            (mask & NMZ_SET_TARGET) ? what
            : pre ? pre->why_target
            : is_text && !(mask & NMZ_SET_TARGET) ? "0 = no loss target; the validation loss decides (patience)"
                                                  : qt.why_target_loss);
    explain(env, "shuffle", o.shuffle ? "on" : "off", tag_of(mask & NMZ_SET_SHUFFLE, 0),
            "visit samples in a new random order every epoch");
    if (is_seq) explain_seq_settings(env, &o, mask);
    if (is_text) {
        if (bpe) {
            snprintf(buf, sizeof buf, "BPE, %d tokens", V);
            if (tok_path)
                snprintf(what, sizeof what, "byte-level BPE from %s: 256 bytes + %d merges + %d special; stored in the model",
                         tok_path, nmz_bpe_merge_count(bpe), nmz_bpe_special_count(bpe));
            else
                snprintf(what, sizeof what,
                         "byte-level BPE learned from %s (%zu bytes): 256 bytes + %d merges + <|endoftext|>; stored in the model",
                         data, bpe_bytes, nmz_bpe_merge_count(bpe));
            explain(env, "tokenizer", buf, tok_path ? "[yours]" : "[data]", what);
        } else {
            snprintf(buf, sizeof buf, "%d chars", V);
            snprintf(what, sizeof what, "from %s: %zu characters%s; stored in the model, so `generate` needs only the model",
                     data, n_chars, n_bad ? " (some invalid UTF-8 read as U+FFFD)" : "");
            explain(env, "vocabulary", buf, "[data]", what);
        }
        if (tnorm || n_removed) {
            snprintf(buf, sizeof buf, "%s%s", tnorm & NMZ_TEXT_STRIP_DIACRITICS ? "strip-marks" : "",
                     tnorm == NMZ_TEXT_NORMALIZE_ALL ? "+alef" : tnorm == NMZ_TEXT_UNIFY_ALEF ? "unify-alef" : "");
            snprintf(what, sizeof what, "%s%s: %zu characters removed; applied to every text the model reads",
                     tnorm & NMZ_TEXT_STRIP_DIACRITICS ? "tashkeel and tatweel removed" : "",
                     tnorm == NMZ_TEXT_NORMALIZE_ALL ? ", alef forms -> bare alef"
                     : tnorm == NMZ_TEXT_UNIFY_ALEF  ? "alef forms -> bare alef"
                                                     : "",
                     n_removed);
            explain(env, "text normalization", buf, "[yours]", what);
        }
        explain(env, "items", items_used ? "one per line" : "running text", items_set ? "[yours]" : pre && pre->data ? "[preset]" : "[auto]",
                items_used ? "newline = end of an item: `generate --count N` makes N separate items"
                           : "the text is one long stream");
        snprintf(buf, sizeof buf, "%d", o.seq_len);
        explain(env, "sequence length", buf, tag_of(mask & NMZ_SET_SEQLEN, pre != NULL),
                pre && !(mask & NMZ_SET_SEQLEN) && pre->why_seq ? pre->why_seq
                : has_attn ? (bpe ? "tokens per training sequence = the context window: every position is a prediction"
                                  : "characters per training sequence = the context window: every position is a prediction")
                           : "characters per training sequence = steps of backpropagation through time");
        explain(env, "carry state", o.carry_state ? "on" : "off", tag_of(mask & NMZ_SET_CARRY, pre != NULL),
                has_attn ? "attention sees the whole window of each sequence; sequences are shuffled"
                : o.carry_state ? "batch k+1 continues batch k: the state (h; and c in an LSTM) is carried over "
                                  "(truncated BPTT), no shuffling"
                                : "every sequence starts from a zero state; sequences are shuffled");
        snprintf(buf, sizeof buf, "%g%%", 100.0 * o.val_fraction);
        explain(env, "validation", buf, tag_of(mask & NMZ_SET_VAL, pre != NULL),
                "the last part of the text is held out: train and validation loss are reported every epoch");
        snprintf(buf, sizeof buf, "%g", (double)o.clip_norm);
        explain(env, "clip norm", buf, tag_of(mask & NMZ_SET_CLIP, pre != NULL),
                o.clip_norm > 0 ? "if the gradient's global L2 norm exceeds this, scale it down (exploding gradients)"
                                : "no gradient clipping");
        snprintf(buf, sizeof buf, "%d", o.patience);
        explain(env, "patience", buf, tag_of(mask & NMZ_SET_PATIENCE, pre != NULL),
                o.patience > 0 ? "stop when the validation loss has not improved for this many epochs; keep the best"
                               : "no early stopping");
    }
    snprintf(buf, sizeof buf, "%llu", (unsigned long long)seed);
    explain(env, "seed", buf, tag_of(seed_set, 0), "same seed => same initial weights and same shuffling, every run");
    if (env && env->after_settings) env->after_settings(env->user); /* e.g. the program's device line */
    if (has_tf && !ctx_len)
        say(env, "note: no position encoding (pos:learned:N or pos:sin:N): attention cannot tell where a %s is\n",
            is_seq ? "step" : "character");
    if (has_tf) {
        int li, heads = 0, hd = 0;
        for (li = 0; li < nmz_net_layer_count(net); li++) {
            char d[160];
            nmz_layer_describe(nmz_net_layer(net, li), d, sizeof d);
            if (sscanf(d, "block %*d (%d heads x %d", &heads, &hd) == 2 ||
                sscanf(d, "attention %*d->%*d (%d heads x %d", &heads, &hd) == 2)
                break;
        }
        say(env, "Transformer: context %d %s, %d block(s) x %d heads of %d, %zu parameters%s\n", ctx_len,
            is_seq ? "steps" : bpe ? "tokens" : "characters", n_blocks, heads, hd, nmz_net_param_count(net),
            tied ? " (the output shares the embedding)" : "");
    }
    say(env, "Created a network with %zu parameters.\n", nmz_net_param_count(net));
    *result = net;
    net = NULL;
    rc = 0;
    goto out;
libfail:
    lib_fail("new");
out:
    nmz_net_free(net);
    nmz_vocab_free(vocab);
    nmz_bpe_free(bpe);
    for (i = 0; specs && i < n_specs; i++) free_spec_parts(&specs[i]); /* res(...) parts */
    free(specs);
    free(dense_sizes);
    if (rc == 0) return NMZ_OK;
    return nmz__last_status() != NMZ_OK ? nmz__last_status() : NMZ_ERR_ARG;
}

/* -------------------------------------------------------- the presets */

int nmz_preset_count(void) { return (int)(sizeof k_presets / sizeof k_presets[0]); }

const char *nmz_preset_name(int i) { return i >= 0 && i < nmz_preset_count() ? k_presets[i].name : NULL; }

const char *nmz_preset_summary(int i) { return i >= 0 && i < nmz_preset_count() ? k_presets[i].summary : NULL; }

const char *nmz_preset_input(int i) { return i >= 0 && i < nmz_preset_count() ? k_presets[i].input : NULL; }

const char *nmz_preset_data(int i) { return i >= 0 && i < nmz_preset_count() ? k_presets[i].data : NULL; }

/* ---------------------------------------------------- training options */

/* returns 1 if consumed, 0 if not a training option, -1 on a bad value */
int nmz_train_option(int argc, char *const *argv, int *i, nmz_train_opts *o, unsigned *mask) {
    const char *a = argv[*i], *v;
    double d;
    long n;
    static const char *const valued[] = {"--lr",    "--momentum",  "--batch", "--epochs", "--target-loss",
                                         "--optimizer", "--beta1", "--beta2", "--eps",    "--schedule",
                                         "--step-size", "--gamma", "--min-lr", NULL};
    int k;
    if (!strcmp(a, "--shuffle") || !strcmp(a, "--no-shuffle")) {
        o->shuffle = !strcmp(a, "--shuffle");
        *mask |= NMZ_SET_SHUFFLE;
        return 1;
    }
    if (!strcmp(a, "--decay-all")) {
        o->decay_all = 1;
        *mask |= NMZ_SET_DECAY;
        return 1;
    }
    if (!strcmp(a, "--weight-decay") || !strcmp(a, "--warmup")) {
        if (!(v = opt_value(argc, argv, i))) return -1;
        if (!strcmp(a, "--weight-decay")) {
            if (!parse_double(v, &d) || d < 0 || d >= 10)
                return -fail1("--weight-decay needs a number in [0, 10) (AdamW's lambda), got '%s'", v);
            o->weight_decay = (float)d;
            *mask |= NMZ_SET_DECAY;
        } else {
            if (!parse_int(v, 0, 100000000L, &n)) return -fail1("--warmup needs a number of batches >= 0, got '%s'", v);
            o->warmup_steps = (int)n;
            *mask |= NMZ_SET_WARMUP;
        }
        return 1;
    }
    if (!strcmp(a, "--lr-steps")) { /* decision 196: RATExEPOCHS,... */
        if (!(v = opt_value(argc, argv, i))) return -1;
        if (nmz_lr_steps_parse(v, o) != NMZ_OK) return -1;
        *mask |= NMZ_SET_LR | NMZ_SET_SCHEDULE;
        return 1;
    }
    if (!strcmp(a, "--carry") || !strcmp(a, "--no-carry")) {
        o->carry_state = !strcmp(a, "--carry");
        *mask |= NMZ_SET_CARRY;
        return 1;
    }
    if (!strcmp(a, "--val") || !strcmp(a, "--clip") || !strcmp(a, "--patience") || !strcmp(a, "--seq-len")) {
        if (!(v = opt_value(argc, argv, i))) return -1;
        if (!strcmp(a, "--val")) {
            if (!parse_double(v, &d) || d < 0 || d >= 1) return -fail1("--val is a fraction in [0, 1), got '%s'", v);
            o->val_fraction = (float)d;
            *mask |= NMZ_SET_VAL;
        } else if (!strcmp(a, "--clip")) {
            if (!parse_double(v, &d) || d < 0) return -fail1("--clip needs a norm >= 0 (0 = off), got '%s'", v);
            o->clip_norm = (float)d;
            *mask |= NMZ_SET_CLIP;
        } else if (!strcmp(a, "--patience")) {
            if (!parse_int(v, 0, 100000, &n)) return -fail1("--patience needs an integer >= 0, got '%s'", v);
            o->patience = (int)n;
            *mask |= NMZ_SET_PATIENCE;
        } else {
            if (!parse_int(v, 1, 100000, &n)) return -fail1("--seq-len needs a positive integer, got '%s'", v);
            o->seq_len = (int)n;
            *mask |= NMZ_SET_SEQLEN;
        }
        return 1;
    }
    for (k = 0; valued[k] && strcmp(a, valued[k]); k++) {
    }
    if (!valued[k]) return 0;
    if (!(v = opt_value(argc, argv, i))) return -1;
    switch (k) {
    case 0:
        if (!parse_double(v, &d) || d <= 0) return -fail1("--lr needs a positive number, got '%s'", v);
        o->learning_rate = (float)d;
        *mask |= NMZ_SET_LR;
        break;
    case 1:
        if (!parse_double(v, &d) || d < 0 || d >= 1) return -fail1("--momentum must be in [0, 1), got '%s'", v);
        o->momentum = (float)d;
        *mask |= NMZ_SET_MOMENTUM;
        break;
    case 2:
        if (!parse_int(v, 1, 1000000000L, &n)) return -fail1("--batch needs a positive integer, got '%s'", v);
        o->batch_size = (int)n;
        *mask |= NMZ_SET_BATCH;
        break;
    case 3:
        if (!parse_int(v, 1, 1000000000L, &n)) return -fail1("--epochs needs a positive integer, got '%s'", v);
        o->max_epochs = (int)n;
        *mask |= NMZ_SET_EPOCHS;
        break;
    case 4:
        if (!parse_double(v, &d) || d < 0) return -fail1("--target-loss needs a number >= 0, got '%s'", v);
        o->target_loss = d;
        *mask |= NMZ_SET_TARGET;
        break;
    case 5:
        if (nmz_optimizer_parse(v, &o->optimizer) != NMZ_OK) return -lib_fail("--optimizer");
        *mask |= NMZ_SET_OPTIMIZER;
        break;
    case 6:
    case 7:
        if (!parse_double(v, &d) || d < 0 || d >= 1) return -fail1("Adam betas must be in [0, 1), got '%s'", v);
        if (k == 6) o->beta1 = (float)d;
        else o->beta2 = (float)d;
        *mask |= NMZ_SET_BETAS;
        break;
    case 8:
        if (!parse_double(v, &d) || d <= 0) return -fail1("--eps needs a positive number, got '%s'", v);
        o->epsilon = (float)d;
        *mask |= NMZ_SET_BETAS;
        break;
    case 9:
        if (nmz_schedule_parse(v, &o->schedule) != NMZ_OK) return -lib_fail("--schedule");
        *mask |= NMZ_SET_SCHEDULE;
        break;
    case 10:
        if (!parse_int(v, 1, 1000000000L, &n)) return -fail1("--step-size needs a positive integer, got '%s'", v);
        o->step_size = (int)n;
        *mask |= NMZ_SET_SCHEDULE;
        break;
    case 11:
        if (!parse_double(v, &d) || d <= 0 || d > 1) return -fail1("--gamma must be in (0, 1], got '%s'", v);
        o->gamma = (float)d;
        *mask |= NMZ_SET_SCHEDULE;
        break;
    default:
        if (!parse_double(v, &d) || d < 0) return -fail1("--min-lr needs a number >= 0, got '%s'", v);
        o->min_lr = (float)d;
        *mask |= NMZ_SET_SCHEDULE;
        break;
    }
    return 1;
}


/* append to buf (as printf would print) */
static void put(char *buf, size_t n, size_t *w, const char *fmt, ...)
#if defined(__GNUC__)
    __attribute__((format(printf, 4, 5)))
#endif
    ;
static void put(char *buf, size_t n, size_t *w, const char *fmt, ...) {
    va_list ap;
    int k;
    if (*w >= n) return;
    va_start(ap, fmt);
    k = vsnprintf(buf + *w, n - *w, fmt, ap);
    va_end(ap);
    if (k > 0) *w = *w + (size_t)k < n ? *w + (size_t)k : n;
}

void nmz_train_describe(const nmz_train_opts *o, char *buf, size_t n) {
    size_t w = 0;
    if (!buf || !n) return;
    buf[0] = '\0';
    if (!o) return;
    if (o->optimizer == NMZ_OPT_ADAM || o->optimizer == NMZ_OPT_ADAMW)
        put(buf, n, &w, "%s lr %g (beta1 %g, beta2 %g, eps %g)", nmz_optimizer_name(o->optimizer), (double)o->learning_rate,
               (double)o->beta1, (double)o->beta2, (double)o->epsilon);
    else /* SGD: momentum is the only optimizer setting that applies */
        put(buf, n, &w, "sgd lr %g, momentum %g", (double)o->learning_rate, (double)o->momentum);
    if (o->optimizer == NMZ_OPT_ADAMW)
        put(buf, n, &w, ", weight decay %g (%s)", (double)o->weight_decay, o->decay_all ? "all parameters" : "weight matrices");
    if (o->schedule == NMZ_SCHED_STEP)
        put(buf, n, &w, ", step schedule (x%g every %d epochs)", (double)o->gamma, o->step_size);
    else if (o->schedule == NMZ_SCHED_COSINE)
        put(buf, n, &w, ", cosine schedule to %g", (double)o->min_lr);
    else if (o->schedule == NMZ_SCHED_STEPS) {
        int k2;
        put(buf, n, &w, ", rate steps");
        for (k2 = 0; k2 < o->n_lr_steps && k2 < NMZ_MAX_LR_STEPS; k2++)
            if (o->lr_step_epochs[k2] > 0) put(buf, n, &w, "%s%g x%d", k2 ? ", " : " ", (double)o->lr_steps[k2], o->lr_step_epochs[k2]);
            else put(buf, n, &w, "%s%g", k2 ? ", " : " ", (double)o->lr_steps[k2]);
    }
    else if (o->schedule == NMZ_SCHED_WARMUP_COSINE)
        put(buf, n, &w, ", warm-up %d batches then cosine to %g (per batch)", o->warmup_steps, (double)o->min_lr);
    put(buf, n, &w, ", batch %d, max epochs %d, target loss %g, shuffle %s", o->batch_size, o->max_epochs, o->target_loss,
           o->shuffle ? "on" : "off");
    if (o->val_fraction > 0) put(buf, n, &w, ", validation %g%%", 100.0 * o->val_fraction);
    if (o->patience > 0) put(buf, n, &w, ", patience %d", o->patience);
    if (o->clip_norm > 0) put(buf, n, &w, ", clip %g", (double)o->clip_norm);
    if (o->seq_len > 0) put(buf, n, &w, ", seq len %d%s", o->seq_len, o->carry_state ? " (state carried)" : "");
}

