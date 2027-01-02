# NeuroMZ library — formats

The reference material behind [DESIGN.md](DESIGN.md): the layer grammar of `nmz_model_new`, the
trace events, and the byte layouts of the `.nmz`, `.nmzd` and collection (`.nmzc`, `.nmzc.hnsw`) files. DESIGN.md
says why each is so.

## Contents

- [The layer grammar](#the-layer-grammar)
- [Trace events](#trace-events)
- [The .nmz model file](#the-nmz-model-file)
- [The .nmzd table file](#the-nmzd-table-file)
- [The collection files (.nmzc, .nmzc.hnsw)](#the-collection-files-nmzc-nmzchnsw)

## The layer grammar

Every layer is written `NUMBER:type:option=value`; only options have defaults. The number is the
layer's units, filters or width; for a layer that keeps the width it receives (a block, pool, bn,
dropout, res, last, mean) it must equal that width, and a mismatch is refused naming the width and
the layer that set it (`16:pool: the layer keeps the channels it receives, 8 (from 8:conv); write
8:pool`). Older forms (`conv:8:3`, `pool:2`, `dropout:0.1`, `bn`, `res(...)`, `flatten`,
`dense:N`, `embed:64`, `proj:32`, `lstm:64`, `block`, `last`, `vocab`, `W:res(LAYER,...)`, ...) are
refused with the whole command in the current form.

Numeric and image models (inputs `N`, `CxHxW`, or `HxW` = `1xHxW`):

```
N[:ACT][:INIT]                                      dense: N units (leaky_relu=ALPHA)
F:conv:k=K|KxL[:stride=S][:pad=P|same][:ACT][:INIT]  F filters, the channels it outputs; pad=same
                                                    by default for stride 1 and an odd KxK (zeros
                                                    around: H and W kept), else 0; pad=0 shrinks
C:pool:k=K|KxL[:stride=S|SxT][:avg|:max]             C = the channels it receives; stride: the window
W:bn[:momentum=M][:eps=E]                           W = the width (channels) it receives
W:dropout:rate=R
res( LAYER LAYER ... )                              y = x + f(x), f the layers in series; f must give
                                                    x's shape back; the last layer linear by default
C:out                                               last: an image output, the CxHxW the layer before
                                                    gives (C its channels; no weights), loss l1
                                                    (--loss mse: the mean squared error)
```

A flatten is inserted before a dense layer that follows conv or pool layers. An image output's model
trains with `--noise N` on a CSV of images: e.g. `new 3x64x64 res( 64:conv:k=3 64:conv:k=3 64:conv:k=3
3:conv:k=3 ) 3:out`.

An image as a sequence of its squares, for Transformer blocks (not mixed with conv or pool):

```
new 3x32x32 256:patch:k=16 256 256 10:softmax
  256:patch:k=16  first: the 16x16 squares (H and W multiples of k), each -> 256 numbers, with a
                  learned position each ([:pos=learned|sin|none] [:ACT] [:INIT], as proj)
  256             blocks, as in time series; W:rnn|lstm|gru too
  10:softmax      the output, after the mean over the squares; or write W:mean|W:last, then dense layers
```

The layers made: `patches` (`[C, H, W] -> [P, C·k·k]`, no weights), a dense layer, the positions, the
blocks, `time_mean`, the head.

Text models (`new text`):

```
new text 320 64:embed 64 64 96:out --length 120 --end "<end>"
  320       the maximum length: a Transformer's context, a recurrent model's training sequence
  64:embed  width and positions: [:pos=learned (default) | :pos=sin] [:INIT]; pos= refused for recurrent
  64        a pre-LN block of that width. Heads: :heads=H alone, H of W/H; :head_dim=K alone,
            W/K of K (K must divide W: 256:head_dim=32 → 8 of 32); both, as written (the
            attention H × K wide); neither, one per 64 of width (the most up to W/64 that
            divide W: 256 → 4, 384 → 6, 160 → 2 of 80, 100 → 1; below 128 one head).
            :ff=F (default 4 × width), gelu; :relu :gelu_tanh :dropout=R; it must keep the
            width it receives. :attn=causal (the default: each position sees itself and the
            positions before it) | :attn=full (every position; such a model cannot generate) |
            :attn=prefix (the sequence's prefix, an image's squares made by `patch`, sees all of
            itself, a later position the prefix and those before it; with no prefix, causal)
  64:lstm   W:rnn, W:lstm[:forget_bias=F], W:gru [:INIT]; W:dropout:rate=R between
  96:out    final LayerNorm, then one score per vocabulary entry; must equal the vocabulary size
            (else refused naming it); embed's table unless :untied or the width differs; :nobias
```

`nmz_net_text_line` gives `text 320 -> embed 64 -> block 64 -> out 96` (a block whose attention is not causal:
`block 64 attn=full`).

Text about an image (`join`):

```
new join( image 3x64x64 512:patch:k=8 512:attn=full + text 1024 512:embed ) 512:attn=prefix 96:out
  join( ... + ... )   one branch per input, in the order of the sequence: the image's squares, then
                      the text; every branch ends at the same width (else refused, naming the widths)
  image 3x64x64       channels x height x width (1x...: grey), then D:patch:k=K (with positions) and
                      blocks that read the image alone
  text 1024 512:embed the text's length (with its start and end) and its embedding
  512:attn=prefix     blocks reading both: the prefix is the squares (blocks stay causal unless written)
  96:out              the text's next character, embed's table read backwards
```

One `join` layer holds the branches. A row is the image's C·H·W values (0..1), then the text's ids; its
output is `[P + T, D]`, P the squares, which are the prefix. Data: a CSV of `image` (a PNG path, relative to
the CSV's folder, or absolute) and `text`; the text between two ends of a text (`\n` or the tokenizer's
first special token), the loss on the text alone; an image of another size is refused, or with
`image_resize` fitted (aspect ratio kept, the rest its edge colour). `nmz_net_text_line`: `join( image
3x64x64 + text 1024 ) 512 -> block 512 attn=prefix -> out 96`.

Text to image (`--diffusion`):

```
new join( text 40 256:embed + image 3x32x32 256:patch:k=4 ) 256:attn=full 256:attn=full 3:unpatch:k=4 3:out --diffusion
  join( text + image ) the branches in either order; --diffusion adds a third, the timestep t: its
                      sinusoidal embedding (NMZ_TIMESTEP_FEATURES = 256 values), a dense layer to the width
  256:attn=full       blocks reading all of it (full attention: a causal or prefix block, or an rnn, is refused)
  3:unpatch:k=4       a dense layer to C·k·k on every position, then `unpatch`: the image's positions laid out
                      as k×k squares of a C×H×W image (the image's own shape), the others dropped; k gives as
                      many squares as the image's patch (else refused)
  3:out               the image: the predicted noise ε (loss mse, the mean (y − t)² of its values)
```

`--diffusion` stores T = 1000 steps, the cosine schedule (ᾱ_t = f(t+1)/f(0), f(s) = cos²((s/T + 0.008)/1.008 ·
π/2), each step's β at most 0.999), the noise as what the model predicts and 0.1, the share of training rows read
with an empty text (all ends: classifier-free guidance). A row of `nmz_dataset_load_diffusion` (a CSV of `text`
and `image`) is the join's inputs in its order: the text's ids (its end, the text, its end, then ends to the
length), the image, the timestep's values; its targets the image. Each read of a row draws t and ε and makes the
inputs x_t = √ᾱ_t·(2·x0 − 1) + √(1 − ᾱ_t)·ε and t, the targets ε: in training a new draw each time, in evaluation
the row's own (the same every time, from the dataset's seed). `nmz_net_diffuse` runs DDIM (η = 0) over the steps
⌊i·T/S⌋ from noise drawn from (seed, image): x0 estimated and clipped to [−1, 1]; with guidance g ≠ 1 each step
has a pass with the text and one with the empty text, ε = ε∅ + g·(εtext − ε∅); g = 1 runs the text's pass alone.
`nmz_net_text_line`: `join( text 40 + image 3x32x32 + timestep ) 256 -> block 256 attn=full x6 -> unpatch
3x32x32`.

Time-series models (input `STEPSxFEATURES`):

```
new 64x4 32:proj 32 32:heads=4 32:last 16:relu 1:linear
  64x4      the steps and the features of each step
  32:proj   optional, first: each step's features -> the width; [:pos=learned|sin|none] (learned
            by default with blocks; refused without blocks) [:ACT] [:INIT]; needed by blocks
  32        a pre-LN block of that width, as in text models; it keeps the width it receives
  32:lstm   W:rnn, W:lstm[:forget_bias=F], W:gru [:INIT]: they read the features directly
  W:dropout:rate=R and res( PART ... ) (blocks and recurrent layers) between them
  32:last   the last step (N:mean: the mean of the steps); N is the width it receives
  1:linear  then the dense head: N[:ACT][:INIT], W:dropout:rate=R, W:bn, res( ... )
```

## Trace events

```c
typedef void (*nmz_trace_fn)(const nmz_trace_event *ev, void *user);
void nmz_net_set_trace(nmz_net *, nmz_trace_fn fn, void *user);   /* NULL = off */
typedef struct nmz_trace_event {
    nmz_trace_phase phase;  int64_t step;   /* FORWARD, LOSS, BACKWARD, UPDATE; pass number */
    int layer, time_step;                   /* -1 = loss/normalize/clip; -1 = not per step   */
    const char *layer_type, *detail;        /* detail: activation, loss spec, param, role    */
    int n_scalars; nmz_trace_scalar scalars[8];
    int n_items;   nmz_trace_item items[NMZ_TRACE_MAX_ITEMS];   /* 12: an LSTM step has 9 */
} nmz_trace_event;
```

| event | forward items / backward items; scalars |
|---|---|
| dense | `x`, `W`, `b`, `z` / `dL/dz` (δ), `x`, `dL/dW`, `dL/db`, `dL/dx` |
| activation | `z`, `a` / `dL/da`, `f'(z)` (not softmax), `dL/dz` |
| loss | `y`, `t`; `L` / `dL/dy`, or fused `dL/dz` (p − t) |
| normalize (layer −1) | `x`, `offset`, `scale`, `x_norm`; detail minmax / zscore |
| conv2d | `x`, `W`, `b`, `z`; `stride`, `pad` / `dL/dz`, `x`, `W`, `dL/dW`, `dL/db`, `dL/dx` |
| maxpool2d | `x`, `y`, `argmax` (flat iy·W + ix, as floats: exact below 2^24; the layer keeps them as int64_t since 2.3.0); `size`, `stride` / `dL/dy`, `argmax`, `dL/dx` |
| pool2d | `x`, `y`, `argmax` (max; as maxpool2d's) / `dL/dy`, `dL/dx`, `argmax`; `kh`, `kw`, `stride_h`, `stride_w`; detail max / avg |
| flatten | `x`, `y` / `dL/dy`, `dL/dx` |
| dropout | `x`, `y`, `mask` / `dL/dy`, `dL/dx`, `mask`; `rate`, `training` |
| batchnorm | `x`, `mean`, `var`, `x_hat`, `gamma`, `beta`, `y`, `running_mean`, `running_var`; `momentum`, `epsilon`, `batch_stats`, `count` / `dL/dy`, `dL/dx_hat`, `dL/dgamma`, `dL/dbeta`, `dL/dx`; detail batch / running |
| residual | `x`, `f(x)`, `y`; `parts` / `dL/dy`, `dL/dx_f`, `dL/dx` |
| last_step, time_mean | `x`, `y` / `dL/dy`, `dL/dx`; `steps` |
| embedding | `ids`, `W`, `e` / `dL/de`, `ids`, `dL/dW` |
| rnn, t = −1 | `x`, `h0`, `W_xh`, `W_hh`, `b`, `h` / `dL/dW_xh`, `dL/dW_hh`, `dL/db`, `W_hh`, `dL/dx`; `steps` |
| rnn, step t | `x_t`, `h_prev`, `z_t`, `h_t` / `dL/dh_out` (from above), `dL/dh_next` (from t+1), `dL/dh`, `dL/dz`, `dL/dh_prev` |
| lstm, t = −1 | `x`, `h0`, `c0`, `W_x`, `W_h`, `b`, `gates` (i f g o), `c`, `h`; `steps`, `forget_bias` / as rnn |
| lstm, step t | `x_t`, `h_prev`, `c_prev`, `i`, `f`, `g`, `o`, `c_t`, `h_t` / rnn's + `dL/dc_next` (× f_{t+1}), `dL/dc`, `dL/da` (gate inputs), `dL/dc_prev` |
| gru | `x`, `h0`, `W_x`, `W_h`, `b`, `gates` (z r h~), `h`; step: `x_t`, `h_prev`, `z`, `r`, `h~`, `h_t` / rnn's + `dL/da`, `dL/dh_direct` (dL/dh ⊙ z) |
| posenc | `x`, `P` (rows used), `y`; `offset`, `max_len` / `dL/dy`, `dL/dP`, `dL/dx` |
| layernorm | `x`, `mean`, `rstd`, `x_hat`, `g`, `b`, `y`; `epsilon` / `dL/dy`, `dL/dx_hat`, `dL/dg`, `dL/db`, `dL/dx` |
| attention | `x`, `W_qkv`, `q`, `k`, `v` (Tk = cached + new), `scores` (0 masked), `weights`, `context`, `W_o`, `y`; `heads`, `head_dim`, `past`, `prefix` (the first positions that saw one another: 0 causal, all of them full) / `dL/dy`, `dL/dcontext`, `dL/dscores`, `dL/dq`, `dL/dk`, `dL/dv`, `dL/dx` |
| ffn | `x`, `W1`, `z`, `a`, `W2`, `y` / `dL/dy`, `dL/da`, `dL/dz`, `dL/dx` |
| block | `x`, `attn_out` (as added), `h`, `ffn_out`, `y`; `dropout` / `dL/dy`, `dL/dh`, `dL/dx` |
| tied_output | `x`, `W`, `b`, `z`; `embedding_layer` / `dL/dz`, `dL/dW` (shared so far), `dL/dx` |
| clip | `norm`, `max_norm`, `scale`; detail clipped / unchanged |
| update SGD | `value`, `grad`, `velocity_prev`, `delta`; `lr`, `momentum`; detail = parameter |
| update Adam(W) | `value`, `grad`, `m`, `v`, `m_hat`, `v_hat`, `delta`; `lr`, `beta1`, `beta2`, `epsilon`, `t`, AdamW `weight_decay` (0 if excluded) |

LSTM and GRU reuse the RNN's `dL/dh*` names so one BPTT table serves all; the gate-input
gradient is `dL/da` because z is the GRU's update gate.

## The .nmz model file

Integers fixed-width little-endian; floats IEEE-754 `f32`/`f64` little-endian; strings
`u32 length` + bytes (no terminator; any length since 2.3.0, a `u64` length in format 4; readers before 2.3.0
refuse a string of more than 4096 bytes). Nothing is dumped as a C struct, so padding,
`sizeof(long)` and endianness do not matter.

```
offset field
0      magic        89 4E 4D 5A 0D 0A 1A 0A  ("\x89NMZ\r\n\x1a\n")
8      u32          format version = 3, or 4 when a size needs it (since 2.3.0; 2 to 4 are read)
12     u32          flags: bit 0 = structure only (NMZ_SAVE_STRUCTURE); other bits refused
       u32 R, R×u32 input rank and per-sample dims
       u32          loss kind: 0 mse, 1 cross_entropy, 2 huber, 3 gaussian_nll, 4 heads, 5 l1,
                    6 an image's mse (since 2.2.0)
       u64, u64     PRNG state, increment;   u64  step counter
       train config u32 max_epochs, u32 batch_size, f32 learning_rate, f32 momentum,
                    u32 shuffle, f64 target_loss
  [v3] train ext.   u32 optimizer (0 SGD, 1 Adam, 2 AdamW), f32 beta1, f32 beta2, f32 epsilon,
                    u32 schedule (0 constant, 1 step, 2 cosine, 3 warm-up+cosine, 4 steps),
                    u32 step_size, f32 gamma, f32 min_lr
       u32 C        class names, C × string
       u32 N        layers, each: string type, u32 config length + config bytes,
                    u32 P parameters, each: string name, u32 rank, rank × u32 dims, values f32
  [v3] u32 S        sections, each: string tag, u32 length, bytes (unknown tags skipped)
end    u32          CRC-32 (IEEE, reflected 0xEDB88320) of every byte above
```

A parameter's values are raw little-endian float32, uncompressed and contiguous, in its dims' order (row after row),
right after its dims: a reader that has walked the layers (reading only the heads and seeking past the values) knows
where every parameter's values are, and can read any slice of a tensor at its place without reading the rest. The
explorer's file reader does so (`nmz_model_file_open`, `nmz_model_file_stage_weights`, since 2.3.0, round 6c): it
reads a model larger than the memory a slice at a time. Only the CRC cannot be checked that way (it covers every
byte), so that reader trusts the file as it is; format 4's wide sizes change the heads, not the values.

| section | content | written |
|---|---|---|
| `norm_groups` | u32 1 (`NMZ_NORM_GROUPS_FEATURE`) | unfitted net with per-value groups; before `normalize` |
| `normalize` | u32 kind, u32 fitted, u32 G, G × f32 offset, G × f32 scale | with normalization |
| `optimizer` | u32 kind, u64 t, u32 n_params (the 16-byte head), then per param u32 count, count × f32 (velocity or m), and for Adam(W) count × f32 v | unless `NMZ_SAVE_NO_OPTIMIZER` or structure only |
| `opt_crc` | u32 CRC-32 of the `optimizer` section's bytes after its head (since 2.1.0): a reader passes over them and still checks the footer (`nmz__crc32_shift` combines the CRCs before, of and after them); they are checked when training reads them back | right after `optimizer` |
| `opt_state` | u32 kind, u64 t (what the full file's state is) | structure files only |
| `vocab` | u32 size V, u32 items, V × (u32 code point, u64 count), ascending | character models |
| `text_norm` | u32 `NMZ_TEXT_*` flags | when non-zero, after `vocab` |
| `train_ext` | f32 val_fraction, f32 clip_norm, u32 carry_state, u32 seq_len, u32 patience | always |
| `train_ext2` | f32 weight_decay, u32 decay_all, u32 warmup_steps | when one is non-zero |
| `train_rel` | f32 min_lr_fraction, f32 warmup_fraction (since 2.1.0): the end rate as a fraction of the run's rate and the warm-up as a fraction of its updates, each 0 (absolute) or in (0, 1]; an older reader skips it and uses `min_lr` and `warmup_steps`, which `new` still sets. A file without it takes the shares a new model of its kind gets: with the warm-up-and-cosine schedule, 0.1 for a model with Transformer blocks and 0.05 for a text model | when one is non-zero, or when the model's kind gets a share |
| `data_source` | string path ("" = none), u32 n, n × u64 item hashes ascending | when known |
| `bpe` | u32 version (1; 2 = digit rule follows), u32 n tokens (≥ 256), n × (u32 len, bytes), u32 merges, each 3 × u32 (left, right, result), u32 specials, that many × u32 id, [v2: u32 digit rule] | with a tokenizer |
| `bpe_recipe` | u32 version (1; a later one is passed over), u32 n + n bytes: the name of the text the tokenizer was learned from (as `new --vocab` named it: a path, or a server's dataset), 32 bytes: that file's SHA-256, u32 + u32: its size (low, high), u32 the tokens asked for (`--bpe N`), u32 digit rule, u32 longest run of one symbol (0 = any), u32 symbols apart (0/1), u32 n required tokens + n × (u32 len, bytes) as given, u32 n removed tokens + n × (u32 len, bytes) (since 2.3.0, round 6a; an older reader skips it and encodes the same: the rules are constraints on the merges) | after `bpe`, a tokenizer `new --bpe` built |
| `lr_steps` | u32 n (1 or more; more than 16 since 2.3.0, in format 4 only), n × (f32 rate, u32 epochs, 0 = to the end) | schedule 4 only |
| `loss` | u32 H (1–64), per head u32 kind (0 mse, 1 huber, 2 bce, 3 ce, 4 gauss, 5 l1, 6 an image's mse), u32 first output, u32 count, f32 weight, f32 δ (huber, else 0) | loss kinds 2–6 only |
| `generate` | u32 output length (0 = none), f32 temperature (0 = none), string end ("" = none) | when one is set |
| `chat` | string user prefix, string agent prefix ("" = none) | when one is set |
| `diffusion` | u32 timesteps (2–100000), u32 schedule (0 cosine), u32 what it predicts (0 the noise), f32 the share of training rows with an empty text (0..1) (since 2.2.0) | diffusion models |
| `app_data` | string (any length): the program's own text, kept with the weights (`nmz_net_set_app_data`); the library never reads it (since 2.3.0; the server keeps its job's position or result there as JSON) | when set |
| `resume` | u32 1, u32 epoch (1 = the first), u64 mini-batches of the epoch done, u32 the part in training order (`nmz_net_train_parts`, 0 for one dataset), u64, u64 the PRNG's state and increment before that part's shuffle, u32 measured (1: the epoch's loss is measured as it trains), f64 × 4 the sums so far (loss, weight, right, rows), u32 updates clipped so far (since 2.3.0) | a checkpoint taken inside an epoch (`on_checkpoint`), full files only |

A file with a `resume` section is a checkpoint inside an epoch: `nmz_net_checkpoint_position` gives its epoch and
mini-batch, and a run given that position (`resume_epoch`, `resume_batch`) draws the same mini-batches and ends with
the same weights, bit for bit, as the run that never stopped. An older reader skips both sections.

Layer configs worth knowing: recurrent u32 units, init, resolved init (LSTM + f32 forget
bias); `pool2d` u32 kind (0 max, 1 avg), u32 kh, kw, sh, sw; `batchnorm` f32 momentum, f32 ε,
u32 F, F × f32 running mean, F × f32 running variance; `attention` u32 heads, u32 head size (0 = width / heads),
[u32 mode: 1 full, 2 prefix]; `block` u32 heads, u32 head size, u32 ffn size, u32 activation, f32 dropout,
[u32 attention mode] (the mode is written only when it is not causal, so a causal layer's config is as before
2.2.0 and older readers read it; one with a mode they refuse as a config of the wrong length); `residual` u32 n, then per part string
type, u32 config length, config (the layer record without parameters, nested ≤ 8 levels and
64 parts; the parts' parameters are its own, prefixed, checked by name and shape;
`nmz__save_layer_config` / `nmz__load_layer_config`); `tied_output` u32 V, top bit set when
it has no bias; `last_step`, `time_mean` none. Types: dense, activation, conv2d, maxpool2d,
flatten, dropout, embedding, rnn, lstm, gru, posenc, layernorm, attention, ffn, block,
tied_output, pool2d, batchnorm, residual, last_step, time_mean, rmsnorm, rope_attention,
glu_ffn, patches (u32 k), join, unpatch (u32 k, C, H, W, i32 its first position: from the start, or from the
end when negative).

### Format 4: 64-bit sizes (since 2.3.0)

Format 4 is format 3 with every size 64-bit: each field below that is a u32 in format 3 is a u64 in format 4
(an i32 becomes an i64), and nothing else changes. The sizes are: the input's dims, `batch_size`, every
string's length, a layer's config length (and a nested part's), the parameters' dims, a section's length, and
in the sections the normalization's G, the optimizer's count of values a parameter, `seq_len` and
`warmup_steps`, `data_source`'s n, the output length of `generate`, the loss heads' first output and count,
`resume`'s clipped updates, and in the layer configs every size a layer keeps: units, widths, kernels, strides,
padding, vocabulary and embedding sizes, head sizes, ffn sizes, F, the positions of `posenc` and
`rope_attention`, `patches`' and `unpatch`'s k, C, H, W and its first position (i64), `join`'s shapes. Counts
of classes, layers, parameters, heads, parts and sections, kinds, flags, ranks, epochs and token ids stay u32.
A layer writes them with `nmz_write_size` / `nmz_write_size_signed` and reads them with `nmz_read_size` /
`nmz_read_size_signed` (neuromz_layer.h).

`nmz_net_save_ex` measures the file first and writes format 3 whenever every size fits what format 3's readers
take: INT32_MAX for a size they read into an int (most), UINT32_MAX for a string's, a config's or a section's
length; a tensor of at most 2^31 values; a step count, Adam's t and a checkpoint's mini-batch within an int; at
most 16 learning-rate steps (`lr_steps`: their count stays a u32, but a reader before 2.3.0 takes 16). So
every model that a build before 2.3.0 could hold is written byte for byte as before, and those builds keep
reading it. Otherwise it writes format 4, which they refuse by its number ("unsupported format version 4 (this
build reads versions 2 to 3)"), never misreading it. `nmz_file_copy` keeps the source's format. A model read
from format 4 and saved in format 3 (or the other way) reads its optimizer's state back from its file first,
since the state's sizes are in the file's format.

## The .nmzd table file

Written by `nmz_table_save_nmzd[_f64]`, read by `nmz_table_load` (by magic, whatever the
name). Little-endian; strings `u32 length` + bytes (no NUL; any length since 2.3.0, a `u64` length in version 3;
readers before 2.3.0 refuse a string of more than 4096 bytes).

```
offset field
0      magic        89 4E 4D 5A 44 0D 0A 1A  ("\x89NMZD\r\n\x1a")
8      u32          version 1, or 2 when any column is float64, or 3 when a size needs it (since 2.3.0)
12     u32          flags: bit 0 = row 0 is a CSV's undecided first row
16     u64          rows (1 .. 2^31−1; since 2.3.0, 1 .. 2^63−1)
24     u32          columns C (1 .. 1 000 000; since 2.3.0 any; v3: u64)
       u32          dtype: 1 = float32 (version 1), 3 = per column (versions 2 and 3)
       per column   string name, [v2, v3: u32 dtype 1 float32 | 2 float64], u32 class count K
                    (0 = numbers, ≤ 10 000; none for float64), K × string class name
       u32          sections (≤ 64), each: string tag, u32 length, bytes (unknown skipped).
                    With flag bit 0: "row0" (C strings: the first row's texts),
                    "csv_lines" (u32 per row), "csv_bad" (per column u32 line of the first
                    non-number field, u32 line of the first empty label, string that field)
       values       rows × C, row-major, each column in its width (f32, or f64: finite,
                    within ±3·10^38); row 0 of an undecided table: NaN where not a number
end    u32          CRC-32 of every byte above
```

Version 3 (since 2.3.0) is version 2 with its sizes 64-bit: the column count, every string's and section's
length and the line numbers of "csv_lines" and "csv_bad" are u64; the class counts, the section count and the
dtypes stay u32. `nmz_table_save_nmzd[_f64]` writes it only when a size needs it: more than INT32_MAX rows or
columns, a line number past INT32_MAX (older readers hold them in an int), or a string or a section of 4 GiB
or more. Every other table is written as before (version 1 or 2, byte for byte); older readers refuse version 3
by its number (".nmzd version 3 (this library reads 1 and 2)").

## The collection files (.nmzc, .nmzc.hnsw)

Since 2.3.0 (round 6d, `NMZ_HAVE_COLLECTIONS`). A collection is a file `PATH` (by convention `NAME.nmzc`), written by
`nmz_coll_create` and `nmz_coll_add` / `_remove`, and its index `PATH.hnsw`. Little-endian; every integer is
unsigned unless marked `i64` (two's complement); CRC-32 is the one of the `.nmz` file (zlib's).

**The collection** is a header, then records, each appended whole and synced before it counts. A record that does
not end where the file ends is trusted as it is (opening reads only its head and the ids' part); the last record's
CRC is checked at every open: a last record cut short, or whose CRC is wrong, is an interrupted write: passed over
(read-only), or cut off (opened to be written). Bytes that are no record in the middle of the file, with a valid
record after them, are damage (`NMZ_ERR_FORMAT`, nothing cut). `nmz_coll_verify` checks every record's CRC.

```
header
0      "NMZC"
4      u32    format version 1
8      u32    H: the header's bytes, its CRC included
12     u32    0 (flags)
16     i64    D, the vectors' values
24     i64    the model's version when it was made (0: none known)
32     i64    created (unix seconds)
40     i64    the ids before this one were given (a compaction's file: the next id then; 0 otherwise)
48     u64    the file's identity (random, new at every compaction: an index of another file is not this one's)
56     u64    0
64     u32    model name bytes, the name (UTF-8, no NUL)
       u32    fingerprint bytes (0..64), the fingerprint (nmz_net_embed_fingerprint; "" none)
H-4    u32    CRC-32 of bytes 0 .. H-5

record (from H on, one after another)
0      "NMZR"
4      u8     type: 1 items, 2 removal marks
5      3 × 0
8      u64    P: the payload's bytes
16     P bytes payload
16+P   u32    CRC-32 of bytes 4 .. 15 and the payload

items payload
0      i64    the first id (ids first .. first + n - 1), or -1: the ids are listed (a compaction's block)
8      u32    n: items
12     u32    S: sources named in this record
16     u64    the bytes of the sources' table
24     i64    the model's version that made these vectors
32     i64    when (unix seconds)
40     S ×    u32 bytes + the source's name (the file as given; a single text has none)
       n ×    i64 id (only when the first id is -1)
       n ×    u32 source (an index into this record's table; 0xFFFFFFFF: none)
       0..7   zero bytes to a multiple of 8 from the payload's start
       n × 40 i64 start, i64 end (byte offsets in the source), i64 line (its first, 1-based), u64 text offset
              (from the texts' start), u64 text bytes
       n × D  f32 the vectors
       ...    the texts, one after another (any bytes)

removal payload
0      u64    n
8      i64    when (unix seconds)
16     n ×    i64 ids removed
```

An id is never given twice in a collection: the next one is the largest id in the file + 1, or the header's field
at 40 when that is larger. A compaction (when removed items pass `compact_removed` percent of those in the file, or
`nmz_coll_compact`) writes the live items into `PATH.compact` (a new identity, the next id kept, blocks of up to 4096
items with their ids listed), syncs it and renames it over `PATH` (on Windows the old file is removed first, as
`nmz_net_save` does).

**The index** `PATH.hnsw` (HNSW, Malkov & Yashunin 2018), written by `nmz_coll_flush` and `nmz_coll_close`, and by
a build or a catch-up (a collection opened to be read too, when its folder is writable): a new file
`PATH.hnsw.HEX.tmp` (16 hex digits of its own, so that a reader and a writer never write the same one) renamed over
the old in one step. Level 0 keeps `2M` links per node, the levels above `M`; a node's level is
`floor(-ln(u) / ln(M))` for `u` in (0, 1] from a hash (SplitMix64) of its item id, at most 60. The live items'
vectors are not in it: loading reads them from the collection; the removed items' nodes (paths, never returned)
carry theirs, since a compaction takes them out of the collection. An index whose identity or D is not the
collection's, whose covered bytes are past the collection's end, whose CRC is wrong, or a node of which has no
vector is built again; one that covers fewer ids than the collection has is caught up (the newer live items
inserted, in id order); removed items are marked when it loads. Built by several threads (`nmz_threads`), the links
depend on the threads' timing; by one, the same items in the same order give the same file.

```
0      "NMZH"
4      u32    format version 1
8      2 × u32 0
16     i64    D
24     i64    M
32     i64    ef_construction it was built with
40     i64    N: nodes
48     i64    the entry node (-1: none)
56     i64    the entry's level (the top level)
64     i64    the collection's bytes it covers
72     i64    the ids it covers (the collection's next id then)
80     u64    the collection's identity
88     u64    0
96     N ×    i64 item id, u8 level
       N ×    (2M + 1) × u32: level 0's link count, then its links (node numbers), the rest 0
       per node of level L > 0, in node order: L × (M + 1) × u32 (levels 1 .. L: the count, then the links)
       u64    R: the nodes of removed items
       R ×    u32 node number, D × f32 its vector
end    u32    CRC-32 of every byte above
```
