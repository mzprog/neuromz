# Changelog

All notable changes to the NeuroMZ library. The command-line program has
its own changelog in [neuromz-cli](https://github.com/mzprog/neuromz-cli).
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## 2.3.0 — unreleased

### Added

- Retrieval (round 6d, `NMZ_HAVE_COLLECTIONS`). Embeddings: `nmz_net_embed`, `nmz_net_embed_text`,
  `nmz_net_embed_batch`, `nmz_net_embed_texts` (many texts through the tokenizer and batched, a text with no known
  unit given zeros instead of refused) and `nmz_net_embed_dim` give a text model's final hidden state (the input of its output
  layer) pooled over a text's tokens (`NMZ_EMBED_MEAN`, or `NMZ_EMBED_LAST`) and scaled to length 1; a text longer
  than the window is read window by window; batches of texts padded on the right for causal and recurrent models;
  CPU and GPU. `nmz_net_embed_fingerprint` says which models' vectors compare. Chunks: `nmz_net_chunk_next` and
  `nmz_net_chunk_text` cut a text into pieces of about N of the model's units with an overlap, at a sentence or line
  end in a chunk's last quarter, else a word boundary, never inside a UTF-8 character (a file can be read in pieces).
  Collections (`nmz_coll_*`): texts and their vectors in an append-only file with a CRC per record (the tail of an
  interrupted write dropped at open), ids never given twice, removal marks and compaction, the model check (another
  model, another D or fingerprint refused in a sentence), exact search that streams the vectors (a collection larger
  than memory too), and an HNSW index from `hnsw_min_items` items on (kept up to date, written as `PATH.hnsw`, caught
  up or rebuilt when it is older or damaged, its memory checked first; linked by the library's threads, each node
  under its own lock as hnswlib does; a read-only open that builds it saves it for the next). The caller may build
  it beside its readers and writers (`hnsw_background`, `nmz_coll_index_begin` / `_run` / `_refresh` / `_finish`:
  the lock only to begin and to swap it in; searches exact meanwhile, the adds meanwhile put in; the old index
  serves during a rebuild; a compaction keeps the index). Concurrent readers, one writer. Formats in
  docs/FORMATS.md. A new status, `NMZ_ERR_NOT_FOUND`.
- The context layout of answers from a collection, kept with a text model (round 6d): `nmz_net_set_context_layout`,
  `_item`, `_k` and their getters (a "context" section, skipped by older readers).
- `nmz_net_stage_values_at` (round 6d): the explorer's values and the position each was read at (-1 resolved).
- Rules for a tokenizer `new --bpe N` learns (round 6a): `--digits grouped|runs|N` (how numbers are cut;
  `grouped`, GPT-2's, stays the default), `--max-repeat N` (the longest run of one repeated symbol in a token,
  4 by default, 0 for any length) and `--symbols-apart` / `--no-symbols-apart` (no token joins a symbol with a
  letter or digit; on by default). They are constraints on the merges training learns, so a tokenizer is still only
  tokens, merges, special tokens and the digit rule, and any reader encodes the same. `nmz_bpe_build` and
  `nmz_bpe_build_file` (`nmz_bpe_build_opts`, `nmz_bpe_rules`) learn under them; `nmz_bpe_train` is unchanged.
- Required tokens: `new ... --required FILE` (one token per line, `nmz_bpe_required_parse`) and `--require TOKEN`.
  A token the pre-tokenizer keeps whole is joined by merges after the learned ones (and with a space before it when
  it starts with a letter or digit); one it would cut becomes a special token. They count toward N.
- The review of a tokenizer before training: the tokenizer keeps its recipe (the text's name and SHA-256, the size
  asked, the rules, the required and removed tokens: the `bpe_recipe` section, skipped by older readers;
  `nmz_bpe_get_recipe`), and `nmz_net_vocab_remove_check` / `nmz_net_vocab_remove` remove tokens and the ones
  built on them; every other token keeps its id and bytes, and the freed ids are filled with the next merges learned
  from the same text after the ones that stay, as many as went. Refused, with a sentence, on a
  trained model (`nmz_net_trained`). `nmz_bpe_token_parts`, `nmz_bpe_is_special`, `nmz_bpe_is_required` for a full
  listing.
- `nmz_net_tokenize` (each unit's id and its bytes in the text, BPE and characters), `nmz_net_unit_find` (a unit
  from its bytes or its label), `nmz_net_kind_name` (a model's kind in one word).
- Step-by-step generation (round 6b, `NMZ_HAVE_NEXT_UNITS`): `nmz_net_next_units` gives the N most likely units
  to follow a sequence of unit ids (kept as ids, never re-encoded from text), with their probabilities at
  temperature 1, the likeliest first (equal ones: the smaller id first). N has no bound but the vocabulary. It reads
  the model's last context window of the ids (a recurrent model: all of them), fed as generation feeds a prime, on
  the net's device, for character and BPE models; an empty sequence or an id outside the vocabulary is refused in
  a sentence. A program's own model and a server's give the same list. `nmz_net_unit_bytes` gives a unit's raw
  bytes (a token's bytes, a character's UTF-8); its visible label stays `nmz_net_unit_label`. `nmz_net_end_unit`
  gives the end-of-text unit a text with none of its own begins from (a BPE model's first special token, else its
  line break; a character model's line break), as generate begins from an empty prime.
- `nmz_net_generate_n`, `nmz_net_generate_batch_n` and `nmz_gen_session_generate_n` (round 6b,
  `NMZ_HAVE_GEN_BYTES`): the same as the calls without `_n`, with each text's length in bytes. A byte-level BPE
  model (or a vocabulary holding U+0000) can write a 0x00 byte inside a text, where `strlen` stops; the texts stay
  NUL-terminated and `n_chars` still counts units. The calls without `_n` are unchanged.
- The network explorer (round 6c, `NMZ_HAVE_EXPLORE`): a net seen as stages, the groups of neurons a view draws as
  columns, and read a slice at a time whatever its size. `nmz_net_stage_count`, `nmz_net_stage` and
  `nmz_net_stage_find` list them (`nmz_stage`: its name, layer, source stage, units, source units, how it is linked
  to its source — `NMZ_LINKS_DENSE`, `ONE_TO_ONE`, `KERNEL`, `TABLE` or `NONE` — its kernel size, bias and
  activation), for every layer kind: a dense, conv2d or tied output layer with the activation after it folded in, an
  attention layer as q, k, v, context and output, a feed-forward layer as hidden and output (a gated one as gate,
  up, hidden and output), a recurrent layer as its gates, its output and its recurrent weights, a Transformer block as
  its eleven parts (ln1, attention q/k/v/context/output, attention + input, ln2, ffn hidden, ffn output, output),
  the parts of `res(...)` and of a join's branches with their adds. `nmz_net_stage_weights` reads the weights and
  biases of a range of units and source units; `nmz_net_stage_values` runs one traced pass of one input (a text's
  ids or the input values, the model's last window as `next_units` reads it) and keeps only the asked units' Input,
  Z and A at one position, on the net's device, after the same memory check as every pass. `nmz_model_file_open`,
  `nmz_model_file_stage_weights`: a model file read a slice at a time (its structure, and each slice's bytes read at
  their offsets), so a model larger than the memory can be looked through.
- `nmz_net_set_data_source_n` and `nmz_net_knows_item_n` (`NMZ_HAVE_KNOWS_ITEM_N`): items with their lengths in
  bytes, so an item holding a 0x00 byte is stored and found whole; `nmz_bpe_find_n`; `nmz_gen_opts.prime_n`
  (`NMZ_HAVE_PRIME_N`): a prime's length in bytes (0: up to its first 0x00, as before).
- `nmz_train_opts.val_part_rows`: a validation set joined from several gives each part's loss and accuracy
  (`nmz_epoch_info.val_part_loss`, `val_part_accuracy`) from the one validation pass.
- `nmz_net_train_check` works out what a training run needs, by part
  (`nmz_train_memory`: the weights still to copy to the device, the
  gradients, the optimizer's state, the batch's tensors, the work space, the
  best epoch's copy, the kept results, and what the device takes beyond the
  library's count), and refuses one that does not fit, before anything is
  allocated. The message says what it needs, what is available, and the
  parts. `nmz_net_train_parts` makes the same check first.
- `nmz_backend_memory_reserve` (`NMZ_CUDA_RESERVE_MB`): the GPU memory left
  free whatever the cap (64 MiB by default, as before; now settable).
- `nmz_backend_memory_uncounted` (`NMZ_GPU_UNCOUNTED_MB`): the least GPU
  memory to count for what the driver takes beyond the library's count (the
  context's code as it loads, cuBLAS's and cuDNN's handles, graphs, rounding).
  `nmz_device_info` gains `mem_reserve`, `mem_uncounted` and
  `mem_uncounted_peak`: the CUDA backend measures the memory the device lost
  beyond what the library counts at each allocation, and the check counts the
  most it has seen (or the floor set, when larger), less what it has lost
  already.
- Backend ABI 15: the `memory_reserve` op, and the three device info fields.
- Checkpoints inside an epoch that go on exactly. `nmz_train_checkpoint_request`
  asks the running training for a checkpoint; it is taken at the end of the
  update, with nothing queued on the device, through the new `on_checkpoint`
  callback of `nmz_train_opts`. A file saved there holds its position (a
  `resume` section: the epoch, the mini-batch, the part, the generator's state
  before the epoch's shuffle, the loss and counts so far), and
  `nmz_net_checkpoint_position` reads it back. A run resumed at that position
  draws the same mini-batches in the same order, with the same dropout, and
  ends with the same file, bit for bit, as the run that never stopped
  (accumulation, several epochs and `nmz_train_parts` too). Two exceptions:
  `carry_state` starts its recurrent state again at the position, and with a
  validation set a run of several epochs picks its best epoch among those
  after the resume.
- `nmz_net_set_app_data` / `nmz_net_app_data`: a program's own text (any
  length), saved with the weights in one file (the `app_data` section).
  NeuroMZ Server keeps its job's position there, so the weights and the place
  they were saved at are written in one atomic write.
- `nmz_memory_thread_used`, `nmz_memory_thread_peak` and
  `nmz_memory_thread_peak_reset`: the library's host memory taken by the
  calling thread, and its peak. A program that trains on several threads at
  once (a server's jobs) measures each training's own peak with them;
  `nmz_memory_peak` counts every thread.
- `nmz_net_param_bytes`: the bytes that a net's parameter values take (also
  of a structure-only net: what they would take), so a program does not work
  it out from the count.

- `nmz_net_unit_label_size`: the bytes a buffer needs for a unit's whole
  label (`nmz_net_unit_label`, which still cuts its text to the buffer it is
  given), so a program can show a long token whole.

### Changed

- A run of one epoch does less work. Its loss and accuracy are measured as
  it trains (`measured_in_training` in `nmz_train_result` and
  `nmz_epoch_info`), instead of by a second pass over the training data
  after it. With a validation set it makes no copy of the best epoch's
  weights, because its only epoch is the best one. The weights, the checkpoint
  and the validation are the same as before. Losses computed on the host
  (huber, gaussian_nll, heads) and image outputs keep the pass. With more
  than one epoch nothing changes. `NMZ_EPOCH_PASS=1` restores the old
  behaviour.
- Whether a run measures its epoch as it trains depends on the epochs it was
  given (`max_epochs`), not on the epochs left after a resume: a run of two
  epochs resumed in its second still measures with a pass, as without the
  resume.
- The memory check before training counts the best epoch's copy only when it
  is made, and on a device it now counts the copy in the device's memory,
  where it is kept. A run of one epoch with no validation set makes no pass
  after it, and the check counts none.
- The check on a GPU counts what it left out: the results kept in the device's
  memory (an epoch's mini-batch counts, the passes' chunks), the graphs'
  index tensors, the copy's allocator rounding, and the 64 MiB the allocator
  keeps free (which the check did not subtract, so a run it passed could
  still fail at its first allocations).
- No fixed limits in the library. Sizes that were capped for no reason are
  now bounded only by memory (`NMZ_ERR_NOMEM`) and by what an int counts
  (a clean error, never an overflow): layer sizes (units, filters, kernels,
  strides, padding, heads, head sizes, hidden sizes, context lengths, patch
  and unpatch sizes), the model grammar's numbers, the training options
  (`--seq-len`, `--accumulate`, `--warmup`, `--patience`, `--batch`,
  `--epochs`, `--step-size`, `--length`, lr steps' epochs), loss heads, the
  branches of a join and the parts of a res( ), generation's stop texts, a
  tokenizer's special tokens, CSV classes and target modes, the files and
  entries of an import, the backends, and the counts in model, dataset,
  safetensors, GGUF, ONNX and PyTorch files (a corrupt count ends at the end
  of the file instead of a huge allocation). A vocabulary has up to 2^24
  entries (token ids are floats); `--bpe` takes 257 .. 2^24. Error messages,
  summaries, explanations and paths are kept whole. Kept, with their reasons
  in the code: format and ABI sizes (magic numbers, header fields,
  `NMZ_MAX_RANK`, the trace limits), value ranges (rates, weights, the LSTM's
  forget bias) and a res( ) nesting of 256 (each level is a recursion of every
  pass). The tops of three ranges are gone: the repetition penalty takes any
  finite value of 1 or more (at most 100 before), diffusion's guidance any
  finite value of 0 or more (at most 100), and an image dataset's noise any
  finite sigma of 0 or more (at most 255; values are still clipped to 0..1).
  Their messages say so.
- A learning-rate schedule of steps has any number of steps (before, 1 to 16:
  `NMZ_MAX_LR_STEPS` is gone). `nmz_train_opts` holds them as
  `int64_t n_lr_steps` and two pointers, `const float *lr_steps` and
  `const int *lr_step_epochs` (they were arrays of 16), with an owner field,
  `lr_steps_own`, that only the library sets. `nmz_lr_steps_parse`,
  `nmz_lr_steps_set` (a program's arrays, copied) and `nmz_train_option`'s
  `--lr-steps` allocate the lists into the options, which own them: the new
  `nmz_train_opts_free` gives them back (setting new steps gives back the old
  ones), and the new `nmz_train_opts_copy` makes options with lists of their
  own. A net holds one list of its own, replaced when its steps change and
  freed with the net: the new `nmz_net_set_train_config` stores options with
  their steps copied, and a saved model's steps, a setting's
  (`nmz_net_set_train_setting`) and `new`'s are the net's. A copy of the
  options by value shares their lists: free only one of them; a copy of a
  net's configuration is valid only until the net's steps change (an undo
  takes `nmz_train_opts_copy`, restores with `nmz_net_set_train_config` and
  frees its copy). Options written through `nmz_net_train_config` stay the
  program's (the net never frees their lists). Source changes for a program:
  read the steps through the pointers, set them with `nmz_lr_steps_set` (or
  point at arrays it keeps alive) instead of writing into the arrays, store
  them in a net with `nmz_net_set_train_config`, and free options it parsed
  steps into with `nmz_train_opts_free`. A model of up to 16 steps is saved in format 3 as
  before; more steps need format 4, which older builds refuse by its version.
  The texts of a long list (`nmz_train_describe`, the `lr-steps` setting) are
  as long as the list: `nmz_train_describe` now returns the whole text's
  length, as `snprintf` does (it was `void`), and the new
  `nmz_net_train_setting_size` gives the bytes a setting's text needs, the NUL
  included; both write what fits into a smaller buffer.
- `nmz_device_info`'s texts are whole: `backend`, `device`, `note`,
  `gpu_driver`, `cudnn` and `cudnn_reason` are pointers (never NULL) to texts
  the library keeps until the program ends, so a copy of the info stays valid
  (before, arrays of 16 to 256 bytes that cut a long device name, reason or
  note: the cuDNN reason at 192 bytes). `cudnn_convs` and `graph_runs` are
  `int64_t`, like `nmz_phase_info`'s `done` and `total`. Backend ABI 18: a
  backend's `init` takes only its table and reports why it cannot be used with
  `nmz_backend_error` (whole; before, into a buffer of 1,024 bytes), and
  `info` points the texts at its own (the library copies them); the CUDA
  module's number follows it. `nmz_gradcheck_result.worst_param` is a pointer
  to the parameter's name, whole (an array of 16 bytes before).
- The cuDNN workspace an algorithm may take is a setting,
  `NMZ_CUDNN_WORKSPACE_MB` (256 MiB by default, as before, and never more than
  a quarter of the free memory).
- `new`'s texts are whole: the input as written in a width's message, the
  tokenizer's or vocabulary's file path in its explanation, the shapes and
  positions of large layers in descriptions and traces. A percentage of any
  length is read (`--warmup 5%`, `--min-lr 10%`: 64 characters before), and
  `--temperature` takes any number above 0, as generation does (above 1000
  was refused).
- Every size is 64-bit: dimensions, shapes, element counts, indexes, rows,
  samples, batches, sequence lengths, steps and parameter counts are
  `int64_t` (byte sizes `size_t`), in the library, its CPU and CUDA backends,
  its file formats and the layer API, so a tensor, a dataset or a table is no
  longer limited to 2^31 values or rows: the memory check is the only bound.
  No size is a `long` any more (32 bits on Windows). `NMZ_MAX_ELEMS` is gone,
  and so are the checks that existed only because a size was an int ("more
  than an int counts"); what is left refuses only an overflow of 64 bits.
  Source changes for a program: shape arrays and the sizes it passes or reads
  (`nmz_net_create`, `nmz_tensor_init`, `nmz_tensor_reshape`, the layer
  constructors, `nmz_dataset_create`, `nmz_table_create`, the fields of
  `nmz_tensor`, `nmz_dataset`, `nmz_train_opts`, `nmz_batch_info`, ...) are
  `int64_t`; print them with `PRId64` (neuromz.h includes <inttypes.h>).
  `NMZ_HAVE_SIZE64` says a header is this one. Backend ABI 16 (every
  dimension and stride of the ops `int64_t`). A layer saves its sizes with
  `nmz_write_size` / `nmz_read_size` (and `_signed`).
- Model files: format 4 is format 3 with its sizes 64-bit, and it is written
  only when a size needs it; every other model is written in format 3, byte
  for byte as before, so older 2.x builds keep reading it, and they refuse a
  format-4 file by its version. Tables: `.nmzd` version 3, the same way
  (see docs/FORMATS.md).
- Public API: `NMZ_MAX_LOSS_HEADS` and `NMZ_MAX_TARGET_MODES` are gone (size
  per-head arrays by `nmz_net_loss_head_count`); `nmz_layer_describe` returns
  the length it needs, like snprintf; `nmz_import_report`'s `format` and
  `architecture` are pointers, and `nmz_import_file`'s `path` and `rel` are
  allocated with it (one free); `NMZ_GEN_MAX_STOPS` stays defined but is no
  longer a limit.
- Positions are `int64_t` where they were floats (exact only to 2^24): a
  max-pool's winners (`maxpool2d`, `pool2d`), the position `posenc` carries
  between calls, and the rows a data set on the device is read by. A plane of
  more than 2^24 values pools exactly, a carried sequence goes past 2^24
  positions, and a data set of more than 2^24 rows stays on the device for
  the run (before, it was copied batch by batch). Backend ABI 17
  (`maxpool_forward`, `maxpool_backward`, `pool2d_forward`, `pool2d_backward`,
  `gather_rows` and `window_rows` take `int64_t` positions); the CUDA module's
  number follows it. The trace's `argmax` item is still floats.
- `nmz_epoch_info.clipped_batches` is an `int64_t`, like every count.
- The cuDNN directory (`nmz_cudnn_path_set`, `NMZ_CUDNN_PATH`) has any length
  (before, 1,023 bytes); the CUDA module asks for its length (host version 2).
- conv2d's work buffers (the weight sums and a sample's columns and their
  gradient) are counted in the library's memory and checked against its
  limit, like every tensor; before, they were allocated past the count. Only
  the buffers the path in use needs are allocated and counted: none on the
  fast CPU kernels, the weight sums alone for the direct loops, the columns
  and sums for the reference im2col path (and the column gradient only when
  the input's gradient is computed). Before, the three were taken for every
  path, so a net on the fast kernels counted (and held) memory it never used.
- The fast CPU kernels' LayerNorm backward pass works at any width (before,
  past 1,024 features it used the reference loops); up to 1,024 its numbers
  are the same as before.

### Fixed

- (round 6d) Windows: a file written whole and renamed over the old one (a
  model's save, a packed dataset, a copy, a collection's index and its
  compaction) replaces it in one step (`MoveFileExW`); the old file was
  removed first, and a crash between the two left none.
- Top-k sampling without the memory for its selection fails with "out of
  memory for top-k sampling"; before, it sampled from every token instead.
- A refused `--lr-steps` (`nmz_lr_steps_parse`) leaves the options as they
  were; before, the steps read up to the bad one were written.
- `new ... --lr-steps 0.05x1,0.01` (the last step lasting to the end, as
  documented) makes a model that trains with its steps; before, `new` kept the
  steps schedule but not its steps, and training refused it with "the steps
  schedule needs 1..16 steps".
- A run that is a tiny share of a schedule (`schedule_span`, its epochs over
  the share past an int) no longer wraps the plan's length: the rate keeps to
  the plan instead of falling to its end within the run.
- Writing a CSV field (`nmz_csv_replace_column`) reads only the field's own
  bytes; the test for quotes read on past it.
- A tensor too large to make says its shape, so a layer that is too wide
  shows which it is: past the memory, "out of memory allocating N floats";
  past what 64 bits count, "tensor too large: 2147483648 x 2147483648 x 4
  values, more than this machine can count in bytes".
- A run resumed inside an epoch drew a new order of mini-batches for the rest
  of that epoch (and new dropout masks), because the file kept the generator
  as it was at the checkpoint, after the epoch's shuffle. With
  `nmz_train_parts` and `shuffle_parts`, a run resumed after its first epoch
  also took the parts in a new order, because the order's generator did not
  go through the epochs before the resume. A resumed epoch's loss and
  accuracy counted only its mini-batches after the resume. All three now go on
  as the run that never stopped (see Added).
- With queued GPU steps (CUDA graphs), a checkpoint taken from the batch
  callback inside an epoch held the weights one mini-batch ahead of the
  position it recorded: the callback comes one step late there. Checkpoints
  taken through `on_checkpoint` wait for the queue to drain.
- A model of more than 100,000,000 parameters trains with a validation set.
  It stopped with "dimension 0 has invalid size", because one dimension was
  limited to 100,000,000 (NMZ_MAX_DIM), and the best epoch's weights are kept
  in one buffer of all the parameters. That limit is gone, and so is the limit
  of 2^31 elements a tensor (see Changed: every size is 64-bit).
- Sizes that wrapped around in 32 bits: the memory plans multiplied rows by
  widths in an int, a gradient check of more than 2^31 parameters made a
  tensor of a truncated size, and a `long` step, batch or count was 32 bits
  on Windows.
- `nmz_net_grow` and the model file take any number of layers an int holds
  (the model file's limit of layers is gone): the memory the new blocks take
  (and their Adam state, when the model keeps it) is checked before they are
  made, `NMZ_ERR_NOMEM` saying what they need.
- Limits that lost data without saying so: a summary or text line of more
  than 64 layers dropped the rest ("x1002" and "out" were lost); a gradient
  check of more than 64 running statistics left the rest changed; a refused
  loss change set back a spec cut at 255 characters; options of a patch layer
  past 200 characters, a layer word's parts past 16, group names past 63
  characters, a tokenizer's specials past 16 and long ONNX names were dropped
  or cut; the model writer cut long texts. A data race: `new`'s explanation of
  an untied output wrote into a static buffer.

## 2.2.0 — 2026-12-21

### Release notes

**New**

- Text to image: diffusion models (DiT-style) with the `unpatch` layer,
  the timestep added to the join, the cosine schedule, and DDIM sampling
  with classifier-free guidance and a seed (`nmz_net_diffuse`).
- Image outputs (denoising): `C:out` last, the `l1` loss (or `mse`),
  Gaussian noise drawn anew each time an image is used, PSNR, and a PNG
  writer.
- Text about an image: the `join` layer (an image's squares, then the
  text, in one sequence), the `patch` layer, and PNG reading, with an
  image of another size fitted on request.
- Attention modes for a block: causal (the default), full and prefix.
- `nmz_net_grow`: Transformer blocks added that pass their input
  through, so the net computes what it did.
- Gradient accumulation, a run as its share of a longer schedule (the
  stages of a plan), a run resumed from a checkpoint, evaluation in
  passes that fit the memory, the phases of an epoch reported, and a
  generation stopped at its next step.
- `nmz_dataset_match_classes`, each bce output's validation accuracy,
  and importance groups reported as they finish.

**Changed**

- A stride-1 conv with an odd square kernel pads by default (`pad=same`);
  `pad=0` gives the old size.
- A residual is written `res( LAYER LAYER ... )`.
- With a validation set, training keeps the weights of the best
  validation epoch (`best_epoch`).
- Training and evaluation refuse data whose class names are not in the
  model's order.
- Each file of a run of several files draws its own noise; a run of one
  file draws as before.
- Importance runs one group at a time: a stopped run keeps the groups
  finished.
- Where NVIDIA's driver is installed but the CUDA module is not, "auto"'s
  note says the package is CPU-only and names the -cuda package to
  download.

**Fixed**

- Generation on the CPU no longer wakes every thread for each small
  product of a step: beside other busy programs a 512-wide model ran at
  50 s per 100 characters on 4 cores, now 3 s.
- The gradient check counts an `l1` residual switching sign within ±ε as
  a kink, not a failure; the memory check counts data sets kept on the
  device.

**Upgrading**

- A new model's stride-1 conv with an odd square kernel keeps the height
  and width (`pad=same`); write `pad=0` for the old size. Saved models
  keep their padding, and the older `conv:F:K` form converts to `:pad=0`.
- A residual is written `res( LAYER LAYER ... )`; the older
  `W:res(LAYER,...)` is refused with the command in the new form. The
  layer and its file record are unchanged.
- Data whose class names are not in the model's order is refused:
  `nmz_dataset_match_classes` puts them there.
- A run of several files draws other noise than 2.1 did after its first
  file; the first file's draws are unchanged.
- A CUDA module of 2.1 does not load: the backend ABI is 14.

### Every change

#### Changed

- A run of several files (`nmz_net_train_parts`) gives each file its own
  training draws (`nmz_dataset_set_noise`'s noise, a diffusion model's step
  and noise), still reproducible from the seed: the files drew the same
  noise before. The first file's draws, and so a run of one file, are
  unchanged; evaluation's draws are not changed.
- Where NVIDIA's driver is installed (its library is there; it is not
  loaded) but the CUDA module is not, "cuda"'s reason and "auto"'s note say
  that this package is CPU-only and name the -cuda package of the version to
  download (`NVIDIA driver found, but this package is CPU-only: download
  neuromz-2.2.0-linux-x64-cuda.tar.gz to use the GPU`); before, the short
  "no usable GPU" note of a machine without one. Without the driver, as
  before. The no-module reason names "the NeuroMZ CUDA package".
- A stride-1 conv with an odd square kernel pads by default (`pad=same`, zeros:
  the height and width kept); `pad=0` gives the old size. Saved models keep
  their padding; the older `conv:F:K` form converts to `:pad=0`.
- A residual is written `res( LAYER LAYER ... )`: its parts in series,
  separated by spaces, with no width of its own; the last part is linear
  unless written. The older `W:res(LAYER,...)` is refused with the command in
  the new form. The layer and its file record are unchanged.
- With a validation set, training keeps the weights of the best validation
  epoch, with or without patience, also when a run is stopped within an
  epoch; `best_epoch` says which.
- `nmz_net_importance_set` runs the groups one after the other, each with all
  its repeats (the same numbers): a stopped run keeps the groups finished
  (`n_groups` of them), each final; before, the repeats finished.
- Training and evaluation refuse data whose class names are not in the
  model's order (`nmz_dataset_match_classes` puts them there): a file's
  labels are numbered as they first appear in it, so another file's order
  trained or tested the wrong classes without a word.

#### Added

- Text to image (diffusion, DiT-style): `C:unpatch:k=K C:out` after a join
  (the `unpatch` layer, `nmz_layer_unpatch`: the join's image positions laid
  out as the image); `new ... --diffusion` (blocks `attn=full`) adds the timestep to the join (its
  sinusoidal embedding, `nmz_timestep_embedding`, a dense layer to the
  width) and stores 1000 steps, the cosine schedule, the noise predicted and
  a 0.1 share of training rows with an empty text (`nmz_net_diffusion`,
  `nmz_net_set_diffusion`, the file's `diffusion` section);
  `nmz_dataset_load_diffusion` (a CSV of text and image: every read of a row
  draws its step and noise, the same for evaluation each time);
  `nmz_net_diffuse` (DDIM, steps, classifier-free guidance, a seed).
  A join's text and image may come in either order when the model writes
  an image.
- `mse` for image outputs (`NMZ_LOSS_IMAGE_MSE`, the mean squared error of
  the values): `--loss l1` (the default) or `mse`; a diffusion model's
  default.
- Image outputs (denoising): `C:out` last, the image the layer before gives
  (no weights; C checked against its channels); the `l1` loss (the mean
  absolute error, `NMZ_LOSS_L1`), its only loss, stored in the model;
  `nmz_dataset_load_images` (a CSV's image column, input and target) and
  `nmz_dataset_set_noise` (Gaussian noise of sigma N on 0..255 drawn anew each
  time an image is used, clipped, reproducible from a seed); PSNR in
  `nmz_epoch_info` and `nmz_train_result` (`psnr`, `val_psnr`) and
  `nmz_net_evaluate_image` (the model's and the noisy input's PSNR); the PNG
  writer `nmz_image_encode` / `nmz_image_save` (8-bit grey or RGB).
- Text about an image: the `join` layer (`join( image CxHxW D:patch:k=K
  LAYER... + text LEN D:embed ) LAYER... V:out`): the image's squares, then
  the text, in one sequence whose prefix is the squares (for `attn=prefix`);
  every branch ends at the same width; saved in the .nmz, shown in the
  summary, the text line and `--explain`; trains, tests, generates and
  traces. Its data: a CSV of `image` and `text` columns (`nmz_text_opts`
  `image`, `image_file`), the image a PNG path from the CSV's folder; the
  text between two ends of a text, the loss on the text alone; an image of
  another size refused, or with `image_resize` fitted (scaled by a triangle
  filter, aspect ratio kept, centred, the rest the mean of its edge pixels;
  the `resize` argument of `nmz_image_load` and `nmz_image_decode`); grey
  and RGB converted. `nmz_gen_opts.image`: the
  text written about an image, stopped at its end and at the model's text
  length. PNG reading (`nmz_image_load`, `nmz_image_decode`: every colour
  type and depth, palettes, interlacing), `nmz_image_path`,
  `nmz_net_image_input`, `nmz_csv_column`, `nmz_csv_replace_column`.
- Attention modes (`nmz_attn_mode`, `W:attn=causal|full|prefix` on a block in
  `new`, `nmz_layer_set_attention_mode`): causal (the default, as before),
  full (every position sees every position: an image's squares) and prefix
  (the sequence's prefix sees all of itself, a later position the prefix and
  the positions before it). The prefix is the positions of the layer flagged
  `NMZ_LAYER_PREFIX` (the `patch` layer's squares; `nmz_ctx.prefix`). Saved
  in the model (a causal block's config is unchanged), shown in its
  description, in `--explain` and in the text model line; the attention
  trace event has `prefix`. `nmz_net_generate_check` says whether a model can
  generate: one with a full block cannot. Every CPU kernel and the CUDA
  kernels take the bound as `nmz_attn_dims.Tf` (backend ABI 14).
- `nmz_net_grow`: Transformer blocks added after the last, each made as it
  is and passing its input through (the attention's output projection and
  the feed-forward's last projection start at zero), so the net computes
  what it did; the old weights keep their optimizer state, the new ones
  start without.
- `nmz_train_opts.accumulate` (`--accumulate N`): each update is the mean
  gradient of N mini-batches, in the memory of one; the schedules count
  updates.
- `nmz_train_opts.schedule_from` and `schedule_span`: a run as its share of
  a longer schedule (the stages of a plan: one warmup, one decay), and
  `nmz_train_schedule_updates`.
- `nmz_train_opts.resume_epoch` and `resume_batch`: a run goes on from a
  checkpoint, its epochs and schedule in place.
- `nmz_net_evaluate_batch`: evaluation in passes of a chosen size; without
  one, passes halved until one fits the memory (`nmz_net_fitting_rows`).
- The `patch` layer for images (`new 3x32x32 256:patch:k=16 256 256 10`):
  the image's KxK squares, each a vector, with learned positions, for
  Transformer blocks; the mean over the squares before the output by
  default. `nmz_layer_patches(k)` cuts the squares.
- `nmz_train_opts.on_phase`: the passes that measure an epoch (the training
  data, then the validation set) report their progress.
- `nmz_gen_opts.on_step` stops a generation at its next step, and
  `nmz_gen_window` says when a generation goes past the context window.
- `nmz_backend_thread_release` (backend ABI 13): a thread gives its device
  state back after a job, all of it after a failed one.
- `nmz_dataset_match_classes`: a dataset's class labels matched by name to
  the model's classes, a column for each of the model's outputs; an unknown
  label is an error naming it; training data gives a new model its classes.
- `nmz_epoch_info.val_output_accuracy`: each bce output's validation
  accuracy (their mean is `val_accuracy`), with `output_metrics`.
- `nmz_importance_opts.on_group`: called as each group is finished.

#### Fixed

- The gradient check counts an entry whose ±ε step turns an `l1` head's
  residual (output − target) to the other side of 0 as at a kink (`kinks`),
  as it does a relu or a max-pool switching, not as a failure: l1 has no
  derivative there. Other losses are checked as before.
- The memory check counts data sets kept on the device: they stay on the
  host when the run would not fit with them.
- The gradient check of an image output with its l1 loss
  (`tslayers/image_models`) failed in about 1 run in 16: the test's models
  took a new seed from the clock every run, and when an output came within
  the ±ε step of its target the numeric gradient crossed l1's kink at 0. The
  test's models are made with `--seed 1` and its targets kept 0.05 from the
  outputs. `join/csv_column` compared text without a NUL with `strcmp`
  (AddressSanitizer: a read past its end); it compares the length given.
- Generation on the CPU no longer wakes every thread for each small product
  of a step: beside other busy programs a 512-wide model ran at 50 s per 100
  characters on 4 cores, now 3 s (and 2.2 s instead of 4 s without them).

## 2.1.0 — 2026-12-13

### Release notes

**New**

- Imports of GGUF (float and quantised), PyTorch `.bin` and ONNX weights
  besides safetensors, and decoders with RMSNorm, rotary attention and a
  gated feed-forward (SmolLM, for example), on the CPU and the GPU.
- Memory is known before it is used: a model, a training run or a view that
  does not fit is refused before anything is allocated, saying what it
  needs and what is available.
- Text models store how they generate (length, temperature, end text) and
  their chat turn format.
- Every view (trace, step, gradient check, attention, compare) works for
  every text model, BPE tokenizers included; passes are explained in words.
- `nmz_net_predict_dataset`, `nmz_table_create`, missing values in CSV
  files, importance, AUC per bce output and `nmz_net_health`.

**Changed**

- Every layer is written `NUMBER:type:option=value`, and text and
  time-series models layer by layer; an older form is refused with the
  same command written the new way.
- A Transformer block has one head per 64 of its width by default;
  `head_dim=K` alone gives width/K heads of K.
- A run's warm-up and end rate are shares of the run: a Transformer text
  model made by `new` warms up over 5% of its updates and ends at 10% of
  its rate.
- Every new model starts from random weights unless a seed is given.
- Presets are the program's files: `nmz_preset_*` is gone.
- Faster: generation no longer slows down as the text grows (CPU and GPU),
  model files read and write five times faster, and GPU training waits
  less for the device.

**Fixed**

- The last piece of a text was left out of training; masked text sets
  stayed off the GPU; the dead-unit count counted non-relu units; with the
  GPU selected, what lives in host memory was checked against the GPU's.

**Upgrading**

- Transformer blocks of width 128 or more written without `heads=` now
  get more heads, one per 64 of the width (256 → 4); the parameter count
  is the same, and stored models keep the heads they were saved with.
- A Transformer text model's schedule is a share of each run: a warm-up
  of 5% of its updates and an end rate of a tenth of its rate, also for
  a model saved by 2.0 (its stored absolute values are not consulted).
  A value set for the run wins over the shares: a program that copies
  the model's configuration and sets `warmup_steps` or `min_lr` trains
  with that value, as with 2.0, and so does the program's
  `train --warmup N` or `--min-lr X`; the shares apply only when
  nothing was set.
- 2.0 programs and servers can still stall on uploads to a busy disk:
  the fix needs both sides at 2.1.
- The protocol is 1.1: 2.0 and 2.1 programs and servers still talk to
  each other, and what 2.1 adds is announced as capabilities.
- A CUDA module of 2.0 does not load: the backend ABI is 12.

### Every change

- **A value set for the run wins over the schedule's shares:** options
  copied from `nmz_net_train_config` with `warmup_steps` or `min_lr`
  changed and the fraction left as stored train with that value (a
  program written for 2.0 sets the absolute values alone); the shares
  apply when nothing was set.
- **`bench_device --kernels fast|reference`:** the CPU kernels of its
  runs, the fast ones (the program's) unless given, as `bench_cpu`'s; its
  CPU times are set against PyTorch's as the program trains.
- **The sanitizer builds at `-O1`, the heavy tests on their small
  models there:** `NMZ_SANITIZE` compiles with `-O1 -g` and the frame
  pointers (it was the Debug build's no optimisation). Under
  AddressSanitizer the memory tests run their small models alone (SmolLM's
  and GPT-2's shapes and the large cases are left out there), and
  `decoder/long_generation` compares the cached text with the whole pass's
  over 48 characters instead of 200; the other builds run all of them. The
  unit suite under the sanitizers (Clang) took more than 2 h 15 min, almost
  all of it the memory tests on the two decoders; it now takes 5 min.
- **Faults the sanitizers found:** a character not in a model's
  vocabulary was named from the text after it was freed
  (`nmz_vocab_encode`), a pass with no events sorted a NULL array, and a
  test lost a model it had made.
- **A Transformer block's heads: one per 64 of its width by default.**
  A block written with neither `:heads=` nor `:head_dim=` (in a text or
  time-series model, and inside `res(...)`) gets the most heads up to width/64 that divide the
  width, so each head has 64 numbers or more: 256 → 4, 384 → 6, 64 → 1,
  160 → 2 of 80, 100 → 1, below 128 one head. Before, one head. The
  parameters are the same, as the attention keeps the block's width.
  `:heads=H` alone gives H heads of width/H, as before. `:head_dim=K`
  alone now gives width/K heads of K, so the attention keeps the width
  too (`256:head_dim=32`: 8 heads of 32; before, one head of K, an
  attention K wide); a width that K does not divide is refused, naming
  both numbers. Both given are used as written (`256:heads=2:head_dim=32`:
  an attention 64 wide). `new --explain` says which rule chose a block's
  heads. A 2.5M chat model (`new text 512 256:embed 256 256 256
  96:out`, lr 0.001, 5 epochs on the GPU) reaches
  loss 1.2843 / 62.3 % with the default four heads against 1.6283 /
  51.5 % with `:heads=1`. The API's constructors still take heads.
- **The schedule follows the run's rate and length:** a Transformer text
  model made by `new` ends its cosine at a tenth of the rate each run
  uses and warms up over 5% of each run's updates (at least 10 batches,
  at most all), worked out when training starts. Before, `new` stored
  absolute values: `train --lr 0.003` still ended at 0.0001, and the
  warm-up was estimated from the text `new` saw (10 batches without
  data), while `new --explain` described a tenth of the rate and 5% of
  the updates. `nmz_train_opts` has `min_lr_fraction` and
  `warmup_fraction` (0: `min_lr` and `warmup_steps` as they are);
  `--min-lr 10%` and `--warmup 5%` (and the settings `min-lr` and
  `warmup`) take them, a plain number is absolute. `nmz_train_batches`
  counts an epoch's batches as training does and `nmz_train_resolve`
  works out a run's schedule, so a program (and a server's job) can say
  exactly what the run will do. The model file's `train_rel` section
  holds the shares; `new` still stores the absolute values for older
  readers.
- **What nothing uses is given back before a refusal for memory:** a check
  that would refuse a pass for the GPU's memory first tears down the
  per-thread GPU states of threads that ended (their streams, cuBLAS
  handles and buffers, which the next threads would take again: a server's
  requests leave theirs), then calls the program's reclaim, set with
  `nmz_memory_set_reclaim` (for the host's memory too), which gives back
  what the program keeps idle (a server's cached models), and looks again.
  A state that a thread holds is never touched. Backend ABI 12:
  `trim_unheld`, the states no thread holds, while other threads compute.
- **Every view's pass checked by its own plan:** `show attention`,
  `show gates`, `trace`, `step`, `compare` (gradient survival) and
  `gradcheck` are checked before they allocate against a plan built from
  the same per-layer memory reports as training's: the passes in the order
  they run (the forward, the loss, the backward layer by layer), each op's
  work space on what is live when it runs, the copies a trace keeps of the
  values its view shows, where each tensor lives on a GPU (a traced
  decoder computes its blocks' parts on the host; an optimizer's update,
  applied or previewed by Adam or AdamW, reads every weight on the device
  after the backward), and the kernels a traced pass runs on (the
  reference CPU kernels; a gradient check is checked under them). The
  check had used a backward pass's estimate with its own extras: under a
  GPU cap of 791 MiB, `compare` on SmolLM-135M (43 tokens) was refused for
  1.2 GiB, and runs now (788.6 MiB). In the memory test (the 14 models of
  training's test and the decoders of SmolLM-135M's and GPT-2's shapes;
  with `NMZ_MEMORY_MODELS`, the real SmolLM-135M and GPT-2 small files)
  every pass's estimate is within −2.3 … +3.7 % of the measured peak on
  the CPU (the real files within 0.51 %) and within 0.3 % of the GPU's
  memory; on a GPU the host side stays an upper bound (up to +64 % for a
  traced training pass), and a gradient check's host side is under by up
  to 0.3 MiB (the copies it reads back).
- **Batch prediction gives every row of a sample's output:** for a model
  whose output has several rows (a dense layer on `[H, W]` inputs gives
  `[H, units]`), `nmz_net_predict_batch` and `nmz_net_predict_dataset` (on
  the CPU and the GPU) wrote one value in H of each chunk of samples and
  left the rest unset; `predict --rows` printed numbers from uninitialised
  memory after the first samples. They take every row now, as
  `nmz_net_predict` did. The bug was in 2.0.0 too.
- **Builds with clang-cl:** the fast CPU kernels check for AVX2 with
  `__cpuid` wherever the MSVC runtime is used. clang-cl defines `__clang__`
  too, and took `__builtin_cpu_supports`, which needs compiler-rt (absent
  with that runtime): the server and the program did not link. Without
  OpenMP, `matmul.c` keeps no thread count it never reads. clang-cl fuses
  `a·b + c` into one multiply-add where it can, as Clang does (MSVC's cl
  does not): the AVX2 kernels then differed from the portable ones in the
  last bits. It gets `-ffp-contract=off` (through `/clang:`) as GCC and
  Clang do. The library, server and program build with clang-cl and
  `-Wshadow -Wpedantic -Wstrict-prototypes -Wmissing-prototypes -Wvla` as
  errors, and pass their tests.
- **The examples' tests write into the build folder:** `example_xor` saved
  `api_xor.nmz` into the source folder; it and `example_mnist` get
  `NMZ_TEST_DIR` as the other tests do.
- **Training's state only for training:** a model loaded, built, created or
  imported holds its weights only. The gradients are allocated by the first
  backward pass (training, a step, a gradient check, clipping) and the
  optimizer's state by the first update that uses it (SGD's velocity, Adam's
  two moments), each when it is needed. A model file's optimizer state stays
  in the file until training resumes, then is read back (checked: a file
  changed since is refused with what to do); saving such a model copies it
  from the file. `nmz_layer_param_grad` is NULL until the first
  backward pass, and `nmz_net_drop_training_state` gives all of it back.
  Training's results are unchanged, byte for byte. Generating with
  SmolLM-135M from a file with Adam's state: a peak of 530 MiB instead of
  2,071 MiB (GPT-2: 491 MiB instead of 1,916).
- **The optimizer state checked when it is read:** reading a model reads
  its optimizer state's head (which optimizer, its step) and passes over
  its values. Their CRC-32 is in a new section of the file, `opt_crc` (19
  bytes, right after `optimizer`), so the rest of the file is still checked
  whole when it is read, and the values when training reads them back or a
  save copies them: a file changed or damaged since is refused then. A file
  from before has no `opt_crc`: its values are read once when it is read,
  as before, and saving it adds the section. Reading SmolLM-135M with
  Adam's state: 1.37 s instead of 2.53 (GPT-2: 1.29 s instead of 2.30;
  the medians of 12 reads, CPU and GPU). Resuming its training, to the end
  of a 4-sample epoch: 6.1 s instead of 6.7 on the CPU, 3.9 s instead of
  5.1 on the GPU (GPT-2: 4.8 instead of 5.7, 3.7 instead of 4.7). The files
  are the same bytes but for the new section and the footer; the generated
  text and the trainings' results are unchanged.
- **A trace records what its view prints** (`nmz_net_trace_view`): the
  pass of `nmz_net_trace_pass`, with a recorder that keeps what
  `nmz_explain_trace` prints for the same choices (`full`, the recurrent
  layer, the attention layer) and nothing more: of each weight's update,
  the rows its table shows (the 8 largest changes; every row with `full`);
  of a text model's pass, the events and values its view reads. The view
  printed from it is the same, byte for byte; a view with other choices is
  refused (`NMZ_ERR_ARG`). The up-front check counts 8 values per weight
  for it. Tracing SmolLM-135M over 15 positions: a peak of 2,657 MiB
  instead of 6,953 MiB on the CPU (2,972 instead of 7,268 with the GPU),
  in 6.8 s instead of 47 s; the check asks 2.2 GiB instead of 5.7.
  `nmz_net_trace_pass` still records every value.
- **Every pass that trains is checked first:** a step, a backward pass, a
  gradient check and an optimizer step take the memory check of
  `nmz_net_train` before they allocate, on the CPU and the GPU, and are
  refused with what they need and what is available ("a training step (the
  gradients, the optimizer's state, and a batch's activations, …) needs
  X; Y is available"); a check made once is not asked again for the same
  shapes, so a recorded GPU step asks the device nothing. A traced pass
  (`nmz_net_trace_pass`) counts what its trace records as well: each value
  of the pass and, for each weight, its update's terms (SmolLM-135M: 5.7
  GiB beyond its weights).
- **Every view for every text model:** a model that reads BPE tokens (SmolLM,
  GPT-2) is traced and explained as a character model is, its tokens shown
  where a character model shows characters (`nmz_net_encode`,
  `nmz_net_unit_label`, `nmz_net_unit_name`, `nmz_net_unit_count`), and
  `nmz_net_attention_stats` counts its tokens. A rotary attention layer
  (`rope_attention`, the Llama family) is seen by the statistics and the
  trace view, which read its rotated keys, values and scores when traced,
  each query head with the key/value head it shares.
- **Training's memory is known before it runs, exactly**
  (`nmz_net_train_memory`): each layer reports what a pass shapes and runs
  (the new optional `memory` op of `nmz_layer_ops`, with `nmz_plan_tensor`
  and `nmz_plan_gemm`), the engine adds the activations, their gradients,
  the batch and the evaluation's chunks, and the backend what its products
  and fused ops take for themselves (backend ABI 10: `scratch`,
  `scratch_kept`). Against the library's own count of its memory, 14 models
  (dense, convolutional, LSTM, GRU, attention, a Llama-family decoder and a
  series model, small and large) come out within 1.6 % with the reference
  kernels and exact with the fast ones, on one thread or several; the
  estimate it replaces (three times each layer's output) was 40–90 % off.
  On the GPU the same 14 come out within 1.1 % of the device memory the run
  held at most (before, 8 of them were 6 to 94 % off): the CUDA backend
  reports each of its buffers by index (the workspace slots, the attention's
  and the fused sequences' work, the reductions, cuBLAS's workspace, cuDNN's)
  and what the thread holds already, a fused op it would decline is planned
  as the layer's own ops (a convolution without cuDNN, a recurrent layer too
  wide for its kernel), and targets kept on the device as class ids are
  counted as such (backend ABI 11: `NMZ_SCRATCH_HELD`, the GRU's, RNN's and
  the loss's scratch, -1 for a declined op).
  Training that does not fit is refused before its first step, saying what
  it needs, what is available and that a smaller batch needs less.
- **GPU memory counted as the device gives it:** `cudaMalloc` takes whole
  2 MiB pages for an allocation above 1 MiB (a tensor of 1.3 MiB takes 2,
  one of 3.5 MiB takes 4), and the library counted the bytes asked for.
  SmolLM-135M's training at 4 × 128 took 4.5 GiB of the device while the
  library counted 3.5 GiB, so 8 × 128 passed the check and ran out of GPU
  memory in its first epoch; it is now refused before it starts (it needs
  6.3 GiB of 5.0). What the CUDA backend holds, its cap, the per-thread
  peak and every memory plan count each allocation's pages (backend ABI 11:
  `allocated`), within 3 % of what the device lost.
- **The library counts its memory:** `nmz_memory_used`, `nmz_memory_peak`
  and `nmz_memory_peak_reset` (tensors and work space); `nmz_memory_limit`
  now also refuses an allocation beyond it (`NMZ_ERR_NOMEM`).
- **A step that runs out of memory is no step:** the weights, the step count
  and the optimizer's state stay as they were (the update brings every
  tensor it touches to where it computes before it changes a weight), and
  the same step runs once there is room. A step whose loss is not finite is
  no step either, whether the GPU's steps wait, run as recorded graphs or
  are queued: the saved net is the same, byte for byte.
- **Model files read and copied without their values**
  (`nmz_net_load_structure`, `nmz_file_copy` with `NMZ_SAVE_NO_OPTIMIZER` or
  `NMZ_SAVE_STRUCTURE`): every byte checked (lengths, CRC), in memory
  independent of the model's size; a copy is the file saving the loaded
  model would write. A model's measured size is its weights (training's
  state is allocated when training needs it).
- **The fast kernels' packing buffers fit the product** (they were 1 MiB
  and more whatever its size), and an op takes all its work space at once;
  a training run gives the pool back at its end.

- **Masked text sets train on the GPU with class ids again** (fixes a
  2.1.0-dev regression): a running text's padded last piece, CSV rows of
  different lengths and one item per line mark their padding as masked, and
  a masked set was gathered on the host as one-hot rows. Evaluation went in
  chunks of 64 sequences of `[T, V]` one-hot targets: GPT-2's one-epoch
  fine-tune and a 25 M Transformer ran out of GPU memory at the end of the
  epoch, and a 6.9 M GPT trained at 34,700 instead of 50,000 tokens/s with a
  4.9 GB instead of a 2.5 GB peak, its validation taking 525 s instead of
  62 s. The class-id cross-entropy ops now skip a row without a class (id
  outside `[0, V)`) and average over the rows that have one, counted on the
  device (inside recorded CUDA graphs too); a masked set stays on the device
  whenever class ids apply, its mask travelling with the data as those ids.
  Unmasked sets give the same bits as before. Backend ABI 8 (what the
  class-id ops compute changed).
- **Generation on the GPU no longer slows down as the text grows:** each new
  position reallocated the KV cache and the tensors sized by it on the host
  and the device (a `cudaFree`, which waits for the GPU, per tensor, layer
  and token) and uploaded a stale copy of the cache; such tensors now grow
  with room for half as much again. The attention of a few query rows over
  many keys (one new position per head) runs a block per row instead of a
  warp. SmolLM-135M on a GTX 1660 Ti: 512 tokens at about 112 tokens/s from
  the first to the last (before: 72 tokens/s falling to 14, 24.4 s in all
  instead of 6.3 s); the text is the CPU's.
- **Generation on the CPU no longer slows down as the text grows:** each
  new position copied the whole attention cache twice in every layer (into
  the pass's buffer and back), and the decoder layers' CPU attention read
  a shared key/value head once for each of its query heads. The cache is
  now extended in place, on the CPU and the GPU: it is copied only when its
  storage is outgrown (then with room for half as much again), and for a
  batch once a step, since its rows move apart. The decoder's CPU attention
  is the Transformer's core, a task per row and key/value head that reads
  each key and value once for all its query heads, with a thread per 2¹⁵
  multiply-adds at most. With the fast kernels it computes in float, as the
  Transformer's does; the reference kernels compute the same numbers in the
  same order as before. SmolLM-135M on an Intel Core i5-8500 (6 cores, fast
  kernels): 512 tokens at 29.6 tokens/s at the start and 27.4 at the end
  (before: 26.7 falling to 17.9; 19.8 s in all instead of 26.7 s), and a
  three-turn chat at 28.1, 28.2 and 27.5 tokens/s (before: 25.9, 22.9 and
  16.3). The greedy text is the GPU's, byte for byte.
- **On the GPU, query heads read their shared key/value head in the
  cache** (models with fewer key/value heads than query heads: SmolLM, the
  Llama family): every step copied each shared head out over the whole
  cache once per query head (and training summed the copies' gradients
  back). The attention core now takes its dimensions (`nmz_attn_dims`: G
  query heads per key/value head and the rows' strides) and reads keys and
  values where they are, as the CPU's does; the Transformer's attention
  without a cache reads them in the projection's rows on every backend.
  For the few query rows of generation, a block takes 256 keys of a
  position for up to 8 query heads of one key/value head, reading each key
  and value once for them, and the position's last block to finish
  combines the blocks in their order: one launch, the same bits every run,
  and a long cache spread over many blocks. SmolLM-135M on a GTX 1660 Ti,
  2,040 tokens: 135 to 136 tokens/s over a run, 114 to 141 at its start,
  middle and end (before: 83 to 87; 103 to 119 at the start falling to 63
  to 64 at the end), 16.7 to 16.9 s instead of 25.4 to 26.4 s, with 931 MiB
  of GPU memory instead of 1,292 to 1,299 MiB; 512 tokens in 5.5 s instead
  of 6.2 to 6.8 s, a three-turn chat in 4.6 to 4.7 s instead of 5.0 to
  5.1 s. The greedy text is the CPU's, byte for byte. Backend ABI 9:
  `attention_forward` and `attention_backward` take `nmz_attn_dims`, and
  `kv_heads` is gone.
- **On the GPU, long query blocks stack the query heads of a shared
  key/value head** (training, a prompt): their rows become one block G·T
  rows deep, so that each product is one cuBLAS call over all key/value
  heads and reads each key and value once, where each query head was its
  own product. Attention's forward and backward for one layer of
  SmolLM-135M's heads (9 over 3, of 64) on a GTX 1660 Ti, the copies
  included: 2.63–2.71 ms instead of 3.71–3.75 at 4 × 512 positions, 1.51–1.60
  instead of 1.88 at 8 × 256, 4.87 instead of 5.28 at 2 × 1024, the same at
  1 × 2048; SmolLM-135M's training epochs are 3 % shorter at 4 × 128 and
  2 × 256 (the products of its weights take most of a step). Heads that do
  not share a key/value head stay where they are (stacking them costs 14 to
  20 %). Backend ABI 11: `NMZ_SCRATCH_ATTENTION_FORWARD` and `_BACKWARD`,
  the stacked heads' buffer in training's memory.
- **A long prompt goes into the cache in blocks of 512 positions**, each
  against the keys and values of the ones before: a pass's attention
  weights grow with the block times the window instead of the window's
  square. A 2,047-token prompt of SmolLM-135M was refused on a 6 GiB GPU
  (its one pass needed 8.0 GiB) and is now encoded in 0.35 s; 1,023 tokens
  take 0.163 to 0.166 s instead of 0.176 to 0.181 s, the same next token.
  `no_cache` passes are one whole window, the reference the blocks are
  tested against (the same text, bit for bit, with the reference kernels;
  the GPU's in blocks is the CPU's in one pass).
- **One CPU attention core for training too:** the decoder layers' CPU
  attention gradients had loops of their own; they now come from the
  Transformer's core, a task per row and key/value head that reads each key
  and value once for all its query heads. With the reference kernels the
  gradients are the former loops' bits (tested against them); with the fast
  kernels they are computed in float, as the Transformer's are, within
  1e-5 of them. The core keeps a score row's gradient in double before it
  is rounded once, as the decoder did, where 2.0.0's Transformer rounded
  it twice. **So the Transformer's results with the reference kernels
  differ from 2.0.0's in the last digits:** its attention gradients, and
  what follows from them (`trace`, `step`, `gradcheck` and `compare`, which
  always use the reference kernels, and training on them, the library's
  default). The more exact form is kept on purpose. The fast CPU kernels
  and the GPU compute as before.
- **Passes explained in words** (`nmz_explain_trace`, `nmz_explain_gates`,
  `nmz_explain_attention`, `nmz_explain_matrix`, `nmz_net_trace_pass`,
  `nmz_net_survival`): the views the program printed of a trace or a step
  (every value with its formula, a text model unrolled, attention step by
  step), of a text model's gates and attention, and a comparison's numbers,
  as lines through a callback. A program and a server make the same pass and
  print the same lines, so a server's model is explained where it is and
  only the lines travel. The views write per thread (a server explains
  several passes at once).
- **Memory is measured before it is allocated, against what is available**
  (`nmz_memory_available`, `nmz_memory_limit`, `nmz_net_train_memory`): a
  model built (`nmz_model_new`), read (`nmz_net_load`) or imported is first
  measured (its layers shaped, nothing allocated), training checks its
  gradients, optimizer state and a batch's activations before the first
  step, a model's first pass on a GPU its weights and activations, and a
  dataset its arrays (and a CSV or .nmzd file its bytes) before they are
  made; each is refused with `NMZ_ERR_NOMEM` saying what it needs and what
  is available: MemAvailable on Linux (not the free memory: a large page
  cache leaves little free but most of it available), the available
  physical memory on Windows, the GPU's free memory. Sizes saturate, so an
  absurd description is refused, never wrapped. `nmz_window_opts`'
  `max_bytes` is removed: windows are measured the same way.
- **Fixed: what the host holds is checked against the host's memory.** A
  model built, read or imported, a dataset and a file read whole were
  checked against the GPU's free memory whenever the GPU was the selected
  device, although they live in host memory: with the GPU selected, a
  1.6 GB model (6.0 GiB with its gradients and Adam's moments) could not be
  read on a 6 GB GPU, so a server refused to generate with it, while the
  program, which reads its model before it selects the device, generated on
  the GPU holding 1.5 GiB there. They are now checked against the host's
  memory; a pass or training on the GPU is checked against the GPU's, as
  before.
- **What a character model does over a text** (`nmz_vocab_encode`,
  `nmz_net_gate_stats`, `nmz_net_attention_stats`, `nmz_attn_stats_add`
  for a recorded trace's events): a text's ids under the
  model's vocabulary (read as a text file is, normalised, an unknown
  character named), the activity of every LSTM and GRU gate, and what every
  attention head attends to with one head's weights over the first window.
  The program's `show gates` and `show attention` computed these numbers
  themselves; a program and a server now compute them with the same code,
  so a server's model is examined where it is and gives the same numbers.

- **`nmz_import_files`:** the files an import of a path reads (the weights,
  an ONNX file's external data, `config.json`, `vocab.json`, `merges.txt`,
  `tokenizer.json`), each with a path below one folder and the path to
  import there: what a program sends a server so that it imports the same
  model.
- **A net's training settings by name** (`nmz_train_setting_count`, `_name`,
  `_main`, `_index`, `nmz_net_train_setting`, `nmz_net_set_train_setting`):
  the stored training configuration and the loss as words and text values
  (`lr` `0.005`, `shuffle` `off`, `loss` `mse:0-1,bce:2`), read for a
  program's `show` and changed for its `set`, checked as
  `nmz_train_option` checks them; a refused value changes nothing.
- **The dead-unit count of `nmz_net_health` counts relu units only:** a
  leaky_relu unit passes alpha·z below zero and never dies, but it was
  counted, so a net like `16:relu:he 8:leaky_relu=0.05` warned "N of 24
  relu units dead" (the program's warning and a server job's `dead_units`).
- **Every layer is written `NUMBER:type:option=value`** (`nmz_model_new`):
  `8:conv:k=3:stride=2:pad=same:relu`, `8:pool:k=2[:avg]`,
  `64:bn[:momentum=M][:eps=E]`, `64:dropout:rate=0.1`, `16:res(16:relu,16)`,
  `64:embed[:pos=learned|sin]`. The number is what the layer outputs or the
  width (channels) it keeps; a kept width that differs from the one reaching
  the layer is refused, naming the layer that set it. `flatten` and `dense:N`
  are removed (a flatten is inserted before a dense layer that follows maps;
  `N` is a dense layer). The older forms are refused with the whole command
  in the current form; the aliases `batchnorm`, `maxpool`, `avgpool`,
  `epsilon=`, `hd=`, `forget-bias=` and `pos=sinusoidal` are gone.
- **Text models are written layer by layer** (`nmz_model_new`): `text 320
  64:embed 64 64 96:out` — the length, embed (width and positions), a block
  per number (one head unless `:heads=H`), `W:rnn|lstm|gru`, and the output
  (the final LayerNorm and embed's table; its number must be the vocabulary's
  size). The old words are refused with the command in the new form;
  `--vocab ascii` (the default) or `--vocab FILE`; `--data` is not an option
  of `new`; without `--seed` a text model's weights are new each time;
  `nmz_net_text_line`. Removed: `embed` and `vocab` from the
  generic layer grammar.
- **Presets are the program's files, not the library's:** `nmz_model_new`
  no longer takes `--preset`, and `nmz_preset_count`, `_name`, `_summary`,
  `_input` and `_data` are removed (a program ships its presets as files of
  these arguments).
- **A text model stores its chat turn format:** `nmz_net_set_chat_user`,
  `nmz_net_set_chat_agent` and their getters; `nmz_model_new` takes
  `--chat-user TEXT` and `--chat-agent TEXT`; saved in a `chat` section of
  the `.nmz` when set (older readers skip it).
- **Every new model starts from random weights** unless `--seed N` is given
  (numeric and image models had seed 42): `nmz_random_seed`, the seed
  `--explain` shows as `[random]`; `reinit` without a seed uses one too.
- **Time-series models are written the same way:** `64x4 32:proj 32 32:last
  1:linear` — `STEPSxFEATURES`, an optional `N:proj` first (the width, and
  the positions: `pos=learned` by default with blocks, `pos=sin`, `pos=none`),
  a block per number (one head unless `:heads=H`), `W:rnn|lstm|gru` (they
  read the features directly), `N:last` or `N:mean` (the width it receives),
  then the dense head. The old words (`proj:D`, `pos:`, `block`, `attn`,
  `ffn`, `ln`, `last`, `tmean`, `lstm:H`) are refused with the command in the
  new form; standalone attention, feed-forward and LayerNorm layers are no
  longer written (a block holds them).
- **`nmz_net_gradcheck` tells rounding from a wrong derivative:** a scalar that
  fails at ε is measured again at 10ε.
- **A text model stores how it generates:** `nmz_net_set_gen_length`,
  `_temperature`, `_end` and `nmz_net_gen_opts`; saved in a `generate`
  section when set.
- **Quantised GGUF files import:** Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q8_1, Q2_K … Q8_K,
  IQ4_NL, IQ4_XS are dequantised to float32 as ggml does, bit for bit; the other IQ
  types, TQ1_0, TQ2_0 and MXFP4 are refused by name; `nmz_import_ex` reports the
  types.
- **No name decides what is built:** imports recognise a structure by its tensors,
  not by `model_type` or `general.architecture`, and refuse tensors or settings
  they would not compute.
- **The tokenizer's digit rule** (`nmz_bpe_set_digits`, `nmz_bpe_digits`): numbers
  kept with the space before them (the default, GPT-2's), one by one, in groups
  of up to N, or whole runs; stored in the model file, set by imports from
  tokenizer.json or the vocabulary.
- **Imports from GGUF, PyTorch .bin and ONNX** (F32, F16, BF16, and the
  quantised GGUF types above; a pickle is read by a reader that runs no code;
  Keras refused: HDF5).
- **Decoder layers:** `nmz_layer_rmsnorm`, `nmz_layer_rope_attention`
  (rotary positions, shared key/value heads, KV cache) and
  `nmz_layer_glu_ffn` (SwiGLU, GeGLU).
- **Decoders with RMSNorm, rotary attention and gated feed-forward
  imported** (config.json `llama`, or a GGUF file): SmolLM-135M gives
  transformers' greedy text.
- **The decoder layers compute on the GPU:** RMSNorm, rotary attention
  (shared key/value heads, the KV cache) and the gated feed-forward run
  forward and backward on the CUDA backend (backend ABI 6: `rmsnorm_forward`,
  `rmsnorm_backward`, `rope_rotate`, `glu_forward`, `glu_backward`,
  `kv_heads`); the projections are device matrix products and the attention
  core is the backend's fused one. They agree with the CPU to 2·10⁻⁷, pass
  the gradient checks on the device, and the KV cache gives what a whole
  pass gives. The CPU's arithmetic is unchanged. SmolLM-135M on a GTX 1660 Ti:
  51 tokens/s generated (22 on the CPU), and a training step of 4 × 128
  tokens with AdamW in 0.29 s (4.4 s on the CPU).
- **Fixed: a limited text set stayed off the GPU.** A running text's last,
  shorter piece is padded, which marks the whole set as masked, and masked
  sets are gathered on the host batch by batch. `nmz_dataset_truncate` now
  checks again whether any target is left uncounted, so a limited set without
  the padded piece trains on the device (with class-id targets).
- **An ONNX model whose weights are in a separate data file** (as exports of
  2 GB or more are) imports with the data file beside it; when that file is
  missing, the error names the file and where it was looked for.
- **`nmz_net_predict_dataset`:** every sample's outputs of a dataset, the
  numbers of `nmz_net_predict_batch` (the same 256-row passes), with progress
  and a stop every 16,384 rows. On a GPU the inputs stay on the device (a
  lazy dataset's windows are cut there) and the device is waited for once per
  16,384 rows instead of once per 256: 863,951 windows of a small forecaster
  on a GTX 1660 Ti are predicted in 0.52 s instead of 0.92 s.
- **Training steps on the GPU do not wait for the device:** where a step runs
  as CUDA graphs, the device checks its loss; a loss that is not finite stops
  that step's update and everything the steps queued behind it would change,
  and the run ends there with the same message and the same net as before.
  The host queues the epoch's full batches and reads each loss one step
  later. The batch callbacks come in order, one step late; one that asks to
  stop ends the run after the step already queued behind it (applied, without
  a callback). `NMZ_STEP_QUEUE=0` waits for every step, as before. A
  forecaster of 897 parameters on 60 series (10,140 batches of 256 an epoch)
  on a GTX 1660 Ti: 173.7 µs a step instead of 196.9 µs, the same weights bit
  for bit.
- **The re-evaluation of the training set each epoch, and
  `nmz_net_evaluate`, run as CUDA graphs:** eight chunks of rows per graph,
  each chunk's loss and count kept on the device and read once at the end of
  the pass, so no chunk waits for the one before; the same numbers bit for
  bit. The forecaster above: 0.615 s a pass instead of 1.314 s, an epoch
  2.38 s instead of 3.31 s.
- **`nmz_net_predict_dataset` runs as CUDA graphs:** a block of 64 passes of
  256 rows is one graph, the same outputs bit for bit; 863,951 windows in
  0.31 µs a window instead of 0.48 µs.
- **`nmz_dataset_window_scales`:** a lazy dataset's window scales computed
  ahead and kept with it (16 bytes a window), so training or prediction on a
  device starts without computing them; a server prepares the next stage's
  data this way while a stage trains. The same numbers.
- **Backend ABI 7:** `keep_begin`, `keep`, `keep_end` (results kept on the
  device), `step_check`, `step_reset`, `step_mark`, `step_wait` (a step's loss
  checked on the device) and `sgd_update` (SGD with momentum as one op). All
  optional; a backend without them waits for the device as before.
- **Model files are read and written five times faster:** the parameters and
  the optimizer's state move in blocks of 16 KiB instead of one number per
  call, and the file's CRC-32 takes eight bytes a step. SmolLM-135M with its
  AdamW state (538 MB): loaded in 1.07 s instead of 5.33 s, saved in 0.97 s
  instead of 6.27 s. The bytes are the same.
- **A tokenizer may lack a byte** no text of it uses; encoding drops it.
- **Text rows from a CSV** (`nmz_dataset_load_text_csv`): every row is one
  sequence, input + output from position 0, and only the output is
  counted in the loss.
- **Items are sequences of their own:** a one-item-per-line text gives one
  sequence per line from position 0, padded, the padding not counted; a
  line longer than the context is refused with its number.
- **Fixed: the last piece of a text was dropped** unless one more character
  followed it.
- **Validation of items is taken at random,** not from the end of the file;
  `nmz_train_result` says how many samples trained and validated.
- **`nmz_table_create`** (a table from numbers, e.g. predictions as
  `.nmzd`) and **`nmz_table_col_digits`** (a CSV column's significant
  digits; `--f64-columns digits`).
- **Missing values:** an empty or `nan` CSV cell is NaN in a numeric
  column, not a reason to read the column as labels; training refuses
  NaN data with the first one's place.
- **Importance:** a stopped run keeps its whole repeats (`stopped`),
  `sample` rows at random, and `target_ci` per target.
- **`nmz_net_health`:** dead relu units, constant outputs and the largest
  pre-activation over one pass; **`nmz_dataset_concat`**
  joins data sets of the same shape.
- **AUC per bce output:** `nmz_net_output_auc`, and each epoch's
  `val_auc` with `nmz_train_opts.output_metrics`.
- **bce:** a sigmoid output before a bce or ce head is refused (it never
  learned); its accuracy counts each output's decision, and
  `nmz_net_output_accuracy` gives each output's; the loss trace event
  names the loss's spec.
- **`--vocab ascii`** in `nmz_model_new`: printable ASCII and newline as
  a fixed vocabulary; a character a model does not know is refused with
  its line and column.
- **`nmz_net_backward_view`:** a backward pass that is not counted as a
  training step; fixes `step` counting two.
- **`nmz_import`:** a model made elsewhere through a registry of formats
  (safetensors; GGUF, PyTorch `.bin`, ONNX and Keras recognised and refused
  by name) and of architectures read from `config.json` (GPT-2 first); the
  same model file as `nmz_import_gpt2`.
- **`nmz_trace_event_write_json_obj`:** a trace event as an object of one
  JSON document, without the fields that do not apply.
- **File errors name the absolute path:** "no file /abs/path".

## 2.0.0 — 2026-12-02

The first release of NeuroMZ 2, a rewrite of the 2017 NeuroMZ 1.0 (a
beginner's project in C, kept in `legacy/`, tag `v1-legacy`). The
main changes since 1.0:

- **An educational engine you can watch:** every number of a forward and
  backward pass (`z`, `a`, the loss, every `δ`, gradient and update) as
  trace events, every derivative checked against numerical gradients, and
  defaults that explain themselves.
- **Layers:** dense, Conv2D, pooling, batch and layer normalisation,
  dropout, residual blocks, embeddings, RNN, LSTM and GRU (BPTT, truncated
  BPTT), causal multi-head attention and decoder-only Transformers with a
  KV cache, and layers for time series; losses for classification,
  regression and forecasting; SGD, Adam and AdamW with schedules,
  clipping, validation and early stopping.
- **Data:** CSV and `.nmzd` tables, windows cut from series (lazily, on the
  threads or the GPU, the same numbers as windows made at once), MNIST,
  CIFAR-10, UTF-8 text with code points or byte-level BPE, and GPT-2's
  weights (safetensors).
- **Devices:** a reference CPU path that stays bit-identical (the golden
  probe), fast CPU kernels (AVX2) and OpenMP threads, and an NVIDIA GPU
  through a CUDA module loaded at run time: the programs link nothing of
  CUDA and fall back to the CPU, saying what is missing.
- **Portable:** GCC, Clang and MSVC on Linux, Windows and macOS; one model
  file format (`.nmz`) for every platform and device; a CMake package.
- MIT licence.

The version numbers 2.0.0, 2.0.1, 2.1.0 and 2.2.0 in the entries below
were development snapshots, withdrawn on 2026-11-28; the entries dated
after that are the development of this release.

### One package; when the GPU cannot be used — 2026-12-02

- **A machine without a GPU gets one short note**: no CUDA
  module, no NVIDIA driver and no CUDA device all make `"auto"` note
  `auto: no usable GPU, using the CPU`; `show device` keeps the reason. A
  GPU that is there but cannot be used keeps its full note.
- **Clearer reasons:** a driver older than CUDA 13 is asked for a driver
  of CUDA 13 (not 13.5: minor-version compatibility); a GPU older than 7.5
  is told it computes on the CPU (not to rebuild); PTX that the driver
  cannot compile asks for a newer driver. The texts are in
  `src/backends/cuda/reasons.c`; tests `backend/cuda_reasons` and
  `cuda_fallback_*` (a fake module whose init fails: the CPU, the note,
  training).
- The no-module reason names the NeuroMZ package (it has the module next
  to the programs).
- Windows without a driver: the reason asked for "a driver for CUDA 0"
  (`cudaRuntimeGetVersion` gives 0 there); the module's own CUDA version
  (`CUDART_VERSION`) is used then.
- `src/text/unicode_tables.h` carries the Unicode License v3 notice of the
  Unicode Character Database 15.1.0 it is derived from.

### The CUDA module on Linux — 2026-12-02

- **GCC builds again:** the loader no longer casts `dlsym`'s pointer to a
  function pointer (GCC's `-pedantic` refused it), and the new OpenMP loops
  are inside `#ifdef _OPENMP` (GCC refused an unknown pragma without
  OpenMP).
- **`libneuromz_cuda.so` exports its two entry points only** and links with
  `--no-undefined`; CI's Linux CUDA job checks its exports, `ldd -r`, that
  the programs import no CUDA library, and the no-driver message.
- macOS finds the program's folder with `_NSGetExecutablePath`; Linux's
  message says "unpack the CUDA package".
- CI's failure details work under macOS's bash 3.2.

### Lazy windows on the threads and the GPU — 2026-12-01

- **A lazy dataset's windows are cut on the GPU**: backend
  ABI 5 adds `window_rows` and `nmz_window_src`. Training copies the
  series (the columns the inputs read, each window's scale and start) to
  the device once and cuts each batch there, the same floats as the host's
  cut, so the same weights bit for bit as the windows made at once. On a
  GTX 1660 Ti an epoch of 29,801 windows of 200 × 72 takes 0.29 s, against
  0.61 s for the windows made at once and 4.29 s cut on the host before.
  `NMZ_LAZY_DEVICE=0` cuts them on the host. Test
  `gpu/lazy_windows_cut_on_device`.
- **Cut by the threads on the host**: `nmz__dataset_rows`
  cuts a batch's windows in parallel; the numbers do not depend on the
  thread count.

### One program, the GPU at run time — 2026-12-01

- **The CUDA backend is a module loaded at run time**:
  `neuromz_cuda.dll` / `libneuromz_cuda.so`, with the CUDA runtime linked
  into it. The library and the programs built on it link nothing of CUDA,
  with or without `NMZ_CUDA` (which now builds the module too, next to the
  build's programs). A program loads the module the first time it uses
  `"cuda"`, from next to itself, else from `nmz_cuda_module_set`'s path or
  `NMZ_CUDA_MODULE`, and checks its ABI (`NMZ_CUDA_MODULE_ABI`); without
  it, `"cuda"` says what is missing and how to add it and `"auto"` uses the
  CPU. cuBLAS is looked for next to the module first. New:
  `nmz_cuda_module_set`, `nmz_cuda_module_file`, `NMZ_HAVE_CUDA_MODULE`;
  the `"cuda"` backend is always listed. Test `backend/cuda_module`.
- **Loading the module or a CUDA library never shows Windows' error box**: a
  file that is no DLL made the loader show a "Bad Image"
  dialog besides failing; the reason now comes back as text only. Without
  the module, `auto` notes `no CUDA module, using the CPU`; the
  messages for a missing cuBLAS or driver say how to add it.

### The model cache and the source layout on Windows — 2026-12-01

- **A released net leaves nothing on the device**: GPT-2's
  head (the tied output without a bias) asked for its unused bias's device
  copy on every forward pass, and its gradient's in the backward pass, so
  `nmz_net_release_device` left 0.2 MiB on the GPU and
  `nmz_backend_release_idle` kept the CUDA context of a server that cached
  GPT-2. Both passes now leave the tensor alone; the numbers are the same
  bit for bit. New test `backend/release_device_everything`.
- **The layout checked with MSVC and CUDA**: plain, OpenMP,
  CUDA and CUDA with OpenMP build with `/W4 /WX` and pass every suite.
- **`docs/BENCHMARKS.md`**: the Windows machine's versions filled in, and
  the whole-model comparison with PyTorch and its accuracy added.

### Lazy windows — 2026-12-01

- **Windows cut from the series per batch**:
  `nmz_window_opts.lazy` keeps one copy of the series and cuts each window
  when a batch needs it, in training, evaluation, prediction, input
  normalization and permutation importance, with the same numbers as
  windows made at once (tested bit for bit). 2,000,000 bars × 72 features
  in 200-bar windows: 565 MiB instead of 107 GiB. New:
  `nmz_dataset_inputs`, `nmz_dataset_is_lazy`, `nmz_dataset_bytes`, and
  `bench/bench_windows`.

### A model's structure alone — 2026-12-01

- **`NMZ_SAVE_STRUCTURE`**: a model file without its
  parameters' values (layers, parameter names and shapes, vocabulary,
  tokenizer, classes, settings), marked in the header so older readers
  refuse it; loaded, a structure-only net (`nmz_net_is_structure_only`)
  that describes but refuses to compute. For a remote `show` or `trace`
  without downloading the weights.
- A released net leaves nothing on the device (completed in the entry above).
- **Device memory per thread**: `nmz_backend_thread_used`,
  `nmz_backend_thread_peak`, `nmz_backend_thread_peak_reset`, so a server
  reports each job's own GPU memory peak.

### The source layout — 2026-12-01

- **The sources in directories**: `src/core`, `src/layers`,
  `src/backends` (`cpu`, `cpu_fast`, `cuda`), `src/io`, `src/text`,
  `src/model`, `src/platform`, moved with `git mv`; `io.c` is now
  `io/nmz.c`. Three files split along their sections: `transformer.c`
  (`posenc.c`, `layernorm.c`, `ffn.c`, `transformer.c`), `table.c`
  (`table.c`, `csv.c`, `nmzd.c`) and `model.c` (`model.c`, `spec.c`,
  `presets.c`, `train_opts.c`). Nothing public changed: headers, API,
  ABI, file formats. The machine code is the same function by function
  except where a helper now in another file was inlined before; the
  golden probe is bit-identical at 1 and 4 threads. A program that
  compiled the library's sources itself (not through its CMake) must
  take the new paths and add `src/` to its include path.

### The model cache — 2026-11-30

- **A net kept between uses** (for the server's model
  cache): `nmz_net_release_device` gives a net's device memory back (its
  parameters to the host first), `nmz_net_drop_training_state` frees its
  gradients and optimizer state for a net that only infers (GPT-2 small:
  1.9 GiB → 475 MiB, the same output bit for bit; training it then fails
  with `NMZ_ERR_STATE`), and `nmz_net_host_bytes` says what its tensors
  hold.

### Fast CPU kernels completed, generation options, float64 columns — 2026-11-30

- **The fast CPU path completed**: the element-wise kernels
  are written on an eight-float vector (AVX2 intrinsics, or a portable
  struct), so their speed no longer depends on the compiler's vectoriser
  (MSVC's left them scalar), and both builds give the same bits (tested);
  the GRU's gates, SGD and the MSE and cross-entropy losses join them. The
  convolution's samples and the LSTM's rows run on the threads in a fixed
  partition (the same result at any thread count): the CNN 1.4× and the
  LSTM 1.2× faster at 2 threads on the laptop. With MSVC on Windows the
  LSTM now takes 0.52–0.74× PyTorch's time and the Transformer 0.83–1.02×
  at 1–6 threads (they took 1.6–2.5×; `docs/BENCHMARKS.md`).
- **Generation: streaming, top-p, stop texts, a repetition penalty,
  sessions**: `nmz_gen_opts` gains `on_text` (each final piece of the
  output; a stop text is never streamed), `top_p`, `stops`/`n_stops` and
  `repetition_penalty`, all off by default (then every text is what it
  was, bit for bit). `nmz_gen_session_*` keeps a Transformer's KV cache
  between calls and feeds only the part of a prime that the cache does
  not hold.
- **Float64 columns**: a table keeps a column in double
  precision where float32 cannot hold its values exactly (a CSV's prices)
  or where a `.nmzd` stores it so, and window scaling is computed from
  those values: a CSV's windows are now exact to its text, and equal to
  the windows of its float64 `.nmzd`. `nmz_table_save_nmzd_f64` writes
  chosen columns (or `"auto"`) as float64, in `.nmzd` version 2; a file
  without float64 columns stays version 1. `nmz_table_col_f64` says which
  columns are kept. Plain (non-windowed) datasets are unchanged, bit for
  bit.

### Build fixes on Linux — 2026-11-30

- **The build id of a tree inside another repository**: a
  source tree without its own `.git` (an archive unpacked inside another
  checkout) was stamped with the enclosing repository's commit. Its SHA is
  now `unknown`, as outside any checkout.
- **GCC `-Wshadow`**: `nmz__transient`'s parameter `slot` shadowed the
  backend registry's type `slot`; renamed `ws_slot`. No change in behaviour.

### Threads, faster generation, the GPU — 2026-11-30

- **`nmz_threads_set(n)`: the library's thread count, set by the program**.
  `OMP_NUM_THREADS` is read once, when the OpenMP runtime
  loads, so a server that set it from its configuration changed nothing.
  Every parallel region now uses `nmz_threads()`, which is this count or
  OpenMP's default (0). The results are the same at any count.
- **Generation on the fast CPU kernels 2–2.8× faster** (GPT-2 124M on one
  thread: 8.9 → 24.9 tokens/s, the reference 15.3,
  PyTorch 24.6): a product of fewer than 6 rows computes each row of C from
  B in place, with no packing. The register tile used to compute 6 rows and
  keep one, and a tied output layer (B transposed) gathered the whole
  embedding into panels on every token. Still deterministic at any thread
  count; the reference path is unchanged.
- **The Transformer on the GPU 1.3× faster in 35% less memory** (the
  comparison's GPT: 38,775 → 50,338 tokens/s, 3888.6 → 2536.6 MB;
  PyTorch 52,600 in 2022): per-element math in float with row sums in
  double; attention reads keys and values in place and shares one
  score-gradient buffer; no residual copies without dropout; the layers'
  backward-only buffers live in per-thread workspace slots, one set for a
  whole stack of blocks; and text targets stay class ids on the device (no
  one-hot batch: the same numbers bit for bit, `NMZ_CE_IDS=0` for
  comparisons). The CPU's numbers are unchanged. Backend ABI 4 adds
  `workspace`, `ce_ids_value`, `ce_ids_grad` and `ce_ids_correct`.
- **A small net's GPU step 1.3–3.5× faster**: the device's
  Adam computes in float (in double it was 3/4 of a small MLP's step on a
  GPU with slow float64: 1.21 → 0.49 ms), and full mini-batches of a
  resident data set run as two CUDA graphs per step (forward + backward,
  then the optimizer), recorded once per epoch — bit for bit the run without
  them; not with dropout, carried state, gradient clipping, a host loss or
  a trace, and any recording that used the host is discarded.
  `nmz_cuda_graphs_set`, `NMZ_CUDA_GRAPHS=0`, `nmz_device_info.graph_runs`.
  Backend ABI 4 (`graph_begin`, `graph_end`, `graph_run`, `graph_free`).
- **cuDNN as a GPU driver**: `nmz_gpu_driver_set` /
  `nmz_gpu_driver_set_thread` choose `native` (the default) or `cudnn`, which
  computes the convolutions (forward, input, filter and bias gradients) with
  cuDNN 9 where it is installed — 2–4× faster on VGG-sized layers, less
  memory; loaded at run time (`nmz_cudnn_path_set`, `NMZ_CUDNN_PATH`), never
  needed to build; deterministic algorithms only. `nmz_device_info` says
  which driver runs, cuDNN's version or why it is missing, and how many
  convolution calls it computed. Pooling stays native (measured). The guide
  of when each wins is in `docs/DESIGN.md`. `bench/bench_gpu.c` times training
  steps on the GPU.
- **`nmz_build_id()`**: "SHA DATE", the git short SHA of the
  library's source and its build date, stamped at every build
  (`cmake/build_id.cmake`); `NMZ_HAVE_BUILD_ID`.
- MSVC: the fast kernels' AVX2 micro-kernel is built (`/arch:AVX2` defines
  no `__FMA__`, so the file compiled to nothing and nothing linked); the
  element-wise kernels are `__forceinline`; `bench_cpu` builds under
  `/W4 /WX`.

### Fast CPU kernels — 2026-11-30

- **A fast CPU path beside the reference**:
  `nmz_cpu_kernels_set(NMZ_CPU_FAST)` (or per thread) makes "the CPU" run a
  packed, cache-blocked GEMM with an AVX2/FMA micro-kernel chosen at run
  time (a portable one elsewhere), OpenMP threads over the products, the
  bias and activation fused into the GEMM, and vectorised element-wise
  kernels. Deterministic for a machine at any thread count; within 1e-5 of
  the reference per pass (tested). Training is 0.8–1.3× PyTorch's CPU time
  on the benchmarks (was 4–9×), with far less memory. The default is still
  the reference, bit for bit; tracing and gradient checks always use it.
- `nmz_matmul_fast`, `nmz_cpu_fast_isa`, `nmz_cpu_kernels_get/parse/name`.
- **bench/**: `bench_cpu` (GEMM GFLOP/s, epochs of four models, `agree`),
  `torch_bench.py`, `run.sh` (the table against PyTorch).
- `scripts/linux-check.sh` builds the server and the program with OpenMP.

### Importance groups, window scalings, a curriculum — 2026-11-29

- **Importance over overlapping groups**:
  `nmz_importance_set_parse` and `nmz_net_importance_set`. Each group is
  permuted on its own pass, so groups may share inputs (a group with none is
  an error); repeat r uses seed `seed + r` for every group (`seeds`,
  `repeat_delta`); each target's own loss term is reported beside the loss
  (`target_base`, `target_delta`, which add up to it); `on_pass` reports
  progress. `nmz_importance_groups` refuses an overlap instead of emptying
  a group. `nmz_net_importance` is unchanged.
- **Window scalings for studies**: `minmax` to a range
  (`has_range`, `range_lo`, `range_hi`), scale-only input columns
  (`scale_only`), a mode per target (`target_modes`), and a column of the
  rows that end a window (`rows`). Without them nothing changes.
- **A curriculum before the shuffle**:
  `nmz_parts_opts.shuffle_from`, the listed order before that epoch.
- `nmz_train_result.early_stopped`: patience ended the run before
  `max_epochs` (a run that reaches the limit is 0, even when it kept an
  earlier epoch).
- CPU results of every existing path are unchanged (the golden probe).

### The GPU across many threads (Windows) — 2026-11-29

- **Fixed: GPU memory left behind by every thread that ended**. On Windows
  the CUDA backend's per-thread state (stream, cuBLAS
  handle and buffers) was freed at the thread's end, where CUDA did not
  give the memory back: 8.5 MiB per thread. A server's thread per request
  filled the card until Windows paged it to the host, and an epoch took up
  to 28 times longer. The states now come from a pool: a thread's end gives
  its state back with no CUDA call, and the next thread takes it. 500
  short-lived threads: the device's free memory 4.2 GB lower before, 0.0
  MiB now (`gpu/thread_state_released`).
- **The memory cap counts the device too**: an allocation that would leave
  less than 64 MiB free on the device fails with a message (a smaller
  batch) instead of the driver paging GPU memory to the host; cuBLAS's
  workspace is the library's (counted, capped, given back).
- `nmz_device_info`: `thread_states`, `thread_states_busy`,
  `mem_thread_states`.
- MSVC: `model.c` initializes the pool spec's locals (C4701 under `/WX`);
  `test_parts.c` and `test_ts_layers.c` build under `/WX`.

### Device kernels for the new layers — 2026-11-29

- **CUDA kernels for `pool2d` (max and average, any window and stride),
  `batchnorm` (training and evaluation, the running statistics), `last` and
  `tmean`; `res(...)` and its parts compute on the device** (backend ABI 3:
  optional `pool2d_*`, `batchnorm_*`, `steps_*` ops). On the
  GTX 1660 Ti an epoch of `conv bn res(conv,bn,conv) avgpool:2` went from
  19.6 s to 0.56 s, `lstm bn last` from 1.68 s to 0.18 s. pool2d, last and
  tmean give the CPU's outputs bit for bit; the CPU path is unchanged.
- Huber, Gaussian NLL and the heads stay on the host (measured: 0.01–0.015
  s per epoch at batch 64 on a 2,000-input MLP).

### Losses for forecasting — 2026-11-29

- **Huber loss** (`NMZ_LOSS_HUBER`, `--loss huber[:delta=D]`, δ = 1 by
  default): ½e² near the target, linear beyond, so heavy-tailed targets
  pull with at most δ.
- **Gaussian negative log-likelihood** (`NMZ_LOSS_GAUSSIAN_NLL`, `--loss
  gauss` or `gaussian_nll`): 2K outputs, K means then K log-variances
  clamped to [−15, 15], trained on K targets; the value leaves out
  ½·log(2π) per target. `nmz_net_predict` gives the means and σ.
- **Per-output losses with weights** (`NMZ_LOSS_HEADS`, e.g. `--loss
  "mse:0-3,bce:4:w=0.5,ce:5-7,huber:8:delta=2,gauss:9-10"`): mse, huber,
  bce (sigmoid inside, stable), ce (softmax over the head) and gauss heads;
  L = Σ w_h · (head h's mean over rows); every output in exactly one head,
  with clear errors otherwise. `nmz_loss_spec_parse`,
  `nmz_net_set_loss_spec`, `nmz_net_set_loss_heads`, `nmz_net_loss_spec`,
  `nmz_net_loss_head_count`, `nmz_net_loss_head`, `nmz_head_kind_name`.
- **`nmz_net_target_size`**: the target columns the loss reads (K for a
  gauss range of 2K outputs); data sets are checked against it.
- **Predictions with links**: `nmz_net_predict` applies the
  links of the new losses (probabilities, softmax, means and σ) and is
  unchanged for mse and cross_entropy; `nmz_net_predict_raw` and
  `nmz_net_output_links` are new.
- **Per-head metrics**: `nmz_net_evaluate_heads` (each head's loss, the
  accuracy of bce and ce heads); regression-only models keep accuracy NaN.
- **Model files**: the new kinds in the header and their heads in a new
  optional `loss` section, written only for them; format 3,
  other models byte-identical. A reader from before stops at the loss id.
- **`nmz_model_new`**: the `--loss` grammar, a linear output for these
  losses, one explanation line per head and the target columns the data
  needs; defaults Adam 0.001, 1000 epochs, no loss target (for these
  losses a target loss of 0 means none).
- The new losses are computed on the host on every backend;
  MSE and cross-entropy, their results, models and files are unchanged.

### Data for real studies — 2026-11-29

- **Tables**: `nmz_table_load` (CSV or `.nmzd`),
  `nmz_table_dataset` (the legacy split, equal to `nmz_dataset_load_csv`,
  or columns by index, range, name or `NAME..NAME`), `nmz_table_windows`
  (windows of a series: stride, horizon, a series column, per-window
  minmax / zscore / last scaling), `nmz_table_save_nmzd` (the format:
  `docs/DESIGN.md`). Datasets
  carry their input names.
- **Several data sets per run**: `nmz_net_train_parts`,
  `nmz_net_fit_normalization_parts`; `nmz_net_train` and
  `nmz_net_train_val` are one part of it, bit-identical. The steps
  schedule `NMZ_SCHED_STEPS` and `nmz_lr_steps_parse` (`--lr-steps`, also
  in `nmz_train_option`). Early stopping keeps the best epoch's batchnorm
  statistics.
- **Normalization groups**: `nmz_net_set_normalization_groups`
  (channel or feature); the result says on how many rows a run fitted.
- **`nmz_net_predict_batch`, `nmz_net_importance`, `nmz_importance_groups`**.
- **`nmz_backend_release_idle`**: backend ABI 2 with
  `trim`; the CUDA backend's thread registry and device reset (to verify on
  a GPU).
- The CSV number forms are documented (`docs/DESIGN.md`).
- Bit identity: every model, trace and output of the CLI harness is
  unchanged.

### Layers for time series and convolutions — 2026-11-29

- **`pool2d`** (`nmz_layer_pool2d`): max or average pooling
  over kh × kw windows with strides sh × sw, on `[C, H, W]`. Specs
  `pool:KxL`, `maxpool:KxL`, `avgpool:K[xL]`, `pool:K[xL]:avg|max`,
  `:stride=S` or `:stride=SxT`. `pool:K` (square max pooling, square
  stride) still builds `maxpool2d`, so earlier specs and files are
  unchanged.
- **`batchnorm`** (`nmz_layer_batchnorm`, `nmz_layer_batchnorm_stats`): per
  feature for `[F]`, per channel for `[C, H, W]`,
  per last-dim feature for `[T, F]`; batch statistics in training (running
  mean and variance updated with the momentum), running statistics in
  evaluation; parameters `gamma` and `beta`; the running statistics are
  stored in the layer's config and a training-mode gradient check leaves
  them unchanged. Spec `bn` / `batchnorm[:momentum=M][:eps=E]`.
- **`res(SPEC,SPEC,...)`** (`nmz_layer_residual`): the
  residual connection y = x + f(x) for any net, a composite layer like the
  Transformer block — parameters `f<i>.<name>`, its parts' trace events
  with `detail` `f<i>[.theirs]` plus its own (x, f(x), y), saved and
  loaded nested; f must keep x's shape (the error says what it became).
- **Numbers in sequence**: the input `STEPSxFEATURES`
  (`new 500x4 lstm:64 last 1`) is a `[T, F]` sequence of floats when the
  net has a sequence layer and no conv/pool layer (otherwise `HxW` is the
  one-channel image it was); rnn, lstm, gru and the Transformer layers
  take it; `proj:D` (a dense layer on every step), and `last` / `tmean`
  (`nmz_layer_last_step`, `nmz_layer_time_mean`: `[T, H]` → `[H]`) for a
  dense head. Such nets default to Adam 0.001, 50 epochs, clipping, and a
  linear output for one unit. Text models are unchanged.
- The five layers are host code: on a device the engine
  brings their data to the host, so they run on every backend; device
  kernels are not written yet.
- Existing models are bit-identical: the same outputs, trained weights and
  `.nmz` bytes (a probe of 43 seeded trainings, traces and
  generations of every layer kind, before and after).

### Explanations of the values you set — 2026-11-29

- **`nmz_model_new` explains a training setting you gave in your own
  words**: `--batch 128` or `--target-loss 0` showed
  `[yours]` beside the default's reason ("mini-batches of 32 ...",
  "stop when the average cross-entropy <= 0.07 ..."). The learning rate,
  momentum, batch size, epochs and target loss now say what your value
  does; `--target-loss 0` says there is no loss target. Only the
  explanation's text changed: models and training are bit-identical.

### GCC 12 and Clang warnings, linux-check.sh — 2026-11-28

- **Warnings fixed in `src/backend.c`** (GCC 12, no change in behaviour):
  `resolve()` sets its backend on every path (`-Wmaybe-uninitialized` in
  `nmz_backend_select` and `nmz_backend_select_thread`), and the "no usable
  CUDA device" note keeps 180 bytes of the reason so it fits the thread's
  240-byte note (`-Wformat-truncation`; with 200 the end of the note could
  be cut).
- **`scripts/linux-check.sh`**: the local Linux check of the four
  repositories side by side: the protocol, the library
  (plain and OpenMP), the server and the program, each with GCC and Clang,
  Release and ASan + UBSan, warnings as errors, every test suite, the
  smoke test's remote section against the server just built and the
  conformance suite against it. It never reads the user's `client.conf`.
- **Docs:** a rule shared by every repository: before any push,
  `linux-check.sh` passes on Linux.

### CIFAR-10, byte-level BPE, GPT-2 — 2026-11-28

- **Byte-level BPE tokenizer** (`nmz_bpe_*`): GPT-2's
  pre-tokenizer and merges, training on a corpus, encode/decode (Arabic and
  invalid UTF-8 round-trip byte for byte), special tokens, GPT-2's
  `vocab.json` + `merges.txt` both ways, stored in the model (`bpe`
  section). Text models with a tokenizer: `nmz_text_opts.bpe`,
  `nmz_net_set_tokenizer`, generation in tokens, `nmz_gen_opts.stop`;
  `new text … --bpe N` or `--tokenizer DIR|FILE.nmz`.
- **safetensors reader** (`nmz_safetensors_*`): F32, F16 and
  BF16 to float32, files past 2 GiB.
- **GPT-2 import** (`nmz_import_gpt2`), with the activation
  `gelu_tanh` (CPU and CUDA) and the tied head without bias
  (`nmz_layer_tied_output_nobias`, `vocab:tied:nobias`).
- **CIFAR-10** (`nmz_dataset_load_cifar10`, `scripts/get_cifar10.sh|.ps1`,
  `--target data-cifar10`) and the presets `cifar10-cnn`, `cifar10-vgg`.
- **The CPU convolution uses OpenMP's threads**: one
  sample's work is shared, each number still computed by one thread in the
  same order — bit-identical, now 4.3× faster on cifar10-vgg with six
  threads. **CUDA**: 32-bit index arithmetic in the convolution helpers
  (cifar10-vgg 32.9 → 30.2 s per epoch, same results).
- **Generation on the CPU 3–5× faster**: a product of a
  few rows is shared among threads by columns and reads a transposed B in
  place instead of copying it (GPT-2: 5.2 → 15.0 tokens/s on one thread,
  24.2 on six; the same text).
- `new` says tokens, not characters, for BPE models.
- Results of existing models are unchanged, bit for bit.

### Portability layer, protocol 1 — 2026-11-28

- **`src/platform.c`**, the library's portability layer: the UTF-8 file
  names (from `error.c`), the backend registry's lock (from `backend.c`)
  and loading cuBLAS at run time (from the CUDA backend) moved there
  unchanged; no other file has operating-system code.
  Results are unchanged, bit for bit.
- Docs, the rules shared by the repositories: neuromz-protocol
  versions the protocol (1.0.0-dev, protocol 1), testing is local, platform
  code stays in the portability layers, nothing depends on Python.
- The CI file (kept for the badge) reads NVIDIA's redistributable index
  with `jq` instead of Python.

### Versions and branches — 2026-11-28

- **Version `2.0.0-dev`** (`NMZ_VERSION_STRING`; `NMZ_VERSION_MAJOR/MINOR/PATCH`
  2, 0, 0; CMake's `project(VERSION)` 2.0.0 with the full string in
  `NMZ_VERSION_STRING` next to it, checked against the header when
  configuring). `find_package(neuromz 2.0)` finds it; within a MAJOR,
  programs test the `NMZ_HAVE_*` macros for features.
- **Development on the branch `2.0.0-dev`**, the default branch; `master`
  stays as it was until a release. CI runs on pushes to both and on pull
  requests (no longer on the old `v2` branch).
- **No releases and no version tags** until the project is ready; versions
  move in lockstep by MAJOR across the repositories, and
  the wire protocol has its own number.
- Comments and documents name the CPU backend's ops "the reference loops"
  (the code from before the backends) instead of a withdrawn version.
  Results are unchanged, bit for bit.

### 2.2.0 — development snapshot, 2026-11-27 (withdrawn)

Threads, and models described in words, for
[neuromz-server](https://github.com/mzprog/neuromz-server) (which runs
several jobs at once) and the program's remote mode. Design:
[`docs/DESIGN.md`](docs/DESIGN.md). On the CPU,
everything computes exactly as in 2.1.0, bit for bit.

#### Added
- **Several nets at once in several threads.** The backend registry and the
  process-wide selection are behind a lock; `nmz_backend_select_thread`
  picks a device for the calling thread only (it wins over
  `nmz_backend_select` there; `NULL` resets it); `nmz_backend_sync` waits
  for a thread's queued device work. The CUDA backend gives every host
  thread its own stream, cuBLAS handle, pinned buffers and work buffers;
  the device, cuBLAS and the memory cap are shared. The rules (what is and
  is not thread-safe) are at the top of `neuromz.h` and in `docs/DESIGN.md`.
  On POSIX the library now links the platform's threads (`Threads::Threads`,
  found by the package config).
- **Models described in words** (moved from the program): `nmz_model_new`
  takes the arguments of the program's `new` (layer specs or `--preset`,
  `--loss`, `--seed`, `--data`, …), explains every default through a line
  callback, and maps data names through a callback (`nmz_model_env`);
  `nmz_model_format`, `nmz_preset_count` / `_name` / `_summary` / `_input`
  / `_data`; `nmz_train_option` parses a training option as the program
  spells it (with `NMZ_SET_*` flags for what was given) and
  `nmz_train_describe` prints a configuration in one line. Errors come
  back through `nmz_last_error`; the library still never prints.
- `NMZ_HAVE_THREADS` and `NMZ_HAVE_MODEL_WORDS`.
- Tests: `threads/*` (six nets in six threads byte-identical to sequential
  runs, per-thread selection, per-thread errors, the registry from eight
  threads, stopping mid-epoch), `model/*`, and `gpu/concurrent_threads`
  (three GPU nets and a CPU net at once, files identical to sequential
  runs).

#### Unchanged
- The public API of 2.1 (everything added is new), the file format, and
  every CPU result: the golden probe gives the same 75 lines and
  11 model files as 2.0.1 and 2.1.0. Progress and stopping already had
  their hooks (`on_batch` / `on_epoch` returning non-zero); they are now
  tested mid-epoch.

### 2.1.0 — development snapshot, 2026-11-27 (withdrawn)

Device backends, and a CUDA backend that trains every model type on an
NVIDIA GPU. Design: [`docs/DESIGN.md`](docs/DESIGN.md). On the CPU,
everything computes exactly as in 2.0.1, bit for bit.

#### Added
- **The backend layer** (`include/neuromz_backend.h`): a table of memory
  functions and about fifty ops (GEMM with transpose flags, element-wise
  ops, activations, softmax and the fused cross-entropy, reductions,
  im2col/col2im, pooling, dropout, embeddings, LayerNorm, attention,
  recurrent cells, the optimizer updates, clipping, the training loop's
  gathers), plus optional fused layer kernels. Every layer computes
  through it; a new backend (HIP, Vulkan, OpenCL) needs no change to the
  engine, the layers or the file format.
  `nmz_backend_register` adds one from outside the library.
- **The CUDA backend** (`-DNMZ_CUDA=ON`, off by default): cuBLAS for the
  matrix products (also strided batched for attention), the library's own
  kernels for everything else, fused sequence kernels for RNN/LSTM/GRU;
  the model, gradients, optimizer state and the training data stay on the
  GPU; per batch only the loss comes back. Deterministic: two runs give
  identical model files. `NMZ_CUDA_ARCHITECTURES` (default: the building
  machine's GPU, else 7.5; every entry with PTX).
- Device selection: `nmz_backend_select("auto" | "cpu" | "cuda")`,
  `nmz_backend_info` (backend, device name, compute capability, memory
  total / free / held / peak / limit, a note on why this device),
  `nmz_backend_query`, `nmz_backend_count`, `nmz_backend_name`,
  `nmz_backend_memory_limit` and `NMZ_CUDA_MEMORY`; `nmz_tensor_ptr` for
  layer authors. The CPU stays the default.
- A CUDA build runs on machines without an NVIDIA GPU or driver: the
  runtime is linked statically, cuBLAS is loaded on first use, and
  "auto" falls back to the CPU with the reason.
- Running out of GPU memory is an `NMZ_ERR_NOMEM` with a message (what was
  needed, what is held, "try a smaller batch size"); the net frees its
  device buffers, so a retry with a smaller batch works in the same
  process. The memory cap keeps Windows from paging GPU memory to the host.
- Tests: `cpu-generic` and a fake device check the device code paths on
  every machine (9 new unit tests); with CUDA, `ctest -L gpu` runs every op
  against the CPU with stated tolerances, gradient checks of every layer
  type on the GPU, and training parity (XOR, Iris, MNIST CNN, names RNN,
  Alice LSTM, a Transformer); skipped without a GPU.
- `examples/bench_device.c` and the README's CPU / OpenMP / GPU table:
  10× (MNIST CNN) to ≈ 240× (a 25M-parameter Transformer) on a GTX 1660 Ti
  against one CPU core; tiny nets are slower on the GPU.
- CI: the CUDA backend compiled on Linux (GCC) and Windows (MSVC) with
  CUDA 13.5, and those builds' tests run without a GPU.

#### Changed
- `nmz_tensor` has one more field (`dev`), `nmz_ctx` one more
  (`backend`), `nmz_layer_ops` one more optional entry (`buffers`):
  source-compatible (`NMZ_TENSOR_EMPTY` and designated initialisers keep
  working), but code built against 2.0 must be recompiled.
- Layers without the new `NMZ_LAYER_BACKEND` flag (written for 2.0, reading
  `->data`) still work on a device: the engine runs them on the host.
- Faster on the CPU too: im2col epoch 4.32 → 4.17 s, naive convolution
  13.2 → 10.6 s, a char-LSTM epoch 6.80 → 6.53 s, a char-GPT epoch 8.64 →
  8.45 s (MSVC; plain pointers into the kernels optimise better).

### 2.0.1 — development snapshot, 2026-11-27 (withdrawn)

#### Fixed
- The Windows data scripts under Windows PowerShell 5.1: `get_text.ps1`
  wrote the Arabic words of a regex as literal letters, which 5.1 reads in
  the ANSI code page, so `kalila.txt` came out different and the script
  stopped with a checksum error; and both scripts hashed with
  `Get-FileHash`, which does not load when 5.1 is started from PowerShell
  7. They now use `\uXXXX` escapes and .NET hashing, CMake prefers `pwsh`
  when it is installed, and CI checks that the scripts stay ASCII. The
  manual `data` workflow verified identical files on Linux, PowerShell 7
  and Windows PowerShell 5.1.
- `.gitattributes`: LF line endings in every checkout (Git for Windows
  converted the example data to CRLF by default).

### 2.0.0 — development snapshot, 2026-11-27 (withdrawn)

The first public release of v2, a rewrite of the 2017 v1 (kept in
`legacy/`, tag `v1-legacy`). The design is in
[`docs/DESIGN.md`](docs/DESIGN.md).

#### The library
- Dense layers and activations, MSE and fused softmax + cross-entropy,
  SGD with momentum; trace events for every number of a pass; numerical
  gradient checks; portable model files.
- Conv2D (naive and im2col), MaxPool2D, Flatten, Dropout, Adam, step and
  cosine schedules, input normalisation, IDX/MNIST loading.
- UTF-8 text, code-point vocabularies, Embedding, RNN with BPTT inside the
  layer, truncated BPTT with a carried state, gradient clipping, validation
  and early stopping, text generation.
- LSTM and GRU, orthogonal initialisation, stacking, gate traces, gradient
  survival, Arabic normalisation, batch generation.
- A decoder-only Transformer (position encodings, LayerNorm, causal
  multi-head attention, GELU feed-forward, pre-LN blocks, weight tying),
  a cache-blocked matrix product, AdamW, warm-up + cosine, KV-cache
  generation, optional OpenMP.

#### Added in 2.0.0
- CMake build (≥ 3.21) for GCC, Clang and MSVC, replacing the Makefile;
  targets `test`, `sanitize`, `bench`, `data`, `data-text`; options
  `NMZ_OPENMP`, `NMZ_SANITIZE`, `NMZ_WERROR`.
- `cmake --install` with a CMake package: `find_package(neuromz)` and the
  target `neuromz::neuromz`; usable through FetchContent as well.
- A model remembers its training data: `nmz_net_set_data_source`,
  `nmz_net_data_path`, `nmz_net_item_count`, `nmz_net_knows_item` (a path
  and the 64-bit hashes of line-per-item data, saved in a new optional
  `data_source` section that older readers skip).
- UTF-8 file names on Windows (the library opens files with `_wfopen`).
- PowerShell versions of the data scripts; both script families also
  verify the SHA-256 of the files they produce.
- `examples/api_mnist.c`, a CNN on MNIST from C, run by CTest as a
  regression when the data is present; `examples/api_xor.c` is one too.
- CI on GitHub Actions: Linux GCC and Clang (Release, OpenMP, ASan +
  UBSan), Windows MSVC (with and without OpenMP), macOS Apple Clang, and a
  check that the installed package works.
- MIT licence.

#### Changed in 2.0.0
- The `neuromz` program moved to its own repository,
  [neuromz-cli](https://github.com/mzprog/neuromz-cli), with its history,
  its smoke test, its walkthroughs and the CLI-driven benchmarks.
- Floating-point contraction is off (`-ffp-contract=off`) so that the
  blocked matrix product stays bit-identical to the naive loops on CPUs
  with FMA (Apple Clang on arm64 contracted by default).
- `bench_conv` uses C11 `timespec_get`; unsigned negations are written as
  `0u - x` (MSVC C4146); two Clang warnings in the tests.
