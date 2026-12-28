# NeuroMZ 2.2.0 — progress

Re-read this first after a context compaction, then continue from the first item not done.

Round 1 (A1-B12) committed on `2.2.0-dev` 2026-12-18: neuromz 08c0102, neuromz-protocol c176788, neuromz-server
5150c52, neuromz-cli 1357e00 (not pushed). Every suite passes on the laptop (CPU).
Round 2 (B8 follow-up, T1-T7) committed 2026-12-18: neuromz 87bf26c, neuromz-protocol 90722b7, neuromz-server
24b29bb, neuromz-cli 78cf9e3 (not pushed).

Rules (from Mohamad's brief, 2026-12-18): laptop only — never connect to the production server (a long training job
runs there) and change nothing on the Windows machine; never the default client.conf (isolated test configs,
local test servers on random ports, own config and data directories; tokens never printed); `2.2.0-dev` from
master in each repo changed, local commits only (no push, tags or releases); every fix works on CPU and GPU,
locally and on a server: what needs a GPU is coded and listed as "needs GPU check"; clean code, no special
cases; clean up (no test servers, temporary files or scripts left); only the items of this round.

Branches: `2.2.0-dev` from `origin/master` (the 2.1.0 release commits) in neuromz, neuromz-protocol,
neuromz-server and neuromz-cli, no upstream (nothing can be pushed by mistake).

Build folders (mine): /tmp/claude-1000/s/238626080486/scratchpad/b/{lib,proto,srv,cli} (`build.sh` builds the
four from the local checkouts, `run.sh` runs suites one at a time). Scratch: removed at the end of each round.

## The agreed 2.2 list

Status: `todo`, `in progress`, `done`, `partly done`, `needs GPU check` (coded, tested on the CPU).

### Critical fixes (this round)

| item | what | status | commits | test |
|---|---|---|---|---|
| A1 | with validation (`--val`, `--val-file`) the weights of the best validation epoch are kept, not the last epoch's; plain training and each stage of `--stages`; the result line says which epoch | done | lib 08c0102, server 5150c52, cli 1357e00 | lib best_epoch_kept, best_epoch_mid_stop; smoke "(kept epoch N)"; e2e stages |
| A2 | training always updates the model it trains, as a new version, whatever `save =` says; `--as NAME` writes a new model NAME instead; no `MODEL.<jobid>` copies; a `--stages` plan always chains (each stage starts from the previous one's result), also for a server-stored model with `save = client` | done | protocol c176788, server 5150c52, cli 1357e00 | srv t_train_updates (3 stages, save=client, stored model: steps 8/16/24, v+3, no it-upd.jID); conformance save policy + output_model; smoke plan/--as/--label; e2e |
| A3 | `--val-file` honoured by `--stages`: the same validation file for every stage | done | cli 1357e00 | not reproduced on this code (CSV and text stages both validated); smoke checks every stage job has the validation set; the plan summary names it |
| A4 | the GPU memory accounting released when a job fails or is cancelled (the server reported 347 MiB available on a mostly free GPU until restarted) | done (checked on a GPU, 2026-12-21) | lib 08c0102, server 5150c52 | builds; CPU paths unchanged (thread_release is a no-op on host backends); the CUDA release untested here (no nvcc) |

### Bugs (this round)

| item | what | status | commits | test |
|---|---|---|---|---|
| B5 | `@~/path` (lists) and `~` in file arguments expand to the home directory | done | cli 1357e00 | smoke: -m ~/x, @~/list with ~ lines, --val-file ~/x (quoted); manual in the shell |
| B6 | `status MODEL` shows only the jobs of the current model (not a deleted model's of the same name) | done | protocol c176788, server 5150c52, cli 1357e00 | srv t_train_updates (model_gone); conformance t_updates; smoke status/jobs show after delete + new |
| B7 | Ctrl-C during `generate` (local and remote) stops the generation and returns to the neuromz prompt | done | lib 08c0102, protocol c176788, server 5150c52, cli 1357e00 | smoke: timeout -s INT local, remote stream, remote --count 2; conformance: ABORT of a stream, the client interrupt flag; manual REPL runs |
| B8 | `generate` past the model's context: said clearly at the start, and as fast as is reasonable | done | lib 08c0102, protocol c176788, server 5150c52, cli 1357e00 | lib gen_window_and_stop; conformance window; smoke note local and remote; speed measured (see Notes) |
| B9 | a `--stages` plan prints a short summary when submitted: the number of stages and the epochs per stage (no question) | done | cli 1357e00 | smoke "Plan: 2 stages ... 2 epochs each" and the validation line; e2e |
| B10 | job progress shows the phase: training x/y mini-batches, validating with a percentage, saving | done (device progress: checked on a GPU, 2026-12-21) | lib 08c0102, protocol c176788, server 5150c52, cli 1357e00 | lib on_phase; manual: jobs show progress.phase training -> evaluating 183968/400000; e2e |
| B11 | periodic checkpoints during an epoch (sensible default interval, configurable) | done (device: checked on a GPU, 2026-12-21) | protocol c176788, server 5150c52, cli 1357e00 | smoke local --checkpoint-every 2 and a bad value; manual 1m checkpoint mid-epoch 3 of a 63 s run; conformance checkpoint_minutes check |
| B12 | an accurate memory pre-check (640x12 at batch 3 and 384x8 at batch 1 were accepted, then ran out of memory) | done (checked on a GPU, 2026-12-21) | lib 08c0102, server 5150c52 | builds; the CPU check is unchanged; the device-resident data change only acts on a GPU |

### Round 2 (training), 2026-12-18

| item | what | status | test |
|---|---|---|---|
| B8 follow-up | generation of the 512x12 model (38.4M parameters, context 1024) past the context | done | measured (see Notes): no stall past the window; the slowness was thread contention, fixed in the library |
| T1 (F1) | `--accumulate N`: an update from N mini-batches | done (device: checked on a GPU, 2026-12-21) | lib accumulate; srv t_plans (result batch 5 x 2); smoke local and remote result line |
| T2 (G1) | one learning-rate schedule across a plan | done | lib schedule_share; srv t_plans (rates warm up once, then fall at every epoch of 4 stages); e2e rates |
| T3 (G2) | the server splits large data (file or folder) into a chained plan | done | srv t_plans (200 rows / split_rows 50 = 4 stages, steps 10/20/30/40, v+4); smoke split, folder, --no-split; e2e 35000-row CSV (4 stages) and 2.6 MB text (3 stages) |
| T4 (G3) | stage names keep counting | done | srv t_plans (second plan stage5..8); smoke stage3..4, stage4..5; e2e stage5..8 |
| T5 (G7) | auto-resume from the checkpoint after a restart | done (device: checked on a GPU, 2026-12-21) | lib resume; srv t_train_resume (SIGKILL mid-job, resumed at epoch >= 3, 40 epochs' steps; the job behind it waits); e2e plan killed in stage 2, resumed at epoch 2, stage 3 after it |
| T6 (G6) | `--sample TEXT [--sample-length N]` | done (device: checked on a GPU, 2026-12-21) | smoke local and remote (jobs show, status); e2e samples per stage |
| T7 (G4) | `test --batch N` | done (device: checked on a GPU, 2026-12-21) | smoke local (same loss as without); smoke and e2e remote; memory measured (see Notes) |

### Round 3 (display and commands), 2026-12-18

Commits: protocol f4442b1, server 8441f18, cli 229ebb8 (the library is unchanged). Nothing needs a GPU check:
the items are display, a file copy and a seed.

| item | what | status | test |
|---|---|---|---|
| D1 (F4) | one duration format everywhere | done | `duration` unit test (0, 9.94, 9.96, 99, 99.6, 100, 5999, 6000, 179999, 180000 s ...); smoke `step ... done in`, status/jobs `done in` |
| D2 (F5) | short `status`: stage k/n, version column, `after jN` | done | srv t_plans (`after` while waiting, none when done); smoke status columns, no "saved as"; e2e |
| D3 (F6) | `jobs wait MODEL` | done | smoke (3-stage plan: header, a line a stage, an ended plan, no plan); e2e in a pty: 6- and 3-stage plans, live line and stage lines |
| D4 (F7) | a progress line that never goes back | done | e2e in a pty: local train, remote train, `jobs wait jN`, plan stages (percentage and epoch only rise, phase with its %) |
| D5 | one line a job in `jobs` | done | smoke (list, queue, tags and paused in `jobs show`) |
| D6 (F8) | `jobs output`, `jobs prune`, samples from 0, `--inputs`, the bce label name | replaced by round 5 | the gold-keeper field reports say what they meant |
| D7 (G5) | random `generate` seed | done | smoke local and remote: two runs differ; `--verbose` seed repeated with `--seed N` gives the same names |
| D8 (G8) | `models copy SRC DST` | done | srv t_plans (a version copied, trains on, the version unchanged; taken name and `@` refused); smoke remote and local |

### Round 4 (patch layer, test batch), 2026-12-18

Commits: neuromz 55d2637, neuromz-server 08b7d31, neuromz-cli bd0bf81 (the protocol is unchanged; not pushed).

| item | what | status | test |
|---|---|---|---|
| P1 (F3) | `D:patch:k=K`: an image's KxK squares, each a vector of width D, learned positions, then blocks | done (device: checked on a GPU, 2026-12-21) | lib tslayers (by hand, gradcheck through a conv before it, errors, file, grammar and its errors); smoke local and remote (train, gradcheck, predict, test, the same losses and prediction on the server as here); e2e locally and through a local test server (see Notes) |
| P2 | `test` without `--batch`: passes that fit the memory | done (device: checked on a GPU, 2026-12-21) | lib memory/evaluate_fits (a cap: the old pass size refused, the chosen one runs, the loss of `--batch 16`); srv t_memory_cap (`models.test`: batch 400 refused, none = batch 8's loss); e2e through a test server capped at 800 MB (see Notes) |

Transpose at training time (F2) is postponed: not part of 2.2.

### Round 5 (gold-keeper field reports, `jobs prune`, class labels), 2026-12-18

Replaces round 3's D6. Commits: neuromz 6da1c34, neuromz-protocol 90bbb6b, neuromz-server 9c28abd, neuromz-cli a73a8d2 (not pushed). F1 and F2 were already fixed (checked, nothing changed).

| item | what | status | test |
|---|---|---|---|
| R1 (F1) | sigmoid/softmax output under `bce`/`ce` | already fixed (2.1.0, `nmz__loss_check_links`) | `new 4 8:relu 1:sigmoid --loss bce` refused, naming `1:linear` |
| R2 (F2) | `trace` text of a bce model | already fixed | `trace` on a 1-output bce model: the bce formula on the logit, no softmax, one sigmoid |
| R3 (F3) | accuracy of several bce outputs | done (device: checked on a GPU, 2026-12-21) | lib loss/bce_val_accuracy_per_output (mean of the outputs' = val accuracy, every epoch); smoke local and remote (train, test, JSON history); by hand: 50%/66%, mean 58% = summary = history |
| R4 (F4) | `predict --inputs` without `--targets` on a file with more columns | done (local already fine; the server took them as targets) | srv integration (predict job on a 3-column file); smoke remote |
| R5 (F5) | importance: finished groups readable while running, kept on cancel | done (device: checked on a GPU, 2026-12-21) | lib importance stopped after 2 groups = the full run's deltas; e2e on a test server: `jobs show` 4 of 30 while running, `jobs output` ranked, cancel kept 11 of 30; local Ctrl-C kept 9 of 30; smoke remote `jobs output` |
| R6 (F6) | `show sample N --data FILE` with the window options | done | smoke (raw, scaled, normalized, JSON); a zz.csv window checked by hand |
| R7 (F7) | `jobs prune` | done | srv integration (reader forbidden, dry run, model and state filters, running refused); smoke remote; e2e: older-than, an emptied batch deleted, a running job untouched |
| R8 | class labels matched by name | done | lib table_class_order; srv integration (other order 100%, unknown label refused); smoke local and remote; e2e below |

R8 before (the committed CLI): a test on a file with another label order gave 31.5%; two files training together
were refused ("class 1 is 'eel', but 'cat' in the first part"). After, locally: 99.2% on the other order; two
files and `@LIST` train; a model whose first file has 2 classes takes the 3rd from the next (dog, cat, eel), 99.0%;
'fox' is an error in test, validation and training, ignored by predict without `--targets`. Through a local
test server: test 98.8%, `@LIST` 99.3%, `--stages` 99.5%, automatic split (split_rows 300) 99.5%; unknown labels
named for test, validation and training (split parts as `cf.csv.p01`).

### Round 6 (growing a model, window options), 2026-12-18

Commits: neuromz 5f931ad, neuromz-protocol 54106bf, neuromz-server 4e173f9, neuromz-cli d99f8da (not pushed).

| item | what | status | test |
|---|---|---|---|
| G1 | `models grow NAME --add N [--as NEW]`: Transformer blocks added after the last, each an exact identity at the start (attention W_o, b_o and the ffn's W2, b2 zero; the rest initialised as a new block's), the outputs unchanged, the old weights' optimizer state kept, the new ones' empty; server models and local files | done (a GPU-trained model: checked on a GPU, 2026-12-21) | lib tf/grow (outputs bit-identical, old weights' Adam steps equal to the ungrown model's, new W_o learns, saved and loaded, refusals); srv integration (test loss and generate the same, trains on) and conformance (versions, --as, conflict, add 0, no blocks); smoke local and remote; e2e locally and through a local test server (see Notes) |
| G2 | a window option without `--window` refused, naming it, in every command | done | smoke local (10 options in train, --series in test, predict, show sample) and remote; a sweep of 9 options x train, test, predict, show sample plus `--val-window-rows`, locally and on a test server: 74 of 74 refused |

### Round 7a (attention modes; image-to-text design), 2026-12-18

Commits: neuromz 93e43f7, neuromz-server d5eb012, neuromz-cli 32ebe8b; neuromz-protocol unchanged (54106bf) (not pushed).

| item | what | status | test |
|---|---|---|---|
| A1 | a block's `:attn=causal|full|prefix` (causal the default, unchanged): saved in the .nmz (a causal file byte-identical to before), shown in the summary, the text line and `new --explain`; training, `test`, `predict`, `generate`, `trace`, locally and on a server; generate (and `train --sample`, `chat`) refused on a model with full blocks | done; the CUDA kernels: checked on a GPU, 2026-12-21 | lib: the reference and fast cores against each other for 6 (past, prefix) cases, which keys get a gradient for full / prefix / causal (attention layer and block), gradcheck of full and prefix, save/load, describe, text line, generate refused for full and prefix-without-prefix the same text as causal, grow keeps the mode, the grammar's errors, a patch model's explain, prefix (4) and trace scalars; test_gpu: 11 full and prefix cases on every attention path (compiled, needs a GPU); srv integration: full and prefix text models created, stored with their mode, generate and `sample` refused for full, prefix trains and generates; smoke local and remote (explain, show, train, gradcheck, predict, test, trace, save/load/upload, generate and --sample refused); e2e image set (Notes) |
| design | research/multimodal/IMAGE-TO-TEXT-DESIGN.md (not in a repo): options for `new`, attaching an image part to the `mzc-base` copy, the data format, `generate` with an image, the first experiment | done | — |

### Round 7b (image to text), 2026-12-19

Commits: neuromz bba3f35, neuromz-protocol 593d88b, neuromz-server 2c7f53d, neuromz-cli 6b8f750 (not pushed).

| item | what | status | test |
|---|---|---|---|
| J1 | `join( image CxHxW D:patch:k=K LAYER... + text LEN D:embed ) LAYER... V:out`: the branches' positions in the written order, the squares the prefix, every branch the same width; summary, text line, `new --explain`, .nmz; train, test, generate, trace, locally and on a server | done; the join's device copies: checked on a GPU, 2026-12-21 | lib test_join (grammar, errors, gradcheck, save/load, generate with and without the cache); smoke local and remote; srv integration (create, describe, train, generate); J5 |
| J2 | the image,text CSV in `train`, `test`, `--val-file`, locally and on a server (images uploaded by hash, once); PNG only; another size refused, grey/RGB converted, alpha dropped; the text between two ends of a text (`\n`, or `<|endoftext|>`) | done | lib (PNG formats and errors, the CSV, paths, columns); smoke (missing image, missing column) local and remote; srv integration (images.missing, images.upload with an integrity refusal); J5 |
| J3 | `generate --image FILE [TEXT]`, locally and on a server | done | lib, smoke, srv integration, J5 |
| J4 | the shapes set: research/multimodal/shapes/make_shapes.py, data in ~/ai/neuromz-vision/shapes | done | contact sheet checked by eye |
| J5 | a short CPU run of a small join model | done | Notes |

### Round 7c (a stray file, `--resize`, quoting, `jobs wait`), 2026-12-19

Commits: neuromz b79885d, neuromz-protocol 9958897, neuromz-server 1c702c4, neuromz-cli d90761b (not pushed).

| item | what | status | test |
|---|---|---|---|
| K1 | the empty file with a random name in the neuromz-cli checkout: the smoke test's random input ran through the system's shell (a line starting with `!`); the script now removes `!` from it | done (the script, not the program) | reproduced 5 of 400 runs of the check before, 0 of 1000 after; ASan/UBSan CLI and the server under Valgrind through the smoke test |
| K2 | `--resize`: an image model's image of another size fitted (`train`, `test`, `--val-file`, `generate --image`), locally and on a server (`resize` in the requests); without it refused as before, the message naming `--resize` | done | lib test_join (larger, smaller, another aspect ratio, the same size unchanged, a CSV); smoke local and remote (8x8, 2x2, 8x4, 4x8 with and without); srv integration (generate with an 8x8 image, refused and fitted) |
| K3 | the shell's quoting: `\"` in double quotes, single quotes as written, `\"` `\'` `\#` `\ ` outside quotes; `help quoting`; locally and on a server | done | smoke (the failing command and five other cases, three of them on a server; an unterminated quote); help_pages |
| K4 | `jobs wait JOB` on a finished job prints the job's own time (the server's `progress.elapsed_s`), not 0.0s | done | by hand on a test server (6.3s live and afterwards); smoke (a finished job's wait is not 0.0s) |

Suites: lib 256 tests (0 failed); server_it 521, accounts 111, test_server 178 checks (0 failed); CLI ctest 10/10;
cli_smoke with a server 1280 checks in six runs, five clean, one with a timing failure in an older check (a
staged plan's `--detach` found its last stage already running; not changed). The smoke test with the ASan/UBSan
CLI and the server under Valgrind: no sanitizer report, empty Valgrind logs; its 38 failures were the CLI's
10 s ping timeout against the slowed server.

### Round 7d (image to image: denoising), 2026-12-19

Commits: neuromz e237ce0, neuromz-protocol 1cc7410, neuromz-server c8d44b4, neuromz-cli fc46c2e (not pushed).

| item | what | status | test |
|---|---|---|---|
| D1 | a stride-1 conv with an odd KxK pads by default (`pad=same`: zeros around, H and W kept); `pad=0` the old size; saved models keep their pad; old `conv:F:K` converts to `:pad=0`; presets and examples that needed a size keep it with `:pad=0` | done; conv pad=same on CUDA: checked on a GPU, 2026-12-21 | lib tslayers/image_models (shapes of k=3, 5, 3x5, stride 2, k=2, pad=0; padded values by hand: ones give 4/6/9 sums, so zeros); smoke (explain of k=7 same and k=3 pad=0) |
| D2, D3, I1 | `res( PART PART ... )`: parts separated by spaces, no width; y = x + f(x), the shapes checked and both named; the last part linear unless written; `W:res(LAYER,...)` refused with the command in the new form (spec_old); layer and file record unchanged | done; res on CUDA: checked on a GPU, 2026-12-21 | lib tslayers (grammar, nested, gradchecks of dense and conv res in the new form, old form converted, shape errors); test_join (res in a join branch); smoke |
| I2 | `C:out`: the image the layer before gives, no weights; C checked against its channels | done | lib tslayers (C:out errors, image_output 3x8x8, norm none, l1); smoke |
| I3 | the `l1` loss (mean absolute error of pixels 0..1): an image output's default and only loss, stored in the model; `--loss l1` on a non-image model refused | done; L1 on CUDA: checked on a GPU, 2026-12-21 | lib loss (by hand, gradcheck, save/load); smoke |
| I4 | `train`/`test --noise N`: a CSV's `image` column (upload and `--resize` as in 7b), Gaussian noise of sigma N/255 drawn anew each time an image is used, clipped, from `--seed` (`--val-file` its own stream); needed for an image-output model, refused for others; L1 and PSNR train/val; test: L1, PSNR, the noisy input's PSNR | done; the image-output path on CUDA: checked on a GPU, 2026-12-21 | lib test_join (noise reproducible, trains: PSNR 11.98 -> 28.75 dB against the noisy 20.28); smoke local and remote (the server's test numbers equal the local ones); srv integration (refused without noise, trains with val PSNR, test, noise on a join model refused) |
| I5 | `generate --image IN --out OUT.png` (8-bit PNG; `--resize`; `--out` required for image outputs; `--seed` accepted, no effect); on a server the PNG comes back (`kind` `image`) | done; `--device cuda`: checked on a GPU, 2026-12-21 | lib png write/read round trip; smoke local and remote (the server's PNG byte-identical to the local one); srv integration |
| I6 | docs: USING-NEUROMZ (*Images out: denoising*, grammar table), README, FORMATS, DESIGN §6.3, TRACE, PROTOCOL (`image-output`, 1.2.0), CHANGELOGs, CLI help | done | help_pages |

Suites: lib 260 tests (0 failed); server integration 529 (with the conformance run), accounts and unit 178 checks
(0 failed); CLI ctest 11/11 and cli_smoke (from a scratch copy, with a server) 1308 checks (0 failed). The CPU run, the server run and the
samples: Notes.

### Round 7e (text to image: diffusion), 2026-12-20

Commits: neuromz d038e4b, neuromz-protocol f71de5f, neuromz-server e6853f5, neuromz-cli 177272a (pushed).

| item | what | status | test |
|---|---|---|---|
| E1 | `C:unpatch:k=K` after a join's layers, then `C:out`: a dense layer to C·K·K on every position, then the weightless `unpatch` layer (copy, transpose, col2im: the backend's ops) lays the join's image positions out as C x H x W (from the end when the text comes first); other positions dropped; `new` refuses it without a join image, with a K that does not give the join's squares, with C:out's C not the image's, or after a text model | done; unpatch on CUDA: checked on a GPU, 2026-12-21 | lib diffusion/unpatch_shapes, unpatch_gradcheck (3 positions, the gradient outside the squares 0), patch_unpatch (round trip exact), errors; smoke |
| E2 | `--diffusion` (new, stored): a join of a text and an image (either order) ending `C:unpatch:k=K C:out` of the image's shape; adds the timestep branch (sinusoidal embedding of t, 256 values made on the host when a row is read, a dense layer to the width); stores T 1000, cosine schedule, the noise predicted, 10% empty texts (file section `diffusion`); `show`, `new --explain`, the text line | done; timestep branch on CUDA: checked on a GPU, 2026-12-21 | lib diffusion/timestep_embedding, noise_schedule, model (file round trip, text line), errors; smoke; srv integration (describe) |
| E3 | `--loss mse` for image outputs (`NMZ_LOSS_IMAGE_MSE`, the mean (y-t)^2 of the values, a host head as l1); a diffusion model's default; l1 stays the others' default; `--loss` takes l1 or mse for an image output | done; on CUDA: checked on a GPU, 2026-12-21 | lib diffusion/image_mse (by hand), unpatch gradcheck through it; tslayers grammar_errors; smoke |
| E4 | train/test on a CSV of `text,image` (the 7b shapes data as it is): every use of a row draws t and the noise (training: a new draw each time, 10% of texts emptied; validation and test: the row's own draw from `--seed`, the same each time); test gives the mse of the predicted noise | done; the diffusion training step on CUDA: checked on a GPU, 2026-12-21 | lib diffusion/rows (x_t, t and eps agree; evaluation fixed; training draws anew; ~10% texts dropped), trains (mse 2.58 -> 0.16); smoke local and remote (the server's test line equal to the local one) |
| E5 | `generate "TEXT" --out img.png [--steps 50] [--guidance 3] [--seed N] [--count N]` (DDIM, eta 0; guidance 1 = the text's pass alone; image i of a seed the same for every count); locally and on a server (`kind` `images`, PNGs) | done; `--device cuda` locally and on a server: checked on a GPU, 2026-12-21 | lib diffusion/ddim (same seed same images, image 1 of 2 = the single image, guidance 1 = 3 for the empty text, errors); smoke local and remote (the server's PNGs byte-identical to the local ones); srv integration |
| E6 | docs: USING-NEUROMZ (*Text to image: diffusion*, grammar table, options), README, JSON.md, `help new diffusion` and the train/test/generate help, FORMATS (grammar, `diffusion` section, loss kinds, unpatch config), DESIGN, PROTOCOL (`diffusion`, 1.2.0), CHANGELOGs | done | help_pages |

Needs GPU check (7e): unpatch forward/backward, the timestep branch, the image mse loss and the diffusion training step
on CUDA (the new `gpu/diffusion` test: dense+unpatch/mse parity, 3 epochs and DDIM CPU vs GPU); `generate --device
cuda` of a diffusion model, locally and on a server.

Suites (scripts/linux-check.sh, gcc and clang, plain and sanitizers: everything passed): lib 272 tests, 115,111
checks (0 failed); server integration 541, unit 178, accounts 111 checks, conformance 50 passed (1 skipped), 0
failed; CLI ctest 12/12 with cli_smoke 1352 checks and its remote section against a test server (0 failed). The CPU run, the server run, the checker and the samples: Notes.

### Agreed features (later prompts)

| item | what | status |
|---|---|---|
| F1 | gradient accumulation (round 2: T1) | done (device: checked on a GPU, 2026-12-21) |
| F2 | transpose at training time | postponed (not part of 2.2) |
| F3 | a `patch` layer for images | done (round 4, P1; device: checked on a GPU, 2026-12-21) |
| F4 | an ETA: 99s, then 1m 40s up to 99m 59s, then 1h 40m 0s up to 49h 59m 59s, then 2d 2h 0m 0s from 50 hours | done (round 3, D1) |
| F5 | shorter `status` lines with an @stageK column | done (round 3, D2) |
| F6 | `jobs wait MODEL`: one live view of a model's whole plan (stage like 6/87, the current job's progress and loss, time left for the stage and for all jobs) | done (round 3, D3) |
| F7 | a clear progress line | done (round 3, D4) |
| F8 | from 2.1.1: samples shown from 0, `--inputs`, the bce label name, `jobs output`, `jobs prune`, a shorter `jobs` list | shorter `jobs` list done (round 3, D5); the rest as the field reports meant it: round 5 (R1–R7) |

### Also agreed (later prompts)

| item | what | status |
|---|---|---|
| G1 | one learning-rate schedule across a whole stages plan (warm-up once at the start, then decaying until the last stage) (round 2: T2) | done |
| G2 | automatic splitting of one large dataset by the server (upload one file or folder; the server splits it by memory and trains the parts in a chain: no list files, no 64-file limit) (round 2: T3) | done |
| G3 | stage names keep counting (61, 62, ...) instead of restarting at 1 and overwriting (round 2: T4) | done |
| G4 | `test --batch` (round 2: T7) | done (device: checked on a GPU, 2026-12-21) |
| G5 | a random default seed (`--seed N` stays) | done for `generate` (round 3, D7) |
| G6 | `--sample` during training (a short generation after each stage) (round 2: T6) | done (device: checked on a GPU, 2026-12-21) |
| G7 | auto-resume after an interruption (round 2: T5) | done (device: checked on a GPU, 2026-12-21) |
| G8 | `models copy` | done (round 3, D8) |

## Phase 8 — Windows GPU checks (2026-12-19, GTX 1660 Ti, cudaomp sm_75, MSVC; report C:\share\reports\phase8-2.2.md)
- GPU checks, CPU vs CUDA, same inputs and seed: ALL PASS
  - library probe (8 cases): attn=causal/full/prefix with patches, conv pad=same (k3/k5) and pad=0, res( ) + C:out + l1
    (two models), grow +2 blocks: max rel diff <= 3.8e-7, CUDA gradcheck 0 failures
  - program, local: denoiser res( ) pad=same C:out l1 --noise 25 (train, test --json PSNR, test --batch 4,
    generate --image --out, --resize, --accumulate 2), join attn=prefix (train, test, generate --image),
    patch+attn=full classifier, models grow: identical or rel <= 2e-8
  - through a server (127.0.0.1 test server): the same, plus a PNG back from generate --out and models grow;
    a cancelled GPU job gave back all 732 MiB
  - needs GPU check (all rounds, incl. 7d: res( ) / conv pad=same / L1 on CUDA, image-output path,
    generate --out --device cuda locally and through a server): done, pass
- Windows tests of the heads (lib e237ce0, protocol 1cc7410, server c8d44b4, CLI fc46c2e): FAIL. Not deployed;
  production stays on 2.1.0.
  - B1 lib: nmz_text_defaults() leaves image_resize uninitialised -> unit join/image_csv fails (fix + test)
  - B2 server: MSVC C4701 at work.c:1311 (c, h, wd) under NMZS_WERROR -> the server does not build on Windows
  - B3 all repos: version still 2.1.0 / 1.1.0 -> 2.2.0-dev / protocol 1.2.0-dev (NMZP_PROTOCOL stays 1.1)
  - B4 CLI: train --json without psnr / val_psnr
  - B5 CLI tests on Windows: cli_smoke $PWD, abs_pat for grow, CRLF cmp, iconv, ~ without USERPROFILE / MSYS
    path conversion; ctrl_c_windows importance not updated for groups
  - with B1-B5 applied: library 11/11, server 5/5 (/WX), conformance 50/0/1 skip, CLI 10/10
- Next: apply B1-B5 on the laptop, push 2.2.0-dev, then on Windows: rebuild, rerun win-check cudaomp plain and these
  GPU checks, then deploy as administrator (update script: draft in the phase-8 report folder, to finish and
  replica-test)

## Fix round after Phase 8 (2026-12-20, laptop)

Commits on `2.2.0-dev`: neuromz f67c54c (and this file's commit), neuromz-protocol 23173d7, neuromz-server
b549af7, neuromz-cli 53167d2. Report: reports/fix-round-2026-12-20.md (outside the repositories).

| item | what | status |
|---|---|---|
| B1 | `nmz_text_defaults()` sets `image_resize` (0); test `text/defaults_every_field` (garbage on the stack first); every other defaults/init function checked: each sets or zeroes every field | done |
| B2 | server work.c: `c`, `h`, `wd` start at 0 (MSVC C4701); warnings stay errors | done (Windows build: to rerun there) |
| B3 | 2.2.0-dev everywhere (VERSION 2.2.0), protocol 1.2.0-dev; `NMZP_PROTOCOL` stays 1.1; the server's and CLI's pins moved to the dev commits (as in 2.1) | done |
| B4 | `train --json`: `psnr`, `val_psnr` in the result and each epoch of the history, locally and from a server | done |
| B5 | the Windows test-script fixes (pwd -W, grow paths, CR before cmp, iconv guard, USERPROFILE, MSYS_NO_PATHCONV=1, ctrl_c_windows importance groups) | done (pass on Linux; Windows: to rerun there) |
| S1 | server: a `jobs.train` of an image-output model without `noise` refused at submission with the CLI's message (`--noise N`), from the description the store keeps | done |
| S2 | `jobs show`: a finished job's `time: X, of it setup (model and data) Y` (the list's "done in"); the setup line alone (often 0.0s) read as its time | reverted in fix round 2 (a misreading: the 0.0s was `jobs wait`'s) |
| S3 | cli_smoke: the staged plan's `--detach` check holds the server's two job slots first, so the last stage always waits | done |
| S4 | the photo set: "the one heat-map crop" is in fact whole source photos (20 crops each) | done in fix round 2 |

Suites: library ctest 7/7 (mnist skipped); server unit 178, integration 529 (conformance 50 passed,
1 skipped), accounts 111 checks, 0 failed; CLI ctest 12/12; cli_smoke with a laptop server 1313 checks, 0 failures.
scripts/linux-check.sh (first run in 2.2): 6 steps FAILED, all three causes older than this round: test_join
csv_column reads its text with strlen (ASan; the text has no NUL, the API gives len), integration.c `label[16]`
(gcc -O1 format-truncation), tslayers/image_models' l1 gradcheck fails in about 1 run in 20 under load. Not pushed;
patches for the first two in reports/fix-round-2026-12-20/.

## Fix round 2 (2026-12-20, laptop)

Commits on `2.2.0-dev`: neuromz 80a40fe (and this file's commit), neuromz-server fc7954b, neuromz-cli a41109b
(neuromz-protocol unchanged at 23173d7). Report: reports/fix-round-2-2026-12-20.md (outside the repositories).

| item | what | status |
|---|---|---|
| 1 | test_join `csv_column` compares the length given (no `strcmp` on text without a NUL) | done |
| 2 | server tests/integration.c `label[24]` (gcc `-O1` `-Wformat-truncation`) | done |
| 3 | tslayers/image_models' l1 gradcheck: cause the clock seed of the test's models (a new model every run) and l1's kink when an output is within ±eps of its target (the step flips one residual's sign); `--seed 1` and targets kept 0.05 from the outputs; 100 of 100 runs pass under parallel load | done |
| 4 | `jobs wait` on a finished job: 2.2.0-dev already prints its duration (the 0.0s was the 2.1 CLI); S2's `jobs show` change and its smoke checks reverted; a smoke check that `jobs wait` prints the list's "done in" | done |
| 5 | photos: the crops of three map/diagram photos (60, train) and five chart crops (val) removed, CSVs 4940/495/500, sources.csv 297; denoise README notes it; den-cpu not retrained | done |
| 6 | `jobs cancel A B ...` cancels each job given, reports each, "N of M job(s) cancelled", exit 0 only when all were; `--json` `jobs`, `cancelled`, each job under its id; smoke checks locally and with a server | done |

Suites (scripts/linux-check.sh, gcc 12 and clang 14, plain and ASan/UBSan): everything passed. Per build:
protocol ctest 4/4 (6157 checks, fuzz 2M in clang-san), library ctest 8/8 (261 tests, 114914 checks; OpenMP
114930), server ctest 5/5 (unit 178, integration 529, accounts 111 checks), conformance 50 passed, 1 skipped,
CLI ctest 12/12, cli_smoke with the server just built 1327 checks (1322 in the sanitizer builds), 0 failures.

## Release preparation 2.2.0 (2026-12-20, laptop + CI; no tag)

Commits on `2.2.0-dev`: library 80a7fe8, a7e1d9f; protocol 21bbb19, d1d51d3, 978538f; server 309d7ce, 476b508; CLI 0ef8a19,
1287ad6, 90482f6 (the later ones fix what CI found, and move the pins). Pre-release (squashed as in 2.1.0, then CI
fixes on top): library 22c0a35, 620d273; protocol 7c1b3a5, 2e95f49; server ef65721, deefe6a; CLI cf81582, 109af88, 9e72ccb. Report: reports/release-prep-2.2.0.md (outside the
repositories).

| item | what | status |
|---|---|---|
| 1 | gradcheck: an entry whose ±ε step turns an `l1` head's residual (y − t) to the other sign counts at the kink (`kinks`, the CLI's "skipped N check(s) at kinks (a relu, a max-pool or an l1 residual switching within +-e)"), not as a failure; other losses unchanged | done; lib loss/gradcheck_l1_kink (fails on the old check) |
| 2 | `jobs cancel A B` on the same model: a job already cancelled (by A's cascade) is reported "Job B has already cancelled" and counts as cancelled; exit non-zero only if a job given is still queued or running afterwards (or not found) | done; smoke (remote) |
| 3 | `jobs retry` and `batch show|cancel` take several ids like `jobs cancel`: each reported, "N of M job(s) retried", "N of M batch(es) shown|cancelled", non-zero if any failed; `--json` counts; local mode refuses as before | done; smoke local and remote |
| 4 | several training files draw apart: each part of `nmz_net_train_parts` has its own stream of training draws (`--noise`, a diffusion model's t and noise), part k at k·2^40 past the seed's draws; part 0 (a run of one file) unchanged; evaluation unchanged; covers the CLI and the server | done; lib diffusion/parts_draw_apart |
| 5 | server `[limits] max_generate_count` (default 64, 1..10000): `models.generate` with a larger `count` (text or images) refused at once, `invalid_argument` "count N is more than this server allows (max_generate_count 64): use a smaller --count"; server.conf.example, SERVER.md, PROTOCOL.md; generate as a job is for 2.3 | done; srv integration (65 texts, 65 images) |
| 6 | two packages per system, both with neuromz and neuromz-server: `neuromz-2.2.0-linux-x64.tar.gz` / `-windows-x64.zip` (CPU) and `...-cuda.tar.gz` / `...-cuda.zip` (module, cuBLAS, NVIDIA EULA); package-linux.sh stages both from one build; check-linux-package.sh and test-package.sh per package (NMZ_PKG_NO_CUDA=1 for the CPU one); packages.yml tests image x package; package-windows.sh makes both zips, test-package-windows.sh tells them by name | done (Windows: prepared, to run in the Windows round) |
| 7 | NVIDIA's driver library present (libcuda.so.1 on LD_LIBRARY_PATH or the usual folders; nvcuda.dll in the system folder or PATH; only the file is looked at) and no CUDA module: "cuda"'s reason and "auto"'s note `NVIDIA driver found, but this package is CPU-only: download neuromz-VERSION-PLATFORM-cuda.(tar.gz|zip) to use the GPU` | done; lib cuda_fallback_cpu_package (a fake empty driver library), test_backend; test-package.sh (CPU package) |
| 8 | versions 2.2.0, protocol 1.2.0, handshake 1.2 (`NMZP_PROTOCOL`, vectors rewritten); pins moved to the final commits | done |
| 9 | README and INSTALL guides: the two packages in two lines; final 2.2.0 CHANGELOG sections (Release notes, Every change) in the four repos; dist/RELEASE-NOTES-2.2.0.md (draft, not published) in neuromz-cli | done |

Tests on the laptop (2026-12-20/21): `linux-check` in full passed (gcc and clang, plain and sanitizers: protocol
4/4 with 2M fuzz runs, library 9/9 and 9/9 with OpenMP, server 5/5, conformance, CLI 12/12 with cli_smoke's remote
section against a laptop server). The CPU package `neuromz-2.2.0-linux-x64.tar.gz` built locally passed
check-linux-package.sh and test-package.sh (31/31) in ubuntu:22.04 and debian:bookworm without network, including
its note on a machine with NVIDIA's driver (a fake empty libcuda.so.1). CI: every workflow passed on the pre-release heads (library 10 jobs, protocol 7, server 7, CLI CI 8 including
Windows and macOS, Packages: the build and both packages in clean ubuntu:22.04 and debian:12 containers):
`neuromz-2.2.0-linux-x64.tar.gz` 2,926,281 bytes, `neuromz-2.2.0-linux-x64-cuda.tar.gz` 448,937,386 bytes. The first
rounds found, all from earlier 2.2 rounds and fixed: MSVC C4701 (warnings are errors) in the library's test_gpu.c
and the CLI's diffusion options, a nested `?:` in cli_smoke.sh's awk that BSD awk (macOS) refuses, and the Windows
Ctrl-C test's importance run ending (4 s on the runner) before its Ctrl-C. The server's resume test failed once on
Windows (the job ran without resuming) and passed on the rerun; the check now says where the checkpoint was at the
kill, so a repeat would tell why.

Generate as a job (asynchronous, beyond max_generate_count) is for 2.3.

## Decisions I took

- A2: the server's `jobs.train` gains `output_model` (copied at submission, the job trains the copy; `conflict`
  if the name exists); the old `as` stays the version label. The CLI's `--as NAME` sends it; the old `--as LABEL`
  is now `--label LABEL` (with `--stages`, `LABEL,LABEL,...` as before). A stored model is never moved out of the
  store by `save=client` (client retention could delete it in the middle of a plan); `save` places new models only.
- A2: `--as` with `--stages`: stage 1 trains the copy, later stages train it (it is the current model by then).
- A3: not reproducible with this code; kept as a test, and B9's summary names the validation file for every stage.
- A4: cause: a server worker thread kept its CUDA state (buffers grown to its largest run) for ever, and that
  state counted as busy, so trimming could not give it back. Fix: the state is released after every job and
  request, and torn down at once after a failed or cancelled GPU job (`nmz_backend_thread_release`, backend ABI 13).
- B6: jobs get `model_gone` when their model is deleted or replaced (`new --overwrite`); a rename moves them with
  the model; uploads with overwrite keep them (a new version of the same model).
- B7: one mechanism everywhere: the library's `on_step` stops a generation at its next step; the server sets it
  from the request's ABORT; the protocol client sends ABORT for the request it waits for when a flag (set by the
  CLI's Ctrl-C handler) turns on; a second Ctrl-C ends the program as before. An aborted or failing stream now
  ends with its ERROR (the client used to wait for a last frame that never came).
- B8: the note is said by the library's `nmz_gen_window` (prime tokens + length > window), locally before the
  text, remotely from the answer's or the stream head's `"window"`. Speed: unchanged (see Notes).
- B11: default every 30 minutes (server setting `jobs.checkpoint_minutes`, request `checkpoint_minutes`, CLI
  `--checkpoint-every 30m|2h|N` epochs, `0m` none); locally `MODEL.checkpoint.nmz` beside the model's file (else
  `neuromz-checkpoint.nmz` in the current folder), written to `.tmp` and then put in place.
- B12: cause: data sets kept resident on the device were uploaded after the pre-check, using memory the check had
  counted for the run; now kept resident only when the run's need still fits.
- T1: the option is `--accumulate N` (as asked): it reads with `--batch N` ("batch 32 x 4 = 128 an update"),
  and `nmz_train_opts.accumulate`. Steps (`nmz_net_step`) still count backward passes; the schedules count
  updates. CUDA graphs are off while accumulating (a graph's step updates the weights every step).
- T2: each stage gets its share of the plan's updates by the bytes of its data (`schedule_from`, `schedule_span`);
  `--warmup P%` and `--min-lr` are of the plan. Plain training is unchanged (share 0..1).
- T3: the server makes the whole plan in one request (`train-plans`): the CLI sends `split` for one file or a
  folder (unless `--no-split` or `--limit`), and `stages` for `--stages`; the old client-side loop stays for older
  servers. Limits `[jobs] split_mb` (10) and `split_rows` (10000), the sizes known to work; parts are stored as
  datasets `NAME.p01` ... and reused when the same bytes are split again. A plan in a `--queue-batch B` goes into
  B, else into a batch of its own; a plan that cannot be queued whole is cancelled (and its own batch deleted).
- T4: N goes on from the highest `MODEL@stageN` stored or queued; `--label` alone names only the last stage.
- T5: a resumed job keeps its id (attempt + 1) and goes on from its own `MODEL@checkpoint` (a whole epoch: the next
  epoch; else that epoch at its batch); `jobs.retry` still starts from the beginning. Found while testing: after a
  restart the jobs were restored newest first, so the plan's next stage took the model before the interrupted one
  (which was left for `jobs.retry`, and the next stage ran on older weights); started jobs now take their models
  back first.
- T6: seed 1 every time (the texts differ only by what the model learned), default 200 characters, at most 4000;
  plain training: after each epoch, a plan's stage: at its end; the last 10 kept with the job.
- T7: `test --batch N` sets the rows of a pass; without it the model's training batch is used as before
  (round 4, P2: halved until a pass fits).
- P1: the layer is composed of what exists: a `patches` layer (no weights: the squares as rows, by the backends'
  im2col and transpose, and col2im back), then the dense layer a series' `proj` is, learned positions and the
  blocks. No new backend op: the CUDA backend has these three, so the ABI stays 13. `patch` is the first layer;
  conv and pool layers are not mixed with it. Without `D:mean` or `D:last` the mean over the squares comes
  before the output (the usual choice for images, ViT's alternative to a class token); with one written, dense
  layers may follow it, as in series. It takes series' options (`pos=learned|sin|none`, an activation, an
  init). Image defaults (Adam, lr 0.001, zscore). An image that is not a multiple of k is refused naming both:
  "'64:patch:k=16': the image is 32x30, not a multiple of k=16".
- P2: the library's evaluation without a batch takes its usual pass size (64 sequences or 256 rows, the fast CPU
  kernels' no more than the training batch) and halves it until the memory plan of one forward pass fits the
  memory there is (the device's, or the host's: available memory, or the library's cap); the result is the same
  to rounding. `nmz_net_fitting_rows` gives that number; the server's confusion matrix uses it too (its passes
  of 256 rows failed silently under a cap). `--batch N` is kept as written, and refused when it does not fit.
- B8: per-thread work thresholds raised (`FAST_SKINNY_PAR` 2^18 -> 2^20 flops, attention 2^15 -> 2^18).
- D1: below 10 s a duration keeps one decimal (`3.2s`), so a short command does not say `0s`; seconds are
  rounded before the range is chosen (99.6 s is `1m 40s`). Server uptime (`show server`) uses it too.
- D2: the server gives a waiting job `after` (the earlier job on its model, by id); `status` and `jobs` print
  `after jN`, other waits `waiting` (`jobs show` gives the server's text), a paused job `paused`. `status`
  columns: stage (`k/n` of its plan, else a count of the model's training jobs), job, type, version, dataset,
  state, progress. `jobs show` keeps "stage k of n of its plan".
- D3: an argument that is not `jN` is a model. The plan is the batch of the model's oldest unfinished staged
  job (else its waiting jobs in turn; else its newest plan, ended: its stages' lines). The plan's time left is
  the stage's plus the stages after it at the mean time of the stages done (before one is done: the current
  stage's projected time). On a plan's line the times come before the losses, so an 80-column terminal cuts
  the losses (each stage's line has them).
- D4: the percentage is the run's part done (epochs before + the current epoch's mini-batches); it and the
  epoch only rise. The time left shows once 2% is done and 0.5 s passed.
- D5: `jobs` columns: job, type, state, progress, model, dataset, created (MM-DD HH:MM); the batch, tags,
  error and wait reason moved to `jobs show`.
- D6: replaced by round 5.
- R3: several bce outputs: accuracy stays the mean of the outputs' accuracies (p >= 0.5), now said so, with each
  output's on the training and validation sets after training, and in `test`; the summary's validation numbers
  are the kept epoch's, as the history's. A server's `models.test` gives no confusion matrix for such models.
- R5: importance runs a group at a time, all its repeats each (the same seeds: the same numbers as before); a
  stop keeps whole groups only. `jobs output ID` of an importance job prints its ranking (`--out` refused).
- R7: `jobs prune [--older-than AGE] [--model M] [--tag T] [--state S] [--all-projects] [--dry-run]`; only
  succeeded, failed and cancelled jobs the user may delete; interrupted jobs and jobs being followed stay; a
  batch is deleted only when this prune empties it.
- R8: every file is matched by name to the model's classes (`nmz_dataset_match_classes`); training files give a
  model with fewer class names than outputs (a new one) its next classes in file order; a full model refuses a
  new label (no clean way to add an output). The library refuses data in another class order, so a caller that
  skips the match fails loudly. New capabilities: `jobs-prune`, `importance-groups`, `output-accuracy`,
  `class-match`.
- D7: the seed is 1..999999999 from the library's random seed, sent to a server too; `--verbose` prints it
  (`(seed N)`, remotely in "generated on ..."), `--json` has `seed`. `chat` is unchanged.
- D8: `models.copy` (capability `model-copy`) copies the file whole (with its optimizer state), none of the
  source's versions; `--overwrite` replaces a model of the new name. Locally SRC and DST are files.
- Versions stay 2.1.0 / 1.1.0 until the release (as in 2.1); the CHANGELOGs have an Unreleased section.
- G1: the new blocks go after the last block (before the output's LayerNorm): the trained blocks below see
  exactly what they saw, the new ones work where the output reads, and every parameter below keeps its number.
  Each is made as the last block is (heads, head size, ffn width, activation, dropout). Exact identity: the
  attention's W_o and b_o and the ffn's W2 and b2 are zero (W_q/k/v, W1, b1, the LayerNorms as a new block's),
  so a grown model's outputs are bit-identical on the CPU (not only to rounding). The new weights are drawn from
  the model's own generator (stored in its file): growing the same file twice gives the same model. Adam has one
  step counter per model: the new weights' moments start at zero under the model's counter, so their first few
  updates are not bias-corrected as a new model's first steps are (about 3x larger for the first steps, then
  the same). `--add` is 1..1000. Locally `models grow [FILE]` works on the file (default `-m`): in place, or
  `--as NEW` (refused when NEW exists; no `--overwrite`, as the server refuses a taken name); a session model
  with unsaved changes is refused. On a server it is a new version and is refused while a training job of the
  model is queued or running (as `reinit`); `--as` reads the source without holding it. Imported Llama-style
  models (rmsnorm, rotary attention and gated ffn layers in residuals) have no blocks of this kind and are
  refused; GPT-2 imports use the block and grow. Capability `model-grow`, `models.grow` (protocol 1.2.0).
- G2: one check, `cli_data_check`, where the options are used (the local loader, `show sample`, and
  `selection_caps` for every remote command); the old `--val-window-rows ... give --window N too` is now the
  same message as the others.

- A1 (round 7a), the prefix length: a property of the model, not of a row. A layer flagged `NMZ_LAYER_PREFIX`
  (today `patch`) makes the prefix; `net->prefix` is the positions of the last such layer (set when the net is
  built, also after loading) and every pass gets it as `nmz_ctx.prefix`. So training, test, generation and
  every block agree, and a future image+text join layer sets it the same way. In a text or series model the
  prefix is 0 (`prefix` = causal); in an image model every position is in it (`prefix` = full). Not chosen: a
  per-row prefix from `input,output` rows (it would differ between training and generation).
- A1: one rule in every kernel: query t sees keys 0 .. max(Tp + t, Tf - 1), Tf the new last field of
  `nmz_attn_dims` (causal 0, full Tk, prefix min(prefix, Tk)); backend ABI 14. With the cache: a full block in
  a carried pass and a prefix block whose prefix is not whole in its first pass are refused by the layer;
  `nmz_net_generate_check` refuses a model with full blocks before anything runs (generate, chat, `train
  --sample` on both sides). Prefix blocks with a whole prefix in the first pass stay exact with the cache.
- A1: the mode is an optional trailing u32 of the attention and block configs, written only when not causal:
  causal files are byte-identical and older readers read them; a mode makes an older reader refuse the config
  (its length). No capability: a server without the option refuses `attn=` as an unknown option, by name.
- A1: shown as `block 64 attn=full (...)` (describe), `block 64 attn=full` (the text line), an `attention`
  line under each block in `--explain` ([default] / [yours] and why); the attention trace event has a 4th
  scalar `prefix` (Tf); `show attention` and `trace --text` show the keys each position saw (the masked
  part only where it is masked). `models grow` copies the last block's mode. The existing tests' attention
  initializers got an explicit Tf 0 (-Wmissing-field-initializers).

- J1 (round 7b): `join` is one layer holding its branches' layers (2-8 branches); the grammar allows exactly an
  image branch then a text branch, which is what the data and generation read. A row is the image's C·H·W
  values (0..1) then the text's ids; the output `[P + T, D]`; the prefix is P (the positions before the text),
  set as `patch` sets it. A join model refuses `--normalize` (other than none) and `--carry`. Its output is tied
  to the text branch's embedding. The automatic output length is the text length - 1 (`[auto]`).
- J2: an image of another size is refused with the row and the file (no resizing: it would hide data
  mistakes); channels are converted (grey to RGB repeated, RGB to grey by luminance 0.299/0.587/0.114, alpha
  dropped). PNG only (every colour type and bit depth, palettes, Adam7, CRCs checked). The text starts and ends
  with a text's end (`\n` for characters, the tokenizer's first special token for BPE): the model learns to
  write the end, `generate --image` stops there (not printed), the loss counts the text and its end.
- J2 on a server: images are kept per project by SHA-256 (`.images/HEX.png`, checked against the hash and the
  PNG signature); the CLI hashes each image, asks `images.missing`, uploads the missing ones (<= 1000 hashes and
  32 MiB a call), then the CSV with the image column rewritten to `sha256:HEX` (named after the original file).
  The server reads only `sha256:` values (no paths). Images stay when a dataset is deleted (shared by content).
- K2 (round 7c): `--resize` fits the image into the model's size with its aspect ratio kept (no stretching, no
  cropping: nothing of the picture is lost or distorted), centred, the rest the mean of the image's edge pixels
  (a photo's or drawing's background, as a rule, rather than black). The scaling is a separable triangle
  (bilinear) filter whose width grows with the reduction, so every source pixel counts when shrinking (no
  aliasing) and enlarging is bilinear. An image of the model's size is used as it is. It is opt-in: without
  `--resize` another size is still refused (J2). PNG only; images up to 64 million pixels with `--resize`.
  `trace --image` has no `--resize` (not in the round's items). On a server `resize` is part of capability
  `image-text` (2.2.0 is unreleased); a model without an image refuses it, here and there.
- K3 (round 7c): in double quotes only `\"` (and `\\` kept as a pair, so `"a\\"` ends at its quote) are
  special; the other backslashes stay for the commands' own escapes (`\n`, `\\` in texts) and Windows paths.
  Single quotes keep everything up to the next `'` (as sh). Outside quotes `\"`, `\'`, `\#`, `\ ` give the
  character; `#` outside quotes starts a comment. A `!` line still goes to the system's shell as typed.
- J3: after an image the text ends at the model's text length at the latest (it never trained past it); a
  prime that fills it is refused. So no window slide and no window note for these models.
- trace of a join model: the every-value view (the attention and sequence views read ids from the input's
  first position); remotely the targets go one-hot (the image's positions have none).
- predict on a join model: refused as on every text model (it points to generate).
- Round 7d: `generate --out FILE` keeps its meaning for text models (the texts written to FILE); it is required for
  an image-output model, which writes a PNG there. "--loss on a non-image model is an error" read as: `--loss l1`
  on a non-image model is an error (the other losses stay as they were).
- Round 7d: the presets (mnist-cnn, cifar10-cnn) keep their sizes and parameter counts with `:pad=0`; old forms
  `conv:F:K` convert with `:pad=0` for the same reason. The golden probe's first conv model too (its sums compare
  with older builds); TRACE.md's worked example likewise.
- Round 7d: the validation noise draws from `seed ^ "val"` (its own stream, so validation rows are not the
  training rows' noise); `train` defaults to seed 1 (as a run's seed), `test` to 0. On a server the same seeds
  give the same draws (smoke compares the numbers).
- Round 7d: an image-output model uses normalization none (pixels 0..1 in and out) and refuses `--normalize`; a
  noisy dataset is never resident on the device (fresh noise each batch is made on the host).
- Round 7d: a grey PNG read back matches within 1e-6 (the loader's luminance 0.299+0.587+0.114 of R = G = B is not
  exactly 1 in float), existing behaviour.
- Round 7e: the timestep's sinusoidal embedding (256 values, DiT's frequency count; cos then sin, f_i = 10000^(-i/128))
  is made on the host when a row is read and is the join's third branch, a dense layer to the width: no device op
  is needed (the backends have no sine). The noise is drawn in the data's read too, so a diffusion dataset is never
  resident on the device.
- Round 7e: the image's mse is a loss of its own (`NMZ_LOSS_IMAGE_MSE`: the mean of (y-t)^2 over every value, as
  l1 is the mean |y-t|); `--loss mse` on an image output means it (the plain mse is ½ the sum per row).
- Round 7e: the text is always padded to the model's text length with its end (the empty text of guidance: all
  ends), so every row has the same positions; the image's values are mapped to [-1, 1] for the noise (2·x0 − 1)
  and generate maps back.
- Round 7e: DDIM uses the "leading" steps ⌊i·T/S⌋, clips the estimated x0 to [-1, 1] and keeps the predicted
  noise; image i of `--count N` starts from the noise of (seed, i), so it is the same for every N. A generate
  without `--seed` draws one (as text generation; the line printed names it).
- Round 7e: evaluation (validation and test) draws each row's step and noise from the data's seed and the row's
  index, so the numbers repeat; training draws from the run's stream (seed, batch row), shuffled rows included.
- Round 7e: a model that writes an image after a join is only a diffusion model (`new` without `--diffusion`
  refuses it: there is no data format for another kind); the text may come before the image only in such a model.
- Round 7e: on a server the generated images come back as `images`, an array of PNGs (`kind` `images`), and the
  text is `prime` as for text models; a diffusion model's training needs no `noise` (the store's check skips it).
- Round 7e: a diffusion CSV's columns are `text` and `image` (`--inputs`/`--targets` refused for it).
- Round 7e: a diffusion model's layers after the join must see every position (the timestep is the last one): a
  causal or prefix block, or a recurrent layer, is refused at `new` ("write D:attn=full"); trace, step and
  gradcheck are refused for such a model (its rows are made as it trains). Found by a review of the diff.
- Round 7e: `nmz_net_diffuse` runs 16 images at a time (32 rows with guidance), so `--count 1024` needs the
  memory of a few rows; the images are the same as in one pass (the test compares 18 images with 2).
- Round 7e: `unpatch` refuses an image of more than 2^28 values (a bound for C·k·k and the squares, as a corrupt
  file could give).
- Round 7e: `help new` lists `join` and `diffusion` among the types (the hint after an unknown type did not list
  `join`).
- Round 7e: the shapes-gen model writes its six blocks out (`256:attn=full` six times; there is no repeat syntax);
  `help new diffusion` shows two, so that its example fits one line (help_pages runs each example as written).
- Round 7e: `help train` does not repeat that a diffusion model draws its own noise (`help new diffusion` says
  it): the page stays within its 3,500 bytes.
- Release 4: part k's stream is k·2^40 past the seed's draws, so part 0 (a run of one file) is unchanged.
- Release 5: `max_generate_count` 64 (1..10000), `invalid_argument`, texts and images alike; not in `server.info`'s
  limits (a protocol addition beyond the item: for 2.3, with generate as a job).
- Release 6: the CPU package's notices are the full notices without the NVIDIA row (one source); the Windows test
  tells the packages by the zip's name.
- Release 7: "NVIDIA driver found" (only the driver library's file is looked for, nothing loaded), ASCII ": ";
  without the driver the old reason stays, naming "the NeuroMZ CUDA package".
- Release 8/9: the date 2026-12-20 in the CHANGELOGs and READMEs (change it at tagging if the day differs); the
  release notes' `<commit>`, `<size>` and `<sha256>` stay placeholders (the packages are built again at tagging);
  the pre-release commits as in 2.1.0 (squashed; the protocol's CI pins the server's pre-release head).

## GPU checks (Windows round, 2026-12-21: GTX 1660 Ti, CUDA 13.5, the -cuda zip's programs; report windows-2.2.0.md)

- P1: patch + attn=full classifier trained on the GPU = CPU (test loss 0.080304, rel 8.0e-10); probe patch+attn causal/full/prefix rel <= 3.14e-7, gradcheck on cuda 0 failures. Pass.
- P2: `test` without `--batch` under a 200 MiB GPU cap picks passes that fit (4.983020758 vs uncapped 4.983020763); `--batch 4000` refused. Pass.
- R3: bce val accuracy per output from GPU runs = CPU (0.8800 0.8425 0.8950), locally and on a server. Pass.
- R5: importance on the GPU = CPU (16 deltas rel <= 2.2e-7); a server job lists groups while running, a cancel keeps them (= the full run's). Pass.
- A4: after a failed (NaN) and a cancelled GPU job the server's GPU memory is back (736 -> 723 / 734 MiB, jobs hold 0.0 MiB) without a restart. Pass.
- B12: 640x12 batch 3 (2789 MiB) and 384x8 batch 1 (609 MiB) run on the 6 GB GPU; batch 64/128 refused up front. Pass.
- B10: a cuda job's progress phases: training -> evaluating -> validating -> training -> evaluating -> saving. Pass.
- B11: local `--checkpoint-every 1m` saves the trained net mid-epoch on the GPU; server checkpoint_minutes=1 mid-epoch. Pass.
- T1: `--accumulate 2` on the GPU = CPU (rel 0), memory of one batch 8 (18.0 MiB; batch 16 22.0). Pass.
- T5: a GPU job killed mid-epoch resumed at its checkpoint (e2 b216; checkpoint byte-identical to an uninterrupted job's; 251 of 467 batches run; same final lr); loss within 2% (new batch order, as documented). Pass.
- T6: `--sample` on the GPU = CPU's samples. Pass.  T7: `test --batch 8` of a 4-block text model on the GPU = one pass (rel 1e-9). Pass.
- G1: grow a GPU-trained model, train on the GPU: outputs unchanged by grow, trained = CPU (rel 6.4e-8). Pass.
- A1: test_gpu attention mask cases (382 checks) and probe attn full/prefix pass. Pass.  J1: join trained/tested/generated on the GPU = CPU. Pass.
- Round 7d: res(conv) pad=same, l1, --noise on the GPU = CPU (rel 0), PNGs identical locally and on a server; probe gradchecks pass. Pass.
- Round 7e: test_gpu gpu/diffusion (unpatch/mse rel 5.1e-8, DDIM max diff 3.0e-4); diffusion train/test/generate on cuda = CPU (rel <= 6.6e-9, PNGs identical), on a server too. Pass.
- Release preparation: the CPU zip names the -cuda zip on a machine with the driver; the -cuda zip on the GPU: clean tests 42/42 and 57/57; test-package-windows.sh 9/9 and 5/5 (with P1). Pass.

## Found in the Windows round (2026-12-21)

| id | what | state |
|---|---|---|
| W1 | dist/test-package-windows.sh reads the version from plain `--version` (`neuromz 2.2.0`): empty, the CPU zip's device check fails | fixed: the Windows round's P1, applied in the release round |
| W2 | tests/package_checks_test.sh: a CPU build on a machine with NVIDIA's driver prints the CPU-package note, not "no usable GPU" | fixed: the Windows round's P2, applied in the release round; on Linux the check names `linux-x64-cuda.tar.gz` (`nmz_cpu_package FILE VER [PKG]`) |
| W3 | CMakeLists.txt: duration_test links `m` under clang-cl (compiler id Clang): `m.lib` not found | fixed: the Windows round's P3, applied in the release round |

## Released (2026-12-21)

NeuroMZ 2.2.0 and protocol 1.2.0, released together on 2026-12-21. Each tag (annotated, "NeuroMZ 2.2.0", protocol
"NeuroMZ protocol 1.2.0") is the `pre-release` head, and `master` was fast-forwarded to it:

| repository | tag | commit | release |
|---|---|---|---|
| neuromz | v2.2.0 | `82a8c95a0dc61787a6b43b0261bc4d7d58da223c` | https://github.com/mzprog/neuromz/releases/tag/v2.2.0 |
| neuromz-cli | v2.2.0 | `e2a7cf47a6cbb612dc45f6be0898cd8c0926ee58` | https://github.com/mzprog/neuromz-cli/releases/tag/v2.2.0 |
| neuromz-server | v2.2.0 | `75b08c80b6f3c81f1e818844569ee90d8d0d704e` | https://github.com/mzprog/neuromz-server/releases/tag/v2.2.0 |
| neuromz-protocol | v1.2.0 | `0af1529c442f5a6a4eec07645a9128bdbee5a997` | https://github.com/mzprog/neuromz-protocol/releases/tag/v1.2.0 |

The packages and `SHA256SUMS` are attached to the neuromz-cli release (the Linux packages from the tag's Packages
run 50847533221, the Windows zips from the Windows round), each checked after download:

| file | size | SHA-256 |
|---|---|---|
| `neuromz-2.2.0-windows-x64.zip` | 2,377,248 bytes (2.3 MiB) | `747030c191a7c30f4b771e960e0f795edc13c12179d70739e676f6a22a522bdf` |
| `neuromz-2.2.0-windows-x64-cuda.zip` | 431,547,031 bytes (411.6 MiB) | `5015274f6d15e5c222a5eb333e7447cbbffd694cceea5b37c796a0c93d719d93` |
| `neuromz-2.2.0-linux-x64.tar.gz` | 2,926,273 bytes (2.8 MiB) | `6f1df90e6e6c25444a5a0b02406b3abf339d640d62c343212c3ca819f0dbe5d8` |
| `neuromz-2.2.0-linux-x64-cuda.tar.gz` | 448,937,511 bytes (428.1 MiB) | `0512e93531804fdda8e840277d9d317e0ef6b3e367e95bb88f116efecc5e853d` |

Release round fixes (scripts and tests only), on `2.2.0-dev` and in the tags: the Windows round's P1-P3 (W1-W3
above), and the server's plans test reads a waiting stage's `after` without depending on timing (a stage whose
turn has come may be queued with nothing ahead while the worker before it hands the model over). Report:
reports/release-2.2.0.md (outside the repositories).

## Notes

- P1 e2e, laptop CPU, a generated set of 1x16x16 images, four classes (a bright pattern in one quadrant), 800 to
  train, 200 to test: `new 1x16x16 32:patch:k=4 32 32 4:softmax --seed 7` (16 squares of 4x4; 26,596
  parameters). Test loss before training (normalization fitted, weights as created) 2.08831 (18.5%); after
  `train img16.csv --epochs 15` (converged after 4 epochs, train loss 0.0307) 0.0524313 (99.0%). Saved, loaded,
  `predict --sample 7` top-left (99.7%). Through a local test server: the same numbers, and the model saved
  back here predicts the same.
- P2 e2e: `new text 512 256:embed 256 256 256 256 29:out` (3.3M parameters) on 40 KB of text (79 sequences).
  Locally: the old pass (32 sequences) peaks at 1.9 GB, `--batch 8` 487 MB, the same loss 4.01525. On a test
  server with `compute.max_ram_mb = 800`: `test --batch 32` refused (out_of_memory), `test` without `--batch`
  loss 4.01525, as `--batch 8`.
- Found in round 4: a CSV's class labels were numbered in the order they first appear in that file; fixed in
  round 5 (R8).
- Found in round 5: window options without `--window` were ignored without a word, in every command; fixed in
  round 6 (G2).
- G1 e2e, laptop CPU, 100 KB of ASCII text (the CLI's USING-NEUROMZ.md and the library's DESIGN.md):
  `new text 128 64:embed 64 64 96:out --vocab ascii --seed 7` (114,528 parameters), `train --epochs 4`
  (epoch losses 3.4012 3.2057 3.1249 3.0937). Before and after `models grow --add 2` (214,496 parameters,
  `block 64 x4`): `test` loss 3.09115 both, `generate --seed 5 --length 80 "The model "` the same text. Training
  the grown model 3 epochs: 2.9834 2.9025 2.8760 (on from 3.09); the same 4-block shape from new weights:
  3.4011 3.2359 3.1899. Through a local test server: the same numbers (version 3 after growing; `--as g1b`
  264,480 parameters, `block 64 x5`, g1 left at v3).

- B8 follow-up (round 2), the user's size: `new text 1024 512:embed 512 x12 96:out --vocab ascii --no-items`
  (38.4M parameters), 4-thread laptop CPU (MetaTrader under wine uses ~70% of a core all the time). No stall past
  the context: the window slide costs one 512-token pass (3-6 s) every 512 characters. The slowness was OpenMP
  oversubscription: each 1-token step runs many small parallel regions on all 4 threads, and with other busy
  programs every barrier waits for a descheduled thread. Before: 1,201 characters (900 prime + 300, crossing
  1024) 16.2 s unloaded, 170.4 s beside 4 busy loops (46-60 s per 100 characters); after: 9.5 s and 31.3 s
  (3.3-10 s per 100). `--length 3000` after the fix: 3,005 characters in 71.8 s, 9.0-13.9 s per 500 before and
  after 1024 (a 3.0 s gap at the slide).
- T7 memory, the same model, local test on 8 KB of text (9 sequences): `--batch 1` 1.0 GiB peak, `--batch 4`
  3.6 GiB (about 0.87 GiB a sequence, the same loss); without `--batch` (the model's batch 32) the test of 40 KB
  was killed for memory (about 28 GiB needed: the user's 31.7 GiB).

- B8 speed, measured on the laptop CPU: a 12-layer 128-wide character model with a 1024 window generated 2600
  characters with the per-100 cost flat across the window (~0.2-0.35 s per 100 before and after 1024); a BPE
  model and the server's stream behave the same. The KV cache is kept between steps; past the window the newest
  half is re-encoded once per half-window (one batched pass), so the cost per character does not grow. Nothing
  faster is possible without another position scheme; only the note was added.
- e2e (local test server, random port, own config and data): a server-stored model, `--profile` with
  `save = client`, `train s1 s2 s3 --stages --epochs 3 --val-file val.csv`: versions v1 -> v4 (one per stage),
  `models list` without any `m2.jN`, and the stage versions' steps 39, 78, 117 (each stage from the one before).

- A1 e2e (round 7a), laptop CPU. The round-4 set was not kept; a new one was made the same way (1x16x16, a
  bright 4x4 cross in one quadrant at a random place in it, noise 0..60 elsewhere; 800 to train, 200 to test,
  other seeds). This set is harder (train 97-99.6%, test 77-89.5%: 800 images overfit). `new 1x16x16
  32:patch:k=4 32 32 4:softmax` against `... 32:attn=full 32:attn=full ...`, `train --epochs 15`, seeds 7-11:
  causal test loss 0.7486 0.2840 0.3864 0.8019 0.3883 (mean 0.522), accuracy 78.0 89.5 83.0 77.0 87.0% (mean
  82.9%); full 0.4075 0.5963 0.5954 0.3229 0.5861 (mean 0.502), 85.0 82.5 82.0 88.0 82.5% (mean 84.0%). The same
  within the seeds' spread (the mean over the squares lets causal blocks reach every square too); full is
  steadier (82-88% against 77-89.5%). Through a local test server (seed 7): the same numbers (causal 0.748579
  78.0%, full 0.407524 85.0%), the saved models the same here, `predict` the same, an uploaded full model the
  same test loss.

- J4 (round 7b): research/multimodal/shapes/make_shapes.py (Pillow): circle, square, triangle; red, green, blue,
  yellow; small, large; on the left, in the middle, on the right (72 captions, longest 37 characters); each image
  drawn on its own at 4x and reduced (shade, size, place and background jittered). 32x32 RGB; train 20,000, val
  1,000, test 1,000 (seed 1), in ~/ai/neuromz-vision/shapes (88 MB).
- J5 e2e (round 7b), laptop CPU (MetaTrader busy beside it): `new "join( image 3x32x32 64:patch:k=4 + text 40
  64:embed )" 64:attn=prefix 64:attn=prefix 96:out --seed 7` (116,128 parameters, 64 squares + 40 text positions).
  Test loss before training 4.92182 (0.6%); `train train.csv --limit 8000 --val-file val.csv --epochs 12`: 18 min
  25 s, kept epoch 10, val 0.000845 (100.0% next character); test loss 0.00108 (100.0%); generate --image on the
  first 100 test images: 98 captions exactly right. Through a local test server: the same model from new weights
  had the same loss before (4.9227 on 300 val rows, as here); train on 2,000 rows (2,000 images uploaded, a second
  run 0) with --val-file (300 rows), 6 epochs, 2 min 10 s: test loss 0.0778 (96.5%); generate --image on the
  server, then `save` here: the saved model gives the server's captions and test loss.
- Found in round 7b, explained and fixed in round 7c (K1): after the CLI's test runs an empty 0600 file with a
  random binary name appeared in the neuromz-cli checkout (one from 2026-12-18 17:20, one from 2026-12-19 12:42).
  The cause is cli_smoke.sh's random-input check: 20 KB of random bytes into the CLI's shell, from the checkout.
  A line whose first byte is `!` (roughly one run in four has one) goes to the system's shell, and a `>` in it
  makes sh create the file named by the bytes after it before the command fails: empty, mode 0600 (the script's
  umask 077), a name of random bytes. The check still passed (it wants exit 1). Evidence: 400 runs of the check
  in scratch folders left 5 such files, each matching a `!` line of its input (e.g. `!\xa2\xc0K\x1f\x01R>`
  then the file's name); with `!` removed from the input, 1000 runs left none. No program bug: no path in the
  CLI, server or library is built from unset or freed memory (every place that creates a file reviewed; a preload
  shim that logs created files with odd names saw none in 2 smoke and 3 ctest runs).
- Round 7d CPU run (laptop CPU, MetaTrader busy beside it), in ~/ai/neuromz-vision: `new 3x64x64 'res(
  64:conv:k=3 64:conv:k=3 64:conv:k=3 3:conv:k=3 )' 3:out --name den-cpu --seed 1` (77,379 parameters, l1), then
  `train photos/train.csv --val-file photos/val.csv --noise 25 --epochs 20 --seed 1` (5,000 / 500 64x64 crops):
  92 min 49 s, 4.6 min an epoch; kept epoch 19: train PSNR 30.58 dB, val 30.26 dB (L1 0.0220). `test
  photos/test.csv --noise 25`: PSNR 30.95 dB against the noisy input's 20.54 dB (L1 0.0206; val the same way:
  30.28 against 20.74). Samples (research/multimodal/denoise/samples: three test crops, make_noisy.py --sigma 25
  --seed 1, then generate --out): 20.51 -> 28.14, 20.82 -> 26.85, 20.35 -> 33.26 dB; compare.png is clean | noisy
  | denoised. Kept as ~/ai/neuromz-vision/den-cpu.nmz.
- Round 7d server run: a laptop test server (port 0, temp dir, CPU): the target model created there, 300 images
  and 50 for validation uploaded, 2 epochs in 29 s (val PSNR 20.15 dB), test and generate --out; den-cpu sent to
  it: the same test numbers as here (100 test images: 30.80 against 20.63 dB) and a PNG byte-identical to the
  local one. Server stopped, its folder deleted.
- Round 7e CPU run (laptop CPU, MetaTrader busy beside it; model, checkpoints and logs on the internal disk, the
  kept model then copied to ~/ai/neuromz-vision): `new "join( text 40 256:embed + image 3x32x32 256:patch:k=4 )"`
  and six `256:attn=full` blocks, `3:unpatch:k=4 3:out --diffusion` (4,880,944 parameters), then `train
  shapes/train.csv --val-file shapes/val.csv --epochs 5` (20,000 / 1,000 rows; adamw 0.001 cosine to 0.0001, batch
  32): 2 h 12 min 35 s, 26-27 min an epoch; mse 0.0539 -> 0.0223, val 0.0565 -> 0.0236 (kept epoch 5). `test
  shapes/test.csv`: mse 0.0219 (seed 0, 1,000 rows, 14 s). Kept as ~/ai/neuromz-vision/shapes-gen-cpu.nmz. The
  first run of the same command (on the external drive) lost its model: the drive dropped at 12:43 (EIO on the
  checkpoint and the save); the rerun's losses are the same to the last digit.
- Round 7e checker (research/multimodal/text2image/check_shapes.py, 2 images x 72 captions, 50 steps, seed 1):
  guidance 1: colour 100%, shape 33.3%, place 34.7%, size 50.0%, all four 4.9%; guidance 3: 97.9%, 34.7%, 33.3%,
  50.0%, 4.9%. Colour is learnt; shape, place and size are at chance (samples/sheet-g3.png: squares of the colour
  scattered patch by patch). One pass from test images noised to t: all four right for 99% at t 200, 65% at 500,
  21% at 800; with the text emptied the colour falls (93% -> 68% at t 800) and the place hardly (69% -> 58%), so
  the model has learnt the colour words but not yet place, shape and size: more training (a GPU run) is next.
  Clipping x0 in DDIM or not makes no difference (39% place both). The checker on the real images: 100%.
- Round 7e server run: a laptop test server (port 0, temp dir, CPU): `new ... 64:attn=full 64:attn=full
  3:unpatch:k=4 3:out --diffusion --name srv-gen` there, 400 rows and 100 for validation uploaded, 2 epochs in
  2.6 s (val mse 0.980), test (100 rows, mse 0.970) and `generate --out srv-{n}.png --count 2 --steps 20`; the
  model saved back: the same two PNGs byte for byte generated here. Server stopped, its folder deleted.
