# OwnAI engineering roadmap

## Phase 0 — AI-only repository foundation

- [x] Establish the Python project package and test layout.
- [x] Add a Python environment diagnostic.
- [x] Add Python CI checks.
- [x] Remove the Android application, Java UI, Gradle files, and APK workflow.
- [x] Keep the active repository focused on the Python AI model.

The first Java RNN prototype was removed from the active source tree with the Android app. Its earlier implementation remains available in Git history for reference.

## Phase 1 — A small model we own

- [x] Implement a first neural network with forward pass, loss, backpropagation, and SGD.
- [x] Train and test the network on XOR using only the Python standard library.
- [x] Implement deterministic character tokenization and Unicode-character BPE tokenization.
- [x] Implement a tiny embedding-based character bigram language model.
- [x] Implement a configurable context window with learned token and position embeddings.
- [x] Implement multi-head causal self-attention.
- [x] Implement and finite-difference test attention backpropagation.
- [x] Connect attention to token/position embeddings and a next-token prediction head.
- [x] Add residual connections, layer normalization, and position-wise feed-forward layers.
- [x] Assemble a configurable decoder-only Transformer with multiple blocks.
- [x] Train all Transformer parameters from random initialization using cross-entropy and clipped SGD.
- [x] Add deterministic train/validation splitting and report both losses.
- [x] Save and reload model checkpoints and tokenizer files.
- [x] Add a repeatable command-line training and generation path.
- [ ] Train on a substantially larger, documented, permitted corpus and record meaningful evaluation results.

The current Transformer uses standard-library Python lists so its operations and gradients remain visible. It is a small educational implementation, not a high-performance training system.

## Phase 2 — Data pipeline and evaluation

- [x] Read a UTF-8 corpus from a user-supplied file.
- [x] Make a deterministic train/validation split.
- [x] Keep validation text out of gradient updates.
- [x] Report training loss, validation loss, and validation perplexity.
- [ ] Add a separate final test split.
- [ ] Add dataset manifests with source, license, retrieval date, and preprocessing details.
- [ ] Add corpus validation for duplicate documents, malformed inputs, and configurable size limits.
- [ ] Add repeatable evaluation sets and benchmark reports.

## Phase 3 — Training reliability and performance

- [x] Save model architecture settings and learned weights in a versioned JSON checkpoint.
- [ ] Save optimizer state and resume training from a checkpoint.
- [ ] Add Adam/AdamW and compare it with SGD.
- [ ] Add true mini-batches and faster tensor operations for larger corpora.
- [ ] Profile runtime and memory on the target Android device.
- [ ] Add learning-rate scheduling and training-run metadata.

## Phase 4 — Model improvements

- [ ] Compare character and subword tokenization on held-out data.
- [ ] Evaluate different context lengths, embedding widths, heads, and layer counts.
- [ ] Add dropout and other regularization only with tests.
- [ ] Improve tokenizer design and add byte-level tokenization.
- [ ] Measure generation quality on a documented evaluation set.

## Phase 5 — Assistant capabilities

- [ ] Add conversation formatting only after the language model baseline is useful.
- [ ] Explore retrieval and explicit user-controlled memory as separate, testable components.
- [ ] Add safety and factuality evaluation.
- [ ] Build an Android client as a separate application when the model interface is stable.

## Compute and capability limits

A small model trained from random initialization is an educational foundation, not a ChatGPT-scale model. Model quality depends on architecture, data quality, tokenization, compute, and evaluation. A larger model requires substantially more compute and carefully sourced data.
