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
- [x] Implement character and Unicode-character BPE tokenization.
- [x] Implement an embedding-based baseline language model.
- [x] Implement a trainable decoder-only Transformer with attention, residuals, layer normalization, and feed-forward blocks.
- [x] Implement and finite-difference test manual attention gradients.
- [x] Add next-token cross-entropy training and gradient clipping.
- [x] Add AdamW with decoupled weight decay.
- [x] Add mini-batch gradient accumulation and one optimizer update per batch.
- [x] Save and restore AdamW moments with model checkpoints.
- [x] Resume from the last completed epoch with a corpus fingerprint check.
- [x] Add a repeatable command-line training and generation path.

## Phase 2 — Data pipeline and evaluation

- [x] Read a UTF-8 corpus from one or more files.
- [x] Search a local corpus folder recursively for text files.
- [x] Split multi-paragraph files into independent documents.
- [x] Remove exact duplicate documents.
- [x] Create deterministic train/validation/test partitions.
- [x] Keep validation and test tokens out of gradient updates.
- [x] Report training, validation, and test loss/perplexity.
- [x] Save CSV epoch metrics and a JSON run summary.
- [x] Bound the BPE merge-learning sample while retaining training-character coverage.
- [x] Add a configurable corpus size limit for phone memory.
- [ ] Add stronger near-duplicate detection and dataset manifests with validated source/license metadata.
- [ ] Train on a substantially larger, documented, permitted corpus and compare held-out results.

## Phase 3 — Training performance and reliability

- [x] Add AdamW and global gradient clipping.
- [x] Add mini-batch gradient accumulation.
- [x] Persist model parameters, optimizer moments, and completed-epoch metadata.
- [x] Resume a run using a matching corpus fingerprint.
- [ ] Add a faster tensor backend and benchmark it against the standard-library implementation.
- [ ] Profile runtime and memory on the target Android device.
- [ ] Add learning-rate scheduling and partial-epoch recovery.

## Phase 4 — Model improvements

- [ ] Compare character and subword tokenization on held-out data.
- [ ] Evaluate different context lengths, embedding widths, heads, and layer counts.
- [ ] Add dropout and other regularization only with tests.
- [ ] Improve tokenizer design and add byte-level tokenization.
- [ ] Measure generation quality on documented evaluation sets.

## Phase 5 — Assistant capabilities

- [ ] Add conversation formatting only after the language model baseline is useful.
- [ ] Explore retrieval and explicit user-controlled memory as separate, testable components.
- [ ] Add safety and factuality evaluation.
- [ ] Build an Android client as a separate application when the model interface is stable.

## Compute and capability limits

A small model trained from random initialization is an educational foundation, not a ChatGPT-scale model. The standard-library implementation makes the mathematics inspectable but is not suitable for high-throughput training. Larger models require optimized numerical kernels, substantial compute, and carefully sourced data.
