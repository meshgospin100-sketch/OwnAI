# OwnAI engineering roadmap

## Phase 0 — AI-only repository foundation

- [x] Establish the Python project package and test layout.
- [x] Add a Python environment diagnostic.
- [x] Add Python CI checks.
- [x] Remove the Android application, Java UI, Gradle files, and APK workflow.
- [ ] Verify the cleaned repository and CI run.

The first Java RNN prototype was removed from the active source tree with the Android app. Its earlier implementation remains available in Git history for reference; the active model is being implemented and tested in Python.

## Phase 1 — A small model we own

- [x] Implement a first neural network from randomly initialized weights, forward pass, loss, backpropagation, and SGD.
- [x] Train and test the network on XOR using only the Python standard library.
- [x] Implement deterministic character tokenization and Unicode-character BPE tokenization.
- [x] Implement a tiny embedding-based character bigram language model.
- [x] Implement a configurable context window with learned token embeddings.
- [x] Add learned positional embeddings and manual gradient updates for each context slot.
- [x] Implement a standalone causal multi-head self-attention forward pass.
- [x] Test attention normalization, tensor dimensions, causal masking, and that future tokens cannot affect earlier outputs.
- [ ] Implement and test backpropagation through self-attention.
- [ ] Connect trainable attention to token/position embeddings and the language-model prediction head.
- [ ] Train and evaluate on a larger, documented text corpus with separate held-out data.
- [ ] Save and reload complete language-model checkpoints.

The new attention module is a real scaled dot-product attention implementation with query, key, value, and output projections. Its causal mask prevents each position from attending to later positions. It is currently a standalone forward-pass component, not a fully trainable Transformer block.

## Phase 2 — Data pipeline

- Import UTF-8 text with source and license metadata.
- Validate empty files, malformed input, duplicates, and corpus limits.
- Create deterministic train/validation/test splits.
- Keep held-out evaluation data out of training.
- Never add private, sensitive, identifying, or unlicensed material.

## Phase 3 — Evaluation and reproducibility

- Report training and validation loss.
- Add a simple perplexity metric where appropriate.
- Record seed, model size, hyperparameters, runtime, and memory.
- Compare generated samples without treating them as proof of understanding.
- Add repeatable benchmark commands.

## Phase 4 — Model improvements

- Compare character and subword tokenization.
- Add checkpoint resume including optimizer state.
- Profile memory and speed on the actual target device.
- Build a decoder-only Transformer from tested causal attention, normalization, feed-forward layers, and residual connections.

## Phase 5 — Assistant capabilities

- Add conversation formatting only after the language model baseline works.
- Explore retrieval and explicit user-controlled memory as separate, testable components.
- Add safety and factuality evaluation.
- Build an Android client as a separate application when the model interface is stable.

## Compute and capability limits

A small model trained from random initialization is an educational foundation, not a ChatGPT-scale model. Model quality depends on architecture, data quality, tokenization, compute, and evaluation. A larger model requires substantially more compute and carefully sourced data.
