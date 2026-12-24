# OwnAI engineering roadmap

## Phase 0 — AI-only repository foundation

- [x] Establish the Python project package and test layout.
- [x] Add a Python environment diagnostic.
- [x] Add Python CI checks.
- [x] Remove the Android application, Java UI, Gradle files, and APK workflow.
- [x] Keep the repository focused on AI model research.
- [ ] Verify the cleaned repository and CI run.

The first Java RNN prototype was removed from the active source tree with the Android app. Its earlier implementation remains available in Git history for reference; the active model will be implemented and tested in Python.

## Phase 1 — A small model we own

- Define a reproducible character-level tokenizer.
- Implement a tiny neural language model with randomly initialized weights.
- Implement the forward pass, loss function, gradients, and optimizer.
- Train on a small, documented text corpus.
- Save and reload model checkpoints.
- Add deterministic tests for shapes, loss reduction on a tiny corpus, and checkpoint round-trips.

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
- Experiment with a small decoder-only Transformer only after the baseline is measured.
- Keep every architecture change testable and benchmarked.

## Phase 5 — Assistant capabilities

- Add conversation formatting only after the language model baseline works.
- Explore retrieval and explicit user-controlled memory as separate, testable components.
- Add safety and factuality evaluation.
- Build an Android client as a separate application when the model interface is stable.

## Compute and capability limits

A small model trained from random initialization is an educational foundation, not a ChatGPT-scale model. Model quality depends on architecture, data quality, tokenization, compute, and evaluation. A larger model requires substantially more compute and carefully sourced data.
