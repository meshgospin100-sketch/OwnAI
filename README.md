# OwnAI

**OwnAI is a from-scratch AI model research project.** The repository builds, trains, evaluates, and improves a small neural language model from randomly initialized parameters. It is not an API wrapper and does not load pretrained model weights.

## Repository scope

- Python is the primary implementation language.
- Training and evaluation code belongs in `ownai/`.
- Automated checks run through GitHub Actions.
- Dataset instructions and provenance belong in `data/`.
- Design notes and milestones belong in `docs/`.

The former Android/Java/Gradle application has been removed from the active source tree. An Android client can be created separately after the model interface is stable.

## Current model

The repository now contains two language-model baselines:

1. The original small feed-forward context model, retained for comparison.
2. A trainable, decoder-only Transformer in `ownai/transformer.py`.

The Transformer is implemented with Python's standard library and manual gradients. Its components are:

- Learned token embeddings and learned positional embeddings.
- Multi-head scaled dot-product self-attention with a causal mask.
- Backpropagation through query, key, value, output projections, attention softmax, and attention values.
- Pre-layer normalization and residual connections.
- A two-layer ReLU feed-forward network in each Transformer block.
- A final normalization layer and next-token prediction head.
- Cross-entropy loss, global gradient clipping, and SGD updates.
- Deterministic train/validation splitting, loss reporting, perplexity reporting, text generation, and JSON model checkpoints.

This is a complete small training path, not a ChatGPT-scale assistant. The implementation is intentionally simple and slow compared with optimized tensor libraries; it exists so the calculations are inspectable and can be learned from.

## Start here

Requirements: Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m pytest
python -m ownai.doctor
```

Train the Transformer from random initialization using the included starter text:

```bash
python -m ownai.train
```

The default run reads `data/train.txt`, uses the first 90% of the text for training and the final 10% for validation, and saves:

- `checkpoints/ownai_transformer.json` — model configuration and learned weights.
- `checkpoints/ownai_tokenizer.json` — the BPE vocabulary and merge rules.

To train on another UTF-8 text file:

```bash
python -m ownai.train --text-file path/to/your_corpus.txt --epochs 20
```

The command prints training and validation loss plus a generated sample. A short corpus is useful for testing the training pipeline, but it is not enough to make a capable assistant. Use text you created, have permission to use, or that is clearly licensed for the intended use. Record dataset source and license information.

On Android/Termux, activate the environment with:

```bash
source .venv/bin/activate
```

If virtual-environment creation is unavailable in your Termux setup, use your installed Python environment and install only the packages specified by this project.

## Engineering principles

1. Implement the model ourselves and make its math inspectable.
2. Start small enough to train and test on available hardware.
3. Record random seeds, model settings, and data provenance.
4. Keep held-out validation text out of training.
5. Never claim intelligence or factual reliability from a low training loss alone.
6. Do not include private, sensitive, identifying, or unlicensed material.
7. Verify every milestone with tests and reproducible experiments before calling it complete.

## Important limitations

- The BPE tokenizer is educational Unicode-character BPE. It is not byte-level BPE and does not implement GPT-style pre-tokenization.
- The starter corpus is deliberately tiny and only demonstrates that training and evaluation run end-to-end.
- The trainer uses one sequence chunk per SGD step, not optimized batched tensor operations.
- Checkpoints save model weights and architecture settings. They do not yet save optimizer state or automatically resume a training run.
- The data split is a deterministic train/validation split; a separate test-set workflow has not yet been added.
- Generation supports greedy decoding or temperature sampling; there is no instruction tuning, retrieval, conversation memory, or safety alignment yet.

## Realistic capability target

A small model trained from random initialization is an educational foundation, not a ChatGPT-scale model. Model quality depends on architecture, data quality, tokenization, compute, and evaluation. A useful assistant requires much larger, carefully sourced datasets, additional training and evaluation, and substantially more compute.
