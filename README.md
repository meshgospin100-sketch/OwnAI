# OwnAI

**OwnAI is a from-scratch AI model research project.** This repository is dedicated to building, training, evaluating, and improving our own neural language model.

It is not a wrapper around an online AI API and will not rely on downloaded pretrained model weights. The model will begin with randomly initialized parameters that we train ourselves using permitted datasets.

## Repository scope

This repository contains the model research code, data preparation tools, experiments, tests, and technical documentation.

- Python is the primary implementation language.
- Training and evaluation code belongs in `ownai/`.
- Automated checks run through GitHub Actions.
- Dataset instructions and provenance belong in `data/`.
- Design notes and milestones belong in `docs/`.

The former Android/Java/Gradle application has been removed so it cannot distract from model development. Its code remains recoverable from earlier Git commits if we later need to study the first RNN experiment. An Android app can be created as a separate client after the model is ready.

## Current status

This is the repository foundation, not a finished assistant. The Python environment diagnostic is present; the trainable Python model, tokenizer, dataset pipeline, checkpoint format, and evaluation suite are the next engineering tasks.

## Start here

Requirements: Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m pytest
python -m ownai.doctor
```

On Android/Termux, activate the environment with:

```bash
source .venv/bin/activate
```

If virtual-environment creation is unavailable in your Termux setup, use your installed Python environment and install only the packages specified by this project.

## Engineering principles

1. Implement the model ourselves and make its math inspectable.
2. Start small enough to train and test on available hardware.
3. Record random seeds, dataset provenance, hyperparameters, and evaluation results.
4. Keep training, validation, and test data separate.
5. Never claim intelligence or factual reliability from a low training loss alone.
6. Do not include private, identifying, or unlicensed training data.
7. Verify every milestone with tests and reproducible experiments before calling it complete.

## Realistic capability target

The first model will be small and educational. It will learn statistical patterns from its training corpus; it will not immediately behave like a modern large language model or a general-purpose personal assistant. We will improve it in measured stages rather than claim capabilities it has not demonstrated.
