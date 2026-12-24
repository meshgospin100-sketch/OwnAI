# OwnAI

**OwnAI is a from-scratch AI model research project.** This repository is dedicated to building, training, evaluating, and improving our own neural language model.

It is not a wrapper around an online AI API and does not use downloaded pretrained model weights. The models begin with randomly initialized parameters that we train ourselves using permitted datasets.

## Repository scope

- Python is the primary implementation language.
- Training and evaluation code belongs in `ownai/`.
- Automated checks run through GitHub Actions.
- Dataset instructions and provenance belong in `data/`.
- Design notes and milestones belong in `docs/`.

The former Android/Java/Gradle application has been removed from the active source tree. An Android client can be created separately after the model interface is stable.

## Current status

OwnAI has two educational milestones:

1. A standard-library multilayer perceptron trained on XOR.
2. A standard-library character-level bigram language model with a learned character embedding table, softmax next-character prediction, and manual SGD gradients.

The character model is a very small baseline. It predicts the next character from the current character; it does not yet understand context across multiple characters or provide conversational ability.

## Start here

Requirements: Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m pytest
python -m ownai.doctor
python -m ownai.neural_network
python -m ownai.language_model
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
6. Do not include private, sensitive, identifying, or unlicensed material.
7. Verify every milestone with tests and reproducible experiments before calling it complete.

## Realistic capability target

A small model trained from random initialization is an educational foundation, not a ChatGPT-scale model. The first character-level baseline is deliberately limited; future work must improve context handling, data quality, evaluation, and model capacity.
