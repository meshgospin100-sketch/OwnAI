# OwnAI

OwnAI is an independently developed language-model learning project. The goal is to build, train, evaluate, and run a small decoder-only Transformer from randomly initialized weights, while keeping the architecture and training process understandable and reproducible.

> **Current status:** Stage 1 — repository and environment foundation. No model has been trained and no pretrained weights are included.

## What we are building

- A documented data pipeline for text the project is allowed to use.
- A tokenizer with explicit vocabulary and encode/decode tests.
- A decoder-only Transformer with causal self-attention, positional information, residual connections, normalization, and a language-model output head.
- A training loop with validation, gradient clipping, reproducible seeds, checkpoint saving, and resume support.
- Text generation with temperature, top-k, and nucleus sampling.
- Evaluation tools that report measurable results instead of claiming intelligence without evidence.

## Development principles

1. **Real implementation, not a mock-up.** Every feature must have code and a test.
2. **Reproducible experiments.** Save configuration, random seed, training progress, and evaluation results.
3. **Data rights matter.** Only use text you created, have permission to use, or that is clearly licensed for the intended use. Record each source and its license.
4. **Honest capability claims.** A tiny model is useful for learning and experiments. It will not perform like a frontier-scale assistant.
5. **Resource-aware defaults.** Start with a very small CPU-friendly configuration and measure memory/time before scaling.

## Planned stages

- [ ] Stage 1 — repository and environment checks
- [ ] Stage 2 — data format, cleaning, and train/validation split
- [ ] Stage 3 — tokenizer and round-trip tests
- [ ] Stage 4 — Transformer architecture and shape/causality tests
- [ ] Stage 5 — training, validation, checkpointing, and resume
- [ ] Stage 6 — text generation and chat interface
- [ ] Stage 7 — evaluation, documentation, and reproducible release

We complete and verify each stage before moving to the next.

## Hardware reality

A phone can be used to edit the project and run tiny checks. Training even a small Transformer on a phone may be slow, thermally constrained, or blocked by missing framework support. Larger or useful general-purpose models require much more data and compute. OwnAI will report actual measured performance and will not pretend a toy model is production-ready.

The standard PyTorch installation selector targets supported desktop/server platforms. Android/Termux is not the same as a conventional glibc Linux installation, so do not assume that a normal Linux ARM64 wheel will install directly in Termux. See the official [PyTorch installation guide](https://pytorch.org/get-started/locally/) before choosing a runtime.

## Current repository layout

```text
OwnAI/
├── .github/workflows/ci.yml
├── data/README.md
├── docs/ROADMAP.md
├── ownai/
│   ├── __init__.py
│   └── doctor.py
├── tests/test_doctor.py
├── .gitignore
├── pyproject.toml
└── README.md
```

## First check

Run the environment report from the repository root:

```bash
python -m ownai.doctor
```

It reports Python/platform information, available memory when readable, and whether PyTorch can be imported. It does not install packages or change your device.

## Ownership and licensing

You control the original code and weights you create, subject to applicable law and the licenses/rights of dependencies, datasets, and third-party components. This repository does not grant rights to third-party training material. Keep dataset provenance and dependency licenses documented. No project-wide code license has been selected yet; public visibility alone should not be treated as permission to reuse or redistribute the code. We will add a license only after its terms are deliberately chosen.
