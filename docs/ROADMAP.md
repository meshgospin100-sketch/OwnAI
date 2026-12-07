# OwnAI technical roadmap

## Stage 1 — Repository and environment

- Establish the Python package and continuous-integration test.
- Record Python, operating-system, architecture, memory, and PyTorch availability.
- Avoid installing unsupported binary wheels or modifying the user's device.
- Exit criterion: project tests pass and the environment report is understood.

## Stage 2 — Data pipeline

- Define a simple documented UTF-8 text format.
- Validate empty files, malformed input, duplicate documents, and train/validation separation.
- Keep source provenance and licensing notes.
- Ensure validation text is never accidentally included in the training split.

## Stage 3 — Tokenizer

- Start with a deterministic tokenizer suitable for a small training corpus.
- Test encode/decode round trips, unknown text behavior, and vocabulary serialization.
- Measure token counts and unknown-token rate before model training.

## Stage 4 — Model

- Implement a decoder-only Transformer with causal attention.
- Test tensor shapes, sequence-length limits, and that future tokens cannot affect earlier-token predictions.
- Count parameters and estimate memory before selecting a model size.

## Stage 5 — Training

- Use next-token prediction, train/validation loss, gradient clipping, fixed seeds, and periodic checkpoints.
- Save optimizer state and configuration so training can resume.
- Detect non-finite loss and stop safely.

## Stage 6 — Inference

- Load only compatible checkpoints.
- Add temperature, top-k, and nucleus sampling with input validation.
- Clearly identify random/untrained checkpoints and refuse to describe them as a trained assistant.

## Stage 7 — Evaluation

- Report held-out loss/perplexity where meaningful, sample generations, throughput, memory use, and known failure modes.
- Compare experiments using the same validation data.
- Do not use a subjective sample as proof of general intelligence.

## Compute strategy

Development begins with tiny CPU experiments. If the available Android runtime cannot import PyTorch reliably, keep source development on the phone but run the training code in a supported Linux environment when one is available. Never claim phone training succeeded unless it has actually run and been measured.
