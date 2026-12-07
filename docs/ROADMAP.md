# OwnAI technical roadmap

## Stage 1 — Offline Android RNN (implemented; requires CI build verification)

- Android Java app with no network permission.
- Character-level tokenizer over Unicode code points.
- Randomly initialized recurrent neural network.
- Next-character language-model objective.
- Manual backpropagation through time, global gradient clipping, and Adam.
- Temperature/top-k generation.
- Save/load model weights in app-private storage.
- JVM tests for train/generate and serialization.

## Stage 2 — Data pipeline

- Import UTF-8 text files with clear source provenance.
- Validate empty files, malformed input, duplicates, and train/validation separation.
- Keep source/license metadata with each corpus.
- Do not add private, sensitive, or identifying information.
- Enforce corpus size and vocabulary limits before allocating model arrays.

## Stage 3 — Evaluation

- Add a held-out validation split that is never trained on.
- Report validation loss/perplexity only where the metric is meaningful.
- Track training loss, validation loss, runtime, and memory use.
- Add repeatable seed-controlled experiments.
- Include output samples as examples, not proof of intelligence.

## Stage 4 — Model improvements

- Compare character-level and subword tokenization.
- Add checkpoint resume including optimizer state.
- Add configurable hidden size, epochs, learning rate, and training progress plots.
- Profile on representative Android devices before increasing model size.
- Consider a small decoder-only Transformer only after resource and evaluation work.

## Compute and capability limits

The first model is deliberately small and trained from random initialization. It is educational and can learn local character patterns from a supplied corpus; it is not a knowledge-rich assistant. Do not claim the model has learned facts unless those facts appear in training data and are verified independently. A larger model needs substantially more permitted training text and compute.
