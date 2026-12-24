# OwnAI

**OwnAI is a from-scratch AI model research project.** The repository builds, trains, evaluates, and improves a small neural language model from randomly initialized parameters. It is not an API wrapper and does not load pretrained model weights.

## Current model

The active model is a decoder-only Transformer implemented with Python's standard library and manual gradients. It includes token and position embeddings, causal multi-head attention, backpropagation, residual connections, layer normalization, feed-forward layers, and a next-token prediction head.

The training system now includes:

- AdamW with decoupled weight decay and global gradient clipping.
- Mini-batch gradient accumulation: several sequences contribute gradients before one optimizer update.
- Saved AdamW first/second moments and completed-epoch metadata.
- Resume training with the same corpus fingerprint and saved tokenizer.
- Recursive loading of multiple UTF-8 \`.txt\` files from a local corpus directory.
- Exact duplicate-document removal and deterministic train/validation/test splits.
- Training, validation, and held-out test loss/perplexity reporting.
- CSV epoch metrics and a JSON run summary.
- A BPE encoder that schedules applicable merges with a priority queue instead of rescanning the whole text for every merge.

The model math remains hand-written and inspectable. It is still a CPU-only educational implementation, not a high-throughput trainer. Mini-batches make gradient updates more stable and reduce the number of optimizer updates; they do not turn the Python implementation into GPU-speed training.

## Setup and tests

Requirements: Python 3.10 or newer.

\`\`\`bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m pytest
python -m ownai.doctor
\`\`\`

## Train on the starter corpus

\`\`\`bash
python -m ownai.train
\`\`\`

The default settings are intentionally modest for an Android phone: context length 32, embedding width 16, one Transformer block, two attention heads, mini-batch size 4, AdamW, and a 5 MiB corpus-read limit.

The run creates:

- \`checkpoints/ownai_transformer.json\` — model parameters, AdamW moments, and resume metadata.
- \`checkpoints/ownai_tokenizer.json\` — vocabulary and BPE merges.
- \`checkpoints/training_metrics.csv\` — per-epoch training and validation results.
- \`checkpoints/training_summary.json\` — final test metrics and run configuration.

## Add a larger local corpus

Create the local data folder and add UTF-8 text files:

\`\`\`bash
mkdir -p data/corpus
\`\`\`

Then copy your permitted \`.txt\` datasets into \`data/corpus\`. Each file can contain multiple independent documents separated by a blank line. The directory is ignored by Git, so your local corpora are not accidentally uploaded to GitHub.

Train on those documents:

\`\`\`bash
python -m ownai.train --data-dir data/corpus --epochs 10 --batch-size 4
\`\`\`

You can also pass several files explicitly:

\`\`\`bash
python -m ownai.train --text-file data/one.txt --text-file data/two.txt
\`\`\`

The loader removes exact duplicate documents and makes deterministic train/validation/test partitions. The tokenizer learns merges from a bounded sample of training text, while all training characters are included in its vocabulary. Validation and test text are not used for gradient updates.

Only use text you wrote, have permission to use, or that is clearly licensed for model training. Record source, author/provider, retrieval date, license, and preprocessing details. Public availability alone does not grant training rights.

The default maximum corpus size is 5 MiB to reduce the risk of exhausting phone memory. Raise it in small increments only after checking your device's free RAM:

\`\`\`bash
python -m ownai.train --data-dir data/corpus --max-corpus-mb 10
\`\`\`

The model stores token IDs and training chunks in memory, and its Python-list operations are computationally expensive. A larger corpus may take a long time to train. Keep block size and batch size modest on a phone.

## Resume an interrupted run

Use the exact same corpus files and split settings, then run:

\`\`\`bash
python -m ownai.train --data-dir data/corpus --resume --epochs 5
\`\`\`

This adds five epochs to the saved run and restores model weights, AdamW moments, and the completed epoch count. The run refuses to resume if the corpus fingerprint or saved tokenizer/model relationship does not match. It does not silently reuse the old optimizer state with a different dataset.

To start a completely new run, omit \`--resume\`. The model and tokenizer checkpoint files will be replaced by the new run.

## Important limitations

- The BPE tokenizer is educational Unicode-character BPE, not byte-level BPE or GPT-style pre-tokenization.
- The default starter corpus is tiny and only checks that the full pipeline works. It does not make OwnAI a useful assistant.
- The current hand-written Transformer is CPU-only Python and will be slow for millions of tokens. Larger-scale training needs an optimized tensor backend and likely a GPU.
- The current train/validation/test split is deterministic and document-aware when at least three documents are available. With fewer documents, it falls back to chronological text slices.
- Resume saves model weights and AdamW moments, but does not yet restore an in-progress partial epoch. It resumes at the last completed epoch.
- There is no instruction tuning, retrieval, conversation memory, safety alignment, or assistant interface yet.

## Engineering principles

1. Build and test the model ourselves.
2. Start small enough to run on the available hardware.
3. Keep held-out validation and test data out of gradient updates.
4. Track dataset provenance and model configuration.
5. Never treat low training loss as proof of understanding or factual reliability.
6. Do not include private, sensitive, identifying, or unlicensed material.
