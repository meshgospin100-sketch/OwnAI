# Local training corpus

Put additional UTF-8 \`.txt\` files in this folder. OwnAI searches it recursively when you run:

\`\`\`bash
python -m ownai.train --data-dir data/corpus
\`\`\`

You can keep several documents in separate files. Within a file, separate independent documents with a blank line (two newline characters). Exact duplicate documents are skipped.

Corpus files in this directory are ignored by Git to avoid accidentally committing large datasets. They remain on your phone. Keep a separate record of each source and its license. Only train on text you wrote, have permission to use, or that is clearly licensed for model training. Publicly viewable does not automatically mean reusable.

The default loader limit is 5 MiB for phone memory safety. Increase it gradually with \`--max-corpus-mb\` only after checking free RAM and available storage. The current hand-written Python training engine is educational and will be slow on very large corpora.
