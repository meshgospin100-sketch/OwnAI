# Training data

Only place text here that you created, have permission to use, or that is clearly licensed for the intended use.

- \`train.txt\` is a tiny starter corpus used only to verify the pipeline.
- Put additional local UTF-8 \`.txt\` documents in \`corpus/\`; the directory is ignored by Git.
- Use blank lines to separate independent documents within a text file.
- The loader recursively reads text files, removes exact duplicate documents, and enforces a configurable total byte limit.
- The default 5 MiB limit is intended to reduce memory pressure on phones; increase it gradually.
- Keep large datasets out of Git.
- Record source, author/provider, retrieval date, license, and preprocessing steps for every dataset.
- Do not add private, sensitive, or identifying information.
- Do not assume that publicly readable text is automatically licensed for model training.

For the folder workflow, see \`corpus/README.md\`.
