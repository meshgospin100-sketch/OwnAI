"""Corpus-aware command-line training for the OwnAI decoder-only Transformer."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
from pathlib import Path

from ownai.optim import AdamW
from ownai.tokenizer import BPETokenizer
from ownai.transformer import TransformerLanguageModel

DEFAULT_TEXT = Path("data/train.txt")
DEFAULT_CORPUS_DIR = Path("data/corpus")
DEFAULT_CHECKPOINT = Path("checkpoints/ownai_transformer.json")
DEFAULT_TOKENIZER = Path("checkpoints/ownai_tokenizer.json")
DEFAULT_METRICS_CSV = Path("checkpoints/training_metrics.csv")
DEFAULT_METRICS_JSON = Path("checkpoints/training_summary.json")


def split_text(text: str, validation_fraction: float = 0.1) -> tuple[str, str]:
    """Backward-compatible deterministic two-way character split."""
    if not 0.0 < validation_fraction < 0.5:
        raise ValueError("validation_fraction must be between 0 and 0.5.")
    if len(text) < 4:
        raise ValueError("Training text must contain at least four characters.")
    split_at = int(len(text) * (1.0 - validation_fraction))
    split_at = min(max(split_at, 2), len(text) - 2)
    return text[:split_at], text[split_at:]


def discover_text_files(
    explicit_files: list[Path],
    data_directories: list[Path],
) -> list[Path]:
    """Find UTF-8 .txt files in explicit paths and recursive corpus directories."""
    discovered: set[Path] = set()
    for path in explicit_files:
        if not path.exists():
            raise FileNotFoundError(f"Corpus path does not exist: {path}")
        if path.is_dir():
            discovered.update(candidate for candidate in path.rglob("*.txt") if candidate.is_file())
        elif path.suffix.lower() == ".txt":
            discovered.add(path)
        else:
            raise ValueError(f"Corpus file must have a .txt extension: {path}")
    for directory in data_directories:
        if not directory.exists():
            continue
        if not directory.is_dir():
            raise ValueError(f"Corpus directory is not a directory: {directory}")
        discovered.update(candidate for candidate in directory.rglob("*.txt") if candidate.is_file())
    return sorted(discovered, key=lambda item: str(item.resolve()))


def load_documents(
    files: list[Path],
    max_corpus_bytes: int = 100 * 1024 * 1024,
) -> tuple[list[str], dict[str, object]]:
    """Load unique UTF-8 documents, splitting multi-paragraph files into documents."""
    if max_corpus_bytes < 1:
        raise ValueError("max_corpus_bytes must be positive.")
    documents: list[str] = []
    seen: set[str] = set()
    total_bytes = 0
    total_characters = 0
    loaded_files: list[str] = []
    duplicates = 0

    for path in files:
        try:
            raw = path.read_bytes()
        except OSError as error:
            raise OSError(f"Cannot read corpus file {path}: {error}") from error
        total_bytes += len(raw)
        if total_bytes > max_corpus_bytes:
            raise ValueError(
                f"Corpus exceeds the configured limit of {max_corpus_bytes / (1024 * 1024):.1f} MiB. "
                "Raise --max-corpus-mb only when your device has enough memory."
            )
        try:
            text = raw.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n").strip()
        except UnicodeDecodeError as error:
            raise ValueError(f"Corpus file is not valid UTF-8: {path}") from error
        if not text:
            continue

        paragraphs = [part.strip() for part in text.split("\n\n") if part.strip()]
        candidates = paragraphs if len(paragraphs) >= 3 else [text]
        for document in candidates:
            digest = hashlib.sha256(document.encode("utf-8")).hexdigest()
            if digest in seen:
                duplicates += 1
                continue
            seen.add(digest)
            documents.append(document)
            total_characters += len(document)
        loaded_files.append(str(path))

    if not documents:
        raise ValueError("No non-empty text documents were found in the selected corpus files.")
    metadata = {
        "files": loaded_files,
        "file_count": len(loaded_files),
        "document_count": len(documents),
        "duplicate_documents_skipped": duplicates,
        "bytes_read": total_bytes,
        "characters_loaded": total_characters,
    }
    return documents, metadata


def split_documents(
    documents: list[str],
    validation_fraction: float = 0.1,
    test_fraction: float = 0.1,
    seed: int = 202,
) -> tuple[str, str, str]:
    """Create deterministic train/validation/test partitions without shared documents.

    When fewer than three independent documents exist, a chronological text split
    is used so all three partitions can still be evaluated.
    """
    if not 0.0 < validation_fraction < 0.5:
        raise ValueError("validation_fraction must be between 0 and 0.5.")
    if not 0.0 < test_fraction < 0.5:
        raise ValueError("test_fraction must be between 0 and 0.5.")
    if validation_fraction + test_fraction >= 0.8:
        raise ValueError("Validation and test fractions leave too little training data.")
    cleaned = [document.strip() for document in documents if document.strip()]
    if not cleaned:
        raise ValueError("Cannot split an empty corpus.")

    if len(cleaned) >= 3:
        shuffled = cleaned[:]
        random.Random(seed).shuffle(shuffled)
        train_count = min(
            max(1, int(len(shuffled) * (1.0 - validation_fraction - test_fraction))),
            len(shuffled) - 2,
        )
        remaining = len(shuffled) - train_count
        validation_count = min(
            max(1, int(len(shuffled) * validation_fraction)),
            remaining - 1,
        )
        training = shuffled[:train_count]
        validation = shuffled[train_count:train_count + validation_count]
        testing = shuffled[train_count + validation_count:]
        return "\n\n".join(training), "\n\n".join(validation), "\n\n".join(testing)

    text = "\n\n".join(cleaned)
    if len(text) < 10:
        raise ValueError("Corpus needs at least ten characters for three-way splitting.")
    train_end = int(len(text) * (1.0 - validation_fraction - test_fraction))
    validation_end = int(len(text) * (1.0 - test_fraction))
    train_end = min(max(train_end, 4), len(text) - 6)
    validation_end = min(max(validation_end, train_end + 2), len(text) - 2)
    return text[:train_end], text[train_end:validation_end], text[validation_end:]


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _write_metrics_csv(path: Path, history: list[dict[str, float]], append: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["epoch", "train_loss", "validation_loss", "mean_grad_norm", "batches"]
    mode = "a" if append and path.exists() else "w"
    with path.open(mode, newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(destination, fieldnames=fields, extrasaction="ignore")
        if mode == "w":
            writer.writeheader()
        for row in history:
            writer.writerow({key: row.get(key, "") for key in fields})


def _perplexity(loss: float) -> str:
    if loss > 700:
        return "overflow"
    return f"{math.exp(loss):.2f}"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train OwnAI's decoder-only Transformer on one or more UTF-8 text files."
    )
    parser.add_argument(
        "--text-file", action="append", default=[],
        help="A .txt corpus file. Repeat this option to add more files.",
    )
    parser.add_argument(
        "--data-dir", action="append", default=[],
        help="Directory searched recursively for .txt files. Defaults to data/corpus.",
    )
    parser.add_argument("--epochs", type=int, default=20,
                        help="Additional epochs to train; with --resume these are added to the saved epoch count.")
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--block-size", type=int, default=32)
    parser.add_argument("--embedding-dim", type=int, default=16)
    parser.add_argument("--heads", type=int, default=2)
    parser.add_argument("--layers", type=int, default=1)
    parser.add_argument("--ff-dim", type=int, default=64)
    parser.add_argument("--vocab-size", type=int, default=256)
    parser.add_argument("--tokenizer-sample-chars", type=int, default=100000,
                        help="Maximum training characters used to learn BPE merges; encoding still covers the full corpus.")
    parser.add_argument("--min-merge-frequency", type=int, default=2)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--test-fraction", type=float, default=0.1)
    parser.add_argument("--max-corpus-mb", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--tokenizer-output", type=Path, default=DEFAULT_TOKENIZER)
    parser.add_argument("--metrics-csv", type=Path, default=DEFAULT_METRICS_CSV)
    parser.add_argument("--metrics-json", type=Path, default=DEFAULT_METRICS_JSON)
    parser.add_argument("--resume", action="store_true",
                        help="Resume model weights, AdamW moments, and completed epoch count.")
    parser.add_argument("--sample", type=str, default="OwnAI")
    parser.add_argument("--max-new-tokens", type=int, default=60)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    positive_values = {
        "--epochs": args.epochs,
        "--batch-size": args.batch_size,
        "--block-size": args.block_size,
        "--embedding-dim": args.embedding_dim,
        "--heads": args.heads,
        "--layers": args.layers,
        "--ff-dim": args.ff_dim,
        "--max-corpus-mb": args.max_corpus_mb,
        "--max-grad-norm": args.max_grad_norm,
        "--tokenizer-sample-chars": args.tokenizer_sample_chars,
        "--learning-rate": args.learning_rate,
    }
    for name, value in positive_values.items():
        if not math.isfinite(value) or value <= 0:
            raise SystemExit(f"{name} must be positive and finite.")
    if not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        raise SystemExit("--weight-decay must be non-negative and finite.")
    if args.embedding_dim % args.heads:
        raise SystemExit("--embedding-dim must be divisible by --heads.")
    if args.max_new_tokens < 0:
        raise SystemExit("--max-new-tokens cannot be negative.")

    explicit_files = [Path(value) for value in args.text_file]
    data_directories = [Path(value) for value in args.data_dir]
    if not explicit_files and not data_directories:
        # The no-argument run uses the starter corpus plus any local corpus files.
        explicit_files = [DEFAULT_TEXT]
        data_directories = [DEFAULT_CORPUS_DIR]
    try:
        corpus_files = discover_text_files(explicit_files, data_directories)
        documents, corpus_metadata = load_documents(
            corpus_files,
            max_corpus_bytes=int(args.max_corpus_mb * 1024 * 1024),
        )
        train_text, validation_text, test_text = split_documents(
            documents,
            validation_fraction=args.validation_fraction,
            test_fraction=args.test_fraction,
            seed=args.seed,
        )
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from error

    dataset_digest = _sha256_text(train_text + "\0" + validation_text + "\0" + test_text)
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    args.tokenizer_output.parent.mkdir(parents=True, exist_ok=True)

    if args.resume:
        if not args.checkpoint.exists() or not args.tokenizer_output.exists():
            raise SystemExit("Cannot resume: checkpoint or tokenizer file does not exist.")
        try:
            model, optimizer, prior_training = TransformerLanguageModel.load_training_checkpoint(
                args.checkpoint, seed=args.seed
            )
            tokenizer = BPETokenizer.load(args.tokenizer_output)
        except (OSError, ValueError, KeyError) as error:
            raise SystemExit(f"Cannot resume training: {error}") from error
        if prior_training.get("dataset_sha256") != dataset_digest:
            raise SystemExit(
                "The corpus or its split differs from the saved run. Start a new run "
                "without --resume, or restore the exact original corpus files."
            )
        if tokenizer.vocab_size != model.vocab_size:
            raise SystemExit("Saved tokenizer vocabulary does not match the saved model.")
        tokenizer_digest = hashlib.sha256(args.tokenizer_output.read_bytes()).hexdigest()
        if prior_training.get("tokenizer_sha256") != tokenizer_digest:
            raise SystemExit("The saved tokenizer file differs from the tokenizer used by this checkpoint.")
        completed_epochs = int(prior_training.get("completed_epochs", 0))
        if abs(optimizer.weight_decay - args.weight_decay) > 1e-15:
            raise SystemExit(
                "The saved AdamW weight_decay differs from --weight-decay. "
                "Use the original value when resuming."
            )
        print(f"Resuming from epoch {completed_epochs}; AdamW update {optimizer.step_count}.")
    else:
        minimum_vocab = len(set(train_text)) + 1
        # Learn frequent merges from a bounded sample, while including every
        # training character so common corpus characters never become UNK.
        bpe_sample = train_text[:args.tokenizer_sample_chars]
        sample_characters = set(bpe_sample)
        remaining_characters = "".join(
            character for character in sorted(set(train_text))
            if character not in sample_characters
        )
        bpe_training_text = bpe_sample + "\n" + remaining_characters
        tokenizer = BPETokenizer.train(
            bpe_training_text,
            vocab_size=max(args.vocab_size, minimum_vocab),
            min_frequency=args.min_merge_frequency,
        )
        model = TransformerLanguageModel(
            vocab_size=tokenizer.vocab_size,
            block_size=args.block_size,
            embedding_dim=args.embedding_dim,
            num_heads=args.heads,
            num_layers=args.layers,
            ff_dim=args.ff_dim,
            seed=args.seed,
        )
        optimizer = AdamW(weight_decay=args.weight_decay)
        completed_epochs = 0
        tokenizer.save(args.tokenizer_output)

    train_ids = tokenizer.encode(train_text)
    validation_ids = tokenizer.encode(validation_text)
    test_ids = tokenizer.encode(test_text)
    if len(train_ids) < 2 or len(validation_ids) < 2 or len(test_ids) < 2:
        raise SystemExit(
            "Train, validation, and test partitions must each encode to at least two tokens. "
            "Add more text or adjust the split fractions."
        )
    if len(train_ids) <= model.block_size:
        print("Notice: the training partition is short for this context length.")
    tokenizer_digest = hashlib.sha256(args.tokenizer_output.read_bytes()).hexdigest()
    model_digest = {
        "vocab_size": model.vocab_size,
        "block_size": model.block_size,
        "embedding_dim": model.embedding_dim,
        "heads": model.num_heads,
        "layers": model.num_layers,
        "ff_dim": model.ff_dim,
    }
    metadata = {
        "dataset_sha256": dataset_digest,
        "dataset": corpus_metadata,
        "model": model_digest,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "seed": args.seed,
        "tokenizer_file": str(args.tokenizer_output),
        "tokenizer_sha256": tokenizer_digest,
    }

    initial_loss = model.evaluate(train_ids)
    print("OwnAI decoder-only Transformer training")
    print(f"Corpus files: {corpus_metadata['file_count']} | documents: {corpus_metadata['document_count']}")
    print(
        f"Corpus characters: {corpus_metadata['characters_loaded']} | "
        f"train/validation/test: {len(train_text)}/{len(validation_text)}/{len(test_text)}"
    )
    print(
        f"Tokens train/validation/test: {len(train_ids)}/{len(validation_ids)}/{len(test_ids)}"
    )
    print(
        f"Model: {model.num_layers} block(s), {model.embedding_dim} dimensions, "
        f"{model.num_heads} head(s), context {model.block_size}, FFN {model.ff_dim}"
    )
    print(f"Optimizer: AdamW | batch size: {args.batch_size} | learning rate: {args.learning_rate}")
    print(f"BPE learning sample: {min(len(train_text), args.tokenizer_sample_chars)} training characters")
    print(f"Initial training loss: {initial_loss:.4f}")

    history = model.fit(
        train_ids,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        validation_ids=validation_ids,
        seed=args.seed + 1,
        checkpoint_path=args.checkpoint,
        batch_size=args.batch_size,
        optimizer=optimizer,
        start_epoch=completed_epochs,
        max_grad_norm=args.max_grad_norm,
        checkpoint_metadata=metadata,
    )
    for row in history:
        print(
            f"Epoch {int(row['epoch']):>4}: "
            f"train={row['train_loss']:.4f} "
            f"validation={row['validation_loss']:.4f} "
            f"grad_norm={row['mean_grad_norm']:.3f} "
            f"batches={int(row['batches'])}"
        )

    test_loss = model.evaluate(test_ids)
    total_completed = completed_epochs + len(history)
    final_metadata = dict(metadata)
    final_metadata["completed_epochs"] = total_completed
    final_metadata["shuffle_seed"] = args.seed + 1
    model.save(args.checkpoint, optimizer=optimizer, training_state=final_metadata)
    _write_metrics_csv(args.metrics_csv, history, append=args.resume)

    summary = {
        "completed_epochs": total_completed,
        "optimizer": "AdamW",
        "optimizer_steps": optimizer.step_count,
        "initial_train_loss": initial_loss,
        "final_train_loss": history[-1]["train_loss"],
        "final_validation_loss": history[-1]["validation_loss"],
        "test_loss": test_loss,
        "validation_perplexity": _perplexity(history[-1]["validation_loss"]),
        "test_perplexity": _perplexity(test_loss),
        "corpus": corpus_metadata,
        "model": model_digest,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "dataset_sha256": dataset_digest,
        "history": history,
    }
    args.metrics_json.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_json.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"Final training loss: {history[-1]['train_loss']:.4f}")
    print(f"Final validation loss: {history[-1]['validation_loss']:.4f}")
    print(f"Final test loss: {test_loss:.4f}")
    print(f"Validation perplexity: {_perplexity(history[-1]['validation_loss'])}")
    print(f"Test perplexity: {_perplexity(test_loss)}")
    print(f"AdamW updates: {optimizer.step_count}")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Tokenizer: {args.tokenizer_output}")
    print(f"Metrics CSV: {args.metrics_csv}")
    print(f"Metrics summary: {args.metrics_json}")
    if args.sample:
        prompt = args.sample
        prompt_ids = tokenizer.encode(prompt)
        if not prompt_ids:
            prompt = tokenizer.decode(train_ids[: min(8, len(train_ids))])
        print("Generated sample (quality depends on corpus size and training):")
        print(model.generate(tokenizer, prompt, max_new_tokens=args.max_new_tokens))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
