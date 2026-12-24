"""Command-line training pipeline for the from-scratch OwnAI Transformer."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from ownai.tokenizer import BPETokenizer
from ownai.transformer import TransformerLanguageModel

DEFAULT_TEXT = Path("data/train.txt")
DEFAULT_CHECKPOINT = Path("checkpoints/ownai_transformer.json")
DEFAULT_TOKENIZER = Path("checkpoints/ownai_tokenizer.json")


def split_text(text: str, validation_fraction: float = 0.1) -> tuple[str, str]:
    """Make a deterministic chronological train/validation split."""
    if not 0.0 < validation_fraction < 0.5:
        raise ValueError("validation_fraction must be between 0 and 0.5.")
    if len(text) < 4:
        raise ValueError("Training text must contain at least four characters.")
    split_at = int(len(text) * (1.0 - validation_fraction))
    split_at = min(max(split_at, 2), len(text) - 2)
    return text[:split_at], text[split_at:]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train OwnAI's randomly initialized decoder-only Transformer."
    )
    parser.add_argument("--text-file", type=Path, default=DEFAULT_TEXT,
                        help="UTF-8 text corpus (default: data/train.txt).")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--embedding-dim", type=int, default=16)
    parser.add_argument("--heads", type=int, default=2)
    parser.add_argument("--layers", type=int, default=1)
    parser.add_argument("--ff-dim", type=int, default=64)
    parser.add_argument("--vocab-size", type=int, default=96)
    parser.add_argument("--min-merge-frequency", type=int, default=2)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--tokenizer-output", type=Path, default=DEFAULT_TOKENIZER)
    parser.add_argument("--sample", type=str, default="OwnAI")
    parser.add_argument("--max-new-tokens", type=int, default=60)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.epochs < 1 or args.max_new_tokens < 0:
        raise SystemExit("--epochs must be positive and --max-new-tokens cannot be negative.")
    if args.embedding_dim < 1 or args.heads < 1 or args.layers < 1 or args.block_size < 1 or args.ff_dim < 1:
        raise SystemExit("--embedding-dim, --heads, --layers, --block-size, and --ff-dim must be positive.")
    if args.embedding_dim % args.heads:
        raise SystemExit("--embedding-dim must be divisible by --heads.")

    try:
        text = args.text_file.read_text(encoding="utf-8")
    except OSError as error:
        raise SystemExit(f"Cannot read corpus {args.text_file}: {error}") from error
    text = text.strip()
    if not text:
        raise SystemExit("The corpus file is empty.")

    train_text, validation_text = split_text(text)
    minimum_vocab = len(set(train_text)) + 1
    vocab_size = max(args.vocab_size, minimum_vocab)
    tokenizer = BPETokenizer.train(
        train_text,
        vocab_size=vocab_size,
        min_frequency=args.min_merge_frequency,
    )
    train_ids = tokenizer.encode(train_text)
    validation_ids = tokenizer.encode(validation_text)
    if len(train_ids) < 2:
        raise SystemExit("The training portion must encode to at least two tokens.")

    model = TransformerLanguageModel(
        vocab_size=tokenizer.vocab_size,
        block_size=args.block_size,
        embedding_dim=args.embedding_dim,
        num_heads=args.heads,
        num_layers=args.layers,
        ff_dim=args.ff_dim,
        seed=args.seed,
    )
    initial_loss = model.evaluate(train_ids)
    print("OwnAI decoder-only Transformer training")
    print(f"Corpus: {args.text_file}")
    print(f"Training characters: {len(train_text)} | validation characters: {len(validation_text)}")
    print(f"Tokenizer vocabulary: {tokenizer.vocab_size} | BPE merges: {len(tokenizer.merges)}")
    print(
        f"Model: {args.layers} block(s), {args.embedding_dim} dimensions, "
        f"{args.heads} head(s), block size {args.block_size}, FFN {args.ff_dim}"
    )
    print(f"Initial training loss: {initial_loss:.4f}")

    history = model.fit(
        train_ids,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        validation_ids=validation_ids if len(validation_ids) >= 2 else None,
        seed=args.seed + 1,
        checkpoint_path=args.checkpoint,
    )
    final = history[-1]
    tokenizer.save(args.tokenizer_output)
    model.save(args.checkpoint)

    print(f"Final training loss: {final['train_loss']:.4f}")
    if "validation_loss" in final:
        print(f"Final validation loss: {final['validation_loss']:.4f}")
        print(f"Validation perplexity: {math.exp(final['validation_loss']):.2f}")
    print(f"Checkpoint saved: {args.checkpoint}")
    print(f"Tokenizer saved: {args.tokenizer_output}")
    if args.sample:
        safe_prompt = args.sample
        if not tokenizer.encode(safe_prompt):
            safe_prompt = tokenizer.decode(train_ids[: min(8, len(train_ids))])
        print("Generated sample:")
        print(model.generate(tokenizer, safe_prompt, max_new_tokens=args.max_new_tokens))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
