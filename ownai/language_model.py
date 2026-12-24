"""A tiny feed-forward language model with learned token and position embeddings.

This is not yet a Transformer: it concatenates the embeddings of a fixed number
of previous tokens and predicts the next token with a softmax output layer.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence

from ownai.tokenizer import BPETokenizer, CharacterTokenizer

Tokenizer = CharacterTokenizer | BPETokenizer


class TinyLanguageModel:
    """Fixed-window model with learned token/position embeddings and manual SGD."""

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 8,
        context_window: int = 4,
        seed: int = 17,
    ) -> None:
        if vocab_size < 2:
            raise ValueError("vocab_size must be at least 2.")
        if embedding_dim < 1:
            raise ValueError("embedding_dim must be positive.")
        if context_window < 1:
            raise ValueError("context_window must be positive.")
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.context_window = context_window
        self.input_dim = embedding_dim * context_window
        rng = random.Random(seed)
        self.embeddings = [
            [rng.uniform(-0.1, 0.1) for _ in range(embedding_dim)]
            for _ in range(vocab_size)
        ]
        # One learned position vector for each slot in the context window.
        self.position_embeddings = [
            [rng.uniform(-0.1, 0.1) for _ in range(embedding_dim)]
            for _ in range(context_window)
        ]
        self.output_weights = [
            [rng.uniform(-0.1, 0.1) for _ in range(self.input_dim)]
            for _ in range(vocab_size)
        ]
        self.output_bias = [0.0 for _ in range(vocab_size)]

    def _validate_context(self, context_ids: Sequence[int]) -> list[int]:
        if not context_ids:
            raise ValueError("Context must contain at least one token.")
        if len(context_ids) > self.context_window:
            context_ids = context_ids[-self.context_window:]
        if any(not 0 <= token_id < self.vocab_size for token_id in context_ids):
            raise ValueError("Input token ID is outside the model vocabulary.")
        return [0] * (self.context_window - len(context_ids)) + list(context_ids)

    def _features(self, padded_context: Sequence[int]) -> list[float]:
        return [
            self.embeddings[token_id][dimension]
            + self.position_embeddings[position][dimension]
            for position, token_id in enumerate(padded_context)
            for dimension in range(self.embedding_dim)
        ]

    def _softmax(self, logits: Sequence[float]) -> list[float]:
        maximum = max(logits)
        exponents = [math.exp(value - maximum) for value in logits]
        total = sum(exponents)
        return [value / total for value in exponents]

    def predict_next(self, context: int | Sequence[int]) -> list[float]:
        """Return next-token probabilities from one token or a token context."""
        context_ids = [context] if isinstance(context, int) else list(context)
        features = self._features(self._validate_context(context_ids))
        logits = [
            sum(weight * value for weight, value in zip(row, features)) + bias
            for row, bias in zip(self.output_weights, self.output_bias)
        ]
        return self._softmax(logits)

    def _examples(self, token_ids: Sequence[int]) -> list[tuple[list[int], int]]:
        if len(token_ids) < 2:
            raise ValueError("Training text must contain at least two tokens.")
        if any(not 0 <= token_id < self.vocab_size for token_id in token_ids):
            raise ValueError("Token ID is outside the model vocabulary.")
        examples = []
        for target_index in range(1, len(token_ids)):
            start = max(0, target_index - self.context_window)
            examples.append((list(token_ids[start:target_index]), token_ids[target_index]))
        return examples

    def loss(self, token_ids: Sequence[int]) -> float:
        examples = self._examples(token_ids)
        total = 0.0
        for context_ids, target_id in examples:
            probability = max(1e-12, self.predict_next(context_ids)[target_id])
            total -= math.log(probability)
        return total / len(examples)

    def train(
        self,
        token_ids: Sequence[int],
        epochs: int = 300,
        learning_rate: float = 0.05,
    ) -> float:
        """Train next-token prediction over sliding context windows using SGD."""
        examples = self._examples(token_ids)
        if epochs <= 0:
            raise ValueError("epochs must be positive.")
        if not math.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("learning_rate must be positive and finite.")

        for _ in range(epochs):
            for context_ids, target_id in examples:
                padded = self._validate_context(context_ids)
                features = self._features(padded)
                probabilities = self._softmax([
                    sum(weight * value for weight, value in zip(row, features)) + bias
                    for row, bias in zip(self.output_weights, self.output_bias)
                ])
                deltas = probabilities[:]
                deltas[target_id] -= 1.0

                # Compute input gradients before changing the output weights.
                feature_gradient = [
                    sum(deltas[row] * self.output_weights[row][column]
                        for row in range(self.vocab_size))
                    for column in range(self.input_dim)
                ]

                for row in range(self.vocab_size):
                    scale = learning_rate * deltas[row]
                    for column in range(self.input_dim):
                        self.output_weights[row][column] -= scale * features[column]
                    self.output_bias[row] -= scale

                embedding_gradients = [[0.0] * self.embedding_dim
                                       for _ in range(self.vocab_size)]
                position_gradients = [[0.0] * self.embedding_dim
                                      for _ in range(self.context_window)]
                for position, token_id in enumerate(padded):
                    offset = position * self.embedding_dim
                    for dimension in range(self.embedding_dim):
                        gradient = feature_gradient[offset + dimension]
                        embedding_gradients[token_id][dimension] += gradient
                        position_gradients[position][dimension] += gradient

                for token_id, gradient in enumerate(embedding_gradients):
                    for dimension, value in enumerate(gradient):
                        self.embeddings[token_id][dimension] -= learning_rate * value
                for position, gradient in enumerate(position_gradients):
                    for dimension, value in enumerate(gradient):
                        self.position_embeddings[position][dimension] -= learning_rate * value

        return self.loss(token_ids)

    def generate(
        self,
        tokenizer: Tokenizer,
        prompt: str,
        max_new_tokens: int = 80,
    ) -> str:
        if tokenizer.vocab_size != self.vocab_size:
            raise ValueError("Tokenizer vocabulary size does not match the model.")
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens cannot be negative.")
        generated_ids = tokenizer.encode(prompt)
        if not generated_ids:
            raise ValueError("Generation prompt must contain at least one token.")
        for _ in range(max_new_tokens):
            context = generated_ids[-self.context_window:]
            probabilities = self.predict_next(context)
            next_id = max(range(self.vocab_size), key=probabilities.__getitem__)
            generated_ids.append(next_id)
        return tokenizer.decode(generated_ids)


DEMO_TEXT = (
    "ownai learns from text. "
    "a neural network learns patterns. "
    "we train our own small language model. "
    "ownai learns one character at a time. "
)


def main() -> int:
    tokenizer = BPETokenizer.train(DEMO_TEXT, vocab_size=48, min_frequency=2)
    token_ids = tokenizer.encode(DEMO_TEXT)
    model = TinyLanguageModel(
        tokenizer.vocab_size, embedding_dim=12, context_window=4, seed=23
    )
    initial_loss = model.loss(token_ids)
    final_loss = model.train(token_ids, epochs=500, learning_rate=0.05)

    print("OwnAI BPE positional-context language model")
    print(f"Tokenizer vocabulary size: {tokenizer.vocab_size}")
    print(f"Embedding dimensions: {model.embedding_dim}")
    print(f"Context window: {model.context_window} previous tokens")
    print(f"Position vectors: {len(model.position_embeddings)}")
    print(f"Training tokens: {len(token_ids)}")
    print(f"Initial loss: {initial_loss:.4f}")
    print(f"Final loss:   {final_loss:.4f}")
    print(f"Generated sample: {model.generate(tokenizer, 'ownai', max_new_tokens=20)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
