"""A tiny trainable character-level neural language model.

This is a bigram model: it embeds the current character and predicts the next
character with a softmax output layer. All parameters start randomly; training,
gradients, and softmax use only the Python standard library.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence

from ownai.tokenizer import CharacterTokenizer


class TinyLanguageModel:
    """Embedding + softmax bigram language model trained with SGD."""

    def __init__(self, vocab_size: int, embedding_dim: int = 8, seed: int = 17) -> None:
        if vocab_size < 2:
            raise ValueError("vocab_size must be at least 2.")
        if embedding_dim < 1:
            raise ValueError("embedding_dim must be positive.")
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        rng = random.Random(seed)
        self.embeddings = [
            [rng.uniform(-0.1, 0.1) for _ in range(embedding_dim)]
            for _ in range(vocab_size)
        ]
        self.output_weights = [
            [rng.uniform(-0.1, 0.1) for _ in range(embedding_dim)]
            for _ in range(vocab_size)
        ]
        self.output_bias = [0.0 for _ in range(vocab_size)]

    def _softmax(self, logits: Sequence[float]) -> list[float]:
        maximum = max(logits)
        exponents = [math.exp(value - maximum) for value in logits]
        total = sum(exponents)
        return [value / total for value in exponents]

    def predict_next(self, token_id: int) -> list[float]:
        if not 0 <= token_id < self.vocab_size:
            raise ValueError("Input token ID is outside the model vocabulary.")
        embedding = self.embeddings[token_id]
        logits = [
            sum(weight * value for weight, value in zip(row, embedding)) + bias
            for row, bias in zip(self.output_weights, self.output_bias)
        ]
        return self._softmax(logits)

    def loss(self, token_ids: Sequence[int]) -> float:
        if len(token_ids) < 2:
            raise ValueError("Training text must contain at least two tokens.")
        total = 0.0
        for current_id, next_id in zip(token_ids, token_ids[1:]):
            if not 0 <= current_id < self.vocab_size or not 0 <= next_id < self.vocab_size:
                raise ValueError("Token ID is outside the model vocabulary.")
            probability = max(1e-12, self.predict_next(current_id)[next_id])
            total -= math.log(probability)
        return total / (len(token_ids) - 1)

    def train(
        self,
        token_ids: Sequence[int],
        epochs: int = 300,
        learning_rate: float = 0.15,
    ) -> float:
        """Train next-character prediction and return final mean cross-entropy."""
        if len(token_ids) < 2:
            raise ValueError("Training text must contain at least two tokens.")
        if epochs <= 0:
            raise ValueError("epochs must be positive.")
        if not math.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("learning_rate must be positive and finite.")
        if any(not 0 <= token_id < self.vocab_size for token_id in token_ids):
            raise ValueError("Token ID is outside the model vocabulary.")

        pairs = list(zip(token_ids, token_ids[1:]))
        for _ in range(epochs):
            for current_id, target_id in pairs:
                embedding = self.embeddings[current_id][:]
                probabilities = self.predict_next(current_id)
                deltas = probabilities[:]
                deltas[target_id] -= 1.0

                # Compute the embedding gradient before changing output weights.
                embedding_gradient = [
                    sum(deltas[row] * self.output_weights[row][column]
                        for row in range(self.vocab_size))
                    for column in range(self.embedding_dim)
                ]

                for row in range(self.vocab_size):
                    scale = learning_rate * deltas[row]
                    for column in range(self.embedding_dim):
                        self.output_weights[row][column] -= scale * embedding[column]
                    self.output_bias[row] -= scale

                for column in range(self.embedding_dim):
                    self.embeddings[current_id][column] -= (
                        learning_rate * embedding_gradient[column]
                    )

        return self.loss(token_ids)

    def generate(
        self,
        tokenizer: CharacterTokenizer,
        prompt: str,
        max_new_tokens: int = 80,
    ) -> str:
        if tokenizer.vocab_size != self.vocab_size:
            raise ValueError("Tokenizer vocabulary size does not match the model.")
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens cannot be negative.")
        encoded = tokenizer.encode(prompt)
        if not encoded:
            raise ValueError("Generation prompt must contain at least one character.")

        generated = list(prompt)
        current_id = encoded[-1]
        for _ in range(max_new_tokens):
            probabilities = self.predict_next(current_id)
            next_id = max(range(self.vocab_size), key=probabilities.__getitem__)
            next_character = tokenizer.decode([next_id])
            if not next_character:
                break
            generated.append(next_character)
            current_id = next_id
        return "".join(generated)


DEMO_TEXT = (
    "ownai learns from text. "
    "a neural network learns patterns. "
    "we train our own small language model. "
    "ownai learns one character at a time. "
)


def main() -> int:
    tokenizer = CharacterTokenizer.from_text(DEMO_TEXT)
    token_ids = tokenizer.encode(DEMO_TEXT)
    model = TinyLanguageModel(tokenizer.vocab_size, embedding_dim=12, seed=23)
    initial_loss = model.loss(token_ids)
    final_loss = model.train(token_ids, epochs=500, learning_rate=0.15)

    print("OwnAI character-level language model")
    print(f"Vocabulary size: {tokenizer.vocab_size}")
    print(f"Embedding dimensions: {model.embedding_dim}")
    print(f"Initial loss: {initial_loss:.4f}")
    print(f"Final loss:   {final_loss:.4f}")
    print(f"Generated sample: {model.generate(tokenizer, 'ownai', max_new_tokens=60)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
