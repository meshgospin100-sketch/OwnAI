"""Causal multi-head self-attention implemented with Python lists.

This module provides the forward pass only. It is deliberately separate from
TinyLanguageModel until its mathematics and causal behavior are tested.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence


Vector = Sequence[float]
Matrix = Sequence[Vector]


class CausalSelfAttention:
    """Scaled dot-product multi-head self-attention with a causal mask.

    Inputs are already-embedded token vectors. At position t, attention can
    use positions 0..t only; future tokens are masked before softmax.
    """

    def __init__(
        self,
        embedding_dim: int,
        num_heads: int = 2,
        seed: int = 31,
    ) -> None:
        if embedding_dim < 1:
            raise ValueError("embedding_dim must be positive.")
        if num_heads < 1:
            raise ValueError("num_heads must be positive.")
        if embedding_dim % num_heads != 0:
            raise ValueError("embedding_dim must be divisible by num_heads.")

        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.head_dim = embedding_dim // num_heads
        rng = random.Random(seed)
        scale = 1.0 / math.sqrt(embedding_dim)

        def matrix() -> list[list[float]]:
            return [
                [rng.uniform(-scale, scale) for _ in range(embedding_dim)]
                for _ in range(embedding_dim)
            ]

        self.query_weights = matrix()
        self.key_weights = matrix()
        self.value_weights = matrix()
        self.output_weights = matrix()
        self.last_attention_weights: list[list[list[float]]] = []

    def _project(self, inputs: Matrix, weights: Matrix) -> list[list[float]]:
        return [
            [
                sum(vector[column] * weights[column][output]
                    for column in range(self.embedding_dim))
                for output in range(self.embedding_dim)
            ]
            for vector in inputs
        ]

    @staticmethod
    def _softmax(scores: Sequence[float]) -> list[float]:
        maximum = max(scores)
        exponentials = [math.exp(score - maximum) for score in scores]
        denominator = sum(exponentials)
        return [value / denominator for value in exponentials]

    def forward(self, inputs: Matrix) -> list[list[float]]:
        """Return contextual vectors; inputs have shape (sequence, embedding_dim)."""
        if not inputs:
            raise ValueError("Attention input sequence must not be empty.")
        if any(len(vector) != self.embedding_dim for vector in inputs):
            raise ValueError("Every input vector must match embedding_dim.")
        if any(not math.isfinite(value) for vector in inputs for value in vector):
            raise ValueError("Attention inputs must contain only finite values.")

        queries = self._project(inputs, self.query_weights)
        keys = self._project(inputs, self.key_weights)
        values = self._project(inputs, self.value_weights)
        sequence_length = len(inputs)
        head_outputs = [
            [[0.0] * self.head_dim for _ in range(sequence_length)]
            for _ in range(self.num_heads)
        ]
        self.last_attention_weights = []

        for head in range(self.num_heads):
            start = head * self.head_dim
            end = start + self.head_dim
            head_weights: list[list[float]] = []

            for query_position in range(sequence_length):
                scores = []
                for key_position in range(query_position + 1):
                    dot = sum(
                        queries[query_position][dimension]
                        * keys[key_position][dimension]
                        for dimension in range(start, end)
                    )
                    scores.append(dot / math.sqrt(self.head_dim))

                probabilities = self._softmax(scores)
                # Store a full row so the causal mask is directly inspectable.
                head_weights.append(
                    probabilities + [0.0] * (sequence_length - len(probabilities))
                )
                for dimension in range(self.head_dim):
                    head_outputs[head][query_position][dimension] = sum(
                        probability * values[key_position][start + dimension]
                        for key_position, probability in enumerate(probabilities)
                    )

            self.last_attention_weights.append(head_weights)

        concatenated = [
            [
                head_outputs[head][position][dimension]
                for head in range(self.num_heads)
                for dimension in range(self.head_dim)
            ]
            for position in range(sequence_length)
        ]
        return [
            [
                sum(
                    concatenated[position][column] * self.output_weights[column][output]
                    for column in range(self.embedding_dim)
                )
                for output in range(self.embedding_dim)
            ]
            for position in range(sequence_length)
        ]
