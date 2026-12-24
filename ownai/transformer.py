"""A small decoder-only Transformer implemented with Python lists.

This module intentionally uses only the Python standard library. It includes
manual reverse-mode derivatives for dense layers, layer normalization,
causal multi-head attention, residual Transformer blocks, and next-token loss.
It is designed for learning and tiny experiments, not high-throughput training.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Sequence

Vector = Sequence[float]
Matrix = Sequence[Vector]


def _zeros(rows: int, columns: int) -> list[list[float]]:
    return [[0.0 for _ in range(columns)] for _ in range(rows)]


def _softmax(values: Sequence[float]) -> list[float]:
    if not values:
        raise ValueError("Softmax input must not be empty.")
    maximum = max(values)
    exponents = [math.exp(value - maximum) for value in values]
    total = sum(exponents)
    return [value / total for value in exponents]


def _copy_matrix(values: Sequence[Sequence[float]]) -> list[list[float]]:
    return [[float(value) for value in row] for row in values]


def _copy_checked(target: list, source: object, name: str) -> None:
    """Copy a nested numeric list into an existing parameter with shape checks."""
    if not isinstance(source, list) or len(target) != len(source):
        raise ValueError(f"Checkpoint parameter shape mismatch: {name}.")
    for index, (target_value, source_value) in enumerate(zip(target, source)):
        label = f"{name}[{index}]"
        if isinstance(target_value, list):
            _copy_checked(target_value, source_value, label)
        else:
            if isinstance(source_value, bool) or not isinstance(source_value, (int, float)):
                raise ValueError(f"Checkpoint contains a non-numeric value: {label}.")
            value = float(source_value)
            if not math.isfinite(value):
                raise ValueError(f"Checkpoint contains a non-finite value: {label}.")
            target[index] = value


def _apply_update(parameter: list, gradient: list, learning_rate: float, scale: float) -> float:
    squared_norm = 0.0
    for index, value in enumerate(parameter):
        grad = gradient[index]
        if isinstance(value, list):
            squared_norm += _apply_update(value, grad, learning_rate, scale)
        else:
            if not math.isfinite(grad):
                raise FloatingPointError("A model gradient became non-finite.")
            squared_norm += grad * grad
            parameter[index] = value - learning_rate * scale * grad
    return squared_norm


class Linear:
    """Position-wise dense projection with manually calculated gradients."""

    def __init__(self, input_dim: int, output_dim: int, seed: int) -> None:
        if input_dim < 1 or output_dim < 1:
            raise ValueError("Linear dimensions must be positive.")
        rng = random.Random(seed)
        scale = 1.0 / math.sqrt(input_dim)
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.weights = [
            [rng.uniform(-scale, scale) for _ in range(output_dim)]
            for _ in range(input_dim)
        ]
        self.bias = [0.0 for _ in range(output_dim)]
        self.grad_weights = _zeros(input_dim, output_dim)
        self.grad_bias = [0.0 for _ in range(output_dim)]
        self._input: list[list[float]] | None = None

    def forward(self, inputs: Matrix) -> list[list[float]]:
        if any(len(row) != self.input_dim for row in inputs):
            raise ValueError("Linear input width does not match input_dim.")
        self._input = _copy_matrix(inputs)
        return [
            [
                sum(row[i] * self.weights[i][j] for i in range(self.input_dim))
                + self.bias[j]
                for j in range(self.output_dim)
            ]
            for row in inputs
        ]

    def backward(self, output_gradient: Matrix) -> list[list[float]]:
        if self._input is None:
            raise RuntimeError("Linear.backward() requires a preceding forward() call.")
        if len(output_gradient) != len(self._input) or any(
            len(row) != self.output_dim for row in output_gradient
        ):
            raise ValueError("Linear output gradient has an invalid shape.")
        input_gradient = _zeros(len(self._input), self.input_dim)
        for position, grad_row in enumerate(output_gradient):
            input_row = self._input[position]
            for output_index, grad in enumerate(grad_row):
                self.grad_bias[output_index] += grad
                for input_index in range(self.input_dim):
                    self.grad_weights[input_index][output_index] += input_row[input_index] * grad
                    input_gradient[position][input_index] += (
                        self.weights[input_index][output_index] * grad
                    )
        return input_gradient

    def zero_grad(self) -> None:
        self.grad_weights = _zeros(self.input_dim, self.output_dim)
        self.grad_bias = [0.0 for _ in range(self.output_dim)]

    def parameter_pairs(self) -> list[tuple[list, list]]:
        return [(self.weights, self.grad_weights), (self.bias, self.grad_bias)]

    def state_dict(self) -> dict:
        return {"weights": self.weights, "bias": self.bias}

    def load_state_dict(self, state: object, name: str) -> None:
        if not isinstance(state, dict):
            raise ValueError(f"Invalid checkpoint section: {name}.")
        _copy_checked(self.weights, state.get("weights"), f"{name}.weights")
        _copy_checked(self.bias, state.get("bias"), f"{name}.bias")


class LayerNorm:
    """Layer normalization over the last (embedding) dimension."""

    def __init__(self, dimension: int, epsilon: float = 1e-5) -> None:
        if dimension < 1 or epsilon <= 0:
            raise ValueError("LayerNorm dimension and epsilon must be positive.")
        self.dimension = dimension
        self.epsilon = epsilon
        self.gamma = [1.0] * dimension
        self.beta = [0.0] * dimension
        self.grad_gamma = [0.0] * dimension
        self.grad_beta = [0.0] * dimension
        self._normalized: list[list[float]] | None = None
        self._inverse_std: list[float] | None = None

    def forward(self, inputs: Matrix) -> list[list[float]]:
        if any(len(row) != self.dimension for row in inputs):
            raise ValueError("LayerNorm input width does not match dimension.")
        normalized: list[list[float]] = []
        inverse_std: list[float] = []
        outputs: list[list[float]] = []
        for row in inputs:
            mean = sum(row) / self.dimension
            variance = sum((value - mean) ** 2 for value in row) / self.dimension
            inv = 1.0 / math.sqrt(variance + self.epsilon)
            norm_row = [(value - mean) * inv for value in row]
            normalized.append(norm_row)
            inverse_std.append(inv)
            outputs.append([
                norm_row[index] * self.gamma[index] + self.beta[index]
                for index in range(self.dimension)
            ])
        self._normalized = normalized
        self._inverse_std = inverse_std
        return outputs

    def backward(self, output_gradient: Matrix) -> list[list[float]]:
        if self._normalized is None or self._inverse_std is None:
            raise RuntimeError("LayerNorm.backward() requires a preceding forward() call.")
        if len(output_gradient) != len(self._normalized) or any(
            len(row) != self.dimension for row in output_gradient
        ):
            raise ValueError("LayerNorm output gradient has an invalid shape.")
        input_gradient = _zeros(len(output_gradient), self.dimension)
        for position, (grad_row, norm_row, inv) in enumerate(
            zip(output_gradient, self._normalized, self._inverse_std)
        ):
            grad_norm = [grad_row[i] * self.gamma[i] for i in range(self.dimension)]
            sum_grad = sum(grad_norm)
            sum_grad_norm = sum(grad_norm[i] * norm_row[i] for i in range(self.dimension))
            for i in range(self.dimension):
                self.grad_gamma[i] += grad_row[i] * norm_row[i]
                self.grad_beta[i] += grad_row[i]
                input_gradient[position][i] = (
                    inv / self.dimension
                    * (self.dimension * grad_norm[i] - sum_grad - norm_row[i] * sum_grad_norm)
                )
        return input_gradient

    def zero_grad(self) -> None:
        self.grad_gamma = [0.0] * self.dimension
        self.grad_beta = [0.0] * self.dimension

    def parameter_pairs(self) -> list[tuple[list, list]]:
        return [(self.gamma, self.grad_gamma), (self.beta, self.grad_beta)]

    def state_dict(self) -> dict:
        return {"gamma": self.gamma, "beta": self.beta}

    def load_state_dict(self, state: object, name: str) -> None:
        if not isinstance(state, dict):
            raise ValueError(f"Invalid checkpoint section: {name}.")
        _copy_checked(self.gamma, state.get("gamma"), f"{name}.gamma")
        _copy_checked(self.beta, state.get("beta"), f"{name}.beta")


class CausalSelfAttention:
    """Trainable multi-head scaled dot-product attention with a causal mask."""

    def __init__(self, embedding_dim: int, num_heads: int = 2, seed: int = 31) -> None:
        if embedding_dim < 1 or num_heads < 1 or embedding_dim % num_heads:
            raise ValueError("embedding_dim must be positive and divisible by num_heads.")
        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.head_dim = embedding_dim // num_heads
        self.query_projection = Linear(embedding_dim, embedding_dim, seed + 1)
        self.key_projection = Linear(embedding_dim, embedding_dim, seed + 2)
        self.value_projection = Linear(embedding_dim, embedding_dim, seed + 3)
        self.output_projection = Linear(embedding_dim, embedding_dim, seed + 4)
        self.last_attention_weights: list[list[list[float]]] = []
        self._queries: list[list[float]] | None = None
        self._keys: list[list[float]] | None = None
        self._values: list[list[float]] | None = None
        self._probabilities: list[list[list[float]]] | None = None

    def forward(self, inputs: Matrix) -> list[list[float]]:
        if not inputs:
            raise ValueError("Attention input sequence must not be empty.")
        if any(len(row) != self.embedding_dim for row in inputs):
            raise ValueError("Every attention input must match embedding_dim.")
        if any(not math.isfinite(value) for row in inputs for value in row):
            raise ValueError("Attention inputs must contain only finite values.")
        queries = self.query_projection.forward(inputs)
        keys = self.key_projection.forward(inputs)
        values = self.value_projection.forward(inputs)
        sequence_length = len(inputs)
        head_outputs = _zeros(sequence_length, self.embedding_dim)
        all_probabilities: list[list[list[float]]] = []
        self.last_attention_weights = []
        scale = math.sqrt(self.head_dim)

        for head in range(self.num_heads):
            start = head * self.head_dim
            end = start + self.head_dim
            head_probabilities: list[list[float]] = []
            public_rows: list[list[float]] = []
            for query_position in range(sequence_length):
                scores = [
                    sum(queries[query_position][d] * keys[key_position][d]
                        for d in range(start, end)) / scale
                    for key_position in range(query_position + 1)
                ]
                probabilities = _softmax(scores)
                head_probabilities.append(probabilities)
                public_rows.append(probabilities + [0.0] * (sequence_length - len(probabilities)))
                for dimension in range(self.head_dim):
                    head_outputs[query_position][start + dimension] = sum(
                        probabilities[key_position] * values[key_position][start + dimension]
                        for key_position in range(query_position + 1)
                    )
            all_probabilities.append(head_probabilities)
            self.last_attention_weights.append(public_rows)

        self._queries, self._keys, self._values = queries, keys, values
        self._probabilities = all_probabilities
        return self.output_projection.forward(head_outputs)

    def backward(self, output_gradient: Matrix) -> list[list[float]]:
        if any(value is None for value in (
            self._queries, self._keys, self._values, self._probabilities
        )):
            raise RuntimeError("Attention.backward() requires a preceding forward() call.")
        queries = self._queries
        keys = self._keys
        values = self._values
        probabilities_by_head = self._probabilities
        assert queries is not None and keys is not None and values is not None
        assert probabilities_by_head is not None
        sequence_length = len(queries)
        if len(output_gradient) != sequence_length or any(
            len(row) != self.embedding_dim for row in output_gradient
        ):
            raise ValueError("Attention output gradient has an invalid shape.")
        head_output_gradient = self.output_projection.backward(output_gradient)
        query_gradient = _zeros(sequence_length, self.embedding_dim)
        key_gradient = _zeros(sequence_length, self.embedding_dim)
        value_gradient = _zeros(sequence_length, self.embedding_dim)
        scale = math.sqrt(self.head_dim)

        for head in range(self.num_heads):
            start = head * self.head_dim
            probabilities = probabilities_by_head[head]
            for query_position in range(sequence_length):
                probs = probabilities[query_position]
                grad_output = head_output_gradient[query_position][start:start + self.head_dim]
                grad_probabilities = [
                    sum(grad_output[d] * values[key_position][start + d]
                        for d in range(self.head_dim))
                    for key_position in range(query_position + 1)
                ]
                weighted_mean = sum(
                    probs[index] * grad_probabilities[index]
                    for index in range(len(probs))
                )
                grad_scores = [
                    probs[index] * (grad_probabilities[index] - weighted_mean)
                    for index in range(len(probs))
                ]
                for key_position, probability in enumerate(probs):
                    for d in range(self.head_dim):
                        value_gradient[key_position][start + d] += probability * grad_output[d]
                        score_gradient = grad_scores[key_position] / scale
                        query_gradient[query_position][start + d] += (
                            score_gradient * keys[key_position][start + d]
                        )
                        key_gradient[key_position][start + d] += (
                            score_gradient * queries[query_position][start + d]
                        )

        query_input_gradient = self.query_projection.backward(query_gradient)
        key_input_gradient = self.key_projection.backward(key_gradient)
        value_input_gradient = self.value_projection.backward(value_gradient)
        return [
            [query_input_gradient[t][d] + key_input_gradient[t][d] + value_input_gradient[t][d]
             for d in range(self.embedding_dim)]
            for t in range(sequence_length)
        ]

    def zero_grad(self) -> None:
        for layer in (
            self.query_projection, self.key_projection,
            self.value_projection, self.output_projection,
        ):
            layer.zero_grad()

    def parameter_pairs(self) -> list[tuple[list, list]]:
        return (
            self.query_projection.parameter_pairs()
            + self.key_projection.parameter_pairs()
            + self.value_projection.parameter_pairs()
            + self.output_projection.parameter_pairs()
        )

    def state_dict(self) -> dict:
        return {
            "query": self.query_projection.state_dict(),
            "key": self.key_projection.state_dict(),
            "value": self.value_projection.state_dict(),
            "output": self.output_projection.state_dict(),
        }

    def load_state_dict(self, state: object, name: str) -> None:
        if not isinstance(state, dict):
            raise ValueError(f"Invalid checkpoint section: {name}.")
        self.query_projection.load_state_dict(state.get("query"), f"{name}.query")
        self.key_projection.load_state_dict(state.get("key"), f"{name}.key")
        self.value_projection.load_state_dict(state.get("value"), f"{name}.value")
        self.output_projection.load_state_dict(state.get("output"), f"{name}.output")


class FeedForward:
    """Position-wise two-layer MLP with a ReLU activation."""

    def __init__(self, embedding_dim: int, hidden_dim: int, seed: int) -> None:
        self.first = Linear(embedding_dim, hidden_dim, seed + 1)
        self.second = Linear(hidden_dim, embedding_dim, seed + 2)
        self._pre_activation: list[list[float]] | None = None

    def forward(self, inputs: Matrix) -> list[list[float]]:
        pre_activation = self.first.forward(inputs)
        self._pre_activation = pre_activation
        activated = [[max(0.0, value) for value in row] for row in pre_activation]
        return self.second.forward(activated)

    def backward(self, output_gradient: Matrix) -> list[list[float]]:
        if self._pre_activation is None:
            raise RuntimeError("FeedForward.backward() requires a preceding forward() call.")
        grad_activated = self.second.backward(output_gradient)
        grad_pre_activation = [
            [grad if value > 0.0 else 0.0 for grad, value in zip(grad_row, activation_row)]
            for grad_row, activation_row in zip(grad_activated, self._pre_activation)
        ]
        return self.first.backward(grad_pre_activation)

    def zero_grad(self) -> None:
        self.first.zero_grad()
        self.second.zero_grad()

    def parameter_pairs(self) -> list[tuple[list, list]]:
        return self.first.parameter_pairs() + self.second.parameter_pairs()

    def state_dict(self) -> dict:
        return {"first": self.first.state_dict(), "second": self.second.state_dict()}

    def load_state_dict(self, state: object, name: str) -> None:
        if not isinstance(state, dict):
            raise ValueError(f"Invalid checkpoint section: {name}.")
        self.first.load_state_dict(state.get("first"), f"{name}.first")
        self.second.load_state_dict(state.get("second"), f"{name}.second")


class TransformerBlock:
    """Pre-layer-normalized decoder block with two residual connections."""

    def __init__(self, embedding_dim: int, num_heads: int, ff_dim: int, seed: int) -> None:
        self.norm1 = LayerNorm(embedding_dim)
        self.attention = CausalSelfAttention(embedding_dim, num_heads, seed + 10)
        self.norm2 = LayerNorm(embedding_dim)
        self.feed_forward = FeedForward(embedding_dim, ff_dim, seed + 20)

    def forward(self, inputs: Matrix) -> list[list[float]]:
        normalized = self.norm1.forward(inputs)
        attended = self.attention.forward(normalized)
        residual = [
            [inputs[t][d] + attended[t][d] for d in range(len(inputs[t]))]
            for t in range(len(inputs))
        ]
        normalized_residual = self.norm2.forward(residual)
        transformed = self.feed_forward.forward(normalized_residual)
        return [
            [residual[t][d] + transformed[t][d] for d in range(len(residual[t]))]
            for t in range(len(residual))
        ]

    def backward(self, output_gradient: Matrix) -> list[list[float]]:
        # The final residual contributes an identity gradient.
        grad_residual = _copy_matrix(output_gradient)
        grad_feed_forward = self.feed_forward.backward(output_gradient)
        grad_norm2 = self.norm2.backward(grad_feed_forward)
        for t in range(len(grad_residual)):
            for d in range(len(grad_residual[t])):
                grad_residual[t][d] += grad_norm2[t][d]

        # The attention residual also contributes an identity gradient.
        grad_attention = self.attention.backward(grad_residual)
        grad_norm1 = self.norm1.backward(grad_attention)
        for t in range(len(grad_residual)):
            for d in range(len(grad_residual[t])):
                grad_residual[t][d] += grad_norm1[t][d]
        return grad_residual

    def zero_grad(self) -> None:
        self.norm1.zero_grad()
        self.attention.zero_grad()
        self.norm2.zero_grad()
        self.feed_forward.zero_grad()

    def parameter_pairs(self) -> list[tuple[list, list]]:
        return (
            self.norm1.parameter_pairs() + self.attention.parameter_pairs()
            + self.norm2.parameter_pairs() + self.feed_forward.parameter_pairs()
        )

    def state_dict(self) -> dict:
        return {
            "norm1": self.norm1.state_dict(),
            "attention": self.attention.state_dict(),
            "norm2": self.norm2.state_dict(),
            "feed_forward": self.feed_forward.state_dict(),
        }

    def load_state_dict(self, state: object, name: str) -> None:
        if not isinstance(state, dict):
            raise ValueError(f"Invalid checkpoint section: {name}.")
        self.norm1.load_state_dict(state.get("norm1"), f"{name}.norm1")
        self.attention.load_state_dict(state.get("attention"), f"{name}.attention")
        self.norm2.load_state_dict(state.get("norm2"), f"{name}.norm2")
        self.feed_forward.load_state_dict(state.get("feed_forward"), f"{name}.feed_forward")


class TransformerLanguageModel:
    """A randomly initialized, trainable, decoder-only Transformer.

    forward(input_ids) predicts one next-token distribution at every input
    position. Inputs must not exceed block_size. All parameters are trained
    from random initialization using manual gradients and clipped SGD.
    """

    FORMAT_VERSION = 1

    def __init__(
        self,
        vocab_size: int,
        block_size: int = 32,
        embedding_dim: int = 32,
        num_heads: int = 4,
        num_layers: int = 2,
        ff_dim: int | None = None,
        seed: int = 101,
    ) -> None:
        if vocab_size < 2:
            raise ValueError("vocab_size must be at least 2.")
        if block_size < 1 or embedding_dim < 1 or num_layers < 1:
            raise ValueError("block_size, embedding_dim, and num_layers must be positive.")
        if num_heads < 1 or embedding_dim % num_heads:
            raise ValueError("embedding_dim must be divisible by num_heads.")
        if ff_dim is None:
            ff_dim = 4 * embedding_dim
        if ff_dim < 1:
            raise ValueError("ff_dim must be positive.")

        self.vocab_size = vocab_size
        self.block_size = block_size
        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.ff_dim = ff_dim
        rng = random.Random(seed)
        self.token_embeddings = [
            [rng.uniform(-0.02, 0.02) for _ in range(embedding_dim)]
            for _ in range(vocab_size)
        ]
        self.position_embeddings = [
            [rng.uniform(-0.02, 0.02) for _ in range(embedding_dim)]
            for _ in range(block_size)
        ]
        self.grad_token_embeddings = _zeros(vocab_size, embedding_dim)
        self.grad_position_embeddings = _zeros(block_size, embedding_dim)
        self.blocks = [
            TransformerBlock(embedding_dim, num_heads, ff_dim, seed + 1000 * (index + 1))
            for index in range(num_layers)
        ]
        self.final_norm = LayerNorm(embedding_dim)
        self.language_model_head = Linear(embedding_dim, vocab_size, seed + 99999)
        self._last_input_ids: list[int] | None = None

    def _validate_ids(self, token_ids: Sequence[int]) -> list[int]:
        if not token_ids:
            raise ValueError("Input token sequence must not be empty.")
        if len(token_ids) > self.block_size:
            raise ValueError("Input sequence is longer than block_size.")
        result = list(token_ids)
        if any(isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < self.vocab_size
               for value in result):
            raise ValueError("Input token ID is outside the model vocabulary.")
        return result

    def forward(self, input_ids: Sequence[int]) -> list[list[float]]:
        ids = self._validate_ids(input_ids)
        hidden = [
            [self.token_embeddings[token_id][d] + self.position_embeddings[position][d]
             for d in range(self.embedding_dim)]
            for position, token_id in enumerate(ids)
        ]
        self._last_input_ids = ids
        for block in self.blocks:
            hidden = block.forward(hidden)
        hidden = self.final_norm.forward(hidden)
        return self.language_model_head.forward(hidden)

    def zero_grad(self) -> None:
        self.grad_token_embeddings = _zeros(self.vocab_size, self.embedding_dim)
        self.grad_position_embeddings = _zeros(self.block_size, self.embedding_dim)
        for block in self.blocks:
            block.zero_grad()
        self.final_norm.zero_grad()
        self.language_model_head.zero_grad()

    def _parameter_pairs(self) -> list[tuple[list, list]]:
        pairs = [
            (self.token_embeddings, self.grad_token_embeddings),
            (self.position_embeddings, self.grad_position_embeddings),
        ]
        for block in self.blocks:
            pairs.extend(block.parameter_pairs())
        pairs.extend(self.final_norm.parameter_pairs())
        pairs.extend(self.language_model_head.parameter_pairs())
        return pairs

    def _apply_gradients(self, learning_rate: float, max_grad_norm: float) -> float:
        squared_norm = 0.0
        for parameter, gradient in self._parameter_pairs():
            squared_norm += _apply_update(parameter, gradient, 0.0, 1.0)
        grad_norm = math.sqrt(squared_norm)
        scale = min(1.0, max_grad_norm / max(grad_norm, 1e-12))
        for parameter, gradient in self._parameter_pairs():
            _apply_update(parameter, gradient, learning_rate, scale)
        return grad_norm

    def train_step(
        self,
        input_ids: Sequence[int],
        target_ids: Sequence[int],
        learning_rate: float = 0.01,
        max_grad_norm: float = 1.0,
    ) -> float:
        ids = self._validate_ids(input_ids)
        targets = list(target_ids)
        if len(targets) != len(ids):
            raise ValueError("target_ids must have the same length as input_ids.")
        if any(isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < self.vocab_size
               for value in targets):
            raise ValueError("Target token ID is outside the model vocabulary.")
        if not math.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("learning_rate must be positive and finite.")
        if not math.isfinite(max_grad_norm) or max_grad_norm <= 0:
            raise ValueError("max_grad_norm must be positive and finite.")

        self.zero_grad()
        logits = self.forward(ids)
        probabilities = [_softmax(row) for row in logits]
        sequence_length = len(ids)
        loss = 0.0
        logit_gradient = _zeros(sequence_length, self.vocab_size)
        for position, target_id in enumerate(targets):
            probability = max(1e-12, probabilities[position][target_id])
            loss -= math.log(probability) / sequence_length
            for token_id, value in enumerate(probabilities[position]):
                logit_gradient[position][token_id] = value / sequence_length
            logit_gradient[position][target_id] -= 1.0 / sequence_length

        hidden_gradient = self.language_model_head.backward(logit_gradient)
        hidden_gradient = self.final_norm.backward(hidden_gradient)
        for block in reversed(self.blocks):
            hidden_gradient = block.backward(hidden_gradient)
        if self._last_input_ids is None:
            raise RuntimeError("Model input cache was lost during backpropagation.")
        for position, token_id in enumerate(self._last_input_ids):
            for dimension in range(self.embedding_dim):
                gradient = hidden_gradient[position][dimension]
                self.grad_token_embeddings[token_id][dimension] += gradient
                self.grad_position_embeddings[position][dimension] += gradient
        self._apply_gradients(learning_rate, max_grad_norm)
        return loss

    def loss(self, input_ids: Sequence[int], target_ids: Sequence[int]) -> float:
        ids = self._validate_ids(input_ids)
        targets = list(target_ids)
        if len(targets) != len(ids):
            raise ValueError("target_ids must have the same length as input_ids.")
        logits = self.forward(ids)
        total = 0.0
        for row, target_id in zip(logits, targets):
            if not 0 <= target_id < self.vocab_size:
                raise ValueError("Target token ID is outside the model vocabulary.")
            total -= math.log(max(1e-12, _softmax(row)[target_id]))
        return total / len(ids)

    @staticmethod
    def _chunks(token_ids: Sequence[int], block_size: int) -> list[tuple[list[int], list[int]]]:
        if len(token_ids) < 2:
            raise ValueError("At least two tokens are required to create next-token examples.")
        chunks = []
        for start in range(0, len(token_ids) - 1, block_size):
            segment = list(token_ids[start:min(start + block_size + 1, len(token_ids))])
            if len(segment) >= 2:
                chunks.append((segment[:-1], segment[1:]))
        return chunks

    def evaluate(self, token_ids: Sequence[int]) -> float:
        chunks = self._chunks(token_ids, self.block_size)
        weighted_loss = 0.0
        count = 0
        for inputs, targets in chunks:
            weighted_loss += self.loss(inputs, targets) * len(inputs)
            count += len(inputs)
        return weighted_loss / count

    def train_batch(
        self,
        batch_inputs: Sequence[Sequence[int]],
        batch_targets: Sequence[Sequence[int]],
        optimizer=None,
        learning_rate: float = 0.001,
        max_grad_norm: float = 1.0,
    ) -> dict[str, float]:
        """Accumulate gradients for several sequences, then update once."""
        from ownai.optim import AdamW

        if not batch_inputs or len(batch_inputs) != len(batch_targets):
            raise ValueError("A batch needs matching, non-empty input and target sequences.")
        checked_inputs = [self._validate_ids(values) for values in batch_inputs]
        checked_targets = [list(values) for values in batch_targets]
        total_tokens = sum(len(values) for values in checked_inputs)
        if any(len(inputs) != len(targets) for inputs, targets in zip(checked_inputs, checked_targets)):
            raise ValueError("Every target sequence must match its input sequence length.")
        if any(
            isinstance(value, bool) or not isinstance(value, int)
            or not 0 <= value < self.vocab_size
            for targets in checked_targets for value in targets
        ):
            raise ValueError("Target token ID is outside the model vocabulary.")
        if optimizer is None:
            optimizer = AdamW()

        self.zero_grad()
        total_loss = 0.0
        for ids, targets in zip(checked_inputs, checked_targets):
            logits = self.forward(ids)
            probabilities = [_softmax(row) for row in logits]
            sequence_length = len(ids)
            logit_gradient = _zeros(sequence_length, self.vocab_size)
            for position, target_id in enumerate(targets):
                probability = max(1e-12, probabilities[position][target_id])
                total_loss -= math.log(probability)
                for token_id, value in enumerate(probabilities[position]):
                    logit_gradient[position][token_id] = value / total_tokens
                logit_gradient[position][target_id] -= 1.0 / total_tokens

            hidden_gradient = self.language_model_head.backward(logit_gradient)
            hidden_gradient = self.final_norm.backward(hidden_gradient)
            for block in reversed(self.blocks):
                hidden_gradient = block.backward(hidden_gradient)
            if self._last_input_ids is None:
                raise RuntimeError("Model input cache was lost during backpropagation.")
            for position, token_id in enumerate(self._last_input_ids):
                for dimension in range(self.embedding_dim):
                    gradient = hidden_gradient[position][dimension]
                    self.grad_token_embeddings[token_id][dimension] += gradient
                    self.grad_position_embeddings[position][dimension] += gradient

        grad_norm = optimizer.step(
            self._parameter_pairs(),
            learning_rate=learning_rate,
            max_grad_norm=max_grad_norm,
        )
        return {"loss": total_loss / total_tokens, "grad_norm": grad_norm}

    def fit(
        self,
        token_ids: Sequence[int],
        epochs: int = 10,
        learning_rate: float = 0.001,
        validation_ids: Sequence[int] | None = None,
        seed: int = 202,
        checkpoint_path: str | Path | None = None,
        batch_size: int = 4,
        optimizer=None,
        start_epoch: int = 0,
        max_grad_norm: float = 1.0,
        checkpoint_metadata: dict | None = None,
    ) -> list[dict[str, float]]:
        """Train with shuffled mini-batches and AdamW; resume by passing optimizer/start_epoch."""
        from ownai.optim import AdamW

        if epochs < 1 or batch_size < 1:
            raise ValueError("epochs and batch_size must be positive.")
        if start_epoch < 0:
            raise ValueError("start_epoch cannot be negative.")
        if optimizer is None:
            optimizer = AdamW()
        chunks = self._chunks(token_ids, self.block_size)
        history: list[dict[str, float]] = []
        for local_epoch in range(epochs):
            absolute_epoch = start_epoch + local_epoch
            order = list(range(len(chunks)))
            random.Random(seed + absolute_epoch).shuffle(order)
            grad_norm_total = 0.0
            batch_count = 0
            for batch_start in range(0, len(order), batch_size):
                selected = [chunks[index] for index in order[batch_start:batch_start + batch_size]]
                metrics = self.train_batch(
                    [sample[0] for sample in selected],
                    [sample[1] for sample in selected],
                    optimizer=optimizer,
                    learning_rate=learning_rate,
                    max_grad_norm=max_grad_norm,
                )
                grad_norm_total += metrics["grad_norm"]
                batch_count += 1

            train_loss = self.evaluate(token_ids)
            row = {
                "epoch": float(absolute_epoch + 1),
                "train_loss": train_loss,
                "mean_grad_norm": grad_norm_total / max(1, batch_count),
                "batches": float(batch_count),
            }
            if validation_ids is not None and len(validation_ids) >= 2:
                row["validation_loss"] = self.evaluate(validation_ids)
            history.append(row)
            if checkpoint_path is not None:
                metadata = dict(checkpoint_metadata or {})
                metadata["completed_epochs"] = absolute_epoch + 1
                metadata["shuffle_seed"] = seed
                self.save(
                    checkpoint_path,
                    optimizer=optimizer,
                    training_state=metadata,
                )
        return history

    def generate_ids(
        self,
        prompt_ids: Sequence[int],
        max_new_tokens: int = 40,
        temperature: float = 0.0,
        seed: int = 303,
    ) -> list[int]:
        generated = list(prompt_ids)
        if not generated:
            raise ValueError("Generation prompt must contain at least one token.")
        if any(isinstance(value, bool) or not isinstance(value, int)
               or not 0 <= value < self.vocab_size for value in generated):
            raise ValueError("Generation prompt contains an invalid token ID.")
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens cannot be negative.")
        if not math.isfinite(temperature) or temperature < 0:
            raise ValueError("temperature must be zero (greedy) or positive.")
        rng = random.Random(seed)
        for _ in range(max_new_tokens):
            context = generated[-self.block_size:]
            logits = self.forward(context)[-1]
            if temperature == 0.0:
                next_id = max(range(self.vocab_size), key=logits.__getitem__)
            else:
                probabilities = _softmax([value / temperature for value in logits])
                draw = rng.random()
                cumulative = 0.0
                next_id = self.vocab_size - 1
                for token_id, probability in enumerate(probabilities):
                    cumulative += probability
                    if draw <= cumulative:
                        next_id = token_id
                        break
            generated.append(next_id)
        return generated

    def generate(
        self,
        tokenizer,
        prompt: str,
        max_new_tokens: int = 40,
        temperature: float = 0.0,
        seed: int = 303,
    ) -> str:
        if tokenizer.vocab_size != self.vocab_size:
            raise ValueError("Tokenizer vocabulary size does not match the model.")
        prompt_ids = tokenizer.encode(prompt)
        generated = self.generate_ids(prompt_ids, max_new_tokens, temperature, seed)
        return tokenizer.decode(generated)

    def state_dict(self) -> dict:
        return {
            "format_version": self.FORMAT_VERSION,
            "config": {
                "vocab_size": self.vocab_size,
                "block_size": self.block_size,
                "embedding_dim": self.embedding_dim,
                "num_heads": self.num_heads,
                "num_layers": self.num_layers,
                "ff_dim": self.ff_dim,
            },
            "token_embeddings": self.token_embeddings,
            "position_embeddings": self.position_embeddings,
            "blocks": [block.state_dict() for block in self.blocks],
            "final_norm": self.final_norm.state_dict(),
            "language_model_head": self.language_model_head.state_dict(),
        }

    def load_state_dict(self, state: object) -> None:
        if not isinstance(state, dict) or state.get("format_version") != self.FORMAT_VERSION:
            raise ValueError("Unsupported or invalid Transformer model state.")
        expected_config = self.state_dict()["config"]
        if state.get("config") != expected_config:
            raise ValueError("Checkpoint model configuration does not match this model.")
        _copy_checked(self.token_embeddings, state.get("token_embeddings"), "token_embeddings")
        _copy_checked(self.position_embeddings, state.get("position_embeddings"), "position_embeddings")
        block_states = state.get("blocks")
        if not isinstance(block_states, list) or len(block_states) != len(self.blocks):
            raise ValueError("Checkpoint Transformer block count is invalid.")
        for index, (block, block_state) in enumerate(zip(self.blocks, block_states)):
            block.load_state_dict(block_state, f"blocks[{index}]")
        self.final_norm.load_state_dict(state.get("final_norm"), "final_norm")
        self.language_model_head.load_state_dict(
            state.get("language_model_head"), "language_model_head"
        )

    def save(
        self,
        path: str | Path,
        optimizer=None,
        training_state: dict | None = None,
    ) -> None:
        """Atomically save model weights plus optional optimizer/resume metadata."""
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "checkpoint_version": 2,
            "model": self.state_dict(),
            "optimizer": optimizer.state_dict() if optimizer is not None else None,
            "training": training_state or {},
        }
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n",
            encoding="utf-8",
        )
        temporary.replace(destination)

    @classmethod
    def _read_checkpoint(cls, path: str | Path) -> tuple[dict, dict | None, dict]:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("Checkpoint root must be a JSON object.")
        if payload.get("checkpoint_version") == 2:
            model_state = payload.get("model")
            optimizer_state = payload.get("optimizer")
            training_state = payload.get("training", {})
            if not isinstance(model_state, dict) or not isinstance(training_state, dict):
                raise ValueError("Checkpoint model or training metadata is invalid.")
            return model_state, optimizer_state, training_state
        # Backward compatibility with version-1 model-only checkpoints.
        return payload, None, {}

    @classmethod
    def load(cls, path: str | Path, seed: int = 101) -> "TransformerLanguageModel":
        model_state, _, _ = cls._read_checkpoint(path)
        config = model_state.get("config")
        if not isinstance(config, dict):
            raise ValueError("Checkpoint is missing its model configuration.")
        model = cls(
            vocab_size=config["vocab_size"],
            block_size=config["block_size"],
            embedding_dim=config["embedding_dim"],
            num_heads=config["num_heads"],
            num_layers=config["num_layers"],
            ff_dim=config["ff_dim"],
            seed=seed,
        )
        model.load_state_dict(model_state)
        return model

    @classmethod
    def load_training_checkpoint(
        cls,
        path: str | Path,
        seed: int = 101,
    ):
        """Return (model, AdamW optimizer, training metadata) for exact resume."""
        from ownai.optim import AdamW

        model_state, optimizer_state, training_state = cls._read_checkpoint(path)
        config = model_state.get("config")
        if not isinstance(config, dict):
            raise ValueError("Checkpoint is missing its model configuration.")
        model = cls(
            vocab_size=config["vocab_size"],
            block_size=config["block_size"],
            embedding_dim=config["embedding_dim"],
            num_heads=config["num_heads"],
            num_layers=config["num_layers"],
            ff_dim=config["ff_dim"],
            seed=seed,
        )
        model.load_state_dict(model_state)
        if optimizer_state is None:
            raise ValueError("This checkpoint has no optimizer state and cannot resume training.")
        if not isinstance(optimizer_state, dict):
            raise ValueError("Checkpoint optimizer state is invalid.")
        optimizer = AdamW(
            beta1=optimizer_state.get("beta1", 0.9),
            beta2=optimizer_state.get("beta2", 0.999),
            epsilon=optimizer_state.get("epsilon", 1e-8),
            weight_decay=optimizer_state.get("weight_decay", 0.01),
        )
        optimizer.load_state_dict(optimizer_state, model._parameter_pairs())
        return model, optimizer, training_state
