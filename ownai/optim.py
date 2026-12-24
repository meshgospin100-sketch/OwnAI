"""AdamW optimizer with global gradient clipping for OwnAI's list-based model."""

from __future__ import annotations

import math
from collections.abc import Sequence


def _zeros_like(value: list) -> list:
    return [
        _zeros_like(item) if isinstance(item, list) else 0.0
        for item in value
    ]


def _copy_numeric_tree(target: list, source: object, name: str) -> None:
    if not isinstance(source, list) or len(target) != len(source):
        raise ValueError(f"Optimizer state shape mismatch: {name}.")
    for index, (target_value, source_value) in enumerate(zip(target, source)):
        if isinstance(target_value, list):
            _copy_numeric_tree(target_value, source_value, f"{name}[{index}]")
        else:
            if isinstance(source_value, bool) or not isinstance(source_value, (int, float)):
                raise ValueError(f"Optimizer state is not numeric: {name}[{index}].")
            value = float(source_value)
            if not math.isfinite(value):
                raise ValueError(f"Optimizer state is not finite: {name}[{index}].")
            target[index] = value


def _sum_squares(value: list) -> float:
    total = 0.0
    for item in value:
        if isinstance(item, list):
            total += _sum_squares(item)
        else:
            if not math.isfinite(item):
                raise FloatingPointError("A model gradient became non-finite.")
            total += item * item
    return total


def _adam_update(
    parameter: list,
    gradient: list,
    first_moment: list,
    second_moment: list,
    learning_rate: float,
    beta1: float,
    beta2: float,
    epsilon: float,
    weight_decay: float,
    clip_scale: float,
    correction1: float,
    correction2: float,
    decay_matrix: bool,
) -> None:
    for index, value in enumerate(parameter):
        grad = gradient[index]
        if isinstance(value, list):
            _adam_update(
                value, grad, first_moment[index], second_moment[index],
                learning_rate, beta1, beta2, epsilon, weight_decay,
                clip_scale, correction1, correction2, decay_matrix,
            )
            continue
        clipped = grad * clip_scale
        m = beta1 * first_moment[index] + (1.0 - beta1) * clipped
        v = beta2 * second_moment[index] + (1.0 - beta2) * clipped * clipped
        first_moment[index] = m
        second_moment[index] = v
        m_hat = m / correction1
        v_hat = v / correction2
        if decay_matrix:
            value *= 1.0 - learning_rate * weight_decay
        parameter[index] = value - learning_rate * m_hat / (math.sqrt(v_hat) + epsilon)


class AdamW:
    """Adam with decoupled weight decay and global gradient clipping.

    Weight decay is applied to matrix parameters (weights and embeddings), not
    one-dimensional biases or normalization scale/offset vectors.
    """

    FORMAT_VERSION = 1

    def __init__(
        self,
        beta1: float = 0.9,
        beta2: float = 0.999,
        epsilon: float = 1e-8,
        weight_decay: float = 0.01,
    ) -> None:
        if not 0.0 <= beta1 < 1.0 or not 0.0 <= beta2 < 1.0:
            raise ValueError("AdamW beta values must be in [0, 1).")
        if not math.isfinite(epsilon) or epsilon <= 0.0:
            raise ValueError("AdamW epsilon must be positive and finite.")
        if not math.isfinite(weight_decay) or weight_decay < 0.0:
            raise ValueError("Weight decay must be non-negative and finite.")
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self.weight_decay = weight_decay
        self.step_count = 0
        self.first_moments: list[list] = []
        self.second_moments: list[list] = []

    def step(
        self,
        parameter_pairs: Sequence[tuple[list, list]],
        learning_rate: float = 0.001,
        max_grad_norm: float = 1.0,
    ) -> float:
        if not math.isfinite(learning_rate) or learning_rate <= 0.0:
            raise ValueError("Learning rate must be positive and finite.")
        if not math.isfinite(max_grad_norm) or max_grad_norm <= 0.0:
            raise ValueError("max_grad_norm must be positive and finite.")
        if not parameter_pairs:
            raise ValueError("AdamW needs at least one parameter group.")

        if not self.first_moments:
            self.first_moments = [_zeros_like(parameter) for parameter, _ in parameter_pairs]
            self.second_moments = [_zeros_like(parameter) for parameter, _ in parameter_pairs]
        if len(parameter_pairs) != len(self.first_moments):
            raise ValueError("Model parameter count does not match AdamW state.")

        squared_norm = 0.0
        for parameter, gradient in parameter_pairs:
            squared_norm += _sum_squares(gradient)
        grad_norm = math.sqrt(squared_norm)
        clip_scale = min(1.0, max_grad_norm / max(grad_norm, 1e-12))

        self.step_count += 1
        correction1 = 1.0 - self.beta1 ** self.step_count
        correction2 = 1.0 - self.beta2 ** self.step_count
        for index, (parameter, gradient) in enumerate(parameter_pairs):
            if len(parameter) != len(gradient):
                raise ValueError("Parameter and gradient shapes do not match.")
            decay_matrix = bool(parameter) and isinstance(parameter[0], list)
            _adam_update(
                parameter, gradient,
                self.first_moments[index], self.second_moments[index],
                learning_rate, self.beta1, self.beta2, self.epsilon,
                self.weight_decay, clip_scale, correction1, correction2,
                decay_matrix,
            )
        return grad_norm

    def state_dict(self) -> dict:
        return {
            "format_version": self.FORMAT_VERSION,
            "step_count": self.step_count,
            "beta1": self.beta1,
            "beta2": self.beta2,
            "epsilon": self.epsilon,
            "weight_decay": self.weight_decay,
            "first_moments": self.first_moments,
            "second_moments": self.second_moments,
        }

    def load_state_dict(
        self,
        state: object,
        parameter_pairs: Sequence[tuple[list, list]],
    ) -> None:
        if not isinstance(state, dict) or state.get("format_version") != self.FORMAT_VERSION:
            raise ValueError("Unsupported or invalid AdamW checkpoint.")
        for name, current in (
            ("beta1", self.beta1),
            ("beta2", self.beta2),
            ("epsilon", self.epsilon),
            ("weight_decay", self.weight_decay),
        ):
            stored = state.get(name)
            if not isinstance(stored, (int, float)) or float(stored) != current:
                raise ValueError(f"AdamW checkpoint setting does not match: {name}.")
        step_count = state.get("step_count")
        if isinstance(step_count, bool) or not isinstance(step_count, int) or step_count < 0:
            raise ValueError("AdamW checkpoint step_count is invalid.")

        first = state.get("first_moments")
        second = state.get("second_moments")
        if not isinstance(first, list) or not isinstance(second, list):
            raise ValueError("AdamW checkpoint is missing moment arrays.")
        if len(first) != len(parameter_pairs) or len(second) != len(parameter_pairs):
            raise ValueError("AdamW checkpoint parameter count does not match the model.")

        self.first_moments = [_zeros_like(parameter) for parameter, _ in parameter_pairs]
        self.second_moments = [_zeros_like(parameter) for parameter, _ in parameter_pairs]
        for index in range(len(parameter_pairs)):
            _copy_numeric_tree(self.first_moments[index], first[index], f"first_moments[{index}]")
            _copy_numeric_tree(self.second_moments[index], second[index], f"second_moments[{index}]")
        self.step_count = step_count
