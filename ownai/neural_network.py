"""A tiny neural network implemented from scratch with Python's standard library.

Architecture: 2 inputs -> 4 sigmoid hidden neurons -> 1 sigmoid output.
The example trains on XOR using binary cross-entropy and backpropagation.
This is a learning exercise, not the OwnAI language model.
"""

from __future__ import annotations

import math
import random
from typing import Sequence

Vector = Sequence[float]
Example = tuple[Vector, float]


def _sigmoid(value: float) -> float:
    """Numerically stable sigmoid for the small values used by this demo."""
    value = max(-60.0, min(60.0, value))
    return 1.0 / (1.0 + math.exp(-value))


class NeuralNetwork:
    """A trainable 2-4-1 multilayer perceptron with manual backpropagation."""

    def __init__(self, seed: int = 7) -> None:
        rng = random.Random(seed)
        self.input_size = 2
        self.hidden_size = 4
        self.w1 = [
            [rng.uniform(-1.0, 1.0) for _ in range(self.input_size)]
            for _ in range(self.hidden_size)
        ]
        self.b1 = [0.0 for _ in range(self.hidden_size)]
        self.w2 = [rng.uniform(-1.0, 1.0) for _ in range(self.hidden_size)]
        self.b2 = 0.0

    @staticmethod
    def _validate_input(inputs: Vector) -> None:
        if len(inputs) != 2:
            raise ValueError("This network expects exactly 2 input values.")
        if not all(math.isfinite(float(value)) for value in inputs):
            raise ValueError("Input values must be finite numbers.")

    def forward(self, inputs: Vector) -> tuple[list[float], float]:
        """Return hidden activations and the output probability."""
        self._validate_input(inputs)
        hidden = [
            _sigmoid(sum(weight * float(value) for weight, value in zip(row, inputs)) + bias)
            for row, bias in zip(self.w1, self.b1)
        ]
        output = _sigmoid(sum(weight * value for weight, value in zip(self.w2, hidden)) + self.b2)
        return hidden, output

    def predict(self, inputs: Vector) -> float:
        """Return the network's output probability, between 0 and 1."""
        return self.forward(inputs)[1]

    @staticmethod
    def _validate_dataset(dataset: Sequence[Example]) -> None:
        if not dataset:
            raise ValueError("Training dataset cannot be empty.")
        for inputs, target in dataset:
            NeuralNetwork._validate_input(inputs)
            if target not in (0, 0.0, 1, 1.0):
                raise ValueError("Targets must be either 0 or 1.")

    def loss(self, dataset: Sequence[Example]) -> float:
        """Calculate mean binary cross-entropy over a dataset."""
        self._validate_dataset(dataset)
        total = 0.0
        epsilon = 1e-12
        for inputs, target in dataset:
            prediction = min(1.0 - epsilon, max(epsilon, self.predict(inputs)))
            total -= float(target) * math.log(prediction)
            total -= (1.0 - float(target)) * math.log(1.0 - prediction)
        return total / len(dataset)

    def train(
        self,
        dataset: Sequence[Example],
        epochs: int = 10_000,
        learning_rate: float = 0.8,
    ) -> float:
        """Train with online stochastic gradient descent; return final mean loss."""
        self._validate_dataset(dataset)
        if epochs <= 0:
            raise ValueError("epochs must be greater than zero.")
        if not math.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("learning_rate must be a positive finite number.")

        for _ in range(epochs):
            for inputs, target in dataset:
                hidden, output = self.forward(inputs)

                # For sigmoid output + binary cross-entropy, dL/dz_output = output - target.
                output_delta = output - float(target)
                previous_output_weights = self.w2[:]

                for index in range(self.hidden_size):
                    self.w2[index] -= learning_rate * output_delta * hidden[index]
                self.b2 -= learning_rate * output_delta

                # Backpropagate the error into each hidden neuron.
                for index in range(self.hidden_size):
                    activation = hidden[index]
                    hidden_delta = (
                        output_delta
                        * previous_output_weights[index]
                        * activation
                        * (1.0 - activation)
                    )
                    for input_index in range(self.input_size):
                        self.w1[index][input_index] -= (
                            learning_rate * hidden_delta * float(inputs[input_index])
                        )
                    self.b1[index] -= learning_rate * hidden_delta

        return self.loss(dataset)


XOR_DATA: tuple[Example, ...] = (
    ((0.0, 0.0), 0.0),
    ((0.0, 1.0), 1.0),
    ((1.0, 0.0), 1.0),
    ((1.0, 1.0), 0.0),
)


def main() -> int:
    """Train the first network and print its predictions."""
    network = NeuralNetwork(seed=7)
    initial_loss = network.loss(XOR_DATA)
    final_loss = network.train(XOR_DATA, epochs=10_000, learning_rate=0.8)

    print("OwnAI first neural network — XOR learning experiment")
    print(f"Initial loss: {initial_loss:.6f}")
    print(f"Final loss:   {final_loss:.6f}")
    print()
    for inputs, target in XOR_DATA:
        probability = network.predict(inputs)
        predicted_class = int(probability >= 0.5)
        print(
            f"input={tuple(int(value) for value in inputs)} "
            f"target={int(target)} probability={probability:.6f} "
            f"prediction={predicted_class}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
