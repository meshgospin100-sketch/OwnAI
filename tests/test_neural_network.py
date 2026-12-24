import pytest

from ownai.neural_network import NeuralNetwork, XOR_DATA


def test_forward_pass_returns_four_hidden_values_and_probability():
    network = NeuralNetwork(seed=7)

    hidden, output = network.forward((0.0, 1.0))

    assert len(hidden) == 4
    assert all(0.0 < value < 1.0 for value in hidden)
    assert 0.0 < output < 1.0


def test_network_learns_xor_from_random_initialization():
    network = NeuralNetwork(seed=7)

    network.train(XOR_DATA, epochs=10_000, learning_rate=0.8)

    for inputs, target in XOR_DATA:
        prediction = network.predict(inputs)
        assert (prediction >= 0.5) == bool(target)


def test_training_reduces_xor_loss():
    network = NeuralNetwork(seed=7)
    initial_loss = network.loss(XOR_DATA)

    final_loss = network.train(XOR_DATA, epochs=10_000, learning_rate=0.8)

    assert final_loss < initial_loss
    assert final_loss < 0.01


def test_network_rejects_wrong_input_size():
    network = NeuralNetwork()

    with pytest.raises(ValueError, match="exactly 2"):
        network.predict((1.0,))


def test_same_seed_produces_same_initial_predictions():
    first = NeuralNetwork(seed=19)
    second = NeuralNetwork(seed=19)

    assert [first.predict(row[0]) for row in XOR_DATA] == [
        second.predict(row[0]) for row in XOR_DATA
    ]
