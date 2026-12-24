import math

import pytest

from ownai.optim import AdamW


def test_adamw_updates_parameters_and_tracks_steps():
    parameters = [[1.0, -2.0], [0.5, 0.8]]
    gradients = [[0.2, -0.4], [0.1, 0.3]]
    optimizer = AdamW(weight_decay=0.0)
    norm = optimizer.step([(parameters, gradients)], learning_rate=0.01)
    assert norm == pytest.approx(math.sqrt(0.04 + 0.16 + 0.01 + 0.09))
    assert parameters != [[1.0, -2.0], [0.5, 0.8]]
    assert optimizer.step_count == 1


def test_adamw_state_round_trip_preserves_moments():
    parameters = [[1.0, -2.0], [0.5, 0.8]]
    gradients = [[0.2, -0.4], [0.1, 0.3]]
    optimizer = AdamW(weight_decay=0.0)
    optimizer.step([(parameters, gradients)], learning_rate=0.01)

    restored = AdamW(weight_decay=0.0)
    restored.load_state_dict(optimizer.state_dict(), [(parameters, gradients)])
    assert restored.step_count == optimizer.step_count
    assert restored.first_moments == optimizer.first_moments
    assert restored.second_moments == optimizer.second_moments


def test_adamw_rejects_non_finite_gradients():
    optimizer = AdamW()
    with pytest.raises(FloatingPointError, match="non-finite"):
        optimizer.step([([[1.0]], [[float("nan")]])])


def test_adamw_rejects_invalid_hyperparameters():
    with pytest.raises(ValueError, match="beta"):
        AdamW(beta1=1.0)
    with pytest.raises(ValueError, match="Weight decay"):
        AdamW(weight_decay=-0.1)
