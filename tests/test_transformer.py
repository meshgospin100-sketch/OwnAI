import json

import pytest

from ownai.optim import AdamW
from ownai.tokenizer import CharacterTokenizer
from ownai.transformer import CausalSelfAttention, LayerNorm, TransformerLanguageModel


def _objective(attention, inputs, upstream):
    output = attention.forward(inputs)
    return sum(
        output[t][d] * upstream[t][d]
        for t in range(len(output))
        for d in range(len(output[t]))
    )


@pytest.mark.parametrize(
    "projection_name",
    ["query_projection", "key_projection", "value_projection", "output_projection"],
)
def test_attention_backward_projection_gradients_match_finite_difference(projection_name):
    attention = CausalSelfAttention(embedding_dim=4, num_heads=2, seed=13)
    inputs = [[0.2, -0.1, 0.4, 0.3], [0.5, 0.7, -0.2, 0.1]]
    upstream = [[0.3, -0.2, 0.1, 0.4], [-0.1, 0.2, 0.5, -0.3]]
    attention.forward(inputs)
    attention.zero_grad()
    attention.forward(inputs)
    attention.backward(upstream)
    projection = getattr(attention, projection_name)
    analytic = projection.grad_weights[0][0]

    parameter = projection.weights
    original = parameter[0][0]
    epsilon = 1e-5
    parameter[0][0] = original + epsilon
    plus = _objective(attention, inputs, upstream)
    parameter[0][0] = original - epsilon
    minus = _objective(attention, inputs, upstream)
    parameter[0][0] = original
    numeric = (plus - minus) / (2.0 * epsilon)
    assert analytic == pytest.approx(numeric, rel=2e-3, abs=2e-5)


def test_layer_norm_input_gradient_matches_finite_difference():
    layer = LayerNorm(dimension=4)
    inputs = [[0.2, -0.1, 0.4, 0.3], [0.5, 0.7, -0.2, 0.1]]
    upstream = [[0.3, -0.2, 0.1, 0.4], [-0.1, 0.2, 0.5, -0.3]]
    layer.forward(inputs)
    analytic = layer.backward(upstream)[0][0]

    epsilon = 1e-5
    original = inputs[0][0]

    def objective(value):
        changed = [row[:] for row in inputs]
        changed[0][0] = value
        output = layer.forward(changed)
        return sum(output[t][d] * upstream[t][d] for t in range(2) for d in range(4))

    numeric = (objective(original + epsilon) - objective(original - epsilon)) / (2.0 * epsilon)
    assert analytic == pytest.approx(numeric, rel=2e-5, abs=2e-5)


def test_transformer_logits_are_causal():
    model = TransformerLanguageModel(
        vocab_size=8, block_size=4, embedding_dim=8, num_heads=2,
        num_layers=2, ff_dim=16, seed=5,
    )
    prefix_logits = model.forward([1, 2, 3])[0]
    changed_future_logits = model.forward([1, 6, 7])[0]
    assert prefix_logits == pytest.approx(changed_future_logits)


def test_transformer_trains_and_reduces_loss_on_tiny_repeated_pattern():
    tokenizer = CharacterTokenizer.from_text("abababababababababab")
    token_ids = tokenizer.encode("abababababababababab")
    model = TransformerLanguageModel(
        vocab_size=tokenizer.vocab_size, block_size=4, embedding_dim=8,
        num_heads=2, num_layers=1, ff_dim=16, seed=19,
    )
    initial = model.evaluate(token_ids)
    history = model.fit(token_ids, epochs=35, learning_rate=0.025, seed=2)
    assert history[-1]["train_loss"] < initial


def test_transformer_mini_batch_performs_one_adamw_update():
    model = TransformerLanguageModel(
        vocab_size=6, block_size=3, embedding_dim=8, num_heads=2,
        num_layers=1, ff_dim=12, seed=3,
    )
    optimizer = AdamW(weight_decay=0.0)
    before = model.token_embeddings[1][0]
    result = model.train_batch(
        [[1, 2, 3], [2, 3, 1]],
        [[2, 3, 1], [3, 1, 2]],
        optimizer=optimizer,
        learning_rate=0.001,
    )
    assert result["loss"] > 0
    assert result["grad_norm"] > 0
    assert optimizer.step_count == 1
    assert model.token_embeddings[1][0] != before


def test_transformer_checkpoint_round_trip(tmp_path):
    model = TransformerLanguageModel(
        vocab_size=6, block_size=4, embedding_dim=8, num_heads=2,
        num_layers=1, ff_dim=12, seed=11,
    )
    expected = model.forward([1, 2, 3])
    path = tmp_path / "model.json"
    model.save(path)
    loaded = TransformerLanguageModel.load(path)
    actual = loaded.forward([1, 2, 3])
    for actual_row, expected_row in zip(actual, expected):
        assert actual_row == pytest.approx(expected_row)


def test_training_checkpoint_restores_adamw_and_epoch_metadata(tmp_path):
    tokenizer = CharacterTokenizer.from_text("abababababababab")
    token_ids = tokenizer.encode("abababababababab")
    model = TransformerLanguageModel(
        vocab_size=tokenizer.vocab_size, block_size=2, embedding_dim=8,
        num_heads=2, num_layers=1, ff_dim=12, seed=5,
    )
    optimizer = AdamW(weight_decay=0.01)
    path = tmp_path / "training.json"
    model.fit(
        token_ids, epochs=1, batch_size=2, learning_rate=0.001,
        optimizer=optimizer, checkpoint_path=path,
        checkpoint_metadata={"dataset_sha256": "abc"},
    )
    restored, restored_optimizer, metadata = TransformerLanguageModel.load_training_checkpoint(path)
    assert restored_optimizer.step_count == optimizer.step_count
    assert metadata["completed_epochs"] == 1
    assert metadata["dataset_sha256"] == "abc"
    expected = model.forward([1, 2])
    actual = restored.forward([1, 2])
    for actual_row, expected_row in zip(actual, expected):
        assert actual_row == pytest.approx(expected_row)


def test_checkpoint_rejects_parameter_shape_mismatch(tmp_path):
    model = TransformerLanguageModel(
        vocab_size=6, block_size=4, embedding_dim=8, num_heads=2,
        num_layers=1, ff_dim=12, seed=11,
    )
    path = tmp_path / "model.json"
    model.save(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["model"]["position_embeddings"].pop()
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="shape mismatch"):
        TransformerLanguageModel.load(path)


def test_model_rejects_invalid_inputs():
    model = TransformerLanguageModel(
        vocab_size=5, block_size=2, embedding_dim=4, num_heads=2,
        num_layers=1, ff_dim=8,
    )
    with pytest.raises(ValueError, match="empty"):
        model.forward([])
    with pytest.raises(ValueError, match="block_size"):
        model.forward([1, 2, 3])
    with pytest.raises(ValueError, match="same length"):
        model.train_step([1, 2], [2], learning_rate=0.01)
