import pytest

from ownai.self_attention import CausalSelfAttention


def test_attention_output_shape_matches_input_shape():
    attention = CausalSelfAttention(embedding_dim=4, num_heads=2)
    output = attention.forward([[1.0, 0.0, 0.5, -0.5], [0.0, 1.0, -0.5, 0.5]])
    assert len(output) == 2
    assert all(len(vector) == 4 for vector in output)


def test_attention_weights_are_normalized_and_causal():
    attention = CausalSelfAttention(embedding_dim=4, num_heads=2)
    attention.forward([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
    ])
    for head in attention.last_attention_weights:
        for position, row in enumerate(head):
            assert sum(row) == pytest.approx(1.0)
            assert all(weight == 0.0 for weight in row[position + 1:])


def test_future_tokens_cannot_change_earlier_outputs():
    attention = CausalSelfAttention(embedding_dim=4, num_heads=2, seed=7)
    prefix = [[0.2, 0.4, -0.1, 0.3], [0.7, -0.2, 0.5, 0.1]]
    first = attention.forward(prefix)
    second = attention.forward(prefix + [[100.0, -100.0, 50.0, 25.0]])
    assert first == second[:len(prefix)]


def test_attention_rejects_bad_dimensions():
    with pytest.raises(ValueError, match="divisible"):
        CausalSelfAttention(embedding_dim=5, num_heads=2)


def test_attention_rejects_empty_or_malformed_input():
    attention = CausalSelfAttention(embedding_dim=4, num_heads=2)
    with pytest.raises(ValueError, match="empty"):
        attention.forward([])
    with pytest.raises(ValueError, match="embedding_dim"):
        attention.forward([[1.0, 2.0]])
