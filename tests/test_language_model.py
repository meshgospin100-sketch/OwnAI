import pytest

from ownai.language_model import DEMO_TEXT, TinyLanguageModel
from ownai.tokenizer import CharacterTokenizer


def test_tokenizer_round_trip_for_known_characters():
    tokenizer = CharacterTokenizer.from_text("hello ownai")
    assert tokenizer.decode(tokenizer.encode("hello ownai")) == "hello ownai"


def test_tokenizer_maps_unknown_characters_to_unknown_token():
    tokenizer = CharacterTokenizer.from_text("abc")
    encoded = tokenizer.encode("z")
    assert encoded == [tokenizer.token_to_id[tokenizer.UNK]]
    assert tokenizer.decode(encoded) == ""


def test_model_outputs_valid_probability_distribution():
    tokenizer = CharacterTokenizer.from_text(DEMO_TEXT)
    model = TinyLanguageModel(tokenizer.vocab_size, embedding_dim=8, seed=5)
    probabilities = model.predict_next(tokenizer.encode("o")[0])
    assert len(probabilities) == tokenizer.vocab_size
    assert all(0.0 <= value <= 1.0 for value in probabilities)
    assert sum(probabilities) == pytest.approx(1.0)


def test_training_reduces_next_character_loss():
    tokenizer = CharacterTokenizer.from_text(DEMO_TEXT)
    ids = tokenizer.encode(DEMO_TEXT)
    model = TinyLanguageModel(tokenizer.vocab_size, embedding_dim=12, seed=23)
    initial_loss = model.loss(ids)
    final_loss = model.train(ids, epochs=500, learning_rate=0.05)
    assert final_loss < initial_loss


def test_generation_preserves_prompt_and_returns_text():
    tokenizer = CharacterTokenizer.from_text(DEMO_TEXT)
    model = TinyLanguageModel(tokenizer.vocab_size, embedding_dim=8, seed=5)
    generated = model.generate(tokenizer, "ownai", max_new_tokens=10)
    assert generated.startswith("ownai")
    assert len(generated) >= 5


def test_model_rejects_out_of_range_token():
    model = TinyLanguageModel(vocab_size=3)
    with pytest.raises(ValueError, match="outside"):
        model.predict_next(3)


def test_context_window_uses_multiple_previous_tokens():
    model = TinyLanguageModel(vocab_size=8, embedding_dim=4, context_window=3, seed=9)
    first = model.predict_next([1, 2, 3])
    second = model.predict_next([4, 2, 3])
    assert first != second


def test_context_is_truncated_to_configured_window():
    model = TinyLanguageModel(vocab_size=8, embedding_dim=4, context_window=2, seed=9)
    assert model.predict_next([1, 2, 3]) == model.predict_next([2, 3])


def test_context_window_must_be_positive():
    with pytest.raises(ValueError, match="context_window"):
        TinyLanguageModel(vocab_size=8, context_window=0)


def test_model_has_one_position_vector_per_context_slot():
    model = TinyLanguageModel(vocab_size=8, embedding_dim=5, context_window=3, seed=9)
    assert len(model.position_embeddings) == 3
    assert all(len(vector) == 5 for vector in model.position_embeddings)


def test_position_embeddings_affect_predictions():
    model = TinyLanguageModel(vocab_size=8, embedding_dim=4, context_window=2, seed=9)
    before = model.predict_next([1, 2])
    model.position_embeddings[0][0] += 1.0
    after = model.predict_next([1, 2])
    assert before != after


def test_training_updates_position_embeddings():
    model = TinyLanguageModel(vocab_size=5, embedding_dim=4, context_window=2, seed=9)
    before = [vector[:] for vector in model.position_embeddings]
    model.train([1, 2, 3, 4, 1, 2], epochs=2, learning_rate=0.05)
    assert model.position_embeddings != before
