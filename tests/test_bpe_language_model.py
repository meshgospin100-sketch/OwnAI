from ownai.language_model import DEMO_TEXT, TinyLanguageModel
from ownai.tokenizer import BPETokenizer


def make_bpe_model():
    tokenizer = BPETokenizer.train(DEMO_TEXT, vocab_size=48, min_frequency=2)
    token_ids = tokenizer.encode(DEMO_TEXT)
    model = TinyLanguageModel(
        tokenizer.vocab_size, embedding_dim=12, context_window=4, seed=23
    )
    return tokenizer, token_ids, model


def test_bpe_token_ids_fit_language_model_vocabulary():
    tokenizer, token_ids, model = make_bpe_model()
    assert token_ids
    assert all(0 <= token_id < tokenizer.vocab_size for token_id in token_ids)
    assert model.vocab_size == tokenizer.vocab_size


def test_bpe_training_reduces_next_token_loss():
    _, token_ids, model = make_bpe_model()
    initial_loss = model.loss(token_ids)
    final_loss = model.train(token_ids, epochs=500, learning_rate=0.05)
    assert final_loss < initial_loss


def test_bpe_model_generates_decodable_text():
    tokenizer, _, model = make_bpe_model()
    generated = model.generate(tokenizer, "ownai", max_new_tokens=8)
    assert generated.startswith("ownai")
    assert isinstance(generated, str)


def test_bpe_model_uses_configured_context_window():
    tokenizer, token_ids, model = make_bpe_model()
    assert model.context_window == 4
    assert model.input_dim == model.embedding_dim * 4
    assert len(model.position_embeddings) == 4
    assert model.loss(token_ids) > 0
