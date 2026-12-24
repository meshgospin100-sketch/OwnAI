import pytest

from ownai.tokenizer import BPETokenizer, CharacterTokenizer


def test_character_tokenizer_round_trip():
    tokenizer = CharacterTokenizer.from_text("hello ownai")
    assert tokenizer.decode(tokenizer.encode("hello ownai")) == "hello ownai"


def test_bpe_learns_repeated_pairs_and_round_trips():
    tokenizer = BPETokenizer.train("abababab abababab", vocab_size=12, min_frequency=2)
    text = "abab ab"
    assert tokenizer.decode(tokenizer.encode(text)) == text
    assert len(tokenizer.merges) > 0
    assert any(len(token) > 1 for token in tokenizer.tokens)


def test_bpe_encodes_unknown_characters_as_unknown():
    tokenizer = BPETokenizer.train("abcabc", vocab_size=8)
    encoded = tokenizer.encode("z")
    assert encoded == [tokenizer.token_to_id[tokenizer.UNK]]


def test_bpe_save_and_load_preserves_encoding(tmp_path):
    tokenizer = BPETokenizer.train("hello hello language language", vocab_size=24)
    path = tmp_path / "tokenizer.json"
    tokenizer.save(path)
    restored = BPETokenizer.load(path)
    sample = "hello language!"
    assert restored.encode(sample) == tokenizer.encode(sample)
    assert restored.decode(restored.encode(sample)) == "hello language"


def test_bpe_rejects_too_small_vocabulary():
    with pytest.raises(ValueError, match="too small"):
        BPETokenizer.train("abcd", vocab_size=3)


def test_bpe_rejects_invalid_token_ids():
    tokenizer = BPETokenizer.train("abcabc", vocab_size=8)
    with pytest.raises(ValueError, match="out of range"):
        tokenizer.decode([tokenizer.vocab_size])



def test_bpe_heap_encoder_matches_sequential_merge_reference():
    tokenizer = BPETokenizer.train(
        "abababababab xyzxyzxyz hello hello hello",
        vocab_size=32,
        min_frequency=2,
    )

    def reference(text):
        pieces = [
            tokenizer.UNK if character not in tokenizer.token_to_id else character
            for character in text
        ]
        for left, right in tokenizer.merges:
            merged = left + right
            updated = []
            index = 0
            while index < len(pieces):
                if (
                    index + 1 < len(pieces)
                    and pieces[index] == left
                    and pieces[index + 1] == right
                ):
                    updated.append(merged)
                    index += 2
                else:
                    updated.append(pieces[index])
                    index += 1
            pieces = updated
        return pieces

    for sample in ("ababab", "xyzxyz", "hello hello", "unseen!", "aababbxyz"):
        assert tokenizer.encode_tokens(sample) == reference(sample)
