import pytest

from ownai.train import split_text


def test_split_text_is_deterministic_and_keeps_both_parts():
    train, validation = split_text("abcdefghij")
    assert train == "abcdefgh"
    assert validation == "ij"


def test_split_text_rejects_too_short_text():
    with pytest.raises(ValueError, match="four"):
        split_text("abc")
