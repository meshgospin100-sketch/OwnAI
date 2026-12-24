"""Deterministic character-level tokenizer for OwnAI's first language model."""

from __future__ import annotations

from collections.abc import Iterable


class CharacterTokenizer:
    """Map individual characters to stable integer IDs.

    The vocabulary is built from the supplied training text. Unknown characters
    map to a dedicated token so inference never fails on unseen input.
    """

    UNK = "<unk>"

    def __init__(self, vocabulary: Iterable[str]) -> None:
        characters = sorted(set(vocabulary))
        if self.UNK in characters:
            characters.remove(self.UNK)
        self.tokens = (self.UNK, *characters)
        self.token_to_id = {token: index for index, token in enumerate(self.tokens)}

    @classmethod
    def from_text(cls, text: str) -> "CharacterTokenizer":
        if not text:
            raise ValueError("Cannot build a vocabulary from empty text.")
        return cls(text)

    @property
    def vocab_size(self) -> int:
        return len(self.tokens)

    def encode(self, text: str) -> list[int]:
        unknown_id = self.token_to_id[self.UNK]
        return [self.token_to_id.get(character, unknown_id) for character in text]

    def decode(self, token_ids: Iterable[int]) -> str:
        result: list[str] = []
        for token_id in token_ids:
            if not 0 <= token_id < self.vocab_size:
                raise ValueError(f"Token ID out of range: {token_id}")
            token = self.tokens[token_id]
            if token != self.UNK:
                result.append(token)
        return "".join(result)
