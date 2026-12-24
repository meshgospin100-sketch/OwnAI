"""OwnAI tokenizers: character-level baseline and trainable byte-pair encoding."""

from __future__ import annotations

import heapq
import json
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path


class CharacterTokenizer:
    """Map individual characters to stable integer IDs."""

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


class BPETokenizer:
    """A small corpus-trained BPE tokenizer implemented with the stdlib.

    Training repeatedly merges the most frequent adjacent token pair.
    This educational implementation operates on Unicode characters (not raw
    UTF-8 bytes) and preserves whitespace as ordinary characters.
    """

    UNK = "<unk>"
    FORMAT_VERSION = 1

    def __init__(self, tokens: Sequence[str], merges: Sequence[tuple[str, str]]) -> None:
        if not tokens or tokens[0] != self.UNK:
            raise ValueError("Vocabulary must begin with the unknown token.")
        if len(set(tokens)) != len(tokens):
            raise ValueError("Vocabulary tokens must be unique.")
        self.tokens = tuple(tokens)
        self.token_to_id = {token: index for index, token in enumerate(self.tokens)}
        self.merges = tuple((str(left), str(right)) for left, right in merges)

    @classmethod
    def train(cls, text: str, vocab_size: int = 256, min_frequency: int = 2) -> "BPETokenizer":
        if not text:
            raise ValueError("Cannot train a tokenizer on empty text.")
        if vocab_size < 2:
            raise ValueError("vocab_size must be at least 2.")
        if min_frequency < 1:
            raise ValueError("min_frequency must be positive.")

        sequences = [list(text)]
        base_characters = sorted(set(text))
        if len(base_characters) + 1 > vocab_size:
            raise ValueError(
                f"vocab_size={vocab_size} is too small for {len(base_characters)} "
                "distinct characters plus the unknown token."
            )

        merges: list[tuple[str, str]] = []
        learned_tokens = set(base_characters)

        while len(learned_tokens) + 1 < vocab_size:
            pair_counts: Counter[tuple[str, str]] = Counter()
            for sequence in sequences:
                pair_counts.update(zip(sequence, sequence[1:]))
            if not pair_counts:
                break

            best_pair, frequency = min(
                pair_counts.items(),
                key=lambda item: (-item[1], item[0]),
            )
            if frequency < min_frequency:
                break

            left, right = best_pair
            merged = left + right
            updated_sequences: list[list[str]] = []
            for sequence in sequences:
                updated: list[str] = []
                index = 0
                while index < len(sequence):
                    if (
                        index + 1 < len(sequence)
                        and sequence[index] == left
                        and sequence[index + 1] == right
                    ):
                        updated.append(merged)
                        index += 2
                    else:
                        updated.append(sequence[index])
                        index += 1
                updated_sequences.append(updated)

            sequences = updated_sequences
            merges.append(best_pair)
            learned_tokens.add(merged)

        ordered_tokens = [cls.UNK, *base_characters]
        ordered_tokens.extend(
            left + right for left, right in merges
            if left + right not in ordered_tokens
        )
        return cls(ordered_tokens, merges)

    @property
    def vocab_size(self) -> int:
        return len(self.tokens)

    def encode_tokens(self, text: str) -> list[str]:
        """Apply learned BPE merges in rank order using a linked-token heap.

        The previous implementation rescanned the entire input once per merge.
        This version schedules only adjacent pairs that can actually merge.
        """
        pieces = [
            self.UNK if character not in self.token_to_id else character
            for character in text
        ]
        if len(pieces) < 2 or not self.merges:
            return pieces

        ranks = {pair: rank for rank, pair in enumerate(self.merges)}
        count = len(pieces)
        previous = [index - 1 for index in range(count)]
        following = [index + 1 for index in range(count)]
        following[-1] = -1
        alive = [True] * count
        # A merged token may only participate in rules learned after its birth.
        birth_rank = [-1] * count
        heap: list[tuple[int, int, int]] = []

        def schedule(left_index: int) -> None:
            if left_index < 0 or not alive[left_index]:
                return
            right_index = following[left_index]
            if right_index < 0 or not alive[right_index]:
                return
            rank = ranks.get((pieces[left_index], pieces[right_index]))
            if rank is not None and rank > max(birth_rank[left_index], birth_rank[right_index]):
                heapq.heappush(heap, (rank, left_index, right_index))

        for index in range(count - 1):
            schedule(index)

        while heap:
            rank, left_index, right_index = heapq.heappop(heap)
            if not alive[left_index] or not alive[right_index]:
                continue
            if following[left_index] != right_index:
                continue
            if ranks.get((pieces[left_index], pieces[right_index])) != rank:
                continue

            pieces[left_index] += pieces[right_index]
            birth_rank[left_index] = rank
            alive[right_index] = False
            next_index = following[right_index]
            following[left_index] = next_index
            if next_index >= 0:
                previous[next_index] = left_index
            schedule(previous[left_index])
            schedule(left_index)

        result: list[str] = []
        index = next((i for i, is_alive in enumerate(alive) if is_alive), -1)
        while index >= 0:
            result.append(pieces[index])
            index = following[index]
        return result

    def encode(self, text: str) -> list[int]:
        unknown_id = self.token_to_id[self.UNK]
        return [self.token_to_id.get(piece, unknown_id) for piece in self.encode_tokens(text)]

    def decode(self, token_ids: Iterable[int]) -> str:
        pieces: list[str] = []
        for token_id in token_ids:
            if not 0 <= token_id < self.vocab_size:
                raise ValueError(f"Token ID out of range: {token_id}")
            piece = self.tokens[token_id]
            if piece != self.UNK:
                pieces.append(piece)
        return "".join(pieces)

    def save(self, path: str | Path) -> None:
        payload = {
            "format_version": self.FORMAT_VERSION,
            "tokens": list(self.tokens),
            "merges": [list(pair) for pair in self.merges],
        }
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> "BPETokenizer":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("format_version") != cls.FORMAT_VERSION:
            raise ValueError("Unsupported tokenizer file format version.")
        merges = payload.get("merges")
        tokens = payload.get("tokens")
        if not isinstance(merges, list) or not isinstance(tokens, list):
            raise ValueError("Tokenizer file is missing tokens or merges.")
        if any(
            not isinstance(pair, list) or len(pair) != 2
            or not all(isinstance(part, str) for part in pair)
            for pair in merges
        ):
            raise ValueError("Tokenizer merge rules are invalid.")
        if not all(isinstance(token, str) for token in tokens):
            raise ValueError("Tokenizer vocabulary is invalid.")
        return cls(tokens, [tuple(pair) for pair in merges])


def main() -> int:
    training_text = (
        "ownai learns from text. ownai learns patterns. "
        "learning language takes data. language models learn patterns. "
    )
    tokenizer = BPETokenizer.train(training_text, vocab_size=64, min_frequency=2)
    sample = "ownai learns language"
    token_ids = tokenizer.encode(sample)

    print("OwnAI BPE tokenizer")
    print(f"Vocabulary size: {tokenizer.vocab_size}")
    print(f"Learned merges: {len(tokenizer.merges)}")
    print(f"Input text: {sample}")
    print(f"Tokens: {tokenizer.encode_tokens(sample)}")
    print(f"Token IDs: {token_ids}")
    print(f"Decoded text: {tokenizer.decode(token_ids)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
