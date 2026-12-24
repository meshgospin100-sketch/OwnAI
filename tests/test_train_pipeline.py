import pytest

from ownai.train import load_documents, split_documents, split_text


def test_split_text_is_deterministic_and_keeps_both_parts():
    train, validation = split_text("abcdefghij")
    assert train == "abcdefgh"
    assert validation == "ij"


def test_split_text_rejects_too_short_text():
    with pytest.raises(ValueError, match="four"):
        split_text("abc")


def test_three_way_document_split_is_repeatable_and_non_overlapping():
    documents = [f"document-{index}" for index in range(10)]
    first = split_documents(documents, seed=7)
    second = split_documents(documents, seed=7)
    assert first == second
    train, validation, test = [set(part.split("\n\n")) for part in first]
    assert train and validation and test
    assert train.isdisjoint(validation)
    assert train.isdisjoint(test)
    assert validation.isdisjoint(test)


def test_three_way_split_falls_back_to_text_for_one_document():
    train, validation, test = split_documents(["abcdefghij" * 10])
    assert len(train) > len(validation)
    assert validation
    assert test
    assert train + validation + test == "abcdefghij" * 10


def test_load_documents_splits_paragraphs_and_skips_exact_duplicates(tmp_path):
    first = tmp_path / "first.txt"
    second = tmp_path / "second.txt"
    first.write_text("alpha paragraph\n\nbeta paragraph\n\ngamma paragraph", encoding="utf-8")
    second.write_text("beta paragraph", encoding="utf-8")
    documents, metadata = load_documents([first, second])
    assert documents == ["alpha paragraph", "beta paragraph", "gamma paragraph"]
    assert metadata["file_count"] == 2
    assert metadata["duplicate_documents_skipped"] == 1


def test_load_documents_enforces_total_corpus_limit(tmp_path):
    path = tmp_path / "large.txt"
    path.write_text("a" * 100, encoding="utf-8")
    with pytest.raises(ValueError, match="exceeds"):
        load_documents([path], max_corpus_bytes=20)


def test_load_documents_rejects_invalid_utf8(tmp_path):
    path = tmp_path / "invalid.txt"
    path.write_bytes(b"\xff\xfe")
    with pytest.raises(ValueError, match="UTF-8"):
        load_documents([path])
