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



def test_cli_trains_then_resumes_with_adamw_state(tmp_path):
    from ownai.train import main
    from ownai.transformer import TransformerLanguageModel

    corpus = tmp_path / "corpus.txt"
    corpus.write_text(
        "First paragraph has enough words for a training example.\n\n"
        "Second paragraph adds several more words for training.\n\n"
        "Third paragraph is kept for validation and evaluation.\n\n"
        "Fourth paragraph is the final held-out test document.",
        encoding="utf-8",
    )
    checkpoint = tmp_path / "model.json"
    tokenizer = tmp_path / "tokenizer.json"
    metrics_csv = tmp_path / "metrics.csv"
    metrics_json = tmp_path / "summary.json"
    arguments = [
        "--text-file", str(corpus),
        "--epochs", "1",
        "--learning-rate", "0.001",
        "--batch-size", "2",
        "--block-size", "2",
        "--embedding-dim", "4",
        "--heads", "2",
        "--layers", "1",
        "--ff-dim", "8",
        "--vocab-size", "32",
        "--max-new-tokens", "0",
        "--checkpoint", str(checkpoint),
        "--tokenizer-output", str(tokenizer),
        "--metrics-csv", str(metrics_csv),
        "--metrics-json", str(metrics_json),
    ]

    assert main(arguments) == 0
    first_model, first_optimizer, first_metadata = TransformerLanguageModel.load_training_checkpoint(checkpoint)
    first_steps = first_optimizer.step_count
    assert first_metadata["completed_epochs"] == 1
    assert first_steps > 0

    assert main(arguments + ["--resume"]) == 0
    resumed_model, resumed_optimizer, resumed_metadata = TransformerLanguageModel.load_training_checkpoint(checkpoint)
    assert resumed_metadata["completed_epochs"] == 2
    assert resumed_optimizer.step_count > first_steps
    assert resumed_model.block_size == first_model.block_size
    assert metrics_csv.exists()
    assert metrics_json.exists()
