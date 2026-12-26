import json
from pathlib import Path

import pytest

from enterprise_search.config import Settings
from evals.dataset import QuestionType, load_questions


def test_load_questions(tmp_path: Path) -> None:
    record = {
        "question_id": "qst_0481",
        "question_type": "info_not_found",
        "source_types": [],
        "question": "Which accounts?",
        "expected_doc_ids": [],
        "gold_answer": "Not available.",
        "answer_facts": ["States that it is not available."],
    }
    path = tmp_path / "q.jsonl"
    path.write_text(json.dumps(record) + "\n\n", encoding="utf-8")
    [question] = load_questions(path)
    assert question.question_type is QuestionType.INFO_NOT_FOUND
    assert question.expected_doc_ids == ()


def test_api_keys_are_masked_and_blank_means_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret")
    monkeypatch.setenv("COHERE_API_KEY", "")
    settings = Settings(_env_file=None)
    assert "sk-secret" not in repr(settings)
    assert settings.cohere_api_key is None
