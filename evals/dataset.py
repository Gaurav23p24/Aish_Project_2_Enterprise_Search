"""Typed access to the benchmark questions."""

from enum import StrEnum
from pathlib import Path

from enterprise_search.schemas import Contract, DocId, NonBlank, SourceType


class QuestionType(StrEnum):
    BASIC = "basic"
    SEMANTIC = "semantic"
    INTRA_DOCUMENT_REASONING = "intra_document_reasoning"
    PROJECT_RELATED = "project_related"
    CONSTRAINED = "constrained"
    CONFLICTING_INFO = "conflicting_info"
    COMPLETENESS = "completeness"
    MISCELLANEOUS = "miscellaneous"
    HIGH_LEVEL = "high_level"
    INFO_NOT_FOUND = "info_not_found"


class EvalQuestion(Contract):
    question_id: NonBlank
    question_type: QuestionType
    source_types: tuple[SourceType, ...]
    question: NonBlank
    expected_doc_ids: tuple[DocId, ...]
    gold_answer: NonBlank
    answer_facts: tuple[NonBlank, ...]


def load_questions(path: Path) -> list[EvalQuestion]:
    with path.open(encoding="utf-8") as lines:
        return [EvalQuestion.model_validate_json(line) for line in lines if line.strip()]
