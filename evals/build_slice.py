"""Build the development slice: every gold document plus stratified random distractors.

Run with `python -m evals.build_slice`. The result depends only on the archive, size and seed.
Scores on a slice are optimistic, because gold documents face far fewer distractors than they do
in the full corpus. Use it to prove the pipeline and compare settings, not to report results.
"""

import hashlib
import heapq
import re
from collections import Counter
from collections.abc import Iterable, Mapping
from pathlib import Path

import structlog

from enterprise_search.config import get_settings
from enterprise_search.ingestion.loader import RawFile, iter_corpus_files, parse_document
from enterprise_search.logging_config import configure_logging
from enterprise_search.schemas import Contract, Document, SourceType
from evals.dataset import load_questions

log = structlog.get_logger()

MIN_PER_SOURCE = 40
_DOC_ID = re.compile(rb'"dataset_doc_uuid"\s*:\s*"(dsid_[0-9a-f]{32})"')


class SliceManifest(Contract):
    corpus_commit: str
    seed: int
    documents: int
    gold_documents: int
    corpus_counts: dict[SourceType, int]
    slice_counts: dict[SourceType, int]
    missing_created_at: int
    sha256: str


def allocate(counts: Mapping[SourceType, int], total: int, floor: int) -> dict[SourceType, int]:
    """Split `total` across sources in proportion to size, giving each at least `floor`."""
    quotas = {s: min(floor, n) for s, n in counts.items()}
    remaining = total - sum(quotas.values())
    if remaining < 0:
        raise ValueError(f"cannot give {len(counts)} sources {floor} documents out of {total}")
    population = sum(counts.values())
    shares = {s: remaining * n / population for s, n in counts.items()}
    for s, share in shares.items():
        quotas[s] = min(counts[s], quotas[s] + int(share))
    # Hand out what rounding left over, largest fraction first.
    for s in sorted(shares, key=lambda s: (-(shares[s] % 1), s)):
        if sum(quotas.values()) < total and quotas[s] < counts[s]:
            quotas[s] += 1
    return quotas


def select_documents(
    files: Iterable[RawFile], gold_ids: frozenset[str], size: int, seed: int
) -> tuple[list[Document], Counter[SourceType]]:
    """One streaming pass. Distractors are those with the smallest seeded hash of their ID, so the
    choice does not depend on archive order. Only selected files are fully parsed."""
    budget = size - len(gold_ids)
    if budget < 0:
        raise ValueError(f"slice size {size} is smaller than the {len(gold_ids)} gold documents")

    counts: Counter[SourceType] = Counter()
    available: Counter[SourceType] = Counter()
    gold: dict[str, RawFile] = {}
    heaps: dict[SourceType, list[tuple[int, str, RawFile]]] = {}
    for raw in files:
        ids = _DOC_ID.findall(raw.data)
        if not ids:
            raise ValueError(f"{raw.path}: no dataset_doc_uuid")
        doc_id = ids[-1].decode()
        counts[raw.source_type] += 1
        if doc_id in gold_ids:
            gold[doc_id] = raw
            continue
        available[raw.source_type] += 1
        rank = int.from_bytes(hashlib.sha256(f"{seed}:{doc_id}".encode()).digest()[:8])
        heap = heaps.setdefault(raw.source_type, [])
        if len(heap) < budget:
            heapq.heappush(heap, (-rank, doc_id, raw))
        elif heap and -rank > heap[0][0]:
            heapq.heapreplace(heap, (-rank, doc_id, raw))

    if missing := gold_ids - gold.keys():
        raise ValueError(f"{len(missing)} gold documents not in corpus, e.g. {min(missing)}")

    quotas = allocate(available, budget, MIN_PER_SOURCE)
    chosen = list(gold.values())
    for source, heap in heaps.items():
        chosen += [raw for _, _, raw in sorted(heap, reverse=True)[: quotas[source]]]
    documents = sorted((parse_document(raw) for raw in chosen), key=lambda d: d.doc_id)
    if len({d.doc_id for d in documents}) != len(documents):
        raise ValueError("duplicate doc_id in slice")
    return documents, counts


def write_slice(documents: Iterable[Document], path: Path) -> str:
    """Write atomically, so a crash never leaves a half-written slice. Returns the SHA-256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = "".join(d.model_dump_json() + "\n" for d in documents).encode("utf-8")
    partial = path.with_suffix(".part")
    partial.write_bytes(data)
    partial.replace(path)
    return hashlib.sha256(data).hexdigest()


def main() -> None:
    settings = get_settings()
    configure_logging(settings.log_level)
    questions = load_questions(settings.questions_file)
    gold_ids = frozenset(d for q in questions for d in q.expected_doc_ids)
    log.info("slice_started", questions=len(questions), gold_documents=len(gold_ids))

    documents, counts = select_documents(
        iter_corpus_files(settings.corpus_archive),
        gold_ids,
        settings.slice_size,
        settings.slice_seed,
    )
    manifest = SliceManifest(
        corpus_commit=settings.corpus_commit_file.read_text(encoding="utf-8").strip(),
        seed=settings.slice_seed,
        documents=len(documents),
        gold_documents=len(gold_ids),
        corpus_counts=dict(sorted(counts.items())),
        slice_counts=dict(sorted(Counter(d.source_type for d in documents).items())),
        missing_created_at=sum(d.created_at is None for d in documents),
        sha256=write_slice(documents, settings.slice_file),
    )
    settings.slice_file.with_suffix(".manifest.json").write_text(
        manifest.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    log.info("slice_written", path=str(settings.slice_file), **manifest.model_dump(mode="json"))


if __name__ == "__main__":
    main()
