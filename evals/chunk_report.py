"""Dry run of the chunker over the development slice: no API keys, nothing is written.

Run with `python -m evals.chunk_report`.
"""

import sys
from collections import defaultdict
from collections.abc import Mapping, Sequence

from enterprise_search.config import get_settings
from enterprise_search.ingestion.chunker import Chunker
from enterprise_search.ingestion.loader import read_documents


def percentile(ordered: Sequence[int], percent: int) -> int:
    """Nearest-rank percentile of already sorted values."""
    return ordered[max(0, -(-percent * len(ordered) // 100) - 1)]


def format_report(documents: Mapping[str, int], tokens: Mapping[str, Sequence[int]]) -> str:
    row = "{:<14}{:>7}{:>8}{:>12}{:>7}{:>7}{:>7}{:>7}{:>11}".format
    lines = [row("source", "docs", "chunks", "chunks/doc", "min", "p50", "p95", "max", "tokens")]
    lines.append("-" * len(lines[0]))
    everything = sorted(count for counts in tokens.values() for count in counts)
    rows = [(source, documents[source], sorted(tokens[source])) for source in sorted(tokens)]
    for name, docs, counts in [*rows, ("TOTAL", sum(documents.values()), everything)]:
        spread = (counts[0], percentile(counts, 50), percentile(counts, 95), counts[-1])
        ratio = f"{len(counts) / docs:.1f}"
        lines.append(row(name, docs, len(counts), ratio, *spread, f"{sum(counts):,}"))
    return "\n".join(lines) + "\n"


def main() -> None:
    settings = get_settings()
    chunker = Chunker.from_settings(settings)
    documents: dict[str, int] = defaultdict(int)
    tokens: dict[str, list[int]] = defaultdict(list)
    for document in read_documents(settings.slice_file):
        documents[document.source_type] += 1
        tokens[document.source_type] += [c.token_count for c in chunker.chunk(document)]
    if not tokens:
        raise SystemExit(f"no documents in {settings.slice_file}")
    sys.stdout.write(
        f"max_tokens={settings.chunk_max_tokens} overlap_tokens={settings.chunk_overlap_tokens}\n"
    )
    sys.stdout.write(format_report(documents, tokens))


if __name__ == "__main__":
    main()
