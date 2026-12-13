"""Summary statistics calculation and formatting for InvertedIndex."""

from __future__ import annotations

from dataclasses import dataclass

from src.indexing.inverted_index import InvertedIndex


@dataclass(frozen=True)
class TermFrequencyStat:
    """Frequency summary for a single vocabulary term."""

    term: str
    document_frequency: int
    total_term_frequency: int


@dataclass(frozen=True)
class IndexStatistics:
    """Comprehensive statistics describing an InvertedIndex."""

    total_documents: int
    total_unique_terms: int
    vocabulary_size: int
    total_term_document_pairs: int
    total_tokens: int
    avg_unique_terms_per_document: float
    avg_document_length: float
    max_document_length: int
    min_document_length: int
    top_terms_by_df: tuple[TermFrequencyStat, ...]
    top_terms_by_tf: tuple[TermFrequencyStat, ...]


def compute_index_statistics(
    index: InvertedIndex,
    *,
    top_k: int = 10,
) -> IndexStatistics:
    """Compute document, vocabulary, and frequency statistics for ``index``."""
    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    docs = index.get_all_documents()
    total_documents = len(docs)
    total_unique_terms = index.get_term_count()

    if total_documents > 0:
        lengths = [doc.length for doc in docs]
        unique_counts = [len(doc.unique_terms) for doc in docs]
        total_tokens = sum(lengths)
        avg_doc_length = total_tokens / total_documents
        avg_unique_terms = sum(unique_counts) / total_documents
        max_doc_length = max(lengths)
        min_doc_length = min(lengths)
    else:
        total_tokens = 0
        avg_doc_length = 0.0
        avg_unique_terms = 0.0
        max_doc_length = 0
        min_doc_length = 0

    term_stats: list[TermFrequencyStat] = []
    total_pairs = 0
    for term in index.get_vocabulary():
        df = index.get_document_frequency(term)
        postings = index.get_postings(term)
        total_tf = sum(posting.term_frequency for posting in postings)
        total_pairs += df
        term_stats.append(
            TermFrequencyStat(
                term=term,
                document_frequency=df,
                total_term_frequency=total_tf,
            )
        )

    top_by_df = tuple(
        sorted(
            term_stats,
            key=lambda stat: (-stat.document_frequency, -stat.total_term_frequency, stat.term),
        )[:top_k]
    )
    top_by_tf = tuple(
        sorted(
            term_stats,
            key=lambda stat: (-stat.total_term_frequency, -stat.document_frequency, stat.term),
        )[:top_k]
    )

    return IndexStatistics(
        total_documents=total_documents,
        total_unique_terms=total_unique_terms,
        vocabulary_size=total_unique_terms,
        total_term_document_pairs=total_pairs,
        total_tokens=total_tokens,
        avg_unique_terms_per_document=avg_unique_terms,
        avg_document_length=avg_doc_length,
        max_document_length=max_doc_length,
        min_document_length=min_doc_length,
        top_terms_by_df=top_by_df,
        top_terms_by_tf=top_by_tf,
    )


def format_index_statistics(stats: IndexStatistics) -> str:
    """Render an ``IndexStatistics`` instance into a clean human-readable report."""
    lines = [
        "=== Inverted Index Statistics ===",
        f"Total documents indexed       : {stats.total_documents}",
        f"Total unique terms            : {stats.total_unique_terms}",
        f"Vocabulary size               : {stats.vocabulary_size}",
        f"Total term-document pairs     : {stats.total_term_document_pairs}",
        f"Total indexed token occurrences: {stats.total_tokens}",
        f"Avg unique terms per document : {stats.avg_unique_terms_per_document:.2f}",
        f"Avg document length (tokens)  : {stats.avg_document_length:.2f}",
        f"Min document length (tokens)  : {stats.min_document_length}",
        f"Max document length (tokens)  : {stats.max_document_length}",
        "",
        "Top terms by Document Frequency (DF):",
    ]
    if stats.top_terms_by_df:
        for idx, item in enumerate(stats.top_terms_by_df, start=1):
            lines.append(
                f"  {idx:2d}. {item.term:<20s} df={item.document_frequency:<5d} "
                f"total_tf={item.total_term_frequency}"
            )
    else:
        lines.append("  (none)")

    lines.append("")
    lines.append("Top terms by Total Term Frequency (TF):")
    if stats.top_terms_by_tf:
        for idx, item in enumerate(stats.top_terms_by_tf, start=1):
            lines.append(
                f"  {idx:2d}. {item.term:<20s} total_tf={item.total_term_frequency:<5d} "
                f"df={item.document_frequency}"
            )
    else:
        lines.append("  (none)")

    return "\n".join(lines)
