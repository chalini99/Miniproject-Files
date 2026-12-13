"""Inverted Index built on top of the custom HashMap for MINISEARCH AI."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from src.indexing.hash_map import HashMap


@dataclass(frozen=True)
class Posting:
    """Single document entry within a term's postings list."""

    doc_id: str
    term_frequency: int


@dataclass(frozen=True)
class DocumentRecord:
    """Forward-index metadata stored for each indexed document."""

    doc_id: str
    category: str | None
    length: int
    unique_terms: tuple[str, ...]


class _TermEntry:
    """Internal postings container for one vocabulary term using HashMap."""

    __slots__ = ("document_frequency", "postings")

    def __init__(self) -> None:
        self.postings: HashMap[int] = HashMap[int](initial_capacity=4)
        self.document_frequency: int = 0


class InvertedIndex:
    """Custom inverted index mapping vocabulary terms to document postings.

    Underlying storage:
        - ``_index``: ``HashMap[_TermEntry]`` mapping ``term -> _TermEntry``.
          Each ``_TermEntry`` stores ``postings`` as a ``HashMap[int]``
          (``doc_id -> term_frequency``) plus ``document_frequency``.
        - ``_documents``: ``HashMap[DocumentRecord]`` acting as a forward index
          for O(U_d) document removal and O(1) document metadata lookup.

    Key time complexities (average case, with ``L`` = document token count,
    ``U_d`` = unique terms in document, ``df`` = document frequency of a term,
    ``V`` = vocabulary size):
        - ``add_document``: O(L)
        - ``remove_document``: O(U_d)
        - ``get_document_frequency``: O(1)
        - ``get_term_frequency``: O(1)
        - ``contains_term``: O(1)
        - ``get_postings`` / ``search_exact``: O(df log df) due to deterministic sorting
        - ``get_vocabulary``: O(V log V) due to deterministic sorting
    """

    def __init__(self, initial_capacity: int = 256) -> None:
        self._index: HashMap[_TermEntry] = HashMap[_TermEntry](
            initial_capacity=initial_capacity
        )
        self._documents: HashMap[DocumentRecord] = HashMap[DocumentRecord](
            initial_capacity=initial_capacity
        )

    @staticmethod
    def _validate_doc_id(doc_id: str) -> None:
        if not isinstance(doc_id, str):
            raise TypeError(f"doc_id must be str, got {type(doc_id).__name__}.")
        if not doc_id.strip():
            raise ValueError("doc_id must be a non-empty string.")

    @staticmethod
    def _validate_term(term: str) -> None:
        if not isinstance(term, str):
            raise TypeError(f"term must be str, got {type(term).__name__}.")

    @staticmethod
    def _validate_tokens(tokens: Sequence[str]) -> None:
        if isinstance(tokens, (str, bytes)):
            raise TypeError("tokens must be a sequence of strings, not str or bytes.")
        for token in tokens:
            if not isinstance(token, str):
                raise TypeError(
                    f"All tokens must be str, got {type(token).__name__}."
                )

    def add_document(
        self,
        doc_id: str,
        tokens: Sequence[str],
        category: str | None = None,
    ) -> None:
        """Index a document's tokens, replacing any prior entry for ``doc_id``.

        Duplicate document IDs in postings are prevented: if ``doc_id`` already
        exists in the index, its previous postings are cleanly removed first.
        Empty token lists are still registered in the document store with length 0.
        """
        self._validate_doc_id(doc_id)
        self._validate_tokens(tokens)

        if self._documents.contains(doc_id):
            self.remove_document(doc_id)

        term_counts = HashMap[int](initial_capacity=16)
        doc_length = 0
        for token in tokens:
            if not token:
                continue
            doc_length += 1
            current_tf = term_counts.get(token, 0)
            term_counts.put(token, (current_tf or 0) + 1)

        unique_terms = tuple(sorted(term_counts.keys()))
        for term in unique_terms:
            tf = term_counts.get(term, 0) or 0
            entry = self._index.get(term)
            if entry is None:
                entry = _TermEntry()
                self._index.put(term, entry)
            entry.postings.put(doc_id, tf)
            entry.document_frequency = entry.postings.size()

        self._documents.put(
            doc_id,
            DocumentRecord(
                doc_id=doc_id,
                category=category,
                length=doc_length,
                unique_terms=unique_terms,
            ),
        )

    def remove_document(self, doc_id: str) -> None:
        """Remove a document and all its postings; delete orphaned vocabulary terms.

        Raises:
            KeyError: If ``doc_id`` is not present in the index.
        """
        self._validate_doc_id(doc_id)
        record = self._documents.get(doc_id)
        if record is None:
            raise KeyError(f"Document not found in index: {doc_id!r}")

        for term in record.unique_terms:
            entry = self._index.get(term)
            if entry is None:
                continue
            if entry.postings.contains(doc_id):
                entry.postings.remove(doc_id)
            entry.document_frequency = entry.postings.size()
            if entry.document_frequency == 0:
                self._index.remove(term)

        self._documents.remove(doc_id)

    def get_postings(self, term: str) -> list[Posting]:
        """Return sorted ``Posting(doc_id, term_frequency)`` entries for ``term``."""
        self._validate_term(term)
        if not term:
            return []

        entry = self._index.get(term)
        if entry is None:
            return []

        postings = [
            Posting(doc_id=doc_id, term_frequency=tf)
            for doc_id, tf in entry.postings.items()
        ]
        postings.sort(key=lambda posting: posting.doc_id)
        return postings

    def get_document_frequency(self, term: str) -> int:
        """Return number of documents containing ``term`` (0 if absent). O(1) average."""
        self._validate_term(term)
        if not term:
            return 0
        entry = self._index.get(term)
        return 0 if entry is None else entry.document_frequency

    def get_term_frequency(self, term: str, doc_id: str) -> int:
        """Return term frequency of ``term`` in ``doc_id`` (0 if absent). O(1) average."""
        self._validate_term(term)
        self._validate_doc_id(doc_id)
        if not term:
            return 0
        entry = self._index.get(term)
        if entry is None:
            return 0
        tf = entry.postings.get(doc_id, 0)
        return 0 if tf is None else tf

    def get_vocabulary(self) -> list[str]:
        """Return all indexed terms in deterministic sorted order. O(V log V)."""
        return sorted(self._index.keys())

    def get_document_count(self) -> int:
        """Return total number of documents registered in the index. O(1)."""
        return self._documents.size()

    def get_term_count(self) -> int:
        """Return total number of unique terms in the vocabulary. O(1)."""
        return self._index.size()

    def contains_term(self, term: str) -> bool:
        """Return True if ``term`` is present in the vocabulary. O(1) average."""
        self._validate_term(term)
        if not term:
            return False
        return self._index.contains(term)

    def search_exact(self, term: str) -> list[Posting]:
        """Perform exact-term lookup and return matching postings sorted by doc_id."""
        return self.get_postings(term)

    def get_document_record(self, doc_id: str) -> DocumentRecord | None:
        """Return forward-index metadata for ``doc_id``, or None if missing."""
        self._validate_doc_id(doc_id)
        return self._documents.get(doc_id)

    def get_all_documents(self) -> list[DocumentRecord]:
        """Return all indexed document records sorted deterministically by doc_id."""
        records = self._documents.values()
        records.sort(key=lambda record: record.doc_id)
        return records

    def contains_document(self, doc_id: str) -> bool:
        """Return True if ``doc_id`` is registered in the index. O(1) average."""
        self._validate_doc_id(doc_id)
        return self._documents.contains(doc_id)
