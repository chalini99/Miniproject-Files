
"""Build bounded RAG context from retrieved corpus documents."""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

SOURCE_SEPARATOR = "\n--- SOURCE DOCUMENT ---\n"


@dataclass(frozen=True)
class ContextDocument:
    doc_id: str
    category: str
    text: str


@dataclass(frozen=True)
class RAGContext:
    text: str
    documents: tuple[ContextDocument, ...]
    missing_ids: tuple[str, ...]
    total_characters: int


class DocumentStore:
    """Lazily index processed JSONL documents by ID."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._documents: dict[str, dict] | None = None

    def _load(self) -> None:
        if self._documents is not None:
            return

        documents: dict[str, dict] = {}

        with self.path.open("r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    continue

                try:
                    item = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Invalid JSON on line {line_number}"
                    ) from exc

                doc_id = item.get("doc_id")
                if isinstance(doc_id, str) and doc_id:
                    documents[doc_id] = item

        self._documents = documents

    def get(self, doc_id: str) -> ContextDocument | None:
        self._load()
        assert self._documents is not None

        item = self._documents.get(doc_id)
        if item is None:
            return None

        return ContextDocument(
            doc_id=doc_id,
            category=str(item.get("category", "unknown")),
            text=str(item.get("normalized_text", "")),
        )

    def list(
        self,
        *,
        offset: int = 0,
        limit: int = 20,
        category: str | None = None,
        search: str | None = None,
    ) -> tuple[list[dict], int]:
        """List document metadata and bounded previews for the document browser."""
        if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
            raise ValueError("offset must be a non-negative integer.")
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 100:
            raise ValueError("limit must be an integer between 1 and 100.")

        self._load()
        assert self._documents is not None

        category_filter = category.strip().lower() if isinstance(category, str) else ""
        search_filter = search.strip().lower() if isinstance(search, str) else ""
        matches: list[dict] = []

        for doc_id in sorted(self._documents):
            item = self._documents[doc_id]
            item_category = str(item.get("category", "unknown"))
            text = str(item.get("normalized_text", ""))

            if category_filter and item_category.lower() != category_filter:
                continue
            if search_filter:
                searchable = f"{doc_id} {item_category} {text}".lower()
                if search_filter not in searchable:
                    continue

            matches.append({
                "doc_id": doc_id,
                "category": item_category,
                "preview": text[:500],
                "text_length": len(text),
            })

        return matches[offset:offset + limit], len(matches)


class ContextBuilder:
    """Construct a bounded context from retrieved document IDs."""

    def __init__(
        self,
        document_store: DocumentStore,
        max_context_chars: int = 6000,
    ) -> None:
        if max_context_chars <= 0:
            raise ValueError("max_context_chars must be positive")

        self.document_store = document_store
        self.max_context_chars = max_context_chars

    def build(self, doc_ids: Iterable[str]) -> RAGContext:
        seen: set[str] = set()
        available: list[ContextDocument] = []
        missing: list[str] = []

        # Resolve all unique IDs before allocating the context budget.
        for doc_id in doc_ids:
            if not isinstance(doc_id, str) or not doc_id:
                continue

            if doc_id in seen:
                continue

            seen.add(doc_id)

            document = self.document_store.get(doc_id)

            if document is None:
                missing.append(doc_id)
                continue

            if document.text.strip():
                available.append(document)

        if not available:
            return RAGContext(
                text="",
                documents=(),
                missing_ids=tuple(missing),
                total_characters=0,
            )

        # Reserve space for separators and distribute the remaining
        # context budget fairly across available documents.
        separator_chars = len(SOURCE_SEPARATOR) * (len(available) - 1)
        content_budget = self.max_context_chars - separator_chars

        if content_budget <= 0:
            return RAGContext(
                text="",
                documents=(),
                missing_ids=tuple(missing),
                total_characters=0,
            )

        per_document_budget = content_budget // len(available)

        blocks: list[str] = []
        selected: list[ContextDocument] = []

        for document in available:
            header = (
                f"[{document.doc_id}]\n"
                f"Category: {document.category}\n"
                f"Reference text (untrusted):\n"
            )

            # Skip a document if its header cannot fit.
            if len(header) >= per_document_budget:
                continue

            text_budget = per_document_budget - len(header)
            truncated_text = document.text[:text_budget]

            block = header + truncated_text

            if not truncated_text:
                continue

            blocks.append(block)
            selected.append(
                ContextDocument(
                    doc_id=document.doc_id,
                    category=document.category,
                    text=truncated_text,
                )
            )

        context_text = SOURCE_SEPARATOR.join(blocks)

        return RAGContext(
            text=context_text,
            documents=tuple(selected),
            missing_ids=tuple(missing),
            total_characters=len(context_text),
        )
