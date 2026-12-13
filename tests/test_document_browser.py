import json

from src.rag.context_builder import DocumentStore


def test_document_store_list_search_and_missing(tmp_path):
    path = tmp_path / "documents.jsonl"
    records = [
        {"doc_id": "doc_00002", "category": "comp.graphics", "normalized_text": "Pixel rendering"},
        {"doc_id": "doc_00001", "category": "sci.space", "normalized_text": "Orbital spacecraft"},
    ]
    path.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )
    store = DocumentStore(path)

    documents, total = store.list(limit=20)
    assert total == 2
    assert [document["doc_id"] for document in documents] == [
        "doc_00001",
        "doc_00002",
    ]

    filtered, filtered_total = store.list(search="pixel")
    assert filtered_total == 1
    assert filtered[0]["doc_id"] == "doc_00002"

    category_filtered, category_total = store.list(category="sci.space")
    assert category_total == 1
    assert category_filtered[0]["doc_id"] == "doc_00001"

    assert store.get("doc_missing") is None
