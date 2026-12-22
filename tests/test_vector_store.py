import pytest

from app.services.vector_store import MemoryVectorStore


def test_memory_vector_store_query_delete():
    store = MemoryVectorStore()
    store.upsert(
        ["1", "2"],
        [[1.0, 0.0], [0.0, 1.0]],
        [{"document_id": 1}, {"document_id": 2}],
    )
    assert store.count() == 2
    hits = store.query([1.0, 0.0], k=2)
    assert hits[0][0] == "1"
    assert hits[0][1] == pytest.approx(1.0)
    assert hits[1][0] == "2"

    store.delete_document(1)
    assert store.count() == 1
    assert [hit[0] for hit in store.query([1.0, 0.0], k=2)] == ["2"]

    store.upsert(["3"], [[1.0, 0.0]], [{"document_id": 3}])
    store.delete(["3"])
    assert store.count() == 1


def test_memory_vector_store_where_and_clear():
    store = MemoryVectorStore()
    store.upsert(
        ["1", "2"],
        [[1.0, 0.0], [0.0, 1.0]],
        [{"document_id": 1, "tag": "a"}, {"document_id": 2, "tag": "b"}],
    )
    hits = store.query([1.0, 0.0], k=10, where={"tag": "a"})
    assert [hit[0] for hit in hits] == ["1"]
    store.delete_all()
    assert store.count() == 0
    assert store.query([1.0, 0.0], k=10) == []


def test_chroma_vector_store_roundtrip(tmp_path):
    pytest.importorskip("chromadb")
    from app.services.vector_store import ChromaVectorStore

    store = ChromaVectorStore(tmp_path, "test_chunks")
    store.upsert(
        ["1", "2"],
        [[1.0, 0.0], [0.0, 1.0]],
        [{"document_id": 1}, {"document_id": 2}],
    )
    assert store.count() == 2
    hits = store.query([1.0, 0.0], k=2)
    assert hits[0][0] == "1"
    assert hits[0][1] == pytest.approx(1.0, abs=1e-4)
    assert set(store.ids()) == {"1", "2"}

    store.delete_document(1)
    assert store.count() == 1
    assert [hit[0] for hit in store.query([1.0, 0.0], k=2)] == ["2"]

    store.upsert(["3"], [[1.0, 0.0]], [{"document_id": 3}])
    store.delete(["3"])
    assert store.count() == 1


def test_chroma_delete_all_removes_more_than_one_page(tmp_path):
    pytest.importorskip("chromadb")
    from app.services.vector_store import ChromaVectorStore

    store = ChromaVectorStore(tmp_path, "bulk_delete")
    ids = [str(index) for index in range(1001)]
    store.upsert(
        ids,
        [[float(index), 1.0] for index in range(1001)],
        [{"document_id": index} for index in range(1001)],
    )

    store.delete_all()

    assert store.count() == 0