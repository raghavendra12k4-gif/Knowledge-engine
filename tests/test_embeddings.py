import pytest

from app.services.embeddings import SentenceTransformerEmbedder, prefixes_for_model


@pytest.mark.parametrize(
    ("model_name", "query_prefix", "passage_prefix"),
    [
        ("BAAI/bge-small-en-v1.5", "Represent this sentence for searching relevant passages: ", ""),
        ("intfloat/e5-small", "query: ", "passage: "),
        ("BAAI/bge-m3", "", ""),
        ("thenlper/gte-small", "", ""),
    ],
)
def test_prefixes_for_model(model_name, query_prefix, passage_prefix):
    assert prefixes_for_model(model_name) == (query_prefix, passage_prefix)


def test_empty_embed_does_not_load_model():
    embedder = SentenceTransformerEmbedder("unused/model")
    assert embedder.embed([]) == []