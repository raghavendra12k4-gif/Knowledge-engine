from pathlib import Path


def _create_note(client, title, content="", tags=None):
    body = {"title": title, "content": content}
    if tags is not None:
        body["tags"] = tags
    response = client.post("/api/notes", json=body)
    assert response.status_code == 200, response.text
    return response.json()


def test_create_note_writes_markdown_file_and_indexes(client):
    payload = _create_note(
        client,
        "Project Plan",
        "# Plan\n\nShip the engine by Friday.",
        tags=["project"],
    )
    note_id = payload["document"]["id"]
    path = Path(payload["document"]["path"])
    assert path.suffix == ".md"
    assert path.exists()
    assert "Ship the engine by Friday." in path.read_text(encoding="utf-8")
    assert payload["note"]["content"] == "# Plan\n\nShip the engine by Friday."
    assert payload["document"]["tags"] == ["project"]
    assert payload["chunk_count"] >= 1

    results = client.get("/api/search", params={"q": "Ship the engine"}).json()[
        "results"
    ]
    assert any(item["document_id"] == note_id for item in results)


def test_save_updates_search_incrementally(client):
    payload = _create_note(client, "Incremental", "alpha beta gamma")
    note_id = payload["document"]["id"]

    updated = client.patch(
        f"/api/notes/{note_id}", json={"content": "# Updated\n\ndelta epsilon zeta"}
    ).json()
    assert updated["note"]["content"] == "# Updated\n\ndelta epsilon zeta"
    assert updated["chunk_count"] >= 1

    chunks = client.get(f"/api/documents/{note_id}/chunks").json()["chunks"]
    assert all("alpha beta gamma" not in chunk["text"] for chunk in chunks)
    assert any("delta epsilon zeta" in chunk["text"] for chunk in chunks)

    assert (
        client.get("/api/search", params={"q": "alpha beta gamma"}).json()["results"]
        == []
    )
    results = client.get("/api/search", params={"q": "delta epsilon zeta"}).json()[
        "results"
    ]
    assert any(item["document_id"] == note_id for item in results)


def test_wikilinks_backlinks_and_create_on_click(client):
    alpha = _create_note(client, "Alpha", "Alpha body.")["document"]["id"]
    beta = _create_note(client, "Beta", "Start.")["document"]["id"]
    client.patch(f"/api/notes/{beta}", json={"content": "See [[Alpha]] for details."})

    backlinks = client.get(f"/api/notes/{alpha}/backlinks").json()
    assert backlinks["count"] == 1
    assert backlinks["backlinks"][0]["document_id"] == beta

    # An unresolved link is resolved when the target note is created.
    gamma = _create_note(client, "Gamma", "")["document"]["id"]
    client.patch(
        f"/api/notes/{beta}",
        json={"content": "See [[Gamma]] and [[Missing]] for details."},
    )
    backlinks = client.get(f"/api/notes/{gamma}/backlinks").json()
    assert any(
        item["document_id"] == beta for item in backlinks["backlinks"]
    )

    outgoing = client.get(f"/api/notes/{beta}").json()["outgoing"]
    unresolved = [link for link in outgoing if not link["resolved"]]
    assert any(link["title"] == "Missing" for link in unresolved)


def test_rename_updates_incoming_links(client):
    old = _create_note(client, "Old Name", "Old body.")["document"]["id"]
    linker = _create_note(client, "Linker", "Read [[Old Name]] now.")["document"]["id"]

    renamed = client.patch(f"/api/notes/{old}", json={"title": "New Name"}).json()
    assert renamed["note"]["title"] == "New Name"

    linker_note = client.get(f"/api/notes/{linker}").json()
    assert "[[New Name]]" in linker_note["note"]["content"]
    assert "[[Old Name]]" not in linker_note["note"]["content"]

    backlinks = client.get(f"/api/notes/{old}/backlinks").json()
    assert backlinks["count"] == 1
    assert backlinks["backlinks"][0]["document_id"] == linker


def test_daily_note_is_stable(client):
    first = client.post(
        "/api/notes/daily", json={"date": "2026-01-02"}
    ).json()
    second = client.post(
        "/api/notes/daily", json={"date": "2026-01-02"}
    ).json()
    assert first["document"]["id"] == second["document"]["id"]
    assert first["note"]["title"] == "Daily note 2026-01-02"
    assert Path(first["document"]["path"]).exists()


def test_delete_note_removes_file_links_and_chunks(client):
    keep = _create_note(client, "Keep", "keep me")["document"]["id"]
    doomed = _create_note(
        client, "Delete Me", "delete me [[Keep]]"
    )["document"]["id"]
    path = Path(client.get(f"/api/notes/{doomed}").json()["document"]["path"])

    response = client.delete(f"/api/notes/{doomed}")
    assert response.status_code == 200
    assert not path.exists()
    assert client.get(f"/api/notes/{doomed}").status_code == 404
    assert client.get(f"/api/notes/{keep}/backlinks").json()["count"] == 0

    results = client.get("/api/search", params={"q": "delete me"}).json()["results"]
    assert all(item["document_id"] != doomed for item in results)


def test_save_keeps_unchanged_chunk_ids_and_vectors(client):
    from app.services import indexing

    paragraphs = [
        f"Paragraph {index} " + " ".join(f"word{index}_{token}" for token in range(60))
        for index in range(1, 7)
    ]
    content = "\n\n".join(paragraphs)
    payload = _create_note(client, "Stable", content)
    note_id = payload["document"]["id"]
    before = {
        chunk["id"]: chunk["text"]
        for chunk in client.get(f"/api/documents/{note_id}/chunks").json()["chunks"]
    }

    content = (
        "Paragraph 1 "
        + " ".join(f"word1_{token}" for token in range(60))
        + "\n\n"
        + "Paragraph 2 "
        + " ".join(f"word2_{token}" for token in range(60))
        + "\n\n"
        + "Paragraph 3 "
        + " ".join(f"word3_{token}" for token in range(60))
        + "\n\n"
        + "Paragraph 4 "
        + " ".join(f"word4_{token}" for token in range(60))
        + "\n\n"
        + "Paragraph 5 "
        + " ".join(f"word5_{token}" for token in range(60))
        + "\n\n"
        + "Paragraph 6 "
        + " ".join(f"word6_{token}" for token in range(60))
        + "\n\n"
        + "Paragraph 7 changed."
    )
    client.patch(f"/api/notes/{note_id}", json={"content": content})

    after = {
        chunk["id"]: chunk["text"]
        for chunk in client.get(f"/api/documents/{note_id}/chunks").json()["chunks"]
    }
    unchanged_before = {cid for cid, text in before.items() if after.get(cid) == text}
    assert unchanged_before, "expected at least one unchanged chunk"

    store = indexing.get_vector_store()
    ids = set(store.ids())
    assert all(str(cid) in ids for cid in unchanged_before)
    assert all(str(cid) in ids for cid in after)

    removed = set(before) - set(after)
    assert all(str(cid) not in ids for cid in removed)


def test_tags_and_suggest(client):
    payload = _create_note(client, "Zebra Notes", "zebra content", tags=["project"])
    note_id = payload["document"]["id"]
    assert payload["document"]["tags"] == ["project"]

    patched = client.patch(
        f"/api/notes/{note_id}", json={"tags": ["project", "urgent"]}
    ).json()
    assert patched["document"]["tags"] == ["project", "urgent"]

    suggestions = client.get("/api/notes/suggest", params={"q": "Zeb"}).json()["notes"]
    assert any(item["document_id"] == note_id for item in suggestions)