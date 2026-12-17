import json

import pytest

from gallery import (
    GALLERY_FORMAT,
    add_embedding,
    gallery_embeddings,
    load_gallery,
    update_profile,
)


def test_add_embedding_persists_multiple_samples_per_identity(tmp_path) -> None:
    path = tmp_path / "data" / "gallery.json"
    first = [0.1] * 128
    second = [0.2] * 128

    add_embedding(path, "Ada", first)
    add_embedding(path, " Ada ", second)

    gallery = load_gallery(path)
    assert gallery["Ada"]["embeddings"] == [first, second]
    assert gallery["Ada"]["employee_id"] == ""
    assert gallery_embeddings(gallery) == {"Ada": [first, second]}


def test_add_embedding_rejects_invalid_embedding(tmp_path) -> None:
    with pytest.raises(ValueError, match="128 finite values"):
        add_embedding(tmp_path / "gallery.json", "Ada", [0.1, float("nan")])


def test_load_gallery_reports_corrupt_json(tmp_path) -> None:
    path = tmp_path / "gallery.json"
    path.write_text("{", encoding="utf-8")

    with pytest.raises(ValueError, match="Could not read the local face gallery"):
        load_gallery(path)


def test_load_gallery_rejects_wrong_embedding_size(tmp_path) -> None:
    path = tmp_path / "gallery.json"
    path.write_text(json.dumps({"Ada": [[0.1, 0.2]]}), encoding="utf-8")

    with pytest.raises(ValueError, match="128 values"):
        load_gallery(path)


def test_load_gallery_migrates_legacy_entries_without_losing_embeddings(
    tmp_path,
) -> None:
    path = tmp_path / "gallery.json"
    embedding = [0.3] * 128
    path.write_text(json.dumps({"Ada": [embedding]}), encoding="utf-8")

    profile = load_gallery(path)["Ada"]

    assert profile["embeddings"] == [embedding]
    assert profile["department"] == ""
    assert json.loads(path.read_text(encoding="utf-8")) == {"Ada": [embedding]}


def test_update_profile_renames_and_saves_metadata_without_losing_embeddings(
    tmp_path,
) -> None:
    path = tmp_path / "gallery.json"
    embedding = [0.4] * 128
    add_embedding(path, "Ada", embedding)

    update_profile(
        path,
        "Ada",
        "Ada Lovelace",
        {
            "employee_id": "E-17",
            "department": "Engineering",
            "role": "Analyst",
            "notes": "Night shift",
        },
    )

    contents = json.loads(path.read_text(encoding="utf-8"))
    profile = load_gallery(path)["Ada Lovelace"]
    assert contents["format"] == GALLERY_FORMAT
    assert profile["embeddings"] == [embedding]
    assert profile["employee_id"] == "E-17"
    assert profile["department"] == "Engineering"
    assert profile["role"] == "Analyst"
    assert profile["notes"] == "Night shift"


def test_update_profile_rejects_duplicate_name_without_changing_gallery(
    tmp_path,
) -> None:
    path = tmp_path / "gallery.json"
    add_embedding(path, "Ada", [0.5] * 128)
    add_embedding(path, "Grace", [0.6] * 128)
    before = path.read_text(encoding="utf-8")

    with pytest.raises(ValueError, match="already exists"):
        update_profile(path, "Ada", "Grace", {})

    assert path.read_text(encoding="utf-8") == before
