from __future__ import annotations

import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any, Mapping, TypedDict

from face_engine import EMBEDDING_SIZE


GALLERY_FORMAT = "face-access-gallery"
GALLERY_VERSION = 1
PROFILE_FIELDS = ("employee_id", "department", "role", "notes")


class Profile(TypedDict):
    embeddings: list[list[float]]
    employee_id: str
    department: str
    role: str
    notes: str


Gallery = dict[str, Profile]


def _validate_embeddings(name: str, samples: Any) -> list[list[float]]:
    if not isinstance(samples, list):
        raise ValueError(f"Samples for {name!r} must be a list.")
    validated_samples: list[list[float]] = []
    for sample in samples:
        if not isinstance(sample, list) or len(sample) != EMBEDDING_SIZE:
            raise ValueError(
                f"Each face embedding for {name!r} must contain "
                f"{EMBEDDING_SIZE} values."
            )
        try:
            values = [float(value) for value in sample]
        except (TypeError, ValueError) as error:
            raise ValueError(f"An embedding for {name!r} is not numeric.") from error
        if not all(math.isfinite(value) for value in values):
            raise ValueError(f"An embedding for {name!r} contains a non-finite value.")
        validated_samples.append(values)
    return validated_samples


def _validate_gallery(data: Any) -> Gallery:
    if not isinstance(data, dict):
        raise ValueError("The local face gallery must be a JSON object.")

    is_versioned = data.get("format") == GALLERY_FORMAT
    if is_versioned:
        if data.get("version") != GALLERY_VERSION:
            raise ValueError("The local face gallery uses an unsupported version.")
        raw_profiles = data.get("profiles")
        if not isinstance(raw_profiles, dict):
            raise ValueError("The local face gallery profiles must be a JSON object.")
    else:
        raw_profiles = data

    gallery: Gallery = {}
    for name, profile_data in raw_profiles.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("The local face gallery contains an invalid identity name.")

        if is_versioned:
            if not isinstance(profile_data, dict):
                raise ValueError(f"Profile data for {name!r} must be a JSON object.")
            allowed_fields = {"embeddings", *PROFILE_FIELDS}
            unexpected_fields = set(profile_data) - allowed_fields
            if unexpected_fields:
                raise ValueError(
                    f"Profile {name!r} contains unsupported fields: "
                    f"{', '.join(sorted(unexpected_fields))}."
                )
            samples = profile_data.get("embeddings")
            metadata = {
                field: profile_data.get(field, "")
                for field in PROFILE_FIELDS
            }
        else:
            samples = profile_data
            metadata = {field: "" for field in PROFILE_FIELDS}

        validated_metadata: dict[str, str] = {}
        for field, value in metadata.items():
            if not isinstance(value, str):
                raise ValueError(f"{field.replace('_', ' ').title()} must be text.")
            validated_metadata[field] = value
        gallery[name] = {
            "embeddings": _validate_embeddings(name, samples),
            **validated_metadata,
        }
    return gallery


def _save_gallery(path: Path, gallery: Gallery) -> None:
    serialized = {
        "format": GALLERY_FORMAT,
        "version": GALLERY_VERSION,
        "profiles": gallery,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f"{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = temporary_file.name
            json.dump(serialized, temporary_file, indent=2)
            temporary_file.write("\n")
        os.replace(temporary_path, path)
    except OSError:
        if temporary_path and os.path.exists(temporary_path):
            os.unlink(temporary_path)
        raise


def load_gallery(path: Path) -> Gallery:
    if not path.exists():
        return {}
    try:
        contents = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Could not read the local face gallery at {path}: {error}") from error
    return _validate_gallery(contents)


def gallery_embeddings(gallery: Gallery) -> dict[str, list[list[float]]]:
    return {name: profile["embeddings"] for name, profile in gallery.items()}


def add_embedding(path: Path, name: str, embedding: Any) -> None:
    normalized_name = name.strip()
    if not normalized_name:
        raise ValueError("Enter an identity label before enrolling a face.")

    try:
        values = [float(value) for value in embedding]
    except (TypeError, ValueError) as error:
        raise ValueError("The face embedding must contain numeric values.") from error
    if len(values) != EMBEDDING_SIZE or not all(math.isfinite(value) for value in values):
        raise ValueError(
            f"The face embedding must contain {EMBEDDING_SIZE} finite values."
        )

    gallery = load_gallery(path)
    profile = gallery.setdefault(
        normalized_name,
        {
            "embeddings": [],
            "employee_id": "",
            "department": "",
            "role": "",
            "notes": "",
        },
    )
    profile["embeddings"].append(values)
    _save_gallery(path, gallery)


def update_profile(
    path: Path,
    old_name: str,
    new_name: str,
    metadata: Mapping[str, str],
) -> None:
    normalized_name = new_name.strip()
    if not normalized_name:
        raise ValueError("The identity label cannot be empty.")

    gallery = load_gallery(path)
    if old_name not in gallery:
        raise ValueError(f"Profile {old_name!r} was not found.")
    if normalized_name.casefold() != old_name.casefold() and any(
        name.casefold() == normalized_name.casefold()
        for name in gallery
        if name != old_name
    ):
        raise ValueError(f"A profile named {normalized_name!r} already exists.")

    unexpected_fields = set(metadata) - set(PROFILE_FIELDS)
    if unexpected_fields:
        raise ValueError(
            f"Unsupported profile fields: {', '.join(sorted(unexpected_fields))}."
        )

    current = gallery[old_name]
    updated: Profile = {"embeddings": current["embeddings"]}
    for field in PROFILE_FIELDS:
        value = metadata.get(field, current[field])
        if not isinstance(value, str):
            raise ValueError(f"{field.replace('_', ' ').title()} must be text.")
        updated[field] = value.strip()

    renamed_gallery = {
        (normalized_name if name == old_name else name):
        (updated if name == old_name else profile)
        for name, profile in gallery.items()
    }
    _save_gallery(path, renamed_gallery)
