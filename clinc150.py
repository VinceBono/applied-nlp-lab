"""Read the pinned CLINC150 split without redistributing query text."""

import hashlib
import json
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile

DATA_URL = "https://archive.ics.uci.edu/static/public/570/clinc150.zip"
ARCHIVE_SHA256 = "0d8ecc3e1edd7b25cabde0177544ce536ddf773844bc80ef1a75f36e7f030ea2"
DATA_SHA256 = "36923c3705a59e08fe9c3883d8bc2dd966ef93e22cb78ac41171782a698d56e0"
DATA_MEMBER = "clinc150_uci/data_full.json"
UNKNOWN = "oos"
OFFICIAL_COUNTS = {
    "train": 15000,
    "val": 3000,
    "test": 4500,
    "oos_train": 100,
    "oos_val": 100,
    "oos_test": 1000,
}


@dataclass(frozen=True)
class Example:
    text: str
    intent: str


@dataclass(frozen=True)
class Dataset:
    train: list[Example]
    validation: list[Example]
    test: list[Example]
    split_counts: dict[str, dict[str, int]]


def canonical_text(text: str) -> str:
    """Use normalization for disjointness checks and keep readable model inputs."""
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def prepare_splits(
    raw: dict[str, list[list[str]]],
) -> Dataset:
    """Prefer test, then validation, when normalized text appears in several splits."""
    partitions = {
        "test": (*raw["test"], *raw["oos_test"]),
        "validation": (*raw["val"], *raw["oos_val"]),
        "train": raw["train"],
    }
    prepared = {}
    split_counts = {}
    owned = set()
    for split, rows in partitions.items():
        groups: dict[str, list[Example]] = {}
        for text, intent in rows:
            key = canonical_text(text)
            if not key:
                raise ValueError("Empty query found in the corpus.")
            groups.setdefault(key, []).append(Example(text, intent))
        kept = []
        overlap = conflicts = duplicates = 0
        for key, group in groups.items():
            if key in owned:
                overlap += len(group)
            elif len({example.intent for example in group}) > 1:
                conflicts += len(group)
            else:
                kept.append(group[0])
                duplicates += len(group) - 1
        owned.update(groups)
        prepared[split] = kept
        unknown_count = sum(example.intent == UNKNOWN for example in kept)
        split_counts[split] = {
            "before": len(rows),
            "cross_split_removed": overlap,
            "within_split_conflict_removed": conflicts,
            "within_split_duplicate_removed": duplicates,
            "supported": len(kept) - unknown_count,
            "unsupported": unknown_count,
            "after": len(kept),
        }
    labels = {example.intent for example in prepared["train"]}
    held_out = {
        example.intent for split in ("validation", "test") for example in prepared[split]
    }
    if UNKNOWN in labels or held_out - labels - {UNKNOWN}:
        raise ValueError(
            "Expected only trained intents and the unsupported label in held-out data."
        )
    return Dataset(prepared["train"], prepared["validation"], prepared["test"], split_counts)


def load_dataset(archive: Path) -> Dataset:
    if hashlib.sha256(archive.read_bytes()).hexdigest() != ARCHIVE_SHA256:
        raise ValueError(f"CLINC150 archive SHA-256 mismatch: {archive}")
    with ZipFile(archive) as data:
        payload = data.read(DATA_MEMBER)
    if hashlib.sha256(payload).hexdigest() != DATA_SHA256:
        raise ValueError("CLINC150 data member SHA-256 mismatch.")
    raw = json.loads(payload)
    for key, count in OFFICIAL_COUNTS.items():
        if len(raw[key]) != count:
            raise ValueError(f"Unexpected number of rows in CLINC150 split {key}.")
    dataset = prepare_splits(raw)
    if len({example.intent for example in dataset.train}) != 150:
        raise ValueError("Expected 150 training intents after preprocessing.")
    return dataset
