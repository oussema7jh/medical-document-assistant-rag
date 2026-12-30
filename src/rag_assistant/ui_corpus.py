"""Local corpus operations for the Streamlit interface."""

from __future__ import annotations

import json
import math
from pathlib import Path

from .index import collection_name

MAX_UPLOAD_BYTES = 20_000_000


def available_versions(index_dir: Path) -> dict[str, dict]:
    versions = {}
    for path in sorted(index_dir.glob("corpus_*.json")):
        try:
            metadata = json.loads(path.read_text(encoding="utf-8"))
            version = metadata["corpus_version"]
            name = collection_name(version)
            if path.stem == metadata["collection"] == name:
                versions[version] = metadata
        except (OSError, UnicodeError, ValueError, KeyError, TypeError, AttributeError):
            continue
    return versions


def retrieval_settings(calibration_path: Path, metadata: dict) -> tuple[int, float]:
    report = json.loads(calibration_path.read_text(encoding="utf-8"))
    for key in ("corpus_version", "encoder", "revision"):
        if report[key] != metadata[key]:
            raise ValueError("Calibration does not match the active corpus and encoder")
    chosen = report["chosen"]
    top_k, cutoff = chosen["top_k"], chosen["max_distance"]
    if (
        type(top_k) is not int
        or top_k < 1
        or type(cutoff) not in (int, float)
        or not math.isfinite(cutoff)
    ):
        raise ValueError("Calibration settings are invalid")
    return top_k, float(cutoff)
