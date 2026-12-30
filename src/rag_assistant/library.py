"""Add approved documents and rebuild the searchable corpus in one safe step."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from .chunking import chunk_records
from .index import build_index
from .ingestion import extract_document, load_manifest
from .ui_corpus import MAX_UPLOAD_BYTES, available_versions


@dataclass(frozen=True)
class NewDocument:
    filename: str
    contents: bytes
    title: str
    version: str
    source_url: str = ""
    language: str = "en"


@dataclass(frozen=True)
class BuildReport:
    corpus_version: str
    documents: int
    passages: int
    pages_without_text: tuple[tuple[str, str], ...]


def read_library(manifest_path: Path) -> list[dict]:
    """Return approved records; a manifest that does not exist yet is an empty library."""
    return load_manifest(manifest_path) if manifest_path.exists() else []


def new_version(now: datetime | None = None) -> str:
    return f"corpus-{now or datetime.now():%Y%m%d-%H%M%S}"


def _slug(value: str) -> str:
    plain = unicodedata.normalize("NFKD", value).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "-", plain.lower()).strip("-")[:48] or "document"


def register(documents: list[NewDocument], existing: list[dict], approved_by: str) -> list[dict]:
    """Describe new files. The named person states that each one may be used."""
    if not approved_by.strip():
        raise ValueError("Enter the name of the person approving these documents.")
    ids = {record["document_id"] for record in existing}
    names = {record["filename"].casefold() for record in existing}
    checksums = {record["sha256"]: record["title"] for record in existing}
    records = []
    for document in documents:
        suffix = Path(document.filename).suffix.lower()
        if suffix not in {".pdf", ".txt"}:
            raise ValueError(f"{document.filename}: only PDF and TXT files are accepted.")
        if len(document.contents) > MAX_UPLOAD_BYTES:
            raise ValueError(f"{document.filename} is over the 20 MB limit.")
        if not document.title.strip() or not document.version.strip():
            raise ValueError(f"{document.filename}: enter a title and an edition or date.")
        checksum = hashlib.sha256(document.contents).hexdigest()
        if checksum in checksums:
            raise ValueError(f"{document.filename} is already in the library.")
        base = document_id = _slug(document.title)
        number = 2
        while document_id in ids or f"{document_id}{suffix}" in names:
            document_id, number = f"{base}-{number}", number + 1
        ids.add(document_id)
        names.add(f"{document_id}{suffix}")
        checksums[checksum] = document.title
        records.append(
            {
                "document_id": document_id,
                "filename": f"{document_id}{suffix}",
                "title": document.title.strip(),
                "source_url": document.source_url.strip(),
                "version": document.version.strip(),
                "language": document.language,
                "sha256": checksum,
                "approval_status": "approved",
                "approved_by": approved_by.strip(),
                "approved_on": f"{datetime.now():%Y-%m-%d}",
            }
        )
    return records


def write_manifest(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
        encoding="utf-8",
    )
    temporary.replace(path)


def build_corpus(
    records: list[dict],
    library_dir: Path,
    index_dir: Path,
    encoder,
    *,
    version: str | None = None,
    progress: Callable[[float], None] | None = None,
) -> BuildReport:
    if not records:
        raise ValueError("Add at least one approved document.")
    if version is None:
        base = version = new_version()
        number = 2
        while version in available_versions(index_dir):
            version, number = f"{base}-{number}", number + 1
    pages = []
    for record in records:
        try:
            extracted = extract_document(record, library_dir)
        except FileNotFoundError as exc:
            raise ValueError(f"{record['title']}: the file is missing from the library.") from exc
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError(f"{record['title']}: the file could not be read.") from exc
        if not any(page.status == "ok" for page in extracted):
            raise ValueError(f"{record['title']}: no readable text. Scanned pages need OCR first.")
        pages.extend(extracted)
    count = getattr(encoder, "count_tokens", None)
    chunks = chunk_records(pages, version, **({"count": count} if count else {}))
    build_index(chunks, encoder, index_dir, version, progress=progress)
    titles = {(r["document_id"], r["version"]): r["title"] for r in records}
    return BuildReport(
        version,
        len(records),
        len(chunks),
        tuple(
            (titles[page.document_id, page.version], page.location)
            for page in pages
            if page.status != "ok"
        ),
    )


def add_documents(
    documents: list[NewDocument],
    approved_by: str,
    manifest_path: Path,
    library_dir: Path,
    index_dir: Path,
    encoder,
    *,
    progress: Callable[[float], None] | None = None,
) -> BuildReport:
    """Store, index and only then approve; any failure leaves the library as it was."""
    existing = read_library(manifest_path)
    added = register(documents, existing, approved_by)
    contents: Mapping[str, bytes] = {
        record["filename"]: document.contents
        for record, document in zip(added, documents, strict=True)
    }
    library_dir.mkdir(parents=True, exist_ok=True)
    written = []
    try:
        for name, data in contents.items():
            path = library_dir / name
            with path.open("xb") as stream:
                written.append(path)
                stream.write(data)
        report = build_corpus(
            [*existing, *added], library_dir, index_dir, encoder, progress=progress
        )
        write_manifest(manifest_path, [*existing, *added])
    except FileExistsError as exc:
        for path in written:
            path.unlink(missing_ok=True)
        raise ValueError(
            f"{Path(exc.filename).name} already exists in the library folder."
        ) from exc
    # Streamlit stops a script with an exception that does not derive from Exception.
    except BaseException:
        for path in written:
            path.unlink(missing_ok=True)
        raise
    return report
