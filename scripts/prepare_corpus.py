"""Check the 26 registered documents and record their approval.

    uv run python scripts/prepare_corpus.py download
    uv run python scripts/prepare_corpus.py check
    uv run python scripts/prepare_corpus.py approve --by "Name of the supervisor"

Put the PDF files in data/library under any name. They are recognised by their SHA-256.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import date
from pathlib import Path
from urllib.request import urlopen

from rag_assistant.library import write_manifest

MINIMUM, MAXIMUM = 20, 30


def match_files(register: list[dict], folder: Path) -> tuple[dict[str, Path], list[Path]]:
    """Map document IDs to files by content; also return files that match no document."""
    wanted = {record["sha256"]: record["document_id"] for record in register}
    found, unknown = {}, []
    for path in sorted(folder.glob("*")) if folder.is_dir() else []:
        if path.suffix.lower() not in {".pdf", ".txt"}:
            continue
        document_id = wanted.get(hashlib.sha256(path.read_bytes()).hexdigest())
        if document_id is None:
            unknown.append(path)
        else:
            found.setdefault(document_id, path)
    return found, unknown


def download(register: list[dict], folder: Path, fetch=None) -> list[str]:
    """Save missing PDF files; a file that differs from the registered edition is not kept."""
    fetch = fetch or (lambda url: urlopen(url, timeout=60).read(20_000_001))
    folder.mkdir(parents=True, exist_ok=True)
    found, _ = match_files(register, folder)
    problems = []
    for record in register:
        name, url = record["document_id"], record["source_url"]
        target = folder / record["filename"]
        if name in found:
            continue
        if not url.startswith("https://") or not url.lower().endswith(".pdf"):
            problems.append(f"{name}: download it by hand from {url}")
            continue
        try:
            data = fetch(url)
        except OSError as error:
            problems.append(f"{name}: {error}. Download it by hand from {url}")
            continue
        if hashlib.sha256(data).hexdigest() != record["sha256"]:
            problems.append(f"{name}: the website now has a different edition. See {url}")
        elif target.exists():
            problems.append(f"{name}: {target} exists with different content")
        else:
            target.write_bytes(data)
    return problems


def approve(register: list[dict], folder: Path, manifest: Path, approver: str) -> int:
    if not approver.strip():
        raise ValueError("Give the name of the person who approved the documents")
    if manifest.exists():
        raise ValueError(f"{manifest} already exists; move it before approving again")
    found, _ = match_files(register, folder)
    if not MINIMUM <= len(found) <= MAXIMUM:
        raise ValueError(f"The brief asks for {MINIMUM} to {MAXIMUM} documents; found {len(found)}")
    records = []
    for record in register:
        if (path := found.get(record["document_id"])) is None:
            continue
        target = folder / record["filename"]
        if path != target:
            if target.exists():
                raise ValueError(f"{target} exists with different content")
            shutil.copyfile(path, target)
        records.append(
            {
                **record,
                "approval_status": "approved",
                "approved_by": approver.strip(),
                "approved_on": date.today().isoformat(),
            }
        )
    write_manifest(manifest, records)
    return len(records)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", choices=("download", "check", "approve"))
    parser.add_argument("--by", default="", help="Person who approved the documents")
    parser.add_argument("--register", type=Path, default=Path("data/corpus-register.jsonl"))
    parser.add_argument("--library", type=Path, default=Path("data/library"))
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.jsonl"))
    args = parser.parse_args()
    lines = args.register.read_text(encoding="utf-8").splitlines()
    register = [json.loads(line) for line in lines if line.strip()]
    if args.action == "download":
        for problem in download(register, args.library):
            print(problem)
    if args.action == "approve":
        try:
            count = approve(register, args.library, args.manifest, args.by)
        except ValueError as error:
            parser.exit(1, f"Not approved: {error}\n")
        print(f"{args.manifest} now lists {count} approved documents.")
        return
    found, unknown = match_files(register, args.library)
    for record in register:
        state = "found  " if record["document_id"] in found else "MISSING"
        print(f"{state} {record['document_id']:24} {record['source_url']}")
        if record.get("notice"):
            print(f"        note: {record['notice']}")
    print(f"\n{len(found)} of {len(register)} documents found.")
    for path in unknown:
        print(f"Not in the register, or a different edition: {path.name}")


if __name__ == "__main__":
    main()
