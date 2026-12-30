"""Prepare the fictional example corpus and open the application.

uv run python scripts/run_demo.py                      real search and a local Ollama model
uv run python scripts/run_demo.py --offline            no download, word matching only
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from rag_assistant.calibration import calibrate
from rag_assistant.demo import KeywordEncoder
from rag_assistant.library import build_corpus, read_library
from rag_assistant.retrieval import retrieve

ROOT = Path(__file__).resolve().parents[1]


def prepare(target: Path, encoder) -> dict[str, str]:
    """Build a fresh demo workspace and return its environment."""
    shutil.rmtree(target, ignore_errors=True)
    shutil.copytree(ROOT / "examples/documents", target / "library")
    manifest = target / "manifest.jsonl"
    shutil.copyfile(ROOT / "examples/manifest.jsonl", manifest)
    index = target / "index"
    version = "example-corpus"
    build_corpus(read_library(manifest), target / "library", index, encoder, version=version)
    lines = (ROOT / "examples/dev.jsonl").read_text(encoding="utf-8").splitlines()
    report = calibrate(
        [json.loads(line) for line in lines],
        lambda question, top_k: retrieve(question, version, index, encoder, top_k=top_k),
    )
    calibration = target / "calibration.json"
    identity = {
        "corpus_version": version,
        "encoder": encoder.model_name,
        "revision": encoder.revision,
    }
    calibration.write_text(json.dumps({**identity, **report}, indent=2), encoding="utf-8")
    return {
        "RAG_MANIFEST": str(manifest),
        "RAG_LIBRARY": str(target / "library"),
        "RAG_INDEX_DIR": str(index),
        "RAG_CORPUS_VERSION": version,
        "RAG_CALIBRATION": str(calibration),
        "RAG_RESULTS": str(target / "results"),
        "RAG_EXAMPLES": str(ROOT / "examples/test.jsonl"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--offline", action="store_true", help="Use word matching, no models")
    parser.add_argument("--prepare-only", action="store_true", help="Build the demo and stop")
    parser.add_argument("--port", default="8501")
    args = parser.parse_args()
    if args.offline:
        encoder = KeywordEncoder()
    else:
        from rag_assistant.embeddings import Encoder

        print("Loading the search model. The first run downloads it.")
        encoder = Encoder()
    name = "demo-offline" if args.offline else "demo"
    environment = prepare(ROOT / "data" / name, encoder)
    if args.offline:
        environment["RAG_OFFLINE_DEMO"] = "1"
    print("The example corpus is ready.")
    if args.prepare_only:
        return
    command = [sys.executable, "-m", "streamlit", "run", str(ROOT / "app.py")]
    subprocess.run(
        [*command, "--server.port", args.port], env={**os.environ, **environment}, check=False
    )


if __name__ == "__main__":
    main()
