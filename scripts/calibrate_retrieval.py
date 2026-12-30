"""Select top-k and a cosine-distance cutoff using development questions only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rag_assistant.calibration import calibrate
from rag_assistant.embeddings import Encoder
from rag_assistant.retrieval import retrieve


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("questions", type=Path)
    parser.add_argument("index_dir", type=Path)
    parser.add_argument("corpus_version")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    questions = [
        json.loads(line)
        for line in args.questions.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    encoder = Encoder()
    report = {
        "corpus_version": args.corpus_version,
        "encoder": encoder.model_name,
        "revision": encoder.revision,
        **calibrate(
            questions,
            lambda question, top_k: retrieve(
                question, args.corpus_version, args.index_dir, encoder, top_k=top_k
            ),
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
