"""Small stand-ins that show the application without downloading any model.

They match words, not meaning. Results obtained with them say nothing about the real assistant.
"""

from __future__ import annotations

import hashlib
import json
import math

from .grounding import stems
from .statements import display_text, split_statements

_SIZE = 1024


class KeywordEncoder:
    model_name = "offline-keyword-demo"
    revision = "1"
    max_tokens = 100_000

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * _SIZE
        for stem in stems(text):
            vector[int(hashlib.sha256(stem.encode()).hexdigest(), 16) % _SIZE] = 1.0
        norm = math.sqrt(sum(vector)) or 1.0
        return [value / norm for value in vector] if any(vector) else [1 / 32.0] * _SIZE

    def documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(text) for text in texts]

    def query(self, question: str) -> list[float]:
        return self._vector(question)

    def count_tokens(self, text: str) -> int:
        return len(text.split())


class KeywordModel:
    """Return the statement that shares most words with the question, or decline."""

    def __init__(self, minimum: float = 0.6) -> None:
        self.minimum = minimum

    def complete(self, messages: list[dict[str, str]], schema: dict) -> str:
        payload = json.loads(messages[1]["content"])
        wanted = stems(payload["question"])
        best = (0.0, 0, None, "")
        for passage in payload["passages"]:
            text = passage["text"]
            for statement in split_statements(text):
                value = text[statement.start : statement.end]
                score = len(wanted & stems(value)) / len(wanted) if wanted else 0.0
                if (score, -len(value)) > best[:2]:
                    best = (score, -len(value), passage["chunk_id"], value)
        if best[2] is None or best[0] < self.minimum:
            return json.dumps({"status": "no_answer", "excerpts": [], "answer": ""})
        return json.dumps(
            {
                "status": "answered",
                "excerpts": [{"chunk_id": best[2], "quote": best[3][:600]}],
                "answer": display_text(best[3]),
            }
        )
