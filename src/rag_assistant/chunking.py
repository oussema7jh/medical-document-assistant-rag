"""Page-local chunks that end between statements, with stable source IDs."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable
from dataclasses import dataclass

from .ingestion import PageRecord
from .statements import split_statements


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    document_id: str
    version: str
    location: str
    text: str
    token_count: int
    corpus_version: str
    # True when a statement continues outside this chunk; quotations may not touch such an edge.
    cut_start: bool = False
    cut_end: bool = False


def count_words(text: str) -> int:
    return len(text.split())


def _word_windows(text, start, end, size, overlap, count):
    """Split one statement that is longer than a whole chunk."""
    words = [(start + m.start(), start + m.end()) for m in re.finditer(r"\S+", text[start:end])]
    costs = [max(1, count(text[a:b])) for a, b in words]
    first = 0
    while True:
        last, total = first, 0
        while last < len(words) and (last == first or total + costs[last] <= size):
            total += costs[last]
            last += 1
        yield words[first][0], words[last - 1][1], first > 0, last < len(words)
        if last >= len(words):
            return
        following, carried = last, 0
        while following - 1 > first and carried + costs[following - 1] <= overlap:
            following -= 1
            carried += costs[following]
        first = following


def _spans(text: str, size: int, overlap: int, count: Callable[[str], int]):
    statements = split_statements(text)
    costs = [count(text[s.start : s.end]) for s in statements]
    index = 0
    while index < len(statements):
        if costs[index] > size:
            yield from _word_windows(
                text, statements[index].start, statements[index].end, size, overlap, count
            )
            index += 1
            continue
        end, total = index, 0
        while end < len(statements) and total + costs[end] <= size:
            total += costs[end]
            end += 1
        # Move a list to the next chunk when that keeps it with its introduction.
        if end < len(statements) and (lead := statements[end].lead) is not None and lead > index:
            stop = end
            while stop < len(statements) and statements[stop].lead == lead:
                stop += 1
            if sum(costs[lead:stop]) <= size:
                end = lead
        first = statements[index]
        orphan = first.lead is not None
        goes_on = end < len(statements) and statements[end].lead is not None
        yield first.start, statements[end - 1].end, orphan, goes_on
        if end >= len(statements):
            return
        following, carried = end, 0
        while following - 1 > index and carried + costs[following - 1] <= overlap:
            following -= 1
            carried += costs[following]
        # Overlap must leave room for new text, or the same chunk would repeat.
        if carried + costs[end] > size:
            following = end
        index = following


def split_page(
    page: PageRecord,
    corpus_version: str,
    *,
    size: int = 300,
    overlap: int = 50,
    count: Callable[[str], int] = count_words,
) -> list[Chunk]:
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("Require positive size and 0 <= overlap < size")
    if page.status != "ok":
        return []
    chunks = []
    for start, end, cut_start, cut_end in _spans(page.text, size, overlap, count):
        value = page.text[start:end]
        location = page.location
        if location.startswith("lines "):
            first_line = page.text.count("\n", 0, start) + 1
            last_line = page.text.count("\n", 0, end) + 1
            location = f"lines {first_line}-{last_line}"
        identity = (
            f"{corpus_version}\0{page.document_id}\0{page.version}\0{location}\0{start}\0{value}"
        )
        chunks.append(
            Chunk(
                hashlib.sha256(identity.encode()).hexdigest()[:24],
                page.document_id,
                page.version,
                location,
                value,
                count(value),
                corpus_version,
                cut_start,
                cut_end,
            )
        )
    return chunks


def chunk_records(
    pages: list[PageRecord],
    corpus_version: str,
    *,
    size: int = 300,
    overlap: int = 50,
    count: Callable[[str], int] = count_words,
) -> list[Chunk]:
    return [
        chunk
        for page in pages
        for chunk in split_page(page, corpus_version, size=size, overlap=overlap, count=count)
    ]
