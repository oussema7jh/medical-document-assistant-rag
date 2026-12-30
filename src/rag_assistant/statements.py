"""Find complete statements in extracted text, so that a quotation never loses its meaning.

PDF extraction breaks lines anywhere, so a line break alone is not trusted. A statement ends at
sentence punctuation followed by a capital letter, before a list item, or after a heading. When in
doubt two statements stay together: showing too much context is safe, showing too little is not.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

MAX_STATEMENT_LENGTH = 1_200

_BULLET = r"(?:[-•▪◦‣●○■□–—‒−*·➔➢✓]\s*(?=\S)|\(?\d{1,2}[.)]\s+(?=[A-ZÀ-ÖØ-Þ])|[a-z]\)\s+)"
_LIST_ITEM = re.compile(rf"\n[^\S\n]*(?={_BULLET})")
_STARTS_WITH_BULLET = re.compile(_BULLET)
_SENTENCE_END = re.compile(r"[.!?…][\"»”’)\]]*(?:\[\d+\])*(?=\s+[\"«“(]?\s*[A-ZÀ-ÖØ-Þ])")
_BLANK_LINE = re.compile(r"\n[^\S\n]*\n\s*(?=[A-ZÀ-ÖØ-Þ])")
_LAST_WORD = re.compile(r"([\w'’]+(?:\.[\w]+)*)\.?$")
_ABBREVIATIONS = frozenset(
    [
        "approx",
        "dr",
        "drs",
        "mr",
        "mrs",
        "ms",
        "pr",
        "prof",
        "st",
        "vs",
        "fig",
        "figs",
        "tab",
        "no",
        "nos",
        "nr",
        "p",
        "pp",
        "vol",
        "ed",
        "eds",
        "al",
        "etc",
        "e.g",
        "i.e",
        "eg",
        "ie",
        "cf",
        "ex",
        "env",
        "max",
        "min",
        "art",
        "chap",
        "réf",
        "ref",
        "n°",
        "mme",
        "m",
        "inc",
        "dept",
        "ca",
        "resp",
        "incl",
        "excl",
    ]
)
NEGATION = re.compile(
    r"\b(?:not|no|never|none|neither|nor|cannot|without|avoid\w*|contraindicat\w*|prohibit\w*|"
    r"forbid\w*|forbidden|stop|ne|pas|jamais|aucune?|ni|sans|éviter|évit\w+|contre-indiqu\w*|"
    r"contre-indication\w*|interdi\w*|déconseill\w*)\b|n't\b|\bn['’]",
    re.IGNORECASE,
)
QUALIFIER = re.compile(
    r"\b(?:only|unless|except\w*|if|maximum|minimum|at least|at most|up to|no more than|"
    r"sauf|uniquement|seulement|si|en cas|au moins|au plus|dépasser|jusqu|maximal\w*|minimal\w*)\b",
    re.IGNORECASE,
)


def display_text(text: str) -> str:
    """Undo PDF line wrapping while keeping one list item per line."""
    marked = _LIST_ITEM.sub("\x00", text)
    lines = (" ".join(part.split()) for part in marked.split("\x00"))
    return "\n".join(line for line in lines if line)


@dataclass(frozen=True)
class Statement:
    start: int
    end: int
    is_item: bool = False
    lead: int | None = None


@dataclass(frozen=True)
class Excerpt:
    text: str
    start: int
    end: int
    partial: bool = False


def _is_abbreviation(before: str) -> bool:
    match = _LAST_WORD.search(before)
    if match is None:
        return False
    word = match[1].casefold()
    return word in _ABBREVIATIONS or (len(word) == 1 and word.isalpha())


def split_statements(text: str) -> list[Statement]:
    """Return ordered, non-overlapping statements that cover all visible text."""
    breaks = {match.start(): "item" for match in _LIST_ITEM.finditer(text)}
    for match in _SENTENCE_END.finditer(text):
        if not _is_abbreviation(text[max(0, match.start() - 20) : match.start()]):
            breaks.setdefault(match.end(), "sentence")
    for match in _BLANK_LINE.finditer(text):
        breaks.setdefault(match.start(), "heading")

    statements: list[Statement] = []
    start = 0
    for position in [*sorted(breaks), len(text)]:
        fragment = text[start:position]
        # A blank line in the middle of a restriction is a layout artefact, not an ending.
        if breaks.get(position) == "heading" and (
            NEGATION.search(fragment) or QUALIFIER.search(fragment)
        ):
            continue
        stripped = fragment.strip()
        if not stripped:
            continue
        first = start + len(fragment) - len(fragment.lstrip())
        is_item = bool(_STARTS_WITH_BULLET.match(text, first))
        lead = None
        if is_item and statements:
            previous = statements[-1]
            if previous.is_item:
                lead = previous.lead
            elif text[previous.end - 1] not in ".!?…":
                lead = len(statements) - 1
        statements.append(Statement(first, first + len(stripped), is_item, lead))
        start = position
    return statements


def _line_window(text: str, start: int, end: int, low: int, high: int) -> tuple[int, int] | None:
    """Take the quoted lines and two lines either side, when the text before them is available."""
    lines = [match.span() for match in re.finditer(r"[^\n]+", text[low:high])]
    lines = [(low + a, low + b) for a, b in lines if text[low + a : low + b].strip()]
    touched = [i for i, (a, b) in enumerate(lines) if a < end and b > start]
    if not touched or touched[0] == 0:
        return None
    first, last = lines[max(0, touched[0] - 2)], lines[min(len(lines) - 1, touched[-1] + 2)]
    return first[0], last[1]


def complete_excerpt(
    quote: str, passage: str, *, cut_start: bool = False, cut_end: bool = False
) -> Excerpt | None:
    """Locate a verbatim quote and widen it to the full statement that contains it.

    None means that the quote is absent, or that its beginning or end is missing from the passage.
    """
    words = quote.split()
    if not words:
        return None
    pattern = r"(?<!\w)" + r"\s+".join(re.escape(word) for word in words) + r"(?!\w)"
    match = re.search(pattern, passage) or re.search(pattern, passage, re.IGNORECASE)
    if match is None:
        return None
    statements = split_statements(passage)
    inside = [
        i for i, s in enumerate(statements) if s.start < match.end() and s.end > match.start()
    ]
    if not inside:
        return None
    first, last = statements[inside[0]], statements[inside[-1]]
    # An introduction such as "Remove these items:" says nothing without its list.
    introduced = [s for s in statements if s.lead == inside[-1]]
    if introduced:
        last = introduced[-1]
    # A list that goes on in the next chunk still ends with a complete item.
    list_continues = cut_end and last.is_item and last == statements[-1] and len(statements) > 1
    cut_end = cut_end and not list_continues
    shortened = bool(introduced) and list_continues
    start, end = first.start, last.end

    lead = statements[first.lead] if first.lead is not None else None
    opening = lead or first
    # The introduction of a list, such as "Do not use:", belongs to each of its items.
    orphan = first.is_item and lead is None and all(s.is_item for s in statements[: inside[0]])
    if orphan and cut_start:
        return None
    if statements[0] == opening:
        begins = passage[opening.start]
        if begins.isalpha() and begins.islower():
            return None

    touches_cut = (cut_start and opening == statements[0]) or (cut_end and last == statements[-1])
    if touches_cut or end - start > MAX_STATEMENT_LENGTH:
        if touches_cut and "\n" not in passage[start:end]:
            return None
        window = _line_window(passage, match.start(), match.end(), start, end)
        if window is None or (cut_end and last == statements[-1] and window[1] >= end):
            return None
        return Excerpt(passage[slice(*window)].strip(), *window, partial=True)
    if lead is None:
        return Excerpt(passage[start:end], start, end, partial=orphan or shortened)
    if end - lead.start <= MAX_STATEMENT_LENGTH:
        return Excerpt(passage[lead.start : end], lead.start, end, partial=shortened)
    return Excerpt(f"{passage[lead.start : lead.end]} […] {passage[start:end]}", lead.start, end)
