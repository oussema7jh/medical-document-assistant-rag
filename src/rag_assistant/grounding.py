"""Check a written answer against its evidence before anyone reads it.

These rules are deliberately strict. An answer that fails is replaced by the verbatim source
text, so a false alarm costs some fluency and never costs accuracy.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence

from .statements import NEGATION, QUALIFIER

_NUMBER = re.compile(r"\d+(?:[.,]\d+)?")
_MEASURE = re.compile(
    r"(\d+(?:[.,]\d+)?)\s*(%|°\s*c|mmhg|mg(?:/kg(?:/(?:j|jour|day|d))?)?|µg|mcg|kg|g|ml|cl|l|cm|mm|"
    r"seconds?|secondes?|s|minutes?|min|hours?|heures?|h|days?|jours?|j|weeks?|semaines?|months?|"
    r"mois|years?|ans?)(?![\w/])",
    re.IGNORECASE,
)
_WORD = re.compile(r"[^\W\d_]{4,}")
_STOPWORDS = frozenset(
    [
        "about",
        "after",
        "also",
        "been",
        "before",
        "being",
        "both",
        "does",
        "during",
        "each",
        "from",
        "have",
        "here",
        "into",
        "must",
        "need",
        "needs",
        "only",
        "other",
        "over",
        "same",
        "shall",
        "should",
        "some",
        "such",
        "than",
        "that",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "through",
        "under",
        "until",
        "very",
        "were",
        "what",
        "when",
        "where",
        "which",
        "while",
        "will",
        "with",
        "within",
        "would",
        "your",
        "according",
        "document",
        "documents",
        "states",
        "says",
        "alors",
        "aussi",
        "avec",
        "avant",
        "cette",
        "ceux",
        "comme",
        "dans",
        "depuis",
        "doit",
        "doivent",
        "donc",
        "elle",
        "elles",
        "entre",
        "etre",
        "leur",
        "leurs",
        "mais",
        "meme",
        "nous",
        "pendant",
        "peut",
        "peuvent",
        "plus",
        "pour",
        "quand",
        "quel",
        "quelle",
        "quels",
        "quelles",
        "selon",
        "sera",
        "sont",
        "sous",
        "tout",
        "toute",
        "toutes",
        "tous",
        "vers",
        "vous",
        "apres",
        "chez",
        "lors",
        "ainsi",
    ]
)


def _plain(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text.casefold())
    return "".join(char for char in decomposed if not unicodedata.combining(char))


def stems(text: str) -> set[str]:
    """Reduce words to a short prefix so that plural and verb endings still match."""
    return {word[:5] for word in _WORD.findall(_plain(text)) if word not in _STOPWORDS}


def _numbers(text: str) -> set[str]:
    return {number.replace(",", ".") for number in _NUMBER.findall(text)}


def _measures(text: str) -> set[tuple[str, str]]:
    return {
        (number.replace(",", "."), re.sub(r"\s+", "", unit.casefold()).rstrip("s") or "s")
        for number, unit in _MEASURE.findall(text)
    }


def unsupported_reason(
    answer: str, evidence: Sequence[str], titles: Sequence[str] = ()
) -> str | None:
    """Return why a written answer cannot be shown, or None when every check passes."""
    if not answer.strip():
        return "empty"
    if answer.rstrip().endswith(":"):
        return "unfinished"
    source = "\n".join(evidence)
    if not _numbers(answer) <= _numbers(source):
        return "number"
    if not _measures(answer) <= _measures(source):
        return "unit"
    if bool(NEGATION.search(answer)) != bool(NEGATION.search(source)):
        return "negation"
    if QUALIFIER.search(source) and not QUALIFIER.search(answer):
        return "condition"
    known = stems(source) | stems(" ".join(titles))
    if stems(answer) - known:
        return "wording"
    return None
