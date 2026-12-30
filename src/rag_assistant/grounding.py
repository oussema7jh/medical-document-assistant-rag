"""Check a written answer against its evidence before anyone reads it.

These rules are deliberately strict. An answer that fails is replaced by the verbatim source
text, so a false alarm costs some fluency and never costs accuracy.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass

from .statements import NEGATION, QUALIFIER, split_statements

_NUMBER = re.compile(r"\d+(?:[.,]\d+)?")
_MEASURE = re.compile(
    r"(\d+(?:[.,]\d+)?)\s*(%|°\s*c|mmhg|mg(?:/kg(?:/(?:j|jour|day|d))?)?|µg|mcg|kg|g|ml|cl|l|cm|mm|"
    r"seconds?|secondes?|s|minutes?|min|hours?|heures?|h|days?|jours?|j|weeks?|semaines?|months?|"
    r"mois|years?|ans?)(?![\w/])",
    re.IGNORECASE,
)
_WORD = re.compile(r"[^\W\d_]{4,}")
_TOKEN = re.compile(r"\d+(?:[.,]\d+)?|[<>≤≥]=?|[^\W\d_]+|[,;:.!?()\[\]•]")
_ACRONYM = re.compile(r"\b[A-Z][A-Z0-9]+\b")
_NOT = frozenset(
    ["not", "no", "never", "none", "cannot", "non", "pas", "jamais", "aucun", "aucune"]
)
# Words that change who, when or how much. They are written without accents.
_LIMITS = frozenset(
    [
        "ne",
        "n",
        "neither",
        "nor",
        "ni",
        "without",
        "sans",
        "only",
        "unless",
        "if",
        "when",
        "except",
        "maximum",
        "minimum",
        "least",
        "most",
        "more",
        "less",
        "fewer",
        "under",
        "over",
        "below",
        "above",
        "before",
        "after",
        "until",
        "within",
        "between",
        "sauf",
        "uniquement",
        "seulement",
        "si",
        "quand",
        "lorsque",
        "lorsqu",
        "moins",
        "plus",
        "jusqu",
        "avant",
        "apres",
        "sous",
        "entre",
        "depuis",
        "cas",
        "dela",
    ]
)
_LIMIT_FAMILY = re.compile(
    r"(?:avoid|contraindicat|prohibit|forbid|except|eviter|evit|contre$|indiqu|interdi|deconseill|"
    r"depass|excee|exced|maxim|minim|inferieur|superieur|stop$)"
)
_SHORT_STOPWORDS = frozenset(
    [
        "the",
        "and",
        "for",
        "are",
        "was",
        "has",
        "had",
        "can",
        "may",
        "its",
        "who",
        "how",
        "you",
        "our",
        "out",
        "per",
        "any",
        "all",
        "use",
        "les",
        "des",
        "une",
        "est",
        "son",
        "ses",
        "ces",
        "cet",
        "qui",
        "que",
        "par",
        "sur",
        "aux",
        "ont",
        "ils",
        "pas",
        "lui",
        "dit",
    ]
)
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


@dataclass(frozen=True)
class _Token:
    kind: str  # "word", "number", "limit" (it changes the meaning) or "break" (end of a clause)
    value: str


def _tokens(text: str) -> list[_Token]:
    """Keep what carries meaning: words, numbers, negations, limits and clause endings."""
    tokens = []
    # "Dès" (from) is a limit, but without its accent it looks like the article "des".
    marked = re.sub(r"\bdès\b", "depuis", text, flags=re.IGNORECASE)
    plain = re.sub(r"n['’]t\b", " not", _plain(marked))
    for value in _TOKEN.findall(plain):
        if value[0].isdigit():
            tokens.append(_Token("number", value.replace(",", ".")))
        elif value in _NOT:
            tokens.append(_Token("limit", "not"))
        elif value[0] in "<>≤≥" or value in _LIMITS or _LIMIT_FAMILY.match(value):
            tokens.append(_Token("limit", value))
        elif not value[0].isalpha() or value in {"but", "mais"}:
            tokens.append(_Token("break", value))
        elif len(value) > 2 and value not in _STOPWORDS and value not in _SHORT_STOPWORDS:
            tokens.append(_Token("word", value))
    return tokens


def _same_word(a: str, b: str) -> bool:
    """Accept plural and verb endings, but not two names that only begin alike."""
    if a == b:
        return True
    shared = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    if max(len(a), len(b)) - shared > 3:
        return False
    return shared >= 4 or shared == min(len(a), len(b))


def _same(a: _Token, b: _Token) -> bool:
    if a.kind == b.kind == "word":
        return _same_word(a.value, b.value)
    return a == b


def _groups(text: str) -> list[list[_Token]]:
    """Return the tokens of each statement; a list stays with its introduction."""
    groups: list[str] = []
    in_list = False
    for statement in split_statements(text):
        value = text[statement.start : statement.end]
        in_list = in_list or statement.is_item
        if in_list and groups:
            groups[-1] += "\n; " + value
        else:
            groups.append(value)
    return [tokens for tokens in map(_tokens, groups) if any(t.kind != "break" for t in tokens)]


def _agrees(sentence: list[_Token], source: list[_Token]) -> bool:
    """Tell whether a sentence keeps the limits of one source statement and the order of its facts."""
    said = [token for token in sentence if token.kind != "break"]
    limits = [i for i, token in enumerate(source) if token.kind == "limit"]
    numbers = {token.value for token in source if token.kind == "number"}
    if not limits and len(numbers) < 2 and not any(token.kind == "limit" for token in said):
        return all(any(_same(token, other) for other in source) for token in said)

    used: list[int] = []
    for token in said:
        start = used[-1] + 1 if used else 0
        found = next((i for i in range(start, len(source)) if _same(token, source[i])), None)
        if found is None:
            return False
        # Jumping over another number could attach this one to the wrong group of patients.
        skipped = source[start:found]
        if used and token.kind == "number" and any(other.kind == "number" for other in skipped):
            return False
        used.append(found)
    for limit in limits:
        # "Not", "under" or "if" mean nothing without the words that follow them.
        for i in range(limit, len(source)):
            if source[i].kind == "break":
                break
            if i not in used:
                return False
    return True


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
    title_words = [token for title in titles for token in _tokens(title) if token.kind == "word"]
    known = [*_tokens(source), *title_words]
    if any(
        token.kind == "word" and not any(_same(token, other) for other in known)
        for token in _tokens(answer)
    ):
        return "wording"
    names = set(re.findall(r"\w+", _plain("\n".join([source, *titles]))))
    if any(_plain(name) not in names for name in _ACRONYM.findall(answer)):
        return "wording"

    statements = [group for text in evidence for group in _groups(text)]
    covered: set[int] = set()
    for sentence in _groups(answer):
        fits = []
        for number, statement in enumerate(statements):
            # Naming the document is allowed, although its title is not part of the extract.
            kept = [
                token
                for token in sentence
                if any(_same(token, other) for other in statement)
                or not any(_same(token, other) for other in title_words)
            ]
            if _agrees(kept, statement):
                fits.append(number)
        if not fits:
            return "meaning"
        covered.update(fits)
    for number, statement in enumerate(statements):
        if number not in covered and any(token.kind == "limit" for token in statement):
            return "condition"
    return None
