import pytest

from rag_assistant.chunking import split_page
from rag_assistant.grounding import unsupported_reason
from rag_assistant.ingestion import PageRecord, repair_symbols
from rag_assistant.statements import complete_excerpt, display_text, split_statements

WARNING = "Do not give codeine to children under twelve."


def test_quote_without_its_negation_is_completed():
    text = f"General rules apply. {WARNING} Ask the pharmacist."
    assert complete_excerpt("give codeine to children under twelve.", text).text == WARNING


@pytest.mark.parametrize("before", range(240, 305))
def test_negation_survives_every_chunk_boundary(before):
    text = " ".join(["Word."] * before) + f" {WARNING} " + " ".join(["More."] * 60)
    for chunk in split_page(PageRecord("d", "1", "page 1", text), "v"):
        found = complete_excerpt(
            "give codeine to children under twelve.",
            chunk.text,
            cut_start=chunk.cut_start,
            cut_end=chunk.cut_end,
        )
        assert found is None or found.text == WARNING


def test_quote_is_refused_when_its_beginning_was_cut():
    text = "Never " + "very " * 20 + "give codeine to children"
    chunks = split_page(PageRecord("d", "1", "page 1", text), "v", size=10, overlap=2)
    assert chunks[-1].cut_start and not chunks[0].cut_start
    assert complete_excerpt("give codeine to children", chunks[-1].text, cut_start=True) is None
    # A page that starts in the middle of a sentence is refused too.
    assert complete_excerpt("give codeine to children.", "give codeine to children. Next.") is None


def test_list_items_keep_their_introduction():
    text = "Do not use the following:\n- codeine\n- aspirin\n\nStaff wash their hands."
    assert complete_excerpt("aspirin", text).text == (
        "Do not use the following:\n- codeine\n- aspirin"
    )
    assert complete_excerpt("codeine", text).text == "Do not use the following:\n- codeine"
    orphan = "- codeine\n- aspirin"
    assert complete_excerpt("aspirin", orphan, cut_start=True) is None
    assert complete_excerpt("aspirin", orphan).partial


def test_introduction_brings_its_whole_list():
    text = "Wash hands. Remove these items:\n• rings\n• watches\n\nThen dry hands."
    expected = "Remove these items:\n• rings\n• watches"
    assert complete_excerpt("Remove these items:", text).text.startswith(expected)
    assert unsupported_reason("Remove these items:", [text]) == "unfinished"

    long_list = "Remove these items:\n" + "\n".join(f"• item number {i}" for i in range(9))
    first, *rest = split_page(PageRecord("d", "1", "page 1", long_list), "v", size=20, overlap=0)
    assert first.cut_end and rest[0].cut_start
    excerpt = complete_excerpt("Remove these items:", first.text, cut_end=True)
    assert excerpt.text == first.text and excerpt.partial
    assert not complete_excerpt("item number 1", first.text, cut_end=True).partial


def test_list_moves_to_the_next_chunk_with_its_introduction():
    text = "One two three four five six. Do not use:\n- codeine\n- aspirin"
    chunks = split_page(PageRecord("d", "1", "page 1", text), "v", size=10, overlap=0)
    assert chunks[1].text == "Do not use:\n- codeine\n- aspirin"
    assert not chunks[1].cut_start


def test_table_rows_and_abbreviations_keep_their_context():
    table = "TDR positif\nAmoxicilline 50 mg/kg/j en 2 prises\nAllergie\nCefpodoxime"
    assert complete_excerpt("Amoxicilline 50 mg/kg/j en 2 prises", table).text == table
    dose = "The dose must never exceed approx. 5 mg per day."
    assert complete_excerpt("5 mg per day.", dose).text == dose
    assert complete_excerpt("5 mg", "Give 15 mg.") is None


def test_long_table_returns_neighbouring_rows_marked_partial():
    table = "\n".join(f"Row {i} takes {i} tablets of the product" for i in range(80))
    excerpt = complete_excerpt("Row 40 takes 40 tablets", table)
    assert excerpt.partial
    assert excerpt.text.splitlines()[0].startswith("Row 38")
    assert excerpt.text.splitlines()[-1].startswith("Row 42")


def test_statements_cover_all_words():
    text = "Title\n\nFirst rule. Second rule, e.g. this one.\n• item one\n• item two\nLast"
    joined = " ".join(text[s.start : s.end] for s in split_statements(text))
    assert joined.split() == text.split()


def test_pdf_list_markers_are_restored():
    assert repair_symbols("Bring:\n\x7f\nwater\n\uf0b7 bread\n") == "Bring:\n• water\n• bread\n"
    assert repair_symbols("2 à 8 °C, ≥ 90 %") == "2 à 8 °C, ≥ 90 %"
    assert display_text("Bring:\n• cold\nwater\n• bread") == "Bring:\n• cold water\n• bread"


SOURCE = "Amoxicilline : 50 mg/kg/j en 2 prises par jour, sans dépasser 2 g par jour, 6 jours."


@pytest.mark.parametrize(
    ("answer", "reason"),
    [
        ("Amoxicilline 50 mg/kg/j en 2 prises, sans dépasser 2 g par jour, 6 jours.", None),
        ("Amoxicilline 60 mg/kg/j, sans dépasser 2 g par jour.", "number"),
        ("Amoxicilline 50 mg/kg/j, sans dépasser 2 mg par jour.", "unit"),
        ("Amoxicilline 50 mg/kg/j en 2 prises par jour.", "negation"),
        ("Azithromycine, sans dépasser 2 g par jour.", "wording"),
    ],
)
def test_written_answer_checks(answer, reason):
    assert unsupported_reason(answer, [SOURCE]) == reason


def test_missing_condition_is_detected():
    source = "Visitors may enter only with a badge."
    assert unsupported_reason("Visitors may enter with a badge.", [source]) == "condition"


@pytest.mark.parametrize(
    ("source", "answer"),
    [
        (
            "Do not give codeine to children. Never exceed 2 g.",
            "Give codeine to children. Never exceed 2 g.",
        ),
        ("Traitement non recommandé chez l'enfant.", "Traitement recommandé chez l'enfant."),
        (WARNING, "Do not give codeine to children over twelve."),
        ("Prendre le comprimé avant le repas.", "Prendre le comprimé après le repas."),
        ("Le vaccin est recommandé dès 65 ans.", "Le vaccin est recommandé après 65 ans."),
        ("Pas d'antibiotique si le score < 2.", "Pas d'antibiotique si le score est de 2."),
        ("Le vaccin VHB est proposé.", "Le vaccin VHC est proposé."),
        ("Adultes 500 mg, enfants 250 mg.", "Adultes 250 mg, enfants 500 mg."),
    ],
)
def test_answer_with_a_changed_meaning_is_refused(source, answer):
    assert unsupported_reason(source, [source]) is None
    assert unsupported_reason(answer, [source]) is not None


@pytest.mark.parametrize(
    ("source", "answer"),
    [
        ("Wash hands with soap for 40 seconds.", "Hands are washed for 40 seconds."),
        (
            "Des antibiotiques sont prescrits pendant 7 jours dans les pyélonéphrites.",
            "Des antibiotiques sont prescrits pendant 7 jours.",
        ),
        (
            "L'utilité des corticoïdes systémiques et locaux n'est pas démontrée.",
            "L'utilité des corticoïdes n'est pas démontrée.",
        ),
    ],
)
def test_faithful_short_answer_is_accepted(source, answer):
    assert unsupported_reason(answer, [source]) is None


def test_item_after_an_explained_item_keeps_its_introduction():
    items = "• codeine. It is a strong opioid.\n• aspirin 500 mg\n• tramadol"
    excerpt = complete_excerpt("aspirin 500 mg", f"Do not use:\n{items}")
    assert excerpt.text.startswith("Do not use:")
    assert unsupported_reason("Use aspirin 500 mg.", [excerpt.text]) == "negation"
    # Without an introduction in the passage, the reader is told that something may be missing.
    assert complete_excerpt("aspirin 500 mg", items).partial
    closed = "The following are forbidden in children.\n• aspirin\n• codeine"
    assert complete_excerpt("aspirin", closed).text.startswith("The following are forbidden")


def test_quote_found_in_two_statements_is_refused():
    text = "Child: 500 mg daily for 3 days. Adult: 500 mg daily for 7 days."
    assert complete_excerpt("500 mg daily", text) is None
    assert complete_excerpt("500 mg daily for 7 days", text).text.startswith("Adult")


def test_long_extract_keeps_a_distant_negation():
    middle = "\n".join(f"condition number {i} described in the long annex" for i in range(40))
    text = f"Do not give this medicine to patients who have\n{middle}\nand give 500 mg twice daily."
    excerpt = complete_excerpt("give 500 mg twice daily.", text)
    assert excerpt.partial and excerpt.text.startswith("Do not give this medicine")
