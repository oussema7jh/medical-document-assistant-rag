"""Create the fictional example documents, their manifest and their questions."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import ListFlowable, PageBreak, Paragraph, SimpleDocTemplate, Spacer

ROOT = Path(__file__).resolve().parents[1] / "examples"
NOTE = "Fictional document written for a student project. It is not medical guidance."

# Each document is a list of pages; each page is a heading followed by paragraphs or lists.
DOCUMENTS = {
    "visitor-policy": (
        "Visitor policy",
        [
            [
                "Visiting hours",
                "Visiting hours on the wards are from 14:00 to 19:00 every day.",
                "No more than two visitors may be at the bedside at the same time.",
                "Children under six years old may visit only with the agreement of the ward manager.",
            ],
            [
                "Visitor register",
                "Reception staff review the printed visitor register each morning at 08:30.",
                "Visitor badges must be returned to reception before leaving the building.",
                "Do not give the ward telephone code to visitors.",
            ],
        ],
    ),
    "hand-hygiene": (
        "Hand hygiene procedure",
        [
            [
                "Alcohol hand rub",
                "Rub hands with alcohol solution for 30 seconds until they are dry.",
                "Do not use alcohol hand rub when hands are visibly dirty.",
            ],
            [
                "Soap and water",
                "Wash hands with soap and water for 60 seconds when they are visibly dirty.",
                "Remove these items before washing hands:",
                ["rings and bracelets", "wrist watches", "false nails"],
            ],
        ],
    ),
    "waste-sorting": (
        "Waste sorting guide",
        [
            [
                "Bag colours",
                "Household waste goes in black bags.",
                "Infectious waste goes in yellow bags.",
                "Paper and cardboard go in blue bins.",
            ],
            [
                "Sharps containers",
                "Close a sharps container when it is three quarters full.",
                "Never put the following in a sharps container:",
                ["gloves", "medicine boxes", "batteries"],
            ],
        ],
    ),
    "sharps-injury": (
        "Sharps injury procedure",
        [
            [
                "First steps",
                "Wash the wound immediately with soap and water.",
                "Do not squeeze the wound to make it bleed.",
            ],
            [
                "Reporting",
                "Report the injury to the occupational health office within 24 hours.",
                "The ward manager keeps the injury form for five years.",
            ],
        ],
    ),
    "cold-chain": (
        "Refrigerated medicine storage",
        [
            [
                "Temperature",
                "Keep the medicine refrigerator between 2 and 8 °C.",
                "Staff record the refrigerator temperature twice a day, at 08:00 and 20:00.",
            ],
            [
                "Power failure",
                "Keep the refrigerator door closed during a power failure.",
                "Call the pharmacy if the temperature stays above 8 °C for more than 30 minutes.",
                "Do not use refrigerated medicines again without the agreement of the pharmacist.",
            ],
        ],
    ),
    "room-cleaning": (
        "Room cleaning schedule",
        [
            [
                "Frequency",
                "Patient rooms are cleaned once a day before noon.",
                "Shared bathrooms are cleaned three times a day.",
            ],
            [
                "After discharge",
                "Clean the mattress cover after each patient discharge.",
                "Curtains are replaced every three months.",
            ],
        ],
    ),
    "linen-handling": (
        "Linen handling",
        [
            [
                "Used linen",
                "Put used linen in the laundry bag at the bedside.",
                "Do not shake used linen in the room.",
            ],
            [
                "Delivery",
                "Clean linen is delivered to each ward on Monday and Thursday.",
                "Store clean linen in a closed cupboard.",
            ],
        ],
    ),
}
ACCESS_TEXT = f"""Building access guide
{NOTE}

The main entrance is open from 06:30 to 21:00.
Staff enter by the north door outside these hours.
Report a lost access card to the security desk on the same day.
The car park gate closes at 22:00.
"""

# (question, document, location, expected answer); None marks a question without an answer.
DEVELOPMENT = [
    ("What are the visiting hours on the wards?", "visitor-policy", "page 1", "14:00 to 19:00"),
    ("Which bags are used for infectious waste?", "waste-sorting", "page 1", "Yellow bags"),
    ("How often are shared bathrooms cleaned?", "room-cleaning", "page 1", "Three times a day"),
    ("When is clean linen delivered to each ward?", "linen-handling", "page 2", "Monday, Thursday"),
    ("What temperature must the medicine refrigerator keep?", "cold-chain", "page 1", "2 to 8 °C"),
    ("When does the car park gate close?", "building-access", "lines 7-7", "22:00"),
    ("Where should staff submit a travel claim?", None, None, None),
    ("What is the menu of the cafeteria today?", None, None, None),
    ("How many holiday days do nurses receive?", None, None, None),
]
FINAL = [
    ("When do staff review the printed visitor register?", "visitor-policy", "page 2", "08:30"),
    ("How many visitors may be at the bedside?", "visitor-policy", "page 1", "Two"),
    ("How long should hands be rubbed with alcohol solution?", "hand-hygiene", "page 1", "30 s"),
    ("Which items must be removed before washing hands?", "hand-hygiene", "page 2", "The list"),
    ("When should a sharps container be closed?", "waste-sorting", "page 2", "Three quarters full"),
    ("Within how many hours must an injury be reported?", "sharps-injury", "page 2", "24 hours"),
    ("Should staff squeeze the wound to make it bleed?", "sharps-injury", "page 1", "No"),
    ("When are curtains replaced?", "room-cleaning", "page 2", "Every three months"),
    ("Can staff shake used linen in the room?", "linen-handling", "page 1", "No"),
    ("Who receives the report of a lost access card?", "building-access", "lines 6-6", "Security"),
    ("Which vaccine is recommended for new employees?", None, None, None),
    ("What is the password of the wireless network?", None, None, None),
    ("Who repairs a broken printer?", None, None, None),
]


def build_pdf(path: Path, title: str, pages: list[list]) -> None:
    styles = getSampleStyleSheet()
    story = []
    for number, (heading, *blocks) in enumerate(pages):
        if number:
            story.append(PageBreak())
        story += [Paragraph(title, styles["Title"]), Paragraph(NOTE, styles["Italic"])]
        story += [Spacer(1, 18), Paragraph(heading, styles["Heading2"])]
        for block in blocks:
            if isinstance(block, list):
                items = [Paragraph(item, styles["BodyText"]) for item in block]
                story.append(ListFlowable(items, bulletType="bullet", start="•"))
            else:
                story.append(Paragraph(block, styles["BodyText"]))
    SimpleDocTemplate(str(path), pagesize=A4, title=title, invariant=1).build(story)


def write_rows(path: Path, rows: list[dict]) -> None:
    text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    path.write_text(text, encoding="utf-8", newline="\n")


def main() -> None:
    folder = ROOT / "documents"
    folder.mkdir(parents=True, exist_ok=True)
    titles = {key: title for key, (title, _) in DOCUMENTS.items()}
    titles["building-access"] = "Building access guide"
    for key, (title, pages) in DOCUMENTS.items():
        build_pdf(folder / f"{key}.pdf", title, pages)
    (folder / "building-access.txt").write_text(ACCESS_TEXT, encoding="utf-8", newline="\n")
    records = [
        {
            "document_id": path.stem,
            "filename": path.name,
            "title": titles[path.stem],
            "source_url": "",
            "version": "example-1",
            "language": "en",
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "approval_status": "approved",
            "approved_by": "Fictional example",
            "notice": NOTE,
        }
        for path in sorted(folder.iterdir())
        if path.suffix in {".pdf", ".txt"}
    ]
    write_rows(ROOT / "manifest.jsonl", records)
    for name, split, rows in (("dev", "development", DEVELOPMENT), ("test", "example", FINAL)):
        write_rows(
            ROOT / f"{name}.jsonl",
            [
                {
                    "id": f"{name}-{number:02}",
                    "split": split,
                    "question": question,
                    "answerable": document is not None,
                    "document_id": document,
                    "location": location,
                    "expected_answer": expected,
                }
                for number, (question, document, location, expected) in enumerate(rows, 1)
            ],
        )
    print(f"Wrote {len(records)} documents to {folder}")


if __name__ == "__main__":
    main()
