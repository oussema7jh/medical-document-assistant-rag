"""Prepare the human review of the evaluation questions, then record it.

    uv run python scripts/review_questions.py page
    uv run python scripts/review_questions.py apply path/to/review.json

The page shows each question beside the text of its cited page. Only a person can decide.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
import unicodedata
from html import escape
from pathlib import Path

DATA = Path("data/eval")
STYLE = """
body{font:16px/1.5 system-ui,sans-serif;color:#172D37;margin:0;background:#F3F7F8}
header{position:sticky;top:0;background:#fff;border-bottom:1px solid #C4D4D9;padding:12px 24px;
display:flex;gap:16px;align-items:center;flex-wrap:wrap}h1{font-size:18px;margin:0}
main{max-width:900px;margin:0 auto;padding:16px}
article{background:#fff;border:1px solid #C4D4D9;border-radius:6px;padding:16px 20px;margin:0 0 16px}
h2{font-size:17px;margin:0 0 8px}.answer{border-left:4px solid #136A69;padding-left:12px}
pre{white-space:pre-wrap;font:14px/1.5 system-ui;background:#F3F7F8;padding:12px;max-height:320px;
overflow:auto}mark{background:#FFE9A8}label{margin-right:18px}a{color:#136A69}
button{background:#136A69;color:#fff;border:0;border-radius:5px;padding:9px 14px;font:inherit}
input[type=text]{font:inherit;padding:6px;border:1px solid #8AA3AB;border-radius:4px}
.note{width:100%;box-sizing:border-box;margin-top:8px}small{color:#4A5F69}
"""
SCRIPT = """
const boxes=[...document.querySelectorAll('article')],count=document.getElementById('count');
const state=()=>Object.fromEntries(boxes.map(a=>[a.id,{decision:
(a.querySelector('input[type=radio]:checked')||{}).value||'',note:a.querySelector('.note').value}]));
const update=()=>{const s=state();count.textContent=
Object.values(s).filter(x=>x.decision).length+' of '+boxes.length+' reviewed';
try{localStorage.setItem('review',JSON.stringify(s))}catch{}};
try{const s=JSON.parse(localStorage.getItem('review')||'{}');for(const a of boxes){const x=s[a.id];
if(!x)continue;a.querySelector('.note').value=x.note;
if(x.decision)a.querySelector(`input[value=${x.decision}]`).checked=true}}catch{}
document.addEventListener('input',update);update();
document.getElementById('save').onclick=()=>{const reviewer=document.getElementById('who').value.trim();
if(!reviewer){alert('Enter your name first.');return}
const blob=new Blob([JSON.stringify({reviewer,questions:state()},null,2)],{type:'application/json'});
const link=document.createElement('a');link.href=URL.createObjectURL(blob);link.download='review.json';
link.click()};
"""


def read(split: str) -> list[dict]:
    lines = (DATA / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def plain(text: str) -> str:
    parts = unicodedata.normalize("NFKD", text.casefold())
    return "".join(char for char in parts if not unicodedata.combining(char))


def highlight(text: str, answer: str) -> str:
    """Mark the words and numbers of the expected answer in the page text."""
    wanted = set(re.findall(r"\d+(?:[.,]\d+)?|[a-z]{5,}", plain(answer)))
    pieces = re.split(r"(\w+(?:[.,]\d+)?)", text)
    return "".join(
        f"<mark>{escape(piece)}</mark>" if plain(piece) in wanted else escape(piece)
        for piece in pieces
    )


def build_page(output: Path, library: Path) -> int:
    from pypdf import PdfReader

    readers: dict[str, PdfReader] = {}
    cards = []
    for row in [*read("test"), *read("dev")]:
        key = row["question_id"]
        if row["answerable"]:
            document, number = row["document_id"], row["page"]
            path = library / f"{document}.pdf"
            reader = readers.setdefault(document, PdfReader(path))
            text = reader.pages[number - 1].extract_text() or ""
            link = f"{path.resolve().as_uri()}#page={number}"
            evidence = (
                f'<p><a href="{escape(link)}" target="_blank">Open {document}, page {number}</a></p>'
                f"<details><summary>Text of the page</summary>"
                f"<pre>{highlight(text, row['expected_answer'])}</pre></details>"
            )
            task = "Is this answer exactly what the page says?"
        else:
            evidence = f"<p><small>{escape(row['notes'])}</small></p>"
            task = "Is it true that none of the 26 documents answers this question?"
        cards.append(
            f'<article id="{key}"><h2>{key}. {escape(row["question"])}</h2>'
            f'<p class="answer">{escape(row["expected_answer"])}</p>{evidence}<p><b>{task}</b></p>'
            f'<label><input type="radio" name="{key}" value="correct"> Yes, correct</label>'
            f'<label><input type="radio" name="{key}" value="wrong"> No, needs a change</label>'
            f'<input class="note" type="text" aria-label="Note for {key}" placeholder="Note">'
            "</article>"
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8"><title>Question review</title>'
        f"<style>{STYLE}</style><header><h1>Question review</h1><span id=count></span>"
        '<input id="who" type="text" placeholder="Your name" aria-label="Your name">'
        f'<button id="save">Save review.json</button></header><main>{"".join(cards)}</main>'
        f"<script>{SCRIPT}</script></html>",
        encoding="utf-8",
    )
    return len(cards)


def apply_review(path: Path) -> tuple[int, list[str]]:
    review = json.loads(path.read_text(encoding="utf-8"))
    reviewer = str(review["reviewer"]).strip()
    if not reviewer:
        raise ValueError("The review has no reviewer name")
    accepted, pending = 0, []
    for split in ("dev", "test"):
        rows = read(split)
        for row in rows:
            decision = review["questions"].get(row["question_id"], {})
            if decision.get("decision") == "correct":
                row.update(status="reviewed", reviewed_by=reviewer)
                accepted += 1
                continue
            if decision.get("decision") == "wrong":
                row.update(status="draft_pending_review", reviewed_by=None)
            if row["status"] != "reviewed":
                state = "needs a change" if decision.get("decision") else "not reviewed"
                pending.append(f"{row['question_id']}: {state}. {decision.get('note', '')}".strip())
        (DATA / f"{split}.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
            encoding="utf-8",
            newline="\n",
        )
        table = DATA / f"{split}.csv"
        raw = table.read_bytes()
        cells = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline="")))
        for cell, row in zip(cells, rows, strict=True):
            cell.update(status=row["status"], reviewed_by=row["reviewed_by"] or "")
        stream = io.StringIO(newline="")
        ending = "\r\n" if b"\r\n" in raw else "\n"
        writer = csv.DictWriter(stream, list(cells[0]), lineterminator=ending)
        writer.writeheader()
        writer.writerows(cells)
        prefix = b"\xef\xbb\xbf" if raw.startswith(b"\xef\xbb\xbf") else b""
        table.write_bytes(prefix + stream.getvalue().encode("utf-8"))
    return accepted, pending


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", choices=("page", "apply"))
    parser.add_argument("review", type=Path, nargs="?")
    parser.add_argument("--output", type=Path, default=Path("data/review/questions.html"))
    parser.add_argument("--library", type=Path, default=Path("data/library"))
    args = parser.parse_args()
    if args.action == "page":
        print(f"{build_page(args.output, args.library)} questions written to {args.output}")
    elif args.review is None:
        parser.error("apply needs the review.json file")
    else:
        accepted, pending = apply_review(args.review)
        print(f"{accepted} questions marked as reviewed.")
        print("\n".join(pending))


if __name__ == "__main__":
    main()
