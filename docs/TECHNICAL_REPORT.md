# Technical report

**Prototype — not for medical use.**

## Purpose

The assistant answers staff questions from 20 to 30 approved documents, cites the document and page,
and declines when the evidence is missing. Everything runs on one computer.

## Design

| Step | Module | Main decision |
|---|---|---|
| Read | `ingestion.py` | Page by page; SHA-256 checked; pages without text reported |
| Split | `statements.py`, `chunking.py` | 300 encoder tokens, 50 overlap, cuts between statements |
| Index | `embeddings.py`, `index.py` | Multilingual E5, Chroma, cosine distance, one collection per version |
| Search | `retrieval.py`, `calibration.py` | Top 3, 5 or 8 and a limit chosen on development questions |
| Answer | `generation.py` | Local Ollama model returns extracts and a short answer as JSON |
| Verify | `citations.py`, `grounding.py` | Extracts must exist; the answer must agree with them |
| Show | `app.py`, `library.py` | Ask, documents, evaluation and help screens |

### Complete quotations

PDF text breaks lines anywhere. The program therefore groups text into statements that end at
sentence punctuation, a list item or a heading. When unsure, it keeps two statements together. Each
quotation is widened to its full statement, and a list item keeps its introduction. A quotation whose
beginning or end was cut away is refused.

### Checked answers

A written answer is displayed only if its numbers, units and words appear in the extracts, and if
negations and conditions agree. Otherwise the exact extract is displayed. The rules are strict: some
correct answers will be shown as source text.

## Tests

The suite covers extraction, chunk boundaries, quotations, written answers, failures of the model,
document import, the interface and the scoring tools. One test places a warning at 65 positions
around a chunk boundary and confirms that its negation is never lost. Tests use stand-in models.

## Results

**The quality targets have not been measured.** The corpus must first be approved and the questions
reviewed. See the [evaluation guide](EVALUATION_GUIDE.md).

## Limits

- The checks compare words. They cannot tell whether an extract answers the question.
- A sentence that continues on the next page may be incomplete.
- Tables lose their columns in PDF extraction. Long ones are shown in part, with a warning.
- Scanned pages are reported but not read.
- An answer in another language than the document is replaced by the source text.
- The application cannot know whether a newer edition of a document exists.
