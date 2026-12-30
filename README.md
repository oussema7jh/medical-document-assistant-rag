# Medical Document Assistant Using RAG

**Prototype — not for medical use.** Doctoline Academic AI PEP Program, Project 05.

The assistant answers staff questions using only approved documents. Each answer shows the document
and page. When the documents do not contain the answer, it says so.

![Answer with its source](docs/images/answer.png)

## Try it in five minutes

Install Python 3.11 and [uv](https://docs.astral.sh/uv/), then:

```bash
uv sync --locked --extra dev
uv run python scripts/run_demo.py --offline
```

The offline demo opens eight fictional documents. It matches words instead of using AI models, so it
shows the screens but not the real answer quality.

For the real assistant, install [Ollama](https://ollama.com) and a local model, then remove
`--offline`:

```bash
ollama pull qwen3:4b-instruct
uv run python scripts/run_demo.py
```

`qwen3:4b-instruct` (2.5 GB, Apache 2.0) is a suggestion for a student laptop. The brief requires a
model approved for the project.

## What it does

| Need in the brief | In the application |
|---|---|
| Upload approved PDF or text documents | **Documents** tab: add files, name the approver, search at once |
| Cut and index the documents | Chunks end between sentences; lists stay with their introduction |
| Find the passages that answer a question | Multilingual E5 search in a local Chroma index |
| Short answer with document name and page | Written answer, checked against its extracts |
| "I could not find this in the documents" | Shown when evidence is missing or fails a check |
| Notice on every screen | "Prototype — not for medical use" |

## How answers are kept faithful

1. The local model picks extracts and writes one or two sentences.
2. Code confirms that each extract is on the cited page and completes any cut sentence. "Give
   codeine…" becomes "Do **not** give codeine…" again.
3. Code compares each sentence of the answer with the statement it comes from: numbers and their
   order, units, negations, limits such as "under twelve", conditions and wording.
4. If a check on the written answer fails, the exact source text is shown instead.

These checks do not prove that the extract answers the question. A person must open the source.

## Status

| Item | State |
|---|---|
| Application, example corpus, automated tests | Done |
| Corpus of 26 documents (6 HAS, 20 CDC) | Approved by Oussema Braham and indexed; the supervisor has still to confirm |
| Search on the 20 development questions | Correct page in the first three results for 13 of 14; 8 of 14 with the calibrated limit |
| Real language model | Not tested yet |
| 60 final and 20 development questions | Written, waiting for review |
| Quality targets (90 %, 90 %, 85 %) | **Not measured yet** |

The [evaluation guide](docs/EVALUATION_GUIDE.md) gives the remaining steps in order.

## Documentation

- [Run the project in VS Code](docs/RUN_IN_VSCODE.md)
- [User guide](docs/USER_GUIDE.md)
- [Setup and configuration](docs/SETUP.md)
- [Evaluation guide](docs/EVALUATION_GUIDE.md)
- [Technical report](docs/TECHNICAL_REPORT.md)
- [Demonstration](docs/DEMO_RUNBOOK.md): [slides](docs/demo/medical-document-assistant.pptx), [3D presentation](docs/demo/medical-document-assistant-3d.html) (download it with the video, then open it in a browser) and [video](docs/demo/medical-document-assistant-demo.mp4)
- [Contribution workflow](CONTRIBUTING.md)

## Team

- **Oussema Braham**: ingestion, indexing, search, calibration, integration
- **Lyna Ben Abderahmen**: questions, answers, citations, interface, user guide

No real patient data, no clinical decisions and no connection to Doctoline systems.
