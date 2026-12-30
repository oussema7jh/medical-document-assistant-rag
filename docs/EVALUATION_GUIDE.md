# Evaluation guide

Follow these steps in order. The three quality targets have not been measured yet.

## 1. Collect the 26 documents

`data/corpus-register.jsonl` lists six French HAS documents and twenty English CDC documents. The
brief asks for 20 to 30, and all 80 questions use the six HAS documents.

Download what can be fetched automatically. Put the other PDF files in `data/library`, under any
name, then check:

```bash
uv run python scripts/prepare_corpus.py download
uv run python scripts/prepare_corpus.py check
```

Files are recognised by their SHA-256. A document reported as missing may have been updated by its
publisher. In that case use the original file, or register the new edition and review its questions.

> **DOC-01 needs a decision.** HAS lists this 2005 hypertension recommendation as suspended. The
> application shows a warning with each citation. Ask the supervisor whether to keep it. Removing it
> means replacing its questions.

## 2. Record the approval

```bash
uv run python scripts/prepare_corpus.py approve --by "Name of the supervisor"
```

Run this only after that person has agreed.

## 3. Review the questions

For each row of `data/eval/test.jsonl` and `test.csv`, open the cited page and check the expected
answer. For each no-answer question, search **all 26** documents, because the CDC documents were
added after the questions were written. Then set `status` to `reviewed` and fill in `reviewed_by`
in both files.

```bash
uv run python scripts/validate_eval.py
```

## 4. Build and calibrate

```bash
uv run python -m rag_assistant.cli ingest data/manifest.jsonl data/library data/extracted/pages.jsonl
uv run python -m rag_assistant.cli build data/extracted/pages.jsonl data/index corpus-v1
uv run python scripts/validate_eval.py --approved-manifest data/manifest.jsonl --split dev --export data/development.jsonl
uv run python scripts/calibrate_retrieval.py data/development.jsonl data/index corpus-v1 data/evaluation-results/calibration.json
```

Write down the chosen `top_k` and `max_distance`. Do not change anything after this point.

## 5. Run the 60 questions once

```bash
uv run python scripts/validate_eval.py --approved-manifest data/manifest.jsonl --split test --export data/final-questions.jsonl
uv run python scripts/evaluate_answers.py run data/final-questions.jsonl data/manifest.jsonl data/index corpus-v1 data/evaluation-results/answers-v1.json --model qwen3:4b-instruct --top-k TOP_K --max-distance MAX_DISTANCE
```

## 6. Judge the answers

Create `data/evaluation-results/reviews-v1.jsonl` with one row per answered question:

```json
{"id": "T-001", "reviewer": "Lyna", "supported": true, "run_sha256": "SHA-256 of answers-v1.json"}
```

Mark `supported` true only if every claim is in the cited extract and the answer covers the question.

```bash
uv run python scripts/evaluate_answers.py score data/final-questions.jsonl data/evaluation-results/answers-v1.json data/evaluation-results/score-v1.json --reviews data/evaluation-results/reviews-v1.jsonl
```

The results appear in the **Evaluation** tab.

## What to report

| Result | Counted on | Target |
|---|---|---|
| Correct source | 45 answerable questions | at least 41 |
| Supported answers | all generated answers | at least 90 % |
| Supported answers, strict | 45 answerable questions, refusals count against | at least 90 % |
| Correct "no answer" | 15 unanswerable questions | at least 13 |

Report both versions of supported answers. The first follows the brief; the second follows the
project rubric and prevents a good score obtained by refusing. Publish raw counts, failures and
latency, and keep the first run even if you correct the system and run it again.
