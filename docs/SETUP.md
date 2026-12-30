# Setup and configuration

## Install

1. Install Python 3.11, [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com).
2. Run `uv sync --locked --extra dev`.
3. Run `uv run pytest -q` to check the installation.
4. Install the approved model, for example `ollama pull qwen3:4b-instruct`.
5. Set `OLLAMA_NO_CLOUD=1` for the Ollama server, so that it uses local models only.

The first real search downloads the encoder `intfloat/multilingual-e5-small`. After that, the
assistant works without the internet.

## Start

```bash
uv run python scripts/run_demo.py            # fictional example corpus
uv run --locked streamlit run app.py         # your own corpus
```

Open the address shown in the terminal, normally `http://127.0.0.1:8501`.

## Settings

| Variable | Default | Purpose |
|---|---|---|
| `RAG_OLLAMA_MODEL` | Choose in the sidebar | Fixes the approved model |
| `RAG_MANIFEST` | `data/manifest.jsonl` | Register of approved documents |
| `RAG_LIBRARY` | `data/library` | Document files |
| `RAG_INDEX_DIR` | `data/index` | Search indexes |
| `RAG_CORPUS_VERSION` | Newest | Corpus selected at start |
| `RAG_CALIBRATION` | `data/evaluation-results/calibration.json` | Search settings from calibration |
| `RAG_DEV_QUESTIONS` | `data/development.jsonl` | Questions used to calibrate |
| `RAG_RESULTS` | `data/evaluation-results` | Scores shown in the Evaluation tab |

A new corpus reuses the last calibration made with the same encoder. Without any calibration, the
application uses 5 passages and a distance limit of 0.22. That limit is an untested default.

Documents, indexes and results stay out of Git. Never add patient data or secrets.
