# Run the project in VS Code (Windows)

**Prototype — not for medical use.** Never enter patient data.

## 1. Install once

1. Install [Visual Studio Code](https://code.visualstudio.com).
2. Open PowerShell and install `uv`, which also provides Python 3.11:

   ```powershell
   winget install astral-sh.uv
   ```

3. Close and reopen VS Code, so that it finds `uv`.

## 2. Open the project

1. If you received a zip file, right-click it and choose **Extract All**. Use a short path such as
   `C:\doctoline`.
2. In VS Code, choose **File > Open Folder** and select the folder `medical-document-assistant-rag`.
   It is the one that contains `app.py`.
3. Choose **Terminal > New Terminal**. Type all the commands below in this terminal.

## 3. Install the libraries

```powershell
uv sync --locked --extra dev
```

The first time, this downloads large files and can take several minutes.

## 4. Start the demonstration

This mode needs no AI model. It uses eight fictional documents.

```powershell
$env:PYTHONUTF8='1'
uv run python scripts/run_demo.py --offline
```

Open <http://127.0.0.1:8501> if the browser does not open by itself. Try these questions:

- Which items must be removed before washing hands?
- Should staff squeeze the wound to make it bleed?
- Which vaccine is recommended for new employees? The correct result is "I could not find this in the
  documents."

Press `Ctrl+C` in the terminal to stop.

## 5. Use the real documents and the AI model

You need the 26 documents and their index, in `data/library`, `data/index` and `data/manifest.jsonl`.
The complete zip file contains them. GitHub does not: follow the [evaluation guide](EVALUATION_GUIDE.md)
to create them.

1. Install [Ollama](https://ollama.com), then download the model (2.5 GB):

   ```powershell
   ollama pull qwen3:4b-instruct
   ```

2. Start the application:

   ```powershell
   uv run --locked streamlit run app.py
   ```

The first question also downloads the search model. The language model has not been evaluated yet, so
check every answer in its source.

## 6. Run the tests

```powershell
uv run pytest -q
```

The last line must say that all tests passed.

## Problems

| Message | What to do |
|---|---|
| `uv` is not recognized | Close VS Code completely and open it again |
| `No such file or directory: scripts/run_demo.py` | The wrong folder is open. Open the folder that contains `app.py` |
| Port 8501 is already in use | Add `--port 8502` to the demonstration command |
| No answer model found | Start Ollama, then run `ollama list` to check the model |
