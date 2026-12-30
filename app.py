"""Streamlit entry point for the medical document assistant."""

from __future__ import annotations

import json
import os
import re
from html import escape
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

import streamlit as st

from rag_assistant import embeddings, generation, pipeline
from rag_assistant.calibration import calibrate
from rag_assistant.evaluation import TARGETS
from rag_assistant.generation import MAX_QUESTION_LENGTH
from rag_assistant.library import NewDocument, add_documents, build_corpus, read_library
from rag_assistant.retrieval import retrieve
from rag_assistant.ui_corpus import available_versions, retrieval_settings

if TYPE_CHECKING:
    from rag_assistant.schemas import AnswerResponse, Citation

PROTOTYPE_NOTICE = "Prototype — not for medical use"
PARTIAL_NOTICE = (
    "This extract belongs to a longer table or list. A condition may be outside it. "
    "Open the page to read all of it."
)
# Used only until a corpus is calibrated. It is an untested default, and the screen says so.
PROVISIONAL_SETTINGS = (5, 0.22)
OFFLINE_SETTINGS = (5, 0.76)
ERROR_MESSAGES = {
    "empty_question": "Enter a question to search the documents.",
    "question_too_long": "Shorten the question and search again.",
    "invalid_corpus": "The document register could not be read. Check it before searching again.",
    "retrieval_failed": "The document index could not be searched. Rebuild it in Documents.",
    "model_unavailable": "The answer model is not running. Start Ollama, then search again.",
    "model_timeout": "The answer model took too long to reply. Try the question again.",
}
METRICS = {
    "citation_accuracy": ("Correct source cited", "correct_sources", "answerable"),
    "grounding_accuracy": ("Answers supported by the documents", "supported_answers", "answered"),
    "abstention": ("Correct “no answer”", "correct_abstentions", "absent"),
}
STYLE = """
<style>
.block-container {max-width: 58rem; padding-top: 2.6rem;}
h1 {font-size: 2rem !important; padding-bottom: 0.4rem !important;}
[class*="st-key-example-"] button {height: 100%; text-align: left;}
[class*="st-key-example-"] button p {white-space: normal;}
.lead {color: #4A5F69; margin: -0.6rem 0 0.4rem; font-size: 1.02rem;}
.answer {border-left: 4px solid #136A69; background: #F3F7F8; padding: 1.1rem 1.3rem;
  border-radius: 0 6px 6px 0; font-size: 1.12rem; line-height: 1.6; white-space: pre-wrap;
  overflow-wrap: anywhere; color: #172D37;}
.asked {color: #4A5F69; margin: 0.4rem 0 0.7rem; overflow-wrap: anywhere;}
.excerpt {border-left: 3px solid #C4D4D9; padding: 0.1rem 0 0.1rem 0.9rem; line-height: 1.55;
  white-space: pre-wrap; overflow-wrap: anywhere; color: #172D37;}
.facts {margin: 0; display: grid; grid-template-columns: auto 1fr; gap: 0.3rem 0.9rem; font-size: 0.9rem;}
.facts dt {color: #4A5F69;} .facts dd {margin: 0; overflow-wrap: anywhere; color: #172D37;}
</style>
"""


def env_path(name: str, default: str) -> Path:
    return Path(os.environ.get(name, default))


def is_offline_demo() -> bool:
    return os.environ.get("RAG_OFFLINE_DEMO") == "1"


@st.cache_resource(show_spinner="Loading the search model…")
def encoder_resource(offline: bool) -> tuple[object, Lock]:
    if offline:
        from rag_assistant.demo import KeywordEncoder

        return KeywordEncoder(), Lock()
    return embeddings.Encoder(), Lock()


@st.cache_data(ttl=15, show_spinner=False)
def installed_models() -> list[str]:
    return generation.OllamaModel.installed()


def html_block(css_class: str, value: str) -> None:
    st.html(f'<div class="{css_class}">{escape(value)}</div>')


def markdown_literal(value: str) -> str:
    return re.sub(r"([\\`*_{}\[\]()#+.!|>~$:-])", r"\\\1", escape(value)).replace("\n", " ")


def place(location: str) -> str:
    """Write a one-line range as a single line."""
    match = re.fullmatch(r"lines (\d+)-(\d+)", location)
    return f"line {match[1]}" if match and match[1] == match[2] else location


def safe_link(url: str | None) -> str | None:
    try:
        parts = urlsplit(url or "")
    except ValueError:
        return None
    return url if parts.scheme == "https" and parts.hostname and parts.username is None else None


def answer_as_text(question: str, response: AnswerResponse) -> str:
    lines = [PROTOTYPE_NOTICE, "", f"Question: {question}", "", response.answer]
    for number, citation in enumerate(response.citations, 1):
        lines += [
            "",
            f"[{number}] {citation.document_title}, {place(citation.location)}",
            f"Edition: {citation.document_version}",
            citation.supporting_excerpt,
        ]
        if citation.partial:
            lines.append(f"Warning: {PARTIAL_NOTICE}")
        if citation.notice:
            lines.append(f"Warning: {citation.notice}")
        if citation.source_url:
            lines.append(citation.source_url)
    return "\n".join([*lines, "", f"Corpus: {response.corpus_version}"])


def render_citation(citation: Citation, *, expanded: bool) -> None:
    title = markdown_literal(citation.document_title)
    with st.expander(f"{title} · {place(citation.location)}", expanded=expanded):
        html_block("excerpt", citation.supporting_excerpt)
        st.caption(f"Edition: {markdown_literal(citation.document_version)}")
        if citation.partial:
            st.warning(PARTIAL_NOTICE, icon=":material/table_rows:")
        if citation.notice:
            st.warning(markdown_literal(citation.notice), icon=":material/history:")
        if link := safe_link(citation.source_url):
            page = f"#page={citation.page_number}" if citation.page_number else ""
            st.link_button("Open source document", link + page, icon=":material/open_in_new:")


def render_response(question: str, response: AnswerResponse, key: str) -> None:
    html_block("asked", question)
    if response.status == "error":
        st.error(ERROR_MESSAGES.get(response.reason, "The search could not finish. Try again."))
        st.caption(f"Request ID `{response.request_id}`")
        return
    if response.status == "no_answer":
        st.info(response.answer, icon=":material/search_off:")
        st.caption(
            "Try naming the topic, the population or the document. If it still fails, "
            "read the original document or ask a colleague."
        )
        return
    html_block("answer", response.answer)
    st.caption(
        "Short answer checked against the extracts below."
        if response.mode == "written"
        else "Exact text from the document."
    )
    st.markdown("**Sources**")
    for number, citation in enumerate(response.citations):
        render_citation(citation, expanded=number == 0)
    st.download_button(
        "Save answer and sources",
        answer_as_text(question, response),
        file_name="answer.txt",
        mime="text/plain",
        icon=":material/download:",
        key=f"save-{key}",
        on_click="ignore",
    )


def request_answer(
    question: str,
    index_dir: Path,
    version: str,
    manifest_path: Path,
    model_name: str,
    settings: tuple[int, float],
) -> AnswerResponse:
    top_k, max_distance = settings
    encoder, lock = encoder_resource(is_offline_demo())
    if is_offline_demo():
        from rag_assistant.demo import KeywordModel

        model = KeywordModel()
    else:
        model = generation.OllamaModel(model_name)
    with lock:
        return pipeline.AnswerPipeline(
            index_dir,
            version,
            manifest_path,
            encoder,
            model,
            max_distance=max_distance,
            top_k=top_k,
        ).answer(question)


def calibration_path(version: str) -> Path:
    """Use the configured report for its own corpus, and one report per corpus otherwise."""
    configured = env_path("RAG_CALIBRATION", "data/evaluation-results/calibration.json")
    try:
        if json.loads(configured.read_text(encoding="utf-8"))["corpus_version"] == version:
            return configured
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return configured.with_name(f"calibration-{version}.json")


def load_settings(version: str, metadata: dict) -> tuple[tuple[int, float], str]:
    """Return search settings and whether they are "own", "carried" over or a "default"."""
    failures = (OSError, UnicodeError, ValueError, KeyError, TypeError, OverflowError)
    try:
        return retrieval_settings(calibration_path(version), metadata), "own"
    except failures:
        pass
    configured = env_path("RAG_CALIBRATION", "data/evaluation-results/calibration.json")
    try:
        earlier = json.loads(configured.read_text(encoding="utf-8"))["corpus_version"]
        return retrieval_settings(configured, {**metadata, "corpus_version": earlier}), "carried"
    except failures:
        return OFFLINE_SETTINGS if is_offline_demo() else PROVISIONAL_SETTINGS, "default"


def choose_model() -> str:
    if is_offline_demo():
        return "word matching (offline demo)"
    if configured := os.environ.get("RAG_OLLAMA_MODEL", "").strip():
        return configured
    models = installed_models()
    if not models:
        st.sidebar.warning("No answer model found. Start Ollama and install a local model.")
        return ""
    return st.sidebar.selectbox("Answer model", models, help="Models stored on this computer.")


def render_sidebar(documents: list[dict], versions: dict[str, dict]) -> tuple[str | None, str]:
    st.sidebar.header("Corpus")
    if built := st.session_state.pop("built_corpus", None):
        st.session_state["active_corpus"] = built
    version = None
    if versions:
        newest = max(versions, key=lambda name: versions[name].get("built_at", ""))
        configured = os.environ.get("RAG_CORPUS_VERSION", "")
        if st.session_state.get("active_corpus") not in versions:
            st.session_state["active_corpus"] = configured if configured in versions else newest
        version = st.sidebar.selectbox("Corpus version", sorted(versions), key="active_corpus")
    model = choose_model()
    metadata = versions.get(version, {})
    facts = {
        "Documents": metadata.get("documents", len(documents)),
        "Passages": metadata.get("chunks", "None"),
        "Model": model or "Not found",
    }
    rows = "".join(f"<dt>{escape(k)}</dt><dd>{escape(str(v))}</dd>" for k, v in facts.items())
    st.sidebar.html(f'<dl class="facts">{rows}</dl>')
    st.sidebar.caption("Documents and questions stay on this computer.")
    return version, model


def example_questions() -> list[str]:
    path = os.environ.get("RAG_EXAMPLES")
    if not path:
        return []
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
        rows = [json.loads(line) for line in lines if line.strip()]
        answered = [row["question"] for row in rows if row["answerable"]]
        absent = [row["question"] for row in rows if not row["answerable"]]
        return [*answered[:1], *answered[3:4], *absent[:1]]
    except (OSError, ValueError, KeyError, TypeError):
        return []


def render_examples() -> None:
    if not (examples := example_questions()):
        return
    st.caption("Try an example")
    for column, example in zip(st.columns(len(examples)), examples, strict=True):
        if column.button(example, key=f"example-{example}", width="stretch"):
            st.session_state["picked_example"] = example
            st.rerun()


def render_ask(version, versions, documents, model_name, index_dir, manifest_path) -> None:
    if not documents or version is None:
        st.info("Add your first approved document in the Documents tab to start asking questions.")
    settings, calibrated = (
        load_settings(version, versions[version]) if version else (PROVISIONAL_SETTINGS, "default")
    )
    ready = bool(documents and version and model_name)
    if ready and calibrated != "own":
        st.caption(
            ":material/tune: This corpus has not been calibrated, so “no answer” may be less "
            "reliable. See the Evaluation tab."
        )
    context = (version, settings, model_name)
    if st.session_state.get("answer_context") != context:
        st.session_state["history"] = []
        st.session_state["answer_context"] = context

    picked = st.session_state.pop("picked_example", None)
    if picked:
        st.session_state["question"] = picked
    with st.form("document-question"):
        question = st.text_area(
            "Question",
            height=68,
            max_chars=MAX_QUESTION_LENGTH,
            disabled=not ready,
            placeholder="Example: When do staff review the visitor register?",
            key="question",
        )
        submitted = st.form_submit_button(
            "Search documents", type="primary", disabled=not ready, icon=":material/search:"
        )
    st.caption("Do not enter patient names or other personal details.")
    if ready and not st.session_state["history"] and not (picked or submitted):
        render_examples()

    if picked or submitted:
        text = (picked or question).strip()
        if not text:
            st.warning("Enter a question to search the documents.")
        else:
            try:
                with st.spinner("Searching the approved documents…"):
                    response = request_answer(
                        text, index_dir, version, manifest_path, model_name, settings
                    )
                st.session_state["history"] = [(text, response), *st.session_state["history"]][:20]
            except Exception:  # noqa: BLE001 - loading a model can fail in library-specific ways.
                st.error("The search could not start. Check the search model and try again.")

    history = st.session_state["history"]
    if history:
        st.subheader("Answer")
        render_response(*history[0], key="0")
    if len(history) > 1:
        st.subheader("Earlier questions")
        for number, (asked, response) in enumerate(history[1:], 1):
            with st.container(border=True):
                render_response(asked, response, key=str(number))


def run_build(action, success: str) -> None:
    bar = st.progress(0.0, text="Reading and indexing the documents…")
    try:
        encoder, lock = encoder_resource(is_offline_demo())
        with lock:
            report = action(encoder, lambda share: bar.progress(share, text="Indexing passages…"))
    except ValueError as exc:
        bar.empty()
        st.error("The documents were not added. Your current corpus is unchanged.")
        html_block("excerpt", str(exc))
        return
    except Exception:  # noqa: BLE001 - the encoder and database raise backend-specific errors.
        bar.empty()
        st.error("The index could not be built. Your current corpus is unchanged.")
        return
    st.session_state["built_corpus"] = report.corpus_version
    # A new key empties the file picker.
    st.session_state["upload_round"] = st.session_state.get("upload_round", 0) + 1
    st.session_state["build_message"] = (
        f"{success} {report.documents} document(s), {report.passages} passages. You can ask now."
    )
    st.session_state["build_gaps"] = report.pages_without_text
    st.rerun()


def render_documents(documents, versions, version, manifest_path, library_dir, index_dir) -> None:
    if message := st.session_state.pop("build_message", None):
        st.success(message, icon=":material/check_circle:")
    if gaps := st.session_state.pop("build_gaps", None):
        listing = "; ".join(f"{title}, {place}" for title, place in gaps[:12])
        more = f" and {len(gaps) - 12} more" if len(gaps) > 12 else ""
        st.warning(
            f"{len(gaps)} page(s) have no readable text and cannot be searched: "
            f"{markdown_literal(listing)}{more}."
        )

    st.subheader("Add documents")
    uploads = st.file_uploader(
        "PDF or TXT files, 20 MB each",
        type=["pdf", "txt"],
        accept_multiple_files=True,
        key=f"uploads-{st.session_state.get('upload_round', 0)}",
    )
    if uploads:
        with st.form("add-documents"):
            details = []
            for number, upload in enumerate(uploads):
                html_block("asked", upload.name)
                left, right = st.columns([3, 2])
                guess = re.sub(r"[_\-]+", " ", Path(upload.name).stem).strip().capitalize()
                details.append(
                    (
                        left.text_input("Title", guess, key=f"title-{number}-{upload.name}"),
                        right.text_input(
                            "Edition or date",
                            key=f"version-{number}-{upload.name}",
                            placeholder="June 2025",
                        ),
                        st.text_input(
                            "Web address of the source (optional)",
                            key=f"url-{number}-{upload.name}",
                            placeholder="https://",
                        ),
                    )
                )
            approver = st.text_input("Approved by", placeholder="Your name")
            confirmed = st.checkbox(
                "These documents are public or approved, and contain no patient data."
            )
            submitted = st.form_submit_button(
                "Add and index", type="primary", icon=":material/library_add:"
            )
        if submitted and not confirmed:
            st.warning("Confirm that the documents may be used before adding them.")
        elif submitted:
            new = [
                NewDocument(upload.name, upload.getvalue(), title, edition, url)
                for upload, (title, edition, url) in zip(uploads, details, strict=True)
            ]
            run_build(
                lambda encoder, progress: add_documents(
                    new,
                    approver,
                    manifest_path,
                    library_dir,
                    index_dir,
                    encoder,
                    progress=progress,
                ),
                "Documents added.",
            )

    st.subheader("Approved documents")
    if not documents:
        st.info("No document has been added yet.")
        return
    st.dataframe(
        [
            {
                "Title": record["title"],
                "Edition": record["version"],
                "File": Path(record["filename"]).suffix[1:].upper(),
                "Approved by": record.get("approved_by", "Not recorded"),
                "Source": safe_link(record["source_url"]),
                "Note": record.get("notice", ""),
            }
            for record in documents
        ],
        width="stretch",
        hide_index=True,
        column_config={"Source": st.column_config.LinkColumn(display_text="Open")},
    )
    if version is None or versions[version].get("documents") != len(documents):
        st.warning("The selected corpus does not contain exactly these documents.")
    if st.button("Rebuild index", icon=":material/refresh:"):
        run_build(
            lambda encoder, progress: build_corpus(
                documents, library_dir, index_dir, encoder, progress=progress
            ),
            "Index rebuilt.",
        )


def latest_results() -> dict | None:
    folder = env_path("RAG_RESULTS", "data/evaluation-results")
    for path in sorted(folder.glob("score*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
            if {"counts", "metrics", "configuration"} <= report.keys():
                return report
        except (OSError, ValueError, AttributeError):
            continue
    return None


def render_evaluation(version, versions, index_dir) -> None:
    st.subheader("Quality targets")
    report = latest_results()
    for column, (key, (label, count, total)) in zip(st.columns(3), METRICS.items(), strict=True):
        value = report["metrics"].get(key) if report else None
        column.metric(
            label,
            "Not measured" if value is None else f"{value:.0%}",
            border=True,
        )
        counts = (
            "" if value is None else f"{report['counts'][count]} of {report['counts'][total]}. "
        )
        column.caption(f"{counts}Target: at least {TARGETS[key]:.0%}")
    if report is None:
        st.info(
            "The 60-question evaluation has not been run. Follow docs/EVALUATION_GUIDE.md; "
            "the results will appear here."
        )
    else:
        settings = report["configuration"]
        st.caption(
            f"Corpus {markdown_literal(str(settings.get('corpus_version')))}, model "
            f"{markdown_literal(str(settings.get('model')))}. "
            f"{report['counts'].get('false_refusals', 0)} unnecessary refusals, "
            f"{report['counts'].get('errors', 0)} errors."
        )

    st.subheader("Search calibration")
    if version is None:
        st.info("Build a corpus first.")
        return
    settings, calibrated = load_settings(version, versions[version])
    if calibrated == "own":
        saved = json.loads(calibration_path(version).read_text(encoding="utf-8"))
        chosen = saved["chosen"]
        st.write(
            f"The search keeps up to **{settings[0]} passages** closer than "
            f"**{settings[1]:.3f}**. A smaller distance is a closer match, not a level of "
            "medical confidence."
        )
        if {"source_correct", "answerable", "correct_abstention", "absent"} <= chosen.keys():
            st.caption(
                f"On development questions: {chosen['source_correct']} of {chosen['answerable']} "
                f"sources found, {chosen['correct_abstention']} of {chosen['absent']} "
                "unanswerable questions stopped by the search."
            )
    else:
        origin = "an earlier corpus" if calibrated == "carried" else "an untested default"
        st.write(
            f"The search limit comes from {origin}. It has not been tested on these documents."
        )
    questions_path = env_path("RAG_DEV_QUESTIONS", "data/development.jsonl")
    if not questions_path.exists():
        st.caption("Calibration needs a file of development questions for this corpus.")
        return
    if st.button("Calibrate on development questions", icon=":material/tune:"):
        try:
            lines = questions_path.read_text(encoding="utf-8").splitlines()
            questions = [json.loads(line) for line in lines if line.strip()]
            encoder, lock = encoder_resource(is_offline_demo())
            with st.spinner("Testing search settings…"), lock:
                result = calibrate(
                    questions,
                    lambda text, top_k: retrieve(text, version, index_dir, encoder, top_k=top_k),
                )
            identity = {key: versions[version][key] for key in ("encoder", "revision")}
            path = calibration_path(version)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                json.dumps({"corpus_version": version, **identity, **result}, indent=2),
                encoding="utf-8",
            )
        except (OSError, ValueError, KeyError) as exc:
            st.error("Calibration could not finish.")
            html_block("excerpt", str(exc))
        else:
            st.rerun()


def render_help() -> None:
    st.subheader("How an answer is made")
    st.markdown(
        "1. **Search.** Your question is compared with every passage of the approved documents.\n"
        "2. **Read.** A language model on this computer picks the sentences that answer it and "
        "writes a short answer.\n"
        "3. **Check.** The program confirms that each extract exists on the cited page, completes "
        "cut sentences, and compares numbers, units, conditions and negations.\n"
        "4. **Show or decline.** If the written answer fails a check, you see the exact source "
        "text. If there is no evidence, the assistant says so."
    )
    st.subheader("Before you rely on an answer")
    st.markdown(
        "- Open the source and read the lines around the extract.\n"
        "- Check that it covers the right population, for example adults or children.\n"
        "- Check the edition. The assistant cannot know that a newer one exists.\n"
        "- Never use this prototype to decide about a patient."
    )


def main() -> None:
    st.set_page_config(
        page_title="Medical Document Assistant", page_icon=":material/menu_book:", layout="wide"
    )
    st.html(STYLE)
    st.title("Medical Document Assistant")
    html_block("lead", "Find an answer in your approved documents, with the page it comes from.")
    st.warning(PROTOTYPE_NOTICE, icon=":material/warning:")
    if is_offline_demo():
        st.caption(
            ":material/wifi_off: **Offline demo.** Simple word matching replaces the search and "
            "answer models. It shows the screens, not the real answer quality."
        )

    manifest_path = env_path("RAG_MANIFEST", "data/manifest.jsonl")
    index_dir = env_path("RAG_INDEX_DIR", "data/index")
    library_dir = env_path("RAG_LIBRARY", "data/library")
    try:
        documents = read_library(manifest_path)
    except (OSError, UnicodeError, ValueError, TypeError, AttributeError) as exc:
        st.error("The document register could not be read. Correct it, then reload the page.")
        html_block("excerpt", str(exc))
        return
    versions = available_versions(index_dir)
    version, model_name = render_sidebar(documents, versions)

    ask, library, evaluation, guide = st.tabs(["Ask", "Documents", "Evaluation", "How it works"])
    with ask:
        render_ask(version, versions, documents, model_name, index_dir, manifest_path)
    with library:
        render_documents(documents, versions, version, manifest_path, library_dir, index_dir)
    with evaluation:
        render_evaluation(version, versions, index_dir)
    with guide:
        render_help()


if __name__ == "__main__":
    main()
