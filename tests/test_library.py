import importlib.util
import json
from pathlib import Path

import pytest

from rag_assistant.demo import KeywordEncoder, KeywordModel
from rag_assistant.library import NewDocument, add_documents, read_library
from rag_assistant.pipeline import AnswerPipeline
from rag_assistant.ui_corpus import available_versions

ROOT = Path(__file__).resolve().parents[1]
LIFT = NewDocument("lift.txt", b"Do not use the service lift for visitors.\n", "Lift policy", "1")


def script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def places(tmp_path):
    return tmp_path / "manifest.jsonl", tmp_path / "library", tmp_path / "index"


def test_added_document_can_be_searched_at_once(tmp_path):
    manifest, library, index = places(tmp_path)
    report = add_documents([LIFT], "Ana", manifest, library, index, KeywordEncoder())
    assert report.documents == report.passages == 1
    (record,) = read_library(manifest)
    assert (record["approved_by"], record["filename"]) == ("Ana", "lift-policy.txt")
    response = AnswerPipeline(
        index, report.corpus_version, manifest, KeywordEncoder(), KeywordModel(), max_distance=0.9
    ).answer("Can visitors use the service lift?")
    assert response.answer == "Do not use the service lift for visitors."
    assert response.citations[0].location == "lines 1-1"


@pytest.mark.parametrize(
    ("document", "approver", "message"),
    [
        (LIFT, " ", "name of the person"),
        (NewDocument("a.docx", b"x", "A", "1"), "Ana", "only PDF and TXT"),
        (NewDocument("a.txt", b"x", "A", ""), "Ana", "edition or date"),
        (NewDocument("a.txt", b"  ", "A", "1"), "Ana", "no readable text"),
        (NewDocument("a.pdf", b"not a pdf", "A", "1"), "Ana", "invalid PDF"),
    ],
)
def test_rejected_document_changes_nothing(tmp_path, document, approver, message):
    manifest, library, index = places(tmp_path)
    with pytest.raises(ValueError, match=message):
        add_documents([document], approver, manifest, library, index, KeywordEncoder())
    assert not manifest.exists()
    assert not list(library.glob("*")) and not available_versions(index)


def test_failed_index_keeps_the_previous_library(tmp_path):
    manifest, library, index = places(tmp_path)
    add_documents([LIFT], "Ana", manifest, library, index, KeywordEncoder())
    before = manifest.read_bytes()

    class BrokenEncoder(KeywordEncoder):
        def documents(self, texts):
            raise RuntimeError("out of memory")

    second = NewDocument("b.txt", b"Another rule.", "Lift policy", "2")
    with pytest.raises(RuntimeError):
        add_documents([second], "Ana", manifest, library, index, BrokenEncoder())
    assert manifest.read_bytes() == before
    assert [path.name for path in library.iterdir()] == ["lift-policy.txt"]
    with pytest.raises(ValueError, match="already in the library"):
        add_documents([LIFT], "Ana", manifest, library, index, KeywordEncoder())


def test_interrupted_import_can_be_tried_again(tmp_path):
    manifest, library, index = places(tmp_path)

    # Streamlit stops a script with an exception that does not derive from Exception.
    class Interrupted(BaseException):
        pass

    def stop(_):
        raise Interrupted

    with pytest.raises(Interrupted):
        add_documents([LIFT], "Ana", manifest, library, index, KeywordEncoder(), progress=stop)
    assert not list(library.glob("*")) and not available_versions(index)
    assert add_documents([LIFT], "Ana", manifest, library, index, KeywordEncoder()).documents == 1


def test_wrong_decision_withdraws_an_earlier_review(tmp_path, monkeypatch):
    review = script("review_questions")
    monkeypatch.setattr(review, "DATA", tmp_path)
    for name in ("dev.jsonl", "dev.csv", "test.jsonl", "test.csv"):
        (tmp_path / name).write_bytes((ROOT / "data" / "eval" / name).read_bytes())

    def decide(decision):
        path = tmp_path / "review.json"
        questions = {"T-010": {"decision": decision, "note": ""}}
        path.write_text(json.dumps({"reviewer": "Ana", "questions": questions}), encoding="utf-8")
        accepted, pending = review.apply_review(path)
        rows = (tmp_path / "test.jsonl").read_text(encoding="utf-8").splitlines()
        row = next(row for row in map(json.loads, rows) if row["question_id"] == "T-010")
        return accepted, row["status"], row["reviewed_by"], any("T-010" in p for p in pending)

    assert decide("correct") == (1, "reviewed", "Ana", False)
    assert decide("wrong") == (0, "draft_pending_review", None, True)


def test_example_corpus_answers_and_declines(tmp_path):
    environment = script("run_demo").prepare(tmp_path / "demo", KeywordEncoder())
    chosen = json.loads(Path(environment["RAG_CALIBRATION"]).read_text())["chosen"]
    pipeline = AnswerPipeline(
        Path(environment["RAG_INDEX_DIR"]),
        environment["RAG_CORPUS_VERSION"],
        Path(environment["RAG_MANIFEST"]),
        KeywordEncoder(),
        KeywordModel(),
        max_distance=chosen["max_distance"],
        top_k=chosen["top_k"],
    )
    for line in (ROOT / "examples/test.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        response = pipeline.answer(row["question"])
        found = {(c.document_id, c.location) for c in response.citations}
        assert found == ({(row["document_id"], row["location"])} if row["answerable"] else set())


def test_register_covers_the_brief_and_every_question():
    lines = (ROOT / "data/corpus-register.jsonl").read_text(encoding="utf-8").splitlines()
    register = {row["document_id"]: row for row in map(json.loads, lines)}
    assert 20 <= len(register) <= 30
    assert {row["approval_status"] for row in register.values()} == {"candidate"}
    documents = json.loads((ROOT / "data/eval/corpus_manifest.json").read_text(encoding="utf-8"))
    for document_id, document in documents["documents"].items():
        assert register[document_id]["sha256"] == document["sha256"]
        assert register[document_id]["version"] == document["version"]


def test_approval_needs_a_name_and_enough_matching_files(tmp_path):
    prepare = script("prepare_corpus")
    library, manifest = tmp_path / "library", tmp_path / "manifest.jsonl"
    library.mkdir()
    register = []
    for number in range(20):
        path = library / f"download ({number}).txt"
        path.write_text(f"Document {number}", encoding="utf-8")
        register.append(
            {
                "document_id": f"doc-{number}",
                "filename": f"doc-{number}.txt",
                "title": f"Document {number}",
                "source_url": "",
                "version": "1",
                "language": "en",
                "sha256": prepare.hashlib.sha256(path.read_bytes()).hexdigest(),
                "approval_status": "candidate",
            }
        )
    with pytest.raises(ValueError, match="name"):
        prepare.approve(register, library, manifest, "")
    with pytest.raises(ValueError, match="found 19"):
        prepare.approve(register[:19], library, manifest, "Ana")
    assert prepare.approve(register, library, manifest, "Ana") == 20
    assert {row["approved_by"] for row in read_library(manifest)} == {"Ana"}
    assert (library / "doc-3.txt").is_file()


def test_download_keeps_only_the_registered_edition(tmp_path):
    prepare = script("prepare_corpus")
    row = {"filename": "a.pdf", "source_url": "https://example.org/a.pdf", "document_id": "a"}
    register = [
        {**row, "sha256": prepare.hashlib.sha256(b"original").hexdigest()},
        {**row, "document_id": "b", "filename": "b.pdf", "sha256": "0" * 64},
        {**row, "document_id": "c", "source_url": "https://example.org/page", "sha256": "1" * 64},
    ]
    problems = prepare.download(register, tmp_path, fetch=lambda url: b"original")
    assert [path.name for path in tmp_path.iterdir()] == ["a.pdf"]
    assert "different edition" in problems[0] and "by hand" in problems[1]
