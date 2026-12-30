import pytest
from fastapi.testclient import TestClient

from legalrag import answer as answer_module
from legalrag.answer import ask, build_prompt, check_answer, gather
from legalrag.api import app
from legalrag.index import index_document


@pytest.fixture
def reply(monkeypatch):
    def use(text):
        monkeypatch.setattr(answer_module, "chat", lambda *a, **k: iter([text]))

    return use


def number_of(sources, citation):
    return next(s.number for s in sources if s.citation == citation)


def test_citations_become_article_and_page(document, reply):
    index_document(document)
    question = "batas waktu menyelesaikan pengaduan"
    n = number_of(gather(question, "doc"), "Pasal 2 ayat (2)")
    reply(f"Paling lambat 60 hari [{n}].")
    result = ask(question, "doc")
    assert result.answer == "Paling lambat 60 hari [Pasal 2 ayat (2), hal. 3]."
    assert [s.citation for s in result.sources if s.cited] == ["Pasal 2 ayat (2)"]
    assert result.warnings == []


def test_short_article_is_given_whole(document):
    index_document(document)
    prompt = build_prompt("q", gather("menyelesaikan 60", "doc"))
    assert "Pasal 2 ayat (1)" in prompt and "Pasal 2 ayat (2)" in prompt


def test_invented_number_and_citation_are_flagged(document):
    index_document(document)
    sources = gather("pengaduan", "doc")
    text, warnings = check_answer("Dendanya 500 juta [99].", "pengaduan", sources)
    assert "[99]" not in text
    assert any("500" in w for w in warnings)
    assert any("unknown source [99]" in w for w in warnings)
    assert any("no valid citation" in w for w in warnings)


@pytest.mark.parametrize(
    ("question", "expected"),
    [("Berapa dendanya?", "tidak ditemukan"), ("What is the fine?", "does not contain")],
)
def test_refusal_uses_the_question_language(document, reply, question, expected):
    reply("NOT_FOUND")
    result = ask(question, "doc")
    assert not result.found
    assert expected in result.answer


def test_api(document, reply):
    reply("Dilarang menerima imbalan [1].")
    with TestClient(app) as client:
        assert client.get("/documents").json()[0]["doc_id"] == "doc"
        ok = client.post("/ask", json={"question": "larangan imbalan", "doc_id": "doc"})
        assert ok.status_code == 200 and ok.json()["found"]
        missing = client.post("/ask", json={"question": "larangan", "doc_id": "../etc"})
        assert missing.status_code == 404
        assert client.post("/ask", json={"question": "", "doc_id": "doc"}).status_code == 422
        assert client.get("/pages/doc/1").status_code == 200
        assert client.get("/pages/doc/99").status_code == 404
        fake = {"file": ("a.pdf", b"not a pdf", "application/pdf")}
        assert client.post("/documents", files=fake).status_code == 415
        existing = {"file": ("doc.pdf", b"%PDF-1.4", "application/pdf")}
        assert client.post("/documents", files=existing).status_code == 409
