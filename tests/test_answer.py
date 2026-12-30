import json

import pytest
from fastapi.testclient import TestClient

from legalrag import answer as answer_module
from legalrag.answer import ask, build_prompt, check_answer, gather, quote_matches
from legalrag.api import app
from legalrag.index import index_document


@pytest.fixture
def reply(monkeypatch):
    def use(answer, source=0, quote="", found=True, verdict="supported"):
        evidence = [{"source": source, "quote": quote}]
        text = json.dumps({"evidence": evidence, "answer": answer, "found": found})
        monkeypatch.setattr(answer_module, "chat", lambda *a, **k: iter([text]))
        monkeypatch.setattr(answer_module, "verify", lambda *a: (verdict, "reason"))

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


def test_missing_citation_is_added_from_a_verified_quote(document, reply):
    index_document(document)
    reply("Paling lambat 60 hari.", source=99, quote="paling lambat 60 hari")
    result = ask("batas waktu menyelesaikan pengaduan", "doc")
    assert result.answer == "Paling lambat 60 hari. [Pasal 2 ayat (2), hal. 3]"
    assert result.warnings == []


def test_unsupported_answer_is_withheld(document, reply):
    reply("Dendanya 5 juta.", source=1, quote="denda lima juta rupiah")
    result = ask("Berapa dendanya?", "doc")
    assert not result.found
    assert "5 juta" not in result.answer
    assert any("Withheld" in w for w in result.warnings)


def test_answer_that_fails_the_second_check_is_withheld(document, reply):
    reply("Paling lambat 60 hari.", source=1, quote="paling lambat 60 hari", verdict="contradicted")
    result = ask("batas waktu menyelesaikan pengaduan", "doc")
    assert not result.found
    assert "60" not in result.answer
    assert "tidak dapat dipastikan" in result.answer
    assert "Pasal 2 ayat (2), hal. 3" in result.answer


def test_short_article_is_given_whole(document):
    index_document(document)
    prompt = build_prompt("q", gather("menyelesaikan 60", "doc"), [])
    assert "Pasal 2 ayat (1)" in prompt and "Pasal 2 ayat (2)" in prompt


def test_invented_number_and_citation_are_flagged(document):
    index_document(document)
    sources = gather("pengaduan", "doc")
    text, warnings = check_answer("Dendanya 500 juta [99].", [], "pengaduan", sources)
    assert "[99]" not in text
    assert any("500" in w for w in warnings)
    assert any("unknown source [99]" in w for w in warnings)


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("Berapa dendanya?", "tidak ditemukan"),
        ("What is the fine?", "does not contain"),
        ("Who certified this copy?", "does not contain"),
    ],
)
def test_refusal_uses_the_question_language(document, reply, question, expected):
    reply("", found=False)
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


def test_quotes_tolerate_scan_damage_but_not_changed_facts():
    source = (
        "disalurkan kepada penyelenggara la n yang berwenang paling lambat 60 (enam puluh) hari"
    )
    assert quote_matches("kepada penyelenggara lain yang berwenang", source)
    assert not quote_matches("berwenang paling lambat 60 (tiga puluh) hari", source)
    assert not quote_matches("berwenang paling lambat 30 (enam puluh) hari", source)


def test_log_explains_a_declined_answer(document, reply, caplog):
    reply("Paling lambat 60 hari.", source=1, quote="paling lambat 60 hari", verdict="contradicted")
    with caplog.at_level("INFO", logger="legalrag"):
        ask("batas waktu\nmenyelesaikan pengaduan", "doc")
    lines = [r.getMessage() for r in caplog.records]
    assert "question on doc: 'batas waktu\\nmenyelesaikan pengaduan'" in lines[0]
    assert any("draft: 'Paling lambat 60 hari.'" in x for x in lines)
    assert any("check: contradicted (reason)" in x for x in lines)
    assert "DECLINED" in lines[-1]
    assert len({x[:8] for x in lines}) == 1  # one tag for the whole question
