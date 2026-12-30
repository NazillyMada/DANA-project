import pytest

from legalrag.index import index_document, indexed_count, search, siblings


@pytest.mark.parametrize("mode", ["hybrid", "dense", "bm25"])
def test_finds_the_right_article(document, mode):
    index_document(document)
    assert search("larangan menerima imbalan", "doc", mode=mode)[0][0].citation == "Pasal 1"


def test_named_article_is_looked_up(document):
    index_document(document)
    found = [c.parent for c, _ in search("Apa isi Pasal 2?", "doc", limit=2)]
    assert found == ["Pasal 2", "Pasal 2"]


def test_visual_items_can_be_excluded(document):
    index_document(document)
    assert search("stempel bundar", "doc")[0][0].modality == "visual"
    assert all(c.modality == "text" for c, _ in search("stempel bundar", "doc", visuals=False))


def test_reindexing_replaces_and_documents_stay_separate(document):
    index_document(document)
    index_document(document)
    assert indexed_count("doc") == 4
    assert search("imbalan", "another-document") == []


def test_siblings_are_in_order(document):
    index_document(document)
    assert [c.citation for c in siblings(document.chunks[2])] == [
        "Pasal 2 ayat (1)",
        "Pasal 2 ayat (2)",
    ]
