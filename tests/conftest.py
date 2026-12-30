import zlib

import pytest

from legalrag import index
from legalrag.config import settings
from legalrag.models import Chunk, Document, Region

TEXTS = {
    "Pasal 1": "Pengelola dilarang menerima imbalan dalam bentuk apapun.",
    "Pasal 2 ayat (1)": "(1) Pengaduan dilakukan paling lambat 30 (tiga puluh) hari.",
    "Pasal 2 ayat (2)": "(2) Penyelenggara wajib menyelesaikan pengaduan paling lambat 60 hari.",
}


def fake_embed(texts, *, query=False):
    """Bag of hashed words: enough to rank texts that share vocabulary."""
    vectors = []
    for text in texts:
        vector = [0.01] * 64
        for token in index.tokenize(text):
            vector[zlib.crc32(token.encode()) % 64] += 1
        vectors.append(vector)
    return vectors


@pytest.fixture
def document(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    monkeypatch.setattr(settings, "storage_dir", tmp_path / "storage")
    monkeypatch.setattr(settings, "qdrant_url", None)
    monkeypatch.setattr(index, "embed", fake_embed)
    index.client.cache_clear()
    chunks = [
        Chunk(
            id=f"doc-t{n:03d}",
            doc_id="doc",
            citation=citation,
            parent=citation.split(" ayat")[0],
            text=text,
            regions=[Region(page=n, bbox=(0, 0, 10, 10))],
        )
        for n, (citation, text) in enumerate(TEXTS.items(), start=1)
    ]
    chunks.append(
        Chunk(
            id="doc-v01",
            doc_id="doc",
            modality="visual",
            citation="Visual: Stempel",
            parent="doc-v01",
            text="Stempel bundar pada halaman 3.",
            regions=[Region(page=3, bbox=(0, 0, 10, 10))],
        )
    )
    document = Document(
        doc_id="doc",
        title="Contoh",
        source="doc.pdf",
        page_sizes=[(10, 10)],
        lines=[],
        chunks=chunks,
    )
    folder = settings.processed_dir / "doc"
    (folder / "pages").mkdir(parents=True)
    (folder / "document.json").write_text(document.model_dump_json())
    (folder / "pages" / "1.jpg").write_bytes(b"jpeg")
    yield document
    index.client().close()
    index.client.cache_clear()
