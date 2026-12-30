from PIL import Image, ImageDraw

from legalrag import ingest
from legalrag.config import settings
from legalrag.ingest import find_title, page_ranges, slugify
from legalrag.models import Chunk, Line


def chunk(text):
    return Chunk(id="1", doc_id="d", citation="Judul", parent="Judul", text=text)


def test_title_is_read_or_left_to_the_file_name():
    title = "PERATURAN PRESIDEN NOMOR 76 TAHUN 2013 TENTANG PENGADUAN"
    assert find_title([chunk(title + " DENGAN RAHMAT TUHAN YANG MAHA ESA")]) == title
    assert find_title([chunk("(2) Laporan pengelolaan pengaduan")]) is None
    assert find_title([]) is None


def test_names():
    assert slugify("Perpres 76 2013") == "perpres-76-2013"
    assert slugify("../../etc/passwd") == "etc-passwd"
    assert page_ranges([1, 2, 3, 14]) == "1-3, 14"


def test_pdf_becomes_a_stored_document(tmp_path, monkeypatch):
    page = Image.new("RGB", (1240, 1755), "white")
    ImageDraw.Draw(page).ellipse((600, 100, 750, 250), outline="black", width=8)
    page.save(tmp_path / "upload.pdf", resolution=150)
    line = {"page": 1, "confidence": 0.99}
    lines = [
        Line(bbox=(600, 450, 700, 478), text="Pasal 1", **line),
        Line(bbox=(300, 490, 900, 518), text="Peraturan ini mulai berlaku.", **line),
    ]
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    monkeypatch.setattr(ingest, "ocr_page", lambda image, page: lines)
    monkeypatch.setattr(ingest, "describe", lambda crop, where: ("emblem", "Bintang."))

    ingest.ingest_pdf(tmp_path / "upload.pdf", "contoh", name="Contoh.pdf", log=lambda _: None)

    document = ingest.load_document("contoh")
    assert (document.source, document.title) == ("Contoh.pdf", "Contoh")
    assert [c.citation for c in document.chunks] == ["Pasal 1", "Visual: Lambang negara"]
    assert (settings.processed_dir / "contoh" / document.visuals[0].crop).exists()
    assert ingest.list_documents() == ["contoh"]
