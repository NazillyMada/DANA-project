from legalrag.ingest import find_title, page_ranges, slugify
from legalrag.models import Chunk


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
