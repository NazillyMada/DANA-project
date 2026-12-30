from legalrag.models import Line
from legalrag.ocr import merge_rows
from legalrag.structure import build_chunks, check_structure, clean_page, join_lines

SIZE = (1240, 1755)


def line(text, y, page=1, x=300, width=600, confidence=0.99):
    return Line(page=page, bbox=(x, y, x + width, y + 28), text=text, confidence=confidence)


def two_pages():
    return [
        line("PRESIDEN", 290),
        line("REPUBLIK INDONESIA", 315),
        line("BAB II", 450),
        line("PENGELOLAAN PENGADUAN", 490),
        line("Bagian Keenam", 530),
        line("Penyelesaian Pengaduan", 570),
        line("Pasal 1", 610),
        line("(1) Pengaduan dapat dilakukan sebagaimana dimaksud pada ayat", 650),
        line("(3) oleh setiap orang.", 690),
        line("(2) Pengaduan ...", 1500, x=900, width=200),
        line("PRESIDEN", 290, page=2),
        line("REPUBLIK INDONESIA", 315, page=2),
        line("- 2 -", 370, page=2),
        line("(2) Pengaduan dilakukan paling lambat 30 (tiga puluh)", 450, page=2, confidence=0.8),
        line("hari sejak menerima layanan.", 490, page=2),
        line("Pasal 2", 550, page=2),
        line("Peraturan ini mulai berlaku.", 590, page=2),
    ]


def test_chunks_follow_articles_and_keep_pages():
    chunks = build_chunks("doc", two_pages(), [SIZE, SIZE])
    assert [c.citation for c in chunks] == ["Pasal 1 ayat (1)", "Pasal 1 ayat (2)", "Pasal 2"]
    assert (
        chunks[0].heading == "BAB II PENGELOLAAN PENGADUAN > Bagian Keenam Penyelesaian Pengaduan"
    )
    assert chunks[0].pages == [1]
    assert chunks[1].pages == [2]
    assert chunks[1].min_confidence == 0.8


def test_wrapped_reference_is_not_a_new_ayat():
    chunks = build_chunks("doc", two_pages(), [SIZE, SIZE])
    assert chunks[0].text.endswith("pada ayat (3) oleh setiap orang.")


def test_letterhead_page_number_and_catchword_are_removed():
    kept = [x.text for x in clean_page(two_pages()[:10], SIZE)]
    assert kept[0] == "BAB II"
    assert "(2) Pengaduan ..." not in kept


def test_article_text_joins_across_pages():
    lines = [
        line("Pasal 1", 1400),
        line("Pengelola dilarang menerima", 1440),
        line("imbalan ...", 1500, x=900, width=200),
        line("imbalan dalam bentuk apapun.", 450, page=2),
    ]
    (chunk,) = build_chunks("doc", lines, [SIZE, SIZE])
    assert chunk.text == "Pengelola dilarang menerima imbalan dalam bentuk apapun."
    assert chunk.pages == [1, 2]


def test_hyphens():
    assert join_lines(["pengelolaan penga-", "duan secara"]) == "pengelolaan pengaduan secara"
    assert (
        join_lines(["berkala sekurang-", "kurangnya jumlah"]) == "berkala sekurang-kurangnya jumlah"
    )
    assert join_lines(["masing-", "masing"]) == "masing-masing"


def test_missing_article_is_reported():
    lines = [line("Pasal 1", 400), line("Isi.", 440), line("Pasal 3", 480), line("Isi.", 520)]
    assert check_structure(build_chunks("doc", lines, [SIZE])) == ["Pasal 2 not found"]
    assert check_structure([]) == ["No Pasal headings found"]


def test_merge_rows_joins_split_words_but_not_separate_lines():
    boxes = [
        line("orang", 450, x=650, width=70),
        line("Agar", 449, x=455, width=60),
        line("setiap", 448, x=545, width=80),
        line("pengundangan", 486, x=454, width=300),
    ]
    assert [x.text for x in merge_rows(boxes)] == ["Agar setiap orang", "pengundangan"]


def test_signature_blocks_after_the_last_article_are_separate():
    lines = [
        line("Pasal 1", 400),
        line("Mulai berlaku.", 440),
        line("Agar setiap orang mengetahuinya.", 500),
        line("Ditetapkan di Jakarta", 560),
        line("NAMA PRESIDEN", 600),
        line("Salinan sesuai dengan aslinya", 700),
        line("Nama Deputi", 740),
    ]
    chunks = build_chunks("doc", lines, [SIZE])
    assert [c.citation for c in chunks[1:]] == [
        "Penutup",
        "Penutup: penetapan",
        "Penutup: pengesahan salinan",
    ]
    assert "Nama Deputi" in chunks[3].text and "PRESIDEN" not in chunks[3].text
