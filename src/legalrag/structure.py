"""Turn OCR lines into chunks that follow the legal structure: BAB > Bagian > Pasal > ayat.

Nothing here corrects wording. Lines are dropped only when they are page furniture
(letterhead, page number, catchword) or stray marks.
"""

import re

from .models import BBox, Chunk, Line, Region

BAB = re.compile(r"^BAB\s*([IVXL]+)$")
BAGIAN = re.compile(r"^Bagian\s*(Ke\w+)$")
PASAL = re.compile(r"^Pasal\s*(\d+)$")
AYAT = re.compile(r"^\((\d{1,2})\)\s*(.*)$")
ANGKA = re.compile(r"^(\d{1,2})\.\s*(.*)$")
CATCHWORD = re.compile(r"(\.{2,}|…)\s*$")
PAGE_NUMBER = re.compile(r"^\W*\d{1,3}\W*$")
LETTERHEAD = {"PRESIDEN", "REPUBLIKINDONESIA"}
PREAMBLE = ("Menimbang", "Mengingat", "MEMUTUSKAN", "Menetapkan")
CLOSING = re.compile(r"^Agar setiap orang")
# Each block after the last Pasal has its own signatory, so they are kept apart.
CLOSING_BLOCKS = {
    "Ditetapkan di": "Penutup: penetapan",
    "Diundangkan di": "Penutup: pengundangan",
    "LEMBARAN NEGARA": "Penutup: Lembaran Negara",
    "Salinan sesuai": "Penutup: pengesahan salinan",
}


def clean_page(lines: list[Line], size: tuple[int, int]) -> list[Line]:
    width, height = size
    kept = []
    for line in lines:
        in_header = line.bbox[3] < height * 0.25
        squashed = re.sub(r"\W", "", line.text)
        if in_header and (squashed in LETTERHEAD or PAGE_NUMBER.match(line.text)):
            continue
        if len(squashed) <= 2:  # specks, initials and stamp fragments read as letters
            continue
        kept.append(line)
    # The catchword repeats the first word of the next page at bottom right.
    if kept and CATCHWORD.search(kept[-1].text) and kept[-1].bbox[0] > width / 2:
        kept.pop()
    return kept


def join_lines(texts: list[str]) -> str:
    out = ""
    for text in texts:
        if not out:
            out = text
        elif re.search(r"[a-z]-$", out) and re.match(r"[a-z]", text):
            before = re.split(r"[\s(/]", out[:-1])[-1].lower()
            after = re.match(r"[a-z]+", text).group()
            # "sekurang-/kurangnya" keeps its hyphen; "penga-/duan" is a plain line break.
            out = out + text if after[:4] in before else out[:-1] + text
        elif re.match(r"^[a-z]\.\s", text):
            out += "\n" + text
        else:
            out += " " + text
    return re.sub(r"(?<=\w)/ (?=\w)", "/", out)


def _regions(lines: list[Line]) -> list[Region]:
    by_page: dict[int, BBox] = {}
    for line in lines:
        old, new = by_page.get(line.page), line.bbox
        by_page[line.page] = (
            new
            if old is None
            else (
                min(old[0], new[0]),
                min(old[1], new[1]),
                max(old[2], new[2]),
                max(old[3], new[3]),
            )
        )
    return [Region(page=p, bbox=b) for p, b in sorted(by_page.items())]


class _Unit:
    def __init__(self, parent: str, citation: str, heading: str):
        self.parent, self.citation, self.heading = parent, citation, heading
        self.lines: list[Line] = []


def build_chunks(doc_id: str, lines: list[Line], sizes: list[tuple[int, int]]) -> list[Chunk]:
    stream = [
        line
        for i, size in enumerate(sizes, start=1)
        for line in clean_page([x for x in lines if x.page == i], size)
    ]
    units: list[_Unit] = [_Unit("Judul", "Judul", "")]
    bab = bagian = ""
    title_for: str | None = None  # collecting the title below a BAB or Bagian heading
    pasal = 0
    item = 0  # last ayat or numbered definition seen in this Pasal

    def heading() -> str:
        return " > ".join(x for x in (bab, bagian) if x)

    for line in stream:
        text = line.text
        if m := PASAL.match(text):
            pasal, item, title_for = int(m[1]), 0, None
            units.append(_Unit(f"Pasal {pasal}", f"Pasal {pasal}", heading()))
            continue
        if m := BAB.match(text):
            bab, bagian, title_for = f"BAB {m[1]}", "", "bab"
            continue
        if m := BAGIAN.match(text):
            bagian, title_for = f"Bagian {m[1]}", "bagian"
            continue
        if title_for == "bab":
            bab += f" {text}"
            continue
        if title_for == "bagian":
            bagian += f" {text}"
            continue
        if not pasal and text.startswith(PREAMBLE):
            name = next(p for p in PREAMBLE if text.startswith(p)).capitalize()
            units.append(_Unit(name, name, "Pembukaan"))
        elif pasal and CLOSING.match(text):
            pasal = -1
            units.append(_Unit("Penutup", "Penutup", "Penutup"))
        elif pasal == -1 and text.startswith(tuple(CLOSING_BLOCKS)):
            name = next(v for k, v in CLOSING_BLOCKS.items() if text.startswith(k))
            units.append(_Unit("Penutup", name, "Penutup"))
        elif pasal > 0:
            # Numbers must run in sequence, so a wrapped "ayat\n(2) ..." is not a new ayat.
            ayat, angka = AYAT.match(text), ANGKA.match(text)
            if ayat and int(ayat[1]) == item + 1:
                item += 1
                units.append(_Unit(f"Pasal {pasal}", f"Pasal {pasal} ayat ({item})", heading()))
            elif angka and int(angka[1]) == item + 1:
                item += 1
                units.append(_Unit(f"Pasal {pasal}", f"Pasal {pasal} angka {item}", heading()))
        units[-1].lines.append(line)

    return [
        Chunk(
            id=f"{doc_id}-t{n:03d}",
            doc_id=doc_id,
            citation=u.citation,
            parent=u.parent,
            heading=u.heading,
            text=join_lines([x.text for x in u.lines]),
            regions=_regions(u.lines),
            min_confidence=min(x.confidence for x in u.lines),
        )
        for n, u in enumerate((u for u in units if u.lines), start=1)
    ]


def check_structure(chunks: list[Chunk]) -> list[str]:
    """Warn about gaps in Pasal numbering, the usual symptom of a misread heading."""
    seen = list(dict.fromkeys(int(c.parent[6:]) for c in chunks if c.parent.startswith("Pasal ")))
    if not seen:
        return ["No Pasal headings found"]
    warnings = [f"Pasal {n} not found" for n in range(1, max(seen) + 1) if n not in seen]
    if seen != sorted(seen):
        warnings.append(f"Pasal numbers out of order: {seen}")
    return warnings
