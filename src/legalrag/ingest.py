"""PDF -> document.json plus page images and visual crops."""

import re
import shutil
from collections.abc import Callable
from pathlib import Path

from .config import settings
from .models import Chunk, Document, VisualElement
from .ocr import ocr_page, render_pages
from .structure import build_chunks, check_structure
from .visual import KINDS, describe, find_regions, group_repeats, nearby_text


def slugify(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    if not slug:
        raise ValueError(f"Cannot make a document id from {name!r}")
    return slug


def page_ranges(pages: list[int]) -> str:
    parts: list[list[int]] = []
    for p in pages:
        if parts and p == parts[-1][1] + 1:
            parts[-1][1] = p
        else:
            parts.append([p, p])
    return ", ".join(str(a) if a == b else f"{a}-{b}" for a, b in parts)


def ingest_pdf(pdf: Path, doc_id: str | None = None, log: Callable = print) -> Document:
    doc_id = slugify(doc_id or pdf.stem)
    folder = settings.processed_dir / doc_id
    work = settings.processed_dir / f".{doc_id}.partial"  # replace the old result only on success
    shutil.rmtree(work, ignore_errors=True)
    (work / "pages").mkdir(parents=True)
    (work / "crops").mkdir()

    pages = render_pages(pdf, settings.render_dpi)
    lines, regions = [], []
    for n, image in enumerate(pages, start=1):
        log(f"OCR page {n}/{len(pages)}")
        image.save(work / "pages" / f"{n}.jpg", quality=80)
        found = ocr_page(image, n)
        lines += found
        regions += find_regions(image, found, n)

    sizes = [p.size for p in pages]
    chunks = build_chunks(doc_id, lines, sizes)
    title = next((c.text for c in chunks if c.parent == "Judul"), doc_id)
    title = title.split(" DENGAN RAHMAT")[0]

    visuals = []
    groups = group_repeats(regions, sizes[0][0]) if regions else []
    for n, group in enumerate(groups, start=1):
        # The median-sized example is the one least likely to include dirt or cut-off ink.
        by_area = sorted(group, key=lambda r: (r.bbox[2] - r.bbox[0]) * (r.bbox[3] - r.bbox[1]))
        example = by_area[len(by_area) // 2]
        crop = pages[example.page - 1].crop(example.bbox)
        name = f"crops/v{n:02d}.png"
        crop.save(work / name)
        log(f"Describing visual element {n}/{len(groups)} (page {example.page})")
        kind, description = describe(crop)
        element = VisualElement(
            id=f"{doc_id}-v{n:02d}",
            kind=kind,
            description=description,
            pages=sorted(r.page for r in group),
            regions=group,
            crop=name,
        )
        visuals.append(element)
        if kind != "noise":
            chunks.append(visual_chunk(doc_id, element, example, lines, sizes[0][0]))

    document = Document(
        doc_id=doc_id,
        title=title,
        source=pdf.name,
        page_sizes=sizes,
        lines=lines,
        visuals=visuals,
        chunks=chunks,
        warnings=check_structure(chunks)
        + [
            f"Low OCR confidence ({x.confidence:.2f}) on page {x.page}: {x.text}"
            for x in lines
            if x.confidence < settings.low_confidence and len(x.text) > 8
        ],
    )
    (work / "document.json").write_text(document.model_dump_json(indent=1), encoding="utf-8")
    shutil.rmtree(folder, ignore_errors=True)
    work.rename(folder)
    return document


def visual_chunk(doc_id, element: VisualElement, example, lines, width) -> Chunk:
    label = KINDS[element.kind]
    text = f"{label} pada halaman {page_ranges(element.pages)}. {element.description}"
    if len(element.pages) == 1:  # repeated marks sit beside different text on every page
        near = nearby_text(example, lines, width)
        if near:
            text += f" Teks tercetak di sekitarnya: {' / '.join(near)}."
    return Chunk(
        id=element.id,
        doc_id=doc_id,
        modality="visual",
        citation=f"Visual: {label}",
        parent=element.id,
        heading="Elemen visual",
        text=text,
        regions=element.regions,
        crop=element.crop,
    )


def load_document(doc_id: str) -> Document:
    path = settings.processed_dir / slugify(doc_id) / "document.json"
    return Document.model_validate_json(path.read_text(encoding="utf-8"))


def list_documents() -> list[str]:
    return sorted(p.parent.name for p in settings.processed_dir.glob("[!.]*/document.json"))
