"""PDF page rendering and OCR. The PDF's own hidden text layer is deliberately ignored."""

from functools import lru_cache
from pathlib import Path

import numpy as np
import pypdfium2 as pdfium
from PIL import Image

from .models import Line


def render_pages(pdf_path: Path, dpi: int) -> list[Image.Image]:
    pdf = pdfium.PdfDocument(pdf_path)
    try:
        return [page.render(scale=dpi / 72).to_pil().convert("RGB") for page in pdf]
    finally:
        pdf.close()


@lru_cache(maxsize=1)
def _engine():
    from rapidocr import LangRec, ModelType, OCRVersion, RapidOCR

    return RapidOCR(
        params={
            "Rec.lang_type": LangRec.LATIN,
            "Rec.ocr_version": OCRVersion.PPOCRV5,
            "Rec.model_type": ModelType.MOBILE,
            "Global.log_level": "warning",
        }
    )


def ocr_page(image: Image.Image, page: int) -> list[Line]:
    result = _engine()(np.array(image)[:, :, ::-1])
    if result.boxes is None:
        return []
    boxes = [
        Line(
            page=page,
            bbox=(int(b[:, 0].min()), int(b[:, 1].min()), int(b[:, 0].max()), int(b[:, 1].max())),
            text=text.strip(),
            confidence=round(float(score), 3),
        )
        for b, text, score in zip(result.boxes, result.txts, result.scores, strict=True)
        if text.strip()
    ]
    return merge_rows(boxes)


def merge_rows(boxes: list[Line]) -> list[Line]:
    """Join boxes on the same printed row; justified text is often split into single words."""
    rows: list[list[Line]] = []
    for box in sorted(boxes, key=lambda b: (b.bbox[1] + b.bbox[3]) / 2):
        middle = (box.bbox[1] + box.bbox[3]) / 2
        if rows:
            last = rows[-1][-1].bbox
            if last[1] < middle < last[3] and box.bbox[1] < (last[1] + last[3]) / 2 < box.bbox[3]:
                rows[-1].append(box)
                continue
        rows.append([box])

    merged = []
    for row in rows:
        row.sort(key=lambda b: b.bbox[0])
        merged.append(
            Line(
                page=row[0].page,
                bbox=(
                    min(b.bbox[0] for b in row),
                    min(b.bbox[1] for b in row),
                    max(b.bbox[2] for b in row),
                    max(b.bbox[3] for b in row),
                ),
                text=" ".join(b.text for b in row),
                confidence=min(b.confidence for b in row),
            )
        )
    return merged
