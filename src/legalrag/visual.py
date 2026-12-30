"""Find non-text marks (emblems, initials, stamps, signatures) and describe them with a VLM."""

import json

import cv2
import numpy as np
from PIL import Image

from .models import BBox, Line, Region
from .ollama import chat

MIN_SIDE = 0.02  # of page width; smaller marks are specks
MIN_INK = 250  # dark pixels


def find_regions(image: Image.Image, lines: list[Line], page: int) -> list[Region]:
    """Ink left over after erasing OCR text boxes, grouped into nearby clusters."""
    gray = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2GRAY)
    height, width = gray.shape
    ink = (gray < 170).astype(np.uint8)
    for x0, y0, x1, y1 in (line.bbox for line in lines):
        ink[max(0, y0 - 3) : y1 + 3, max(0, x0 - 4) : x1 + 4] = 0
    margin = int(width * 0.03)
    ink[:margin], ink[-margin:], ink[:, :margin], ink[:, -margin:] = 0, 0, 0, 0

    size = int(width * 0.02)
    grouped = cv2.dilate(ink, np.ones((size, size), np.uint8))
    count, labels = cv2.connectedComponents(grouped)
    regions = []
    for i in range(1, count):
        ys, xs = np.nonzero(ink * (labels == i))
        if len(ys) < MIN_INK:
            continue
        x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
        if min(x1 - x0, y1 - y0) < width * MIN_SIDE:  # fold lines and scan edges
            continue
        pad = int(width * 0.012)
        regions.append(
            Region(
                page=page,
                bbox=(
                    int(max(0, x0 - pad)),
                    int(max(0, y0 - pad)),
                    int(min(width, x1 + pad)),
                    int(min(height, y1 + pad)),
                ),
            )
        )
    return regions


def _similar(a: BBox, b: BBox, width: int) -> bool:
    centre = [((r[0] + r[2]) / 2, (r[1] + r[3]) / 2) for r in (a, b)]
    near = np.hypot(centre[0][0] - centre[1][0], centre[0][1] - centre[1][1]) < width * 0.12
    area = [(r[2] - r[0]) * (r[3] - r[1]) for r in (a, b)]
    return bool(near and 0.33 < area[0] / area[1] < 3)


def group_repeats(regions: list[Region], width: int) -> list[list[Region]]:
    """Marks in the same place on several pages are one element, so they are described once."""
    groups: list[list[Region]] = []
    for region in regions:
        for group in groups:
            if all(g.page != region.page for g in group) and _similar(
                group[-1].bbox, region.bbox, width
            ):
                group.append(region)
                break
        else:
            groups.append([region])
    return groups


KINDS = {
    "emblem": "Lambang negara",
    "initials": "Paraf tulisan tangan",
    "signature": "Tanda tangan tulisan tangan",
    "stamp": "Stempel",
    "stamp_and_signature": "Stempel dan tanda tangan tulisan tangan",
    "figure": "Gambar, diagram, atau tabel",
    "noise": "Bukan elemen visual",
}

SYSTEM = "You describe marks cropped from a scanned Indonesian legal document. Report only what is visible."

PROMPT = """Classify the main mark in this crop. Where it was found: {where}

kind is one of:
- emblem: printed state emblem or logo
- initials: a short pen mark, usually repeated at the bottom of many pages to approve each page
- signature: a handwritten signature, usually once near a printed name at the end
- stamp: official round or square stamp without a signature
- stamp_and_signature: a stamp with handwriting across it
- figure: chart, diagram, photo or table
- noise: dirt, fold line, or only printed text

Then write "description" in Bahasa Indonesia, 1-2 sentences, about shape and appearance only.
Do not report any words, letters or names: text is read separately. Do not guess."""

SCHEMA = {
    "type": "object",
    "properties": {
        "kind": {"type": "string", "enum": list(KINDS)},
        "description": {"type": "string"},
    },
    "required": ["kind", "description"],
}


def location(group: list[Region], page_height: int) -> str:
    """Plain facts about where a mark appears, which help tell initials from a signature."""
    middle = (group[0].bbox[1] + group[0].bbox[3]) / 2 / page_height
    part = "top" if middle < 1 / 3 else "middle" if middle < 2 / 3 else "bottom"
    pages = "one page only" if len(group) == 1 else f"the same place on {len(group)} pages"
    return f"{part} of the page, on {pages}."


def describe(crop: Image.Image, where: str) -> tuple[str, str]:
    reply = "".join(
        chat(SYSTEM, PROMPT.format(where=where), images=[crop], schema=SCHEMA, max_tokens=200)
    )
    data = json.loads(reply)
    return data["kind"], data["description"].strip()


def nearby_text(region: Region, lines: list[Line], width: int) -> list[str]:
    """Printed lines touching or just around a mark, e.g. the name under a signature."""
    x0, y0, x1, y1 = region.bbox
    gap = width * 0.05
    return [
        line.text
        for line in lines
        if line.page == region.page
        and line.bbox[3] > y0 - gap
        and line.bbox[1] < y1 + gap
        and line.bbox[2] > x0
        and line.bbox[0] < x1
        and len(line.text) > 2
    ]
