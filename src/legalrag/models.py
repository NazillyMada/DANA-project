"""Data passed between pipeline stages and stored in data/processed/<doc>/document.json."""

from typing import Literal

from pydantic import BaseModel, Field

BBox = tuple[int, int, int, int]  # x0, y0, x1, y1 in page-image pixels


class Line(BaseModel):
    page: int
    bbox: BBox
    text: str
    confidence: float


class Region(BaseModel):
    page: int
    bbox: BBox


class VisualElement(BaseModel):
    id: str
    kind: str = "unknown"
    description: str = ""
    pages: list[int]
    regions: list[Region]
    crop: str  # path relative to the document folder


class Chunk(BaseModel):
    id: str
    doc_id: str
    modality: Literal["text", "visual"] = "text"
    citation: str  # e.g. "Pasal 12 ayat (3)"
    parent: str  # e.g. "Pasal 12"
    heading: str = ""  # e.g. "BAB II PENGELOLAAN PENGADUAN > Bagian Keenam ..."
    text: str
    regions: list[Region] = Field(default_factory=list)
    crop: str | None = None
    min_confidence: float = 1.0

    @property
    def pages(self) -> list[int]:
        return sorted({r.page for r in self.regions})


class Document(BaseModel):
    doc_id: str
    title: str
    source: str
    page_sizes: list[tuple[int, int]]
    lines: list[Line]
    visuals: list[VisualElement] = Field(default_factory=list)
    chunks: list[Chunk] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
