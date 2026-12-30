"""Answer a question from retrieved sources, then check the answer against them."""

import re
import time
from threading import Lock

from PIL import Image
from pydantic import BaseModel

from .config import settings
from .index import Mode, index_document, indexed_count, search, siblings
from .ingest import load_document, page_ranges
from .models import Chunk
from .ollama import chat

SHORT_PASAL = 1200  # characters; short articles are given to the model whole
NOT_FOUND = "NOT_FOUND"
_lock = Lock()  # embedded Qdrant and a CPU model both serve one request at a time

SYSTEM = f"""You answer questions about one Indonesian regulation using only the numbered sources.

Rules:
1. Use only facts stated in the sources. Never use outside knowledge.
2. After each statement cite its source number, like [1] or [2]. Every answer needs a citation.
3. If the sources do not answer the question, reply with exactly {NOT_FOUND} and nothing else. \
Do not substitute a related fact.
4. Copy numbers, time limits and names exactly.
5. "ttd." means the original was signed, but no handwritten signature is visible there.
6. Sources marked VISUAL describe marks seen on the scan; attached images show them.
7. Reply in the language of the question. Be direct: 1-4 sentences, or a short list."""


class Source(BaseModel):
    number: int
    citation: str
    pages: list[int]
    cited: bool = False
    chunk: Chunk

    @property
    def label(self) -> str:
        return f"{self.citation}, hal. {page_ranges(self.pages)}"


class Answer(BaseModel):
    question: str
    answer: str
    found: bool
    sources: list[Source]
    warnings: list[str]
    seconds: dict[str, float]


def ensure_indexed(doc_id: str) -> None:
    if not indexed_count(doc_id):
        index_document(load_document(doc_id))


def gather(question: str, doc_id: str, *, mode: Mode = "hybrid", visuals: bool = True):
    """Top hits, plus the other ayat of the two best articles when those articles are short."""
    hits = [chunk for chunk, _ in search(question, doc_id, mode=mode, visuals=visuals)]
    selected = list(hits)
    parents = list(dict.fromkeys(c.parent for c in hits if c.modality == "text"))[:2]
    for parent in parents:
        family = siblings(next(c for c in hits if c.parent == parent))
        if sum(len(c.text) for c in family) <= SHORT_PASAL:
            selected += [c for c in family if c.id not in {s.id for s in selected}]
    order = {parent: i for i, parent in enumerate(dict.fromkeys(c.parent for c in hits))}
    selected.sort(key=lambda c: (order[c.parent], c.id))
    return [
        Source(number=n, citation=c.citation, pages=c.pages, chunk=c)
        for n, c in enumerate(selected, start=1)
    ]


def build_prompt(question: str, sources: list[Source]) -> str:
    blocks = [
        f"[{s.number}] {'VISUAL' if s.chunk.modality == 'visual' else s.label}\n{s.chunk.text}"
        for s in sources
    ]
    return "SOURCES\n\n" + "\n\n".join(blocks) + f"\n\nQUESTION: {question}"


def is_english(text: str) -> bool:
    words = set(re.findall(r"[a-z]+", text.lower()))
    return len(words & {"the", "what", "who", "how", "is", "are", "does", "which", "when"}) >= 2


def check_answer(text: str, question: str, sources: list[Source]) -> tuple[str, list[str]]:
    """Mark cited sources, replace [n] with article and page, and flag unsupported content."""
    warnings = []
    by_number = {s.number: s for s in sources}
    for group in re.findall(r"\[([\d,\s]+)\]", text):
        for n in map(int, re.findall(r"\d+", group)):
            if n in by_number:
                by_number[n].cited = True
            else:
                warnings.append(f"Removed citation to unknown source [{n}]")

    plain = re.sub(r"\[[\d,\s]+\]", "", text)
    plain = re.sub(r"(?m)^\s*\d+[.)]\s", "", plain)  # list numbering
    evidence = question + " " + " ".join(f"{s.label} {s.chunk.text}" for s in sources)
    unsupported = set(re.findall(r"\d+", plain)) - set(re.findall(r"\d+", evidence))
    if unsupported:
        warnings.append(f"Numbers not found in the sources: {', '.join(sorted(unsupported))}")
    if not any(s.cited for s in sources):
        warnings.append("The answer has no valid citation; treat it as unverified")

    def label(match: re.Match) -> str:
        known = [by_number[int(n)] for n in re.findall(r"\d+", match[1]) if int(n) in by_number]
        return f"[{'; '.join(s.label for s in known)}]" if known else ""

    return re.sub(r"\[([\d,\s]+)\]", label, text).strip(), warnings


def ask(question: str, doc_id: str, *, mode: Mode = "hybrid", visuals: bool = True) -> Answer:
    question = question.strip()
    if not question:
        raise ValueError("The question is empty")
    with _lock:
        started = time.perf_counter()
        ensure_indexed(doc_id)
        sources = gather(question, doc_id, mode=mode, visuals=visuals)
        retrieved = time.perf_counter()
        folder = settings.processed_dir / doc_id
        images = [Image.open(folder / s.chunk.crop) for s in sources if s.chunk.crop]
        reply = "".join(
            chat(
                SYSTEM,
                build_prompt(question, sources),
                images=images[: settings.max_images],
                max_tokens=settings.max_answer_tokens,
            )
        ).strip()
        finished = time.perf_counter()

    found = NOT_FOUND not in reply
    if found:
        text, warnings = check_answer(reply, question, sources)
    else:
        warnings = []
        text = (
            "The document does not contain an answer to this question."
            if is_english(question)
            else "Jawaban atas pertanyaan ini tidak ditemukan dalam dokumen."
        )
    return Answer(
        question=question,
        answer=text,
        found=found,
        sources=sources,
        warnings=warnings,
        seconds={
            "retrieval": round(retrieved - started, 2),
            "generation": round(finished - retrieved, 2),
        },
    )
