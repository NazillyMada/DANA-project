"""Answer a question from retrieved sources, then check the answer against them."""

import json
import logging
import re
import time
import uuid
from threading import Lock

from PIL import Image
from pydantic import BaseModel

from .config import settings
from .index import Mode, index_document, indexed_count, search, siblings
from .ingest import load_document, page_ranges
from .models import Chunk
from .ollama import OllamaError, chat

SHORT_PASAL = 1200  # characters; short articles are given to the model whole
log = logging.getLogger(__name__)
_lock = Lock()  # embedded Qdrant and a CPU model both serve one request at a time

SYSTEM = """You answer questions about one Indonesian regulation using only the numbered sources.

First fill "evidence": copy word for word the sentence or list items that answer the question, \
with their source number. Similar rules often sit side by side. Before choosing one, check that \
it matches what the question asks: who must act, what they must do, and from when a time limit runs.
Then write "answer" from the evidence alone:
- Never use outside knowledge. Copy numbers, time limits and names exactly.
- Cite the source number after each statement, like [1].
- Be direct: 1-4 sentences, or a complete list when the question asks for one.
Last, set "found": true if your answer comes from the evidence, or false if the sources do not \
state what was asked. A related fact is not an answer.

"ttd." means the original was signed, but no handwritten signature is visible there.
Sources marked VISUAL describe marks seen on the scan. Use only the one that was asked about."""

SCHEMA = {
    "type": "object",
    "properties": {
        "evidence": {
            "type": "array",
            "minItems": 1,
            "maxItems": 4,
            "items": {
                "type": "object",
                "properties": {"source": {"type": "integer"}, "quote": {"type": "string"}},
                "required": ["source", "quote"],
            },
        },
        "answer": {"type": "string"},
        "found": {"type": "boolean"},
    },
    "required": ["evidence", "answer", "found"],
}


VERIFY = """You check an answer about an Indonesian regulation against its sources. Be strict.

"ttd." is printed text that replaces a signature: that person's handwriting is not on this copy.

Give one short "reason", then a "verdict":
- "supported": the sources state the answer, about the same person, office or thing.
- "contradicted": the sources say something else, or the answer links facts that they keep apart.
- "not_answered": the answer is true but does not give what the question asks for."""

VERIFY_SCHEMA = {
    "type": "object",
    "properties": {
        "reason": {"type": "string", "maxLength": 200},
        "verdict": {"type": "string", "enum": ["supported", "contradicted", "not_answered"]},
    },
    "required": ["reason", "verdict"],
}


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
    """Top hits, plus the other ayat of each article found, when that article is short.

    Neighbouring ayat often differ in one detail, such as the 30 and 60 day limits in Pasal 12,
    so the model needs to see them side by side.
    """
    hits = [chunk for chunk, _ in search(question, doc_id, mode=mode, visuals=visuals)]
    selected = list(hits)
    parents = list(dict.fromkeys(c.parent for c in hits if c.modality == "text"))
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


def build_prompt(question: str, sources: list[Source], attached: list[Source]) -> str:
    blocks = []
    for s in sources:
        label = "VISUAL" if s.chunk.modality == "visual" else s.label
        if s in attached:
            label += " (shown in the attached image)"
        blocks.append(f"[{s.number}] {label}\n{s.chunk.text}")
    language = "English" if is_english(question) else "Bahasa Indonesia"
    return (
        "SOURCES\n\n"
        + "\n\n".join(blocks)
        + f"\n\nQUESTION: {question}\nWrite the answer in {language}; keep quotes as printed."
    )


ENGLISH = {
    "the",
    "what",
    "who",
    "whom",
    "whose",
    "which",
    "when",
    "where",
    "why",
    "how",
    "is",
    "are",
    "was",
    "does",
    "do",
    "did",
    "can",
    "must",
    "of",
}


def is_english(text: str) -> bool:
    words = re.findall(r"[a-z]+", text.lower())
    return bool(words) and (words[0] in ENGLISH or len(ENGLISH & set(words)) >= 2)


def decline(question: str, related: list[Source]) -> str:
    """Say plainly whether nothing was found, or something was but not safely enough to state."""
    english = is_english(question)
    if not related:
        if english:
            return "The document does not contain an answer to this question."
        return "Jawaban atas pertanyaan ini tidak ditemukan dalam dokumen."
    where = "; ".join(s.label for s in related)
    if english:
        return f"I could not confirm an answer. Please read the related text yourself: {where}."
    return f"Jawaban tidak dapat dipastikan. Silakan periksa sendiri bagian terkait: {where}."


def _letters(text: str) -> str:
    return re.sub(r"\W+", "", text).lower()


def quote_matches(quote: str, text: str, allowed: int = 2) -> bool:
    """True if the quote appears in the text with at most `allowed` letters different.

    The model tends to repair letters lost in the scan ("la n" -> "lain"). Two letters allow that,
    but not a swapped word such as "tiga" for "enam". Digits must match exactly.
    """
    a, b = _letters(quote), _letters(text)
    if not a or a in b:
        return bool(a)
    if len(a) < 20 or not set(re.findall(r"\d+", quote)) <= set(re.findall(r"\d+", text)):
        return False
    previous = [0] * (len(b) + 1)  # zeros: the match may start anywhere in the text
    for i, x in enumerate(a, start=1):
        current = [i]
        for j, y in enumerate(b, start=1):
            current.append(min(previous[j] + 1, current[-1] + 1, previous[j - 1] + (x != y)))
        previous = current
    return min(previous) <= allowed


def check_answer(
    text: str, evidence: list[dict], question: str, sources: list[Source]
) -> tuple[str, list[str]]:
    """Verify quotes, mark cited sources, show [n] as article and page, flag unsupported content."""
    warnings = []
    by_number = {s.number: s for s in sources}
    quoted = []
    for item in evidence:
        quote, source = item["quote"], by_number.get(item["source"])
        if not _letters(quote):
            continue
        if source is None or not quote_matches(quote, source.chunk.text):
            # The quote may be real but attributed to the wrong source.
            source = next((s for s in sources if quote_matches(quote, s.chunk.text)), None)
        if source:
            quoted.append(source)
        else:
            warnings.append(f"Quote not found word for word in the sources: {item['quote'][:100]}")
    if not re.search(r"\[[\d,\s]+\]", text):  # the model sometimes forgets to cite its evidence
        text += "".join(f" [{n}]" for n in sorted({s.number for s in quoted}))
    for group in re.findall(r"\[([\d,\s]+)\]", text):
        for n in map(int, re.findall(r"\d+", group)):
            if n in by_number:
                by_number[n].cited = True
            else:
                warnings.append(f"Removed citation to unknown source [{n}]")

    plain = re.sub(r"\[[\d,\s]+\]", "", text)
    plain = re.sub(r"(?m)^\s*\d+[.)]\s", "", plain)  # list numbering
    known = question + " " + " ".join(f"{s.label} {s.chunk.text}" for s in sources)
    unsupported = set(re.findall(r"\d+", plain)) - set(re.findall(r"\d+", known))
    if unsupported:
        warnings.append(f"Numbers not found in the sources: {', '.join(sorted(unsupported))}")

    def label(match: re.Match) -> str:
        known = [by_number[int(n)] for n in re.findall(r"\d+", match[1]) if int(n) in by_number]
        return f"[{'; '.join(s.label for s in known)}]" if known else ""

    return re.sub(r"\[([\d,\s]+)\]", label, text).strip(), warnings


def verify(question: str, answer: str, cited: list[Source]) -> tuple[str, str]:
    """Second, separate look at the answer: does the cited text really say this?"""
    sources = "\n\n".join(f"{s.label}\n{s.chunk.text}" for s in cited)
    prompt = f"SOURCES\n\n{sources}\n\nQUESTION: {question}\nANSWER: {answer}"
    reply = "".join(chat(VERIFY, prompt, schema=VERIFY_SCHEMA, max_tokens=200))
    data = json.loads(reply)
    return data["verdict"], data["reason"]


def ask(question: str, doc_id: str, *, mode: Mode = "hybrid", visuals: bool = True) -> Answer:
    question = question.strip()
    if not question:
        raise ValueError("The question is empty")
    tag = uuid.uuid4().hex[:6]  # links the log lines of one question
    log.info("[%s] question on %s: %r", tag, doc_id, question)
    with _lock:
        started = time.perf_counter()
        ensure_indexed(doc_id)
        sources = gather(question, doc_id, mode=mode, visuals=visuals)
        retrieved = time.perf_counter()
        folder = settings.processed_dir / doc_id
        attached = [s for s in sources if s.chunk.crop][: settings.max_images]
        log.info(
            "[%s] search %.1fs, sources: %s; image: %s",
            tag,
            retrieved - started,
            " | ".join(s.label for s in sources),
            attached[0].label if attached else "none",
        )
        reply = "".join(
            chat(
                SYSTEM,
                build_prompt(question, sources, attached),
                images=[Image.open(folder / s.chunk.crop) for s in attached],
                schema=SCHEMA,
                max_tokens=settings.max_answer_tokens,
            )
        )
        finished = time.perf_counter()

    try:
        data = json.loads(reply)
    except json.JSONDecodeError as error:
        log.error("[%s] model reply is not valid JSON: %r", tag, reply)
        raise OllamaError(
            "The model's reply was cut off; raise LEGALRAG_MAX_ANSWER_TOKENS"
        ) from error
    found = data["found"] and bool(data["answer"].strip())
    log.info(
        "[%s] model %.1fs, found=%s, draft: %r",
        tag,
        finished - retrieved,
        data["found"],
        data["answer"],
    )
    log.debug("[%s] evidence: %s", tag, data["evidence"])
    warnings = []
    if found:
        text, warnings = check_answer(data["answer"], data["evidence"], question, sources)
        cited = [s for s in sources if s.cited]
        if not cited:
            found, warnings = False, ["Withheld an answer that no source supports"]
        else:
            with _lock:
                plain = re.sub(r"\s*\[[\d,\s]+\]", "", data["answer"])
                verdict, reason = verify(question, plain, cited)
            log.info("[%s] check: %s (%s)", tag, verdict, reason)
            if verdict != "supported":
                found, warnings = False, [f"Withheld an answer that failed the check: {reason}"]
    checked = time.perf_counter()
    if not found:
        text = decline(question, [s for s in sources if s.cited])
    for warning in warnings:
        log.warning("[%s] %s", tag, warning)
    outcome = "ANSWERED" if found else "DECLINED"
    log.info("[%s] %s in %.1fs: %r", tag, outcome, checked - started, text)
    return Answer(
        question=question,
        answer=text,
        found=found,
        sources=sources,
        warnings=warnings,
        seconds={
            "retrieval": round(retrieved - started, 2),
            "generation": round(finished - retrieved, 2),
            "check": round(checked - finished, 2),
        },
    )
