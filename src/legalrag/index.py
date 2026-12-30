"""Hybrid search over chunks: dense vectors and BM25 in Qdrant, merged by reciprocal rank."""

import atexit
import re
import zlib
from collections import Counter
from functools import lru_cache
from typing import Literal

from qdrant_client import QdrantClient, models

from .config import settings
from .models import Chunk, Document
from .ollama import embed

COLLECTION = "legalrag"
Mode = Literal["hybrid", "dense", "bm25"]

# Function words only. "tidak", "wajib" and "dapat" carry legal meaning, so they stay.
STOPWORDS = frozenset(
    """yang dan di ke dari untuk pada dengan dalam atau adalah ini itu oleh sebagai bagi atas
    apa apakah siapa berapa bagaimana mana saja the of and to in is a an what who how for""".split()  # noqa: SIM905
)
K1, B = 1.2, 0.75
PASAL_REFERENCE = re.compile(r"\b(?:pasal|article)\s+(\d+)", re.IGNORECASE)


def tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [w for w in words if w not in STOPWORDS]


def search_text(chunk: Chunk) -> str:
    """Text used for matching: the heading and citation give short ayat their context."""
    return "\n".join(x for x in (chunk.heading, chunk.citation, chunk.text) if x)


def _token_id(token: str) -> int:
    return zlib.crc32(token.encode())


def sparse_document(text: str, average: float) -> models.SparseVector:
    tokens = tokenize(text)
    scale = K1 * (1 - B + B * len(tokens) / average)
    weights = {_token_id(t): n * (K1 + 1) / (n + scale) for t, n in Counter(tokens).items()}
    return models.SparseVector(indices=list(weights), values=list(weights.values()))


def sparse_query(text: str) -> models.SparseVector:
    ids = sorted({_token_id(t) for t in tokenize(text)})
    return models.SparseVector(indices=ids, values=[1.0] * len(ids))


@lru_cache(maxsize=1)
def client() -> QdrantClient:
    if settings.qdrant_url:
        return QdrantClient(url=settings.qdrant_url)
    settings.storage_dir.mkdir(parents=True, exist_ok=True)
    # FastAPI serves requests from several threads; a lock in answer.py keeps access safe.
    db = QdrantClient(
        path=str(settings.storage_dir / "qdrant"), force_disable_check_same_thread=True
    )
    atexit.register(db.close)
    return db


def _for_doc(doc_id: str) -> models.Filter:
    return models.Filter(
        must=[models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))]
    )


def index_document(document: Document) -> int:
    chunks = document.chunks
    texts = [search_text(c) for c in chunks]
    vectors = embed(texts)
    average = sum(len(tokenize(t)) for t in texts) / len(texts)
    db = client()
    if not db.collection_exists(COLLECTION):
        db.create_collection(
            COLLECTION,
            vectors_config={
                "dense": models.VectorParams(size=len(vectors[0]), distance=models.Distance.COSINE)
            },
            # Qdrant applies the IDF half of BM25 at query time.
            sparse_vectors_config={"bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)},
        )
    db.delete(COLLECTION, points_selector=models.FilterSelector(filter=_for_doc(document.doc_id)))
    db.upsert(
        COLLECTION,
        points=[
            models.PointStruct(
                id=zlib.crc32(chunk.id.encode()),
                vector={"dense": vector, "bm25": sparse_document(text, average)},
                payload=chunk.model_dump(),
            )
            for chunk, text, vector in zip(chunks, texts, vectors, strict=True)
        ],
    )
    return len(chunks)


def indexed_count(doc_id: str) -> int:
    db = client()
    if not db.collection_exists(COLLECTION):
        return 0
    return db.count(COLLECTION, count_filter=_for_doc(doc_id)).count


def search(
    question: str,
    doc_id: str,
    *,
    limit: int | None = None,
    mode: Mode = "hybrid",
    visuals: bool = True,
) -> list[tuple[Chunk, float]]:
    limit = limit or settings.top_k
    query_filter = _for_doc(doc_id)
    if not visuals:
        query_filter.must_not = [
            models.FieldCondition(key="modality", match=models.MatchValue(value="visual"))
        ]
    db = client()
    pool = max(20, limit)
    ranked = []
    if mode in ("hybrid", "dense"):
        vector = embed([question], query=True)[0]
        ranked.append(
            db.query_points(
                COLLECTION, query=vector, using="dense", limit=pool, query_filter=query_filter
            ).points
        )
    if mode == "hybrid" and (wanted := PASAL_REFERENCE.findall(question)):
        # "Apa isi Pasal 12?" names its article, so look it up directly as well.
        named = models.Filter(
            must=[
                *query_filter.must,
                models.FieldCondition(
                    key="parent", match=models.MatchAny(any=[f"Pasal {n}" for n in wanted])
                ),
            ]
        )
        points = db.scroll(COLLECTION, scroll_filter=named, limit=pool)[0]
        ranked.append(sorted(points, key=lambda p: p.payload["id"]))
    if mode in ("hybrid", "bm25") and tokenize(question):
        ranked.append(
            db.query_points(
                COLLECTION,
                query=sparse_query(question),
                using="bm25",
                limit=pool,
                query_filter=query_filter,
            ).points
        )
    scores: Counter = Counter()
    chunks: dict[str, Chunk] = {}
    for points in ranked:
        for rank, point in enumerate(points, start=1):
            chunk = Chunk.model_validate(point.payload)
            chunks[chunk.id] = chunk
            scores[chunk.id] += 1 / (60 + rank)
    return [(chunks[i], score) for i, score in scores.most_common(limit)]


def siblings(chunk: Chunk) -> list[Chunk]:
    """Every chunk of the same Pasal, in document order."""
    same = models.Filter(
        must=[
            models.FieldCondition(key="doc_id", match=models.MatchValue(value=chunk.doc_id)),
            models.FieldCondition(key="parent", match=models.MatchValue(value=chunk.parent)),
        ]
    )
    points = client().scroll(COLLECTION, scroll_filter=same, limit=100)[0]
    return sorted((Chunk.model_validate(p.payload) for p in points), key=lambda c: c.id)
