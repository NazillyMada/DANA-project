"""Evaluation: OCR error rate, retrieval, and end-to-end answers. Results go to eval/results/."""

import json
import re
from collections.abc import Callable
from itertools import groupby
from statistics import mean, median

import pypdfium2 as pdfium
import typer

from .answer import Answer, ask, ensure_indexed
from .config import ROOT, settings
from .index import search
from .ingest import load_document
from .models import Chunk, Line
from .ocr import merge_rows

DOC = "perpres-76-2013"
EVAL = ROOT / "eval"


def edit_distance(a: str, b: str) -> int:
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, start=1):
        current = [i]
        for j, y in enumerate(b, start=1):
            current.append(min(previous[j] + 1, current[-1] + 1, previous[j - 1] + (x != y)))
        previous = current
    return previous[-1]


def error_rates(reference: str, text: str) -> dict[str, float]:
    ref, hyp = reference.split(), text.split()
    ref_text, hyp_text = " ".join(ref), " ".join(hyp)
    return {
        "cer": edit_distance(ref_text, hyp_text) / len(ref_text),
        "wer": edit_distance(ref, hyp) / len(ref),
    }


def hidden_text(page: pdfium.PdfPage) -> str:
    """The PDF's own text layer, with its lines put in reading order so the comparison is fair."""
    textpage = page.get_textpage()
    height = page.get_height()
    lines, text, boxes = [], "", []
    for i in range(textpage.count_chars() + 1):
        char = textpage.get_text_range(i, 1) if i < textpage.count_chars() else "\n"
        if char not in ("\r", "\n"):
            text += char
            if char.strip():
                boxes.append(textpage.get_charbox(i))
        elif text.strip() and boxes:
            left, bottom, right, top = zip(*boxes, strict=True)
            edges = (min(left), height - max(top), max(right), height - min(bottom))
            bbox = tuple(round(v * 10) for v in edges)
            lines.append(Line(page=1, bbox=bbox, text=text.strip(), confidence=1))
            text, boxes = "", []
        else:
            text, boxes = "", []
    return "\n".join(row.text for row in merge_rows(lines))


def questions(name: str) -> list[dict]:
    text = (EVAL / f"{name}.jsonl").read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line]


def matches(chunk: Chunk, wanted: str) -> bool:
    if wanted.startswith("visual:"):
        return chunk.modality == "visual" and int(wanted[7:]) in chunk.pages
    return chunk.citation == wanted


def save(name: str, data) -> None:
    folder = EVAL / "results"
    folder.mkdir(exist_ok=True)
    (folder / f"{name}.json").write_text(
        json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def eval_ocr(_name: str) -> None:
    document = load_document(DOC)
    pdf = pdfium.PdfDocument(settings.data_dir / document.source)
    rows = []
    for path in sorted((EVAL / "gold").glob("page-*.txt")):
        page = int(path.stem[5:])
        gold = path.read_text(encoding="utf-8")
        ours = "\n".join(x.text for x in document.lines if x.page == page)
        hidden = hidden_text(pdf[page - 1])
        rows.append(
            {
                "page": page,
                "hidden_layer": error_rates(gold, hidden),
                "ours": error_rates(gold, ours),
            }
        )
    typer.echo("\nOCR errors (lower is better)   hidden text layer      our OCR")
    for r in rows:
        a, b = r["hidden_layer"], r["ours"]
        typer.echo(
            f"  page {r['page']:>2}: CER / WER             "
            f"{a['cer']:6.2%} / {a['wer']:6.2%}   {b['cer']:6.2%} / {b['wer']:6.2%}"
        )
    save("ocr", rows)


def eval_retrieval(name: str) -> None:
    ensure_indexed(DOC)
    asked = [q for q in questions(name) if q["relevant"]]
    results = {}
    variants = [("bm25", True), ("dense", True), ("hybrid", True), ("hybrid", False)]
    for mode, visuals in variants:
        variant = mode if visuals else f"{mode}, no visual items"
        rows = []
        for q in asked:
            found = [c for c, _ in search(q["question"], DOC, limit=10, mode=mode, visuals=visuals)]
            ranks = [
                next((i for i, c in enumerate(found, start=1) if matches(c, w)), None)
                for w in q["relevant"]
            ]
            best = min((r for r in ranks if r), default=None)
            rows.append(
                {
                    "id": q["id"],
                    "hit1": best == 1,
                    "recall4": mean(bool(r and r <= 4) for r in ranks),
                    "mrr10": 1 / best if best else 0.0,
                }
            )
        results[variant] = {
            **{k: round(mean(r[k] for r in rows), 3) for k in ("hit1", "recall4", "mrr10")},
            "missed_at_4": [r["id"] for r in rows if r["recall4"] < 1],
        }
    typer.echo(
        f"\nRetrieval, {len(asked)} questions      hit@1  recall@4  MRR@10  not all in top 4"
    )
    for variant, r in results.items():
        typer.echo(
            f"  {variant:<26}  {r['hit1']:5.0%}  {r['recall4']:8.0%}  {r['mrr10']:6.2f}  "
            f"{', '.join(r['missed_at_4'])}"
        )
    save(f"{name}-retrieval", results)


def score(question: dict, result: Answer) -> dict:
    row = {
        "id": question["id"],
        "category": question["category"],
        "question": question["question"],
        "answer": result.answer,
        "warnings": result.warnings,
        "answered": result.found,
        "seconds": sum(result.seconds.values()),
    }
    if not question["relevant"]:
        return row | {"correct": not result.found, "cited": None}
    text = result.answer.lower()
    cited = [s.chunk for s in result.sources if s.cited]
    return row | {
        "correct": result.found and all(re.search(f, text) for f in question["facts"]),
        "cited": any(matches(c, w) for c in cited for w in question["relevant"]),
    }


def eval_answers(name: str, ask_one: Callable = ask) -> None:
    rows = []
    typer.echo("\nAnswers")
    for q in questions(name):
        row = score(q, ask_one(q["question"], DOC))
        rows.append(row)
        outcome = "ok" if row["correct"] else "WRONG ANSWER" if row["answered"] else "declined"
        marks = f"{outcome:<12}"
        marks += {True: " right source", False: " no right source", None: ""}[row["cited"]]
        typer.echo(f"  {row['id']} {row['seconds']:5.0f}s  {marks}")
        save(f"{name}-answers", rows)  # keep partial results if the run is interrupted
    typer.echo("\n  category       correct   right source cited")
    for category, group in groupby(rows, key=lambda r: r["category"]):
        group = list(group)
        cited = [r["cited"] for r in group if r["cited"] is not None]
        typer.echo(
            f"  {category:<13} {sum(r['correct'] for r in group):>3}/{len(group):<3}"
            + (f"  {sum(cited):>5}/{len(cited)}" if cited else "")
        )
    typer.echo(
        f"  total         {sum(r['correct'] for r in rows):>3}/{len(rows)}, "
        f"median {median(r['seconds'] for r in rows):.0f}s per question"
    )
    wrong = [r["id"] for r in rows if r["answered"] and not r["correct"]]
    declined = [r["id"] for r in rows if not r["answered"] and not r["correct"]]
    typer.echo(f"  wrong or incomplete answers shown: {len(wrong)} {', '.join(wrong)}")
    typer.echo(f"  wrongly declined:                  {len(declined)} {', '.join(declined)}")


def run(part: str, name: str) -> None:
    parts = {"ocr": eval_ocr, "retrieval": eval_retrieval, "answers": eval_answers}
    if part != "all" and part not in parts:
        raise typer.BadParameter(f"part must be all, {', '.join(parts)}")
    if not (EVAL / f"{name}.jsonl").exists():
        raise typer.BadParameter(f"eval/{name}.jsonl does not exist")
    for step, function in parts.items():
        if part in ("all", step):
            function(name)
