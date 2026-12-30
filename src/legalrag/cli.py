"""Command line: ingest, search, ask, eval, serve."""

import logging
from pathlib import Path
from typing import Annotated

import typer

from .ollama import OllamaError

app = typer.Typer(no_args_is_help=True, add_completion=False, pretty_exceptions_enable=False)
DEFAULT_DOC = "perpres-76-2013"
Doc = Annotated[str, typer.Option(help="Document id")]


@app.command()
def ingest(pdf: Path, doc: Annotated[str | None, typer.Option(help="Document id")] = None):
    """Read a scanned PDF: OCR, visual elements, legal structure, search index."""
    from .index import index_document
    from .ingest import ingest_pdf

    if not pdf.is_file():
        raise typer.BadParameter(f"{pdf} does not exist")
    document = ingest_pdf(pdf, doc, log=typer.echo)
    index_document(document)
    texts = sum(c.modality == "text" for c in document.chunks)
    typer.echo(f"{document.doc_id}: {texts} text and {len(document.visuals)} visual elements")
    for warning in document.warnings:
        typer.secho(f"Warning: {warning}", fg="yellow")


@app.command()
def search(question: str, doc: Doc = DEFAULT_DOC, limit: int = 5, mode: str = "hybrid"):
    """Show what retrieval finds, without generating an answer."""
    from .answer import ensure_indexed
    from .index import search as run

    ensure_indexed(doc)
    for chunk, score in run(question, doc, limit=limit, mode=mode):
        typer.echo(f"{score:.4f}  {chunk.citation} (hal. {chunk.pages})  {chunk.text[:110]!r}")


@app.command()
def ask(question: str, doc: Doc = DEFAULT_DOC):
    """Answer a question with citations."""
    from .answer import ask as run

    result = run(question, doc)
    typer.echo(result.answer)
    typer.echo()
    for source in result.sources:
        if source.cited:
            typer.echo(f"  - {source.label}: {source.chunk.text[:140]}")
    for warning in result.warnings:
        typer.secho(f"Warning: {warning}", fg="yellow")
    typer.echo(
        f"  retrieval {result.seconds['retrieval']}s, answer {result.seconds['generation']}s"
    )


@app.command("eval")
def evaluate(
    part: Annotated[str, typer.Option(help="ocr, retrieval, answers or all")] = "all",
    questions: Annotated[str, typer.Option(help="questions or holdout")] = "questions",
):
    """Measure OCR, retrieval and answers against the files in eval/."""
    from .evaluate import run

    run(part, questions)


@app.command()
def serve(host: str = "127.0.0.1", port: int = 8000):
    """Start the HTTP API."""
    import uvicorn

    from .log import setup_logging

    setup_logging()
    uvicorn.run("legalrag.api:app", host=host, port=port)


def main():
    logging.getLogger("httpx").setLevel(logging.WARNING)
    try:
        app()
    except OllamaError as error:
        typer.secho(f"Error: {error}", fg="red", err=True)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
