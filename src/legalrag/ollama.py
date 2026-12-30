"""Small client for the Ollama HTTP API: embeddings, vision and chat."""

import base64
import io
import json
from collections.abc import Iterator

import httpx
from PIL import Image

from .config import settings

# Qwen3 embeddings expect an instruction on queries but not on documents.
QUERY_PREFIX = (
    "Instruct: Given a question, retrieve passages of an Indonesian regulation that answer it\n"
    "Query: "
)


class OllamaError(RuntimeError):
    pass


def _url(path: str) -> str:
    return settings.ollama_url.rstrip("/") + path


def _check(response: httpx.Response) -> None:
    if response.status_code == 404:
        raise OllamaError(f"Model missing. Run `ollama pull`. Details: {response.text}")
    if response.is_error:
        raise OllamaError(f"Ollama returned {response.status_code}: {response.text}")


def embed(texts: list[str], *, query: bool = False) -> list[list[float]]:
    inputs = [QUERY_PREFIX + t for t in texts] if query else texts
    try:
        response = httpx.post(
            _url("/api/embed"),
            json={"model": settings.embed_model, "input": inputs},
            timeout=settings.request_timeout,
        )
    except httpx.TransportError as error:
        raise OllamaError(f"Cannot reach Ollama at {settings.ollama_url}: {error}") from error
    _check(response)
    return response.json()["embeddings"]


def encode_image(image: Image.Image, min_side: int = 224) -> str:
    """PNG as base64. Small crops are enlarged so the vision model can see them."""
    scale = min_side / min(image.size)
    if scale > 1:
        image = image.resize(
            (round(image.width * scale), round(image.height * scale)), Image.Resampling.LANCZOS
        )
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, "PNG")
    return base64.b64encode(buffer.getvalue()).decode()


def chat(
    system: str,
    user: str,
    *,
    images: list[Image.Image] | None = None,
    schema: dict | None = None,
    max_tokens: int = 400,
) -> Iterator[str]:
    """Stream the reply. Temperature 0 keeps answers repeatable."""
    message: dict = {"role": "user", "content": user}
    if images:
        message["images"] = [encode_image(i) for i in images]
    body: dict = {
        "model": settings.vlm_model,
        "messages": [{"role": "system", "content": system}, message],
        "stream": True,
        "keep_alive": "30m",
        "options": {
            "temperature": 0,
            "seed": 7,
            "num_ctx": settings.num_ctx,
            "num_predict": max_tokens,
        },
    }
    if schema:
        body["format"] = schema
    try:
        with httpx.stream(
            "POST", _url("/api/chat"), json=body, timeout=settings.request_timeout
        ) as response:
            if response.is_error:
                response.read()
            _check(response)
            for line in response.iter_lines():
                if line:
                    data = json.loads(line)
                    if "error" in data:
                        raise OllamaError(data["error"])
                    yield data["message"]["content"]
    except httpx.TransportError as error:
        raise OllamaError(f"Cannot reach Ollama at {settings.ollama_url}: {error}") from error


def installed_models() -> list[str]:
    response = httpx.get(_url("/api/tags"), timeout=5)
    _check(response)
    return [m["name"] for m in response.json()["models"]]
