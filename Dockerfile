FROM python:3.12-slim-bookworm
COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /bin/uv
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /srv
ENV UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 PATH=/srv/.venv/bin:$PATH
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project
COPY README.md ./
COPY src src
RUN uv sync --frozen --no-dev
# Download the OCR models at build time, so the container does not need to later.
RUN python -c "from legalrag.ocr import _engine; _engine()"
COPY app app
COPY .streamlit .streamlit
COPY eval eval
COPY data data

RUN useradd --create-home app && mkdir storage && chown -R app storage data eval
USER app
EXPOSE 8000 8501
CMD ["legalrag", "serve", "--host", "0.0.0.0"]
