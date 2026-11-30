# MaintiDoc application image: ingestion and evaluation jobs, API, Streamlit interface.
# CPU-only torch, Tesseract with French data for the OCR fallback, non-root user.
FROM python:3.11.14-slim-bookworm

RUN apt-get update \
    && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-fra \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.10.7 /uv /uvx /bin/
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1

RUN useradd --create-home --uid 1000 app \
    && mkdir -p /home/app/.cache/huggingface /app/data \
    && chown -R app:app /home/app /app
WORKDIR /app

# Dependencies first (cached layer), then the project code.
COPY --chown=app:app pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --extra ml --no-install-project
COPY --chown=app:app src ./src
COPY --chown=app:app services ./services
COPY --chown=app:app configs ./configs
COPY --chown=app:app prompts ./prompts
RUN uv sync --frozen --no-dev --extra ml

USER app
