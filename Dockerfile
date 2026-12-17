FROM python:3.13-slim

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:${PATH}"

COPY --from=ghcr.io/astral-sh/uv:0.11.26 /uv /uvx /bin/

RUN apt-get update \
    && apt-get install --yes --no-install-recommends tesseract-ocr tesseract-ocr-eng \
    && groupadd --system docverify \
    && useradd --system --gid docverify --create-home --uid 10001 docverify \
    && mkdir -p /data/db /data/uploads /models /tmp \
    && chown -R docverify:docverify /data /models /home/docverify \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project --no-cache
COPY . .

ENV DOCVERIFY_DATABASE_PATH=/data/db/docverify.db \
    DOCVERIFY_UPLOAD_DIR=/data/uploads \
    DOCVERIFY_TESSERACT_CMD=/usr/bin/tesseract \
    HF_HOME=/models/huggingface \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

USER docverify
EXPOSE 8000 8501
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
