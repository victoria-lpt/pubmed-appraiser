# A public, read-only pubmed-appraiser server (for the Chrome extension and the web page).
# Build:  docker build -t pubmed-appraiser .
# Run:    docker run -p 8080:8080 -e NCBI_API_KEY=... pubmed-appraiser
# See docs/hosting.md for Google Cloud Run.
FROM python:3.13-slim

COPY --from=ghcr.io/astral-sh/uv:0.8 /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy HF_HOME=/app/.hf

COPY pyproject.toml uv.lock README.md LICENSE ./
RUN uv sync --frozen --no-dev --extra web --no-install-project
COPY src ./src
RUN uv sync --frozen --no-dev --extra web

# Published models (MIT) and the embedding model are baked in, so a cold start downloads nothing.
# The CC BY-NC risk-of-bias models are never published, so a hosted server uses the rules for those domains.
RUN mkdir -p models && uv run pubmed-appraiser download-models \
    && uv run python -c "from pubmed_appraiser.ml import embeddings; assert embeddings.available()"

ENV HOST=0.0.0.0 \
    HF_HUB_OFFLINE=1 \
    PORT=8080 \
    PUBMED_APPRAISER_PUBLIC=1 \
    PUBMED_APPRAISER_MODEL_DIR=/app/models \
    PUBMED_APPRAISER_CACHE_DIR=/tmp/pubmed-appraiser \
    PUBMED_APPRAISER_CACHE_MAX=3000 \
    PUBMED_APPRAISER_MAX_CITED=100

RUN useradd --create-home appraiser && chown -R appraiser /app/.hf
USER appraiser
EXPOSE 8080
CMD ["uv", "run", "--no-sync", "pubmed-appraiser", "serve"]
