# syntax=docker/dockerfile:1.7
#
# CogniSynth backend image: server.js (Express, port 5000) + the v2 Python pipeline it
# spawns (richy_v2 → kg_v2 → summarize_v2, qa_engine_v2 --serve).
#
#   docker build -t cognisynth .
#   docker run -p 5000:5000 --env-file .env -v hf-cache:/home/app/.cache/huggingface cognisynth
#
# Nothing secret or heavy is baked in: .dockerignore whitelists the files below, API keys
# come from the environment at run time, and model weights (bge-m3, bge-reranker-v2-m3,
# Docling's layout/TableFormer models, GLiNER) live in a mounted Hugging Face cache.
# The image runs PIPELINE_VERSION=v2 only; the v1 scripts are not copied.

ARG PYTHON_VERSION=3.11
ARG NODE_VERSION=22
ARG UV_VERSION=0.9

# ── Stage 1: Python dependencies from uv.lock (CPU-only torch) ──────────────
FROM ghcr.io/astral-sh/uv:${UV_VERSION} AS uv
FROM python:${PYTHON_VERSION}-slim-bookworm AS python-deps
COPY --from=uv /uv /bin/uv
# Generous timeout: ~200 wheels download in parallel and one slow file used to fail the build.
ENV UV_COMPILE_BYTECODE=1 \
    UV_HTTP_TIMEOUT=300 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/app/.venv
WORKDIR /app
# Dependencies only (no project install): this layer is rebuilt only when the lockfile changes.
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --frozen --no-dev --no-install-project

# ── Stage 2: server.js dependencies ─────────────────────────────────────────
FROM node:${NODE_VERSION}-bookworm-slim AS node-deps
WORKDIR /app
COPY package.json package-lock.json ./
RUN npm ci --omit=dev --no-audit --no-fund

# ── Stage 3: runtime ────────────────────────────────────────────────────────
FROM python:${PYTHON_VERSION}-slim-bookworm AS runtime
# libgl1 + libglib2.0-0: OpenCV (pulled in by Docling) needs them to import.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 tesseract-ocr \
    && rm -rf /var/lib/apt/lists/*
# Node from the official image (same Debian release), so server.js and Python share one image.
COPY --from=node-deps /usr/local/bin/node /usr/local/bin/node

RUN groupadd --system --gid 10001 app \
    && useradd --system --uid 10001 --gid app --home-dir /home/app --create-home --shell /usr/sbin/nologin app
WORKDIR /app

# server.js runs <app>/.venv/bin/python, so the venv keeps its /app/.venv path.
COPY --from=python-deps --chown=app:app /app/.venv /app/.venv
COPY --from=node-deps --chown=app:app /app/node_modules /app/node_modules
COPY --chown=app:app package.json package-lock.json uv.lock server.js paper_run.js saved_runs.js chat_activation.js saved_retrieval.py presentation_api.js presentation_evidence.py settings.py llm_client.py doc_utils.py \
     parse_cache.py model_cache.py richy_v2.py kg_v2.py summarize_v2.py summary_policy.py summary_expansion.py paper_kind.py fact_plan.py fact_inventory.py comparison_facts.py evidence_conflicts.py qa_engine_v2.py qa_routes.py progress.py \
     results_core.py results_lookup.py results_settings.py results_table.py export_pptx.py ./
COPY --chown=app:app presentation_plan.py presentation_render.py presentation_numeric.py presentation_service.py presentation_validate.py ./
COPY --chown=app:app chat_conversation.js results_api.js qa_config.py qa_conversation.py qa_repair.py \
     results_compare.py results_compat.py \
     presentation_context.py presentation_copy.py presentation_preview.py presentation_selection.py ./
COPY --chown=app:app scripts/__init__.py scripts/presentation_qa.py ./scripts/

# The pipeline writes its outputs next to server.js (enriched_output.md, paper_summary.md,
# scratch/, uploads/, extracted_assets/); the app user owns them.
RUN mkdir -p uploads scratch extracted_assets/pictures models /home/app/.cache/huggingface \
    && chown app:app /app \
    && chown -R app:app uploads scratch extracted_assets models /home/app/.cache

ENV PATH="/app/.venv/bin:${PATH}" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    NODE_ENV=production \
    PORT=5000 \
    PIPELINE_VERSION=v2 \
    HF_HOME=/home/app/.cache/huggingface

USER app
EXPOSE 5000

# Liveness: GET /api/health must answer 200 (server.js; does not touch Neo4j or the models).
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD ["node", "-e", "fetch('http://127.0.0.1:'+(process.env.PORT||5000)+'/api/health').then(r=>process.exit(r.ok?0:1)).catch(()=>process.exit(1))"]

CMD ["node", "server.js"]
