# CogniSynth

CogniSynth processes machine learning research papers (PDF) into a Neo4j knowledge graph, a structured grounded summary, extracted figures and results tables, interactive Q&A with citations, and exportable PowerPoint presentations.

## Features

- **PDF Ingestion & Parsing**: Extracts structured text, tables, formulas, and figures from research PDFs.
- **Knowledge Graph**: Builds an entity-relation graph in Neo4j with interactive 3D exploration and triple export.
- **Grounded Summary**: Produces an 11-field structured summary linked back to cited source passages.
- **Results Explorer**: Displays extracted benchmark tables and supports side-by-side comparisons.
- **Paper Q&A**: Chat interface backed by hybrid graph and vector retrieval with source citations.
- **Presentation Generator**: Builds multi-profile PowerPoint (`.pptx`) slide decks (`short`, `standard`, `detailed`) with outline preview and download.

## Prerequisites

- **Python 3.11** (managed via [`uv`](https://docs.astral.sh/uv/))
- **Node.js 20+**
- **Neo4j 5** (local instance or via Docker Compose)
- An API key for **Gemini** (`GEMINI_API_KEY`) and/or **Groq** (`GROQ_API_KEY`)
- *(Optional)* LibreOffice + Poppler (`libreoffice`, `pdftoppm`) if you want rendered slide previews inside the Presentations page.

## Quick Start

### 1. Configure Environment

```bash
cp .env.example .env
# Edit .env and set NEO4J_PASSWORD plus GEMINI_API_KEY and/or GROQ_API_KEY
```

### 2. Install Dependencies

```bash
# Python pipeline dependencies
uv sync

# Backend server dependencies
npm ci

# Frontend dependencies
cd frontend-v2 && npm ci
```

### 3. Run Services

Start Neo4j (e.g. via Docker Compose or a local Neo4j 5 instance), then start the backend and frontend:

```bash
# Backend API (port 5000)
node server.js

# Frontend web UI (port 3000)
cd frontend-v2 && npm run dev
```

Or run Neo4j + the backend together with Docker Compose:

```bash
docker compose up --build
```

Then open [http://localhost:3000](http://localhost:3000).

## CLI Usage

Individual stages can also be run directly from the command line:

```bash
.venv/bin/python richy_v2.py path/to/paper.pdf
.venv/bin/python kg_v2.py path/to/paper.pdf
.venv/bin/python summarize_v2.py
.venv/bin/python qa_engine_v2.py "What datasets were used?" --json
.venv/bin/python results_table.py --format md
.venv/bin/python export_pptx.py
```

## Tests

```bash
make test           # Offline Python unit tests
make test-server    # Express server tests
make test-frontend  # Frontend TypeScript check & Vitest suite
```
