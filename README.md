# ShieldBase Insurance Quotation Assistant

LangGraph hybrid chatbot built for the ShieldBase insurance take-home assessment. It supports:

- conversational product Q&A using RAG over a local knowledge base
- transactional quote flows for auto, home, and life insurance
- mid-quote conversational detours without losing quote progress

## Current Scope

This repository is aimed at the assessment PDF first. The core graph, RAG flow, and quotation flow are implemented. A lightweight FastAPI demo app and browser page are included so the project can be run and shown live.

The stricter internal specs in `CLAUDE.md` and `AGENTS.md` are not fully complete yet, especially around the larger API surface and extra test modules.

## Project Layout

```text
backend/
  config.py              Settings from `.env`
  main.py                Minimal FastAPI demo app
  graph/                 LangGraph state, nodes, and routing
  rag/                   KB ingestion and retrieval
  quote/                 Quote schemas and pricing formulas
data/knowledge_base/     Fictional ShieldBase insurance documents
frontend/index.html      Lightweight browser demo
tests/                   Pytest suite for graph, RAG, and quote flow
```

## Local Setup

This project targets Python 3.11+.

1. Create a virtual environment:

```bash
python3 -m venv .venv
```

2. Activate it:

```bash
source .venv/bin/activate
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Create your local environment file:

```bash
cp .env.example .env
```

5. Update `.env` with real values:

- `OPENROUTER_API_KEY`: your OpenRouter API key
- `OPENROUTER_BASE_URL`: usually `https://openrouter.ai/api/v1`
- `LLM_MODEL`: chat model for routing and answer generation
- `EMBEDDING_MODEL`: embedding model for KB ingestion and retrieval
- `VECTOR_STORE_PATH`: local ChromaDB directory, default `./data/vectorstore`
- `APP_HOST` and `APP_PORT`: optional local server settings

Example:

```env
OPENROUTER_API_KEY=sk-or-v1-your-real-key
OPENROUTER_BASE_URL=https://openrouter.ai/api/v1
LLM_MODEL=anthropic/claude-3.5-haiku
EMBEDDING_MODEL=openai/text-embedding-3-small
VECTOR_STORE_PATH=./data/vectorstore
APP_HOST=0.0.0.0
APP_PORT=8000
```

6. Ingest the local knowledge base into the vector store:

```bash
python -m backend.rag.ingest --reset
```

You need to do this at least once before testing the RAG flow locally.

## Run Locally

Start the FastAPI app:

```bash
python -m backend.main
```

Then open the browser demo at:

```text
http://127.0.0.1:8000/
```

If you changed `APP_HOST` or `APP_PORT`, use that address instead.

The local demo page talks to the backend chat endpoint and shows the assistant reply, current mode, and quote step after each turn.

## Useful Demo Scenarios

Try these in order during a walkthrough:

1. `What types of insurance do you offer?`
2. `I want an auto quote`
3. `2020 Toyota Corolla`
4. `driver age 22 clean comprehensive`
5. `What does comprehensive auto cover?`
6. `accept`

The important assessment behavior is step 5: the assistant should answer the coverage question and remind you that your quote progress is still saved.

## Run Tests

Use the virtualenv pytest binary:

```bash
.venv/bin/pytest -q
```

If you want to run only the core assessment tests first:

```bash
.venv/bin/pytest tests/test_ingest.py tests/test_router.py tests/test_rag_node.py tests/test_quote_flow.py tests/test_validate.py tests/test_graph_skeleton.py -q
```

## Notes

- The demo app is intentionally small. It is there to make the assessment solution runnable and easy to present.
- The browser page is a simple assessment aid, not a polished product frontend.
- Some repo docs still describe stricter requirements than what is currently implemented. Those should be reconciled after the PDF-first gaps are closed.
