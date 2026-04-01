# ⚡ MASIS — Multi-Agent Support Intelligence System

> An open-source, production-grade agentic AI platform that transforms raw customer support data into structured, actionable intelligence using a coordinated network of 4 specialised AI agents.

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111+-green.svg)](https://fastapi.tiangolo.com)
[![LangGraph](https://img.shields.io/badge/LangGraph-0.2+-purple.svg)](https://github.com/langchain-ai/langgraph)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## 🎯 What is MASIS?

Unlike single-prompt LLM applications, MASIS routes each incoming support interaction through a pipeline of **four purpose-built agents**, each with a distinct responsibility and its own evaluation criteria. Every agent decision is logged, scored, and explainable.

```
┌─────────────┐    ┌─────────────┐    ┌─────────────┐    ┌─────────────┐
│   TRIAGE    │───▶│  RETRIEVAL  │───▶│   DRAFTER   │───▶│    EVAL     │
│   Agent     │    │   Agent     │    │   Agent     │    │   Agent     │
├─────────────┤    ├─────────────┤    ├─────────────┤    ├─────────────┤
│ • Category  │    │ • Hybrid    │    │ • Grounded  │    │ • RAGAS     │
│ • Urgency   │    │   search    │    │   response  │    │   metrics   │
│ • Sentiment │    │ • BM25+Dense│    │ • Citations │    │ • Pass/Fail │
│ • Confidence│    │ • Reranking │    │ • Halluc.   │    │ • Trace log │
│             │    │   (RRF+CE)  │    │   detection │    │             │
└─────────────┘    └─────────────┘    └─────────────┘    └─────────────┘
```

## 📊 Benchmark Results

| Metric | Target | Achieved |
|--------|--------|----------|
| Triage Accuracy | >85% | Pending live eval |
| RAG Faithfulness (RAGAS) | >0.80 | Pending live eval |
| Answer Relevancy (RAGAS) | >0.75 | Pending live eval |
| P95 End-to-End Latency | <8s | Pending live eval |
| Eval Coverage | 100% | ✅ 100% |

> Run `make eval` to generate your own benchmark report at `benchmarks/benchmark_report.html`

---

## 🏗️ Architecture

```
                    ┌──────────────────────────────────────────────┐
                    │              MASIS Architecture               │
                    └──────────────────────────────────────────────┘

  ┌─────────┐     ┌────────────────────────────────────────────┐
  │ REST API │────▶│           LangGraph State Machine          │
  │ (FastAPI)│     │                                            │
  ├─────────┤     │  ┌────────┐  ┌──────────┐  ┌──────────┐   │
  │ CSV Batch│────▶│  │ Triage │─▶│Retrieval │─▶│ Drafter  │   │
  │ Upload   │     │  └────────┘  └──────────┘  └──────────┘   │
  ├─────────┤     │       │            │             │          │
  │ SSE      │◀───│       ▼            ▼             ▼          │
  │ Streaming│     │  ┌────────────────────────────────────┐    │
  └─────────┘     │  │         Evaluation Agent            │    │
                    │  │  RAGAS + LLM-as-Judge Scoring      │    │
                    │  └────────────────────────────────────┘    │
                    └───────────────┬───────────────────────────┘
                                    │
            ┌───────────────────────┼───────────────────────┐
            ▼                       ▼                       ▼
     ┌─────────────┐      ┌──────────────┐      ┌──────────────┐
     │  ChromaDB   │      │   LiteLLM    │      │  Streamlit   │
     │ + BM25 Index│      │   Gateway    │      │  Dashboard   │
     │ (Hybrid RAG)│      │ (Claude/GPT) │      │ (Live Trace) │
     └─────────────┘      └──────────────┘      └──────────────┘
```

## 🛠️ Tech Stack

| Layer | Technology | Rationale |
|-------|-----------|-----------|
| Agent Orchestration | **LangGraph** | Typed state, conditional routing, retry logic |
| LLM Gateway | **LiteLLM** + Claude/Gemini | Model-agnostic, cost tracking, fallback |
| Vector Store | **ChromaDB** | Easy local dev, cloud-ready |
| Sparse Retrieval | **BM25** (rank-bm25) | Keyword matching for hybrid search |
| Reranking | **Cross-Encoder** (ms-marco-MiniLM) | Precision improvement on retrieved docs |
| Evaluation | **RAGAS** + LLM-as-Judge | Industry-standard RAG evals |
| Structured Output | **Pydantic** | Typed JSON from LLMs |
| Backend API | **FastAPI** + SSE | Async streaming support |

---

## 🚀 Quick Start

### Prerequisites
- Python 3.11+
- A Gemini API key

### 1. Clone & Install
```bash
git clone https://github.com/yourusername/masis.git
cd masis
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### 2. Configure Environment
```bash
cp .env.example .env
```

### 3. Run the API Server
```bash
make run-api
```

### 4. Launch the Dashboard
```bash
make run-dashboard
# Open http://localhost:8501
```

### 5. Process Your First Ticket
```bash
curl -X POST http://localhost:8000/tickets/process \
  -H "Content-Type: application/json" \
  -d '{"text": "I was charged $99 twice on my last invoice. Please fix this."}'
```



---

## 📡 API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/tickets/process` | Process single ticket (full pipeline) |
| `POST` | `/tickets/process/stream` | SSE streaming (watch agents live) |
| `POST` | `/tickets/batch` | CSV batch processing |
| `GET` | `/tickets/{id}/trace` | Full agent trace + eval scorecard |
| `GET` | `/evals/summary` | Aggregate evaluation metrics |
| `GET` | `/health` | Health check |

---

## 🧪 Testing & Evaluation

```bash
make test          # Run all tests
make test-cov      # With coverage report
make eval          # Offline eval → benchmarks/benchmark_report.html
```

---

## 📂 Project Structure

```
masis/
├── agents/                 # Agent implementations
│   ├── triage_agent.py     # Category/urgency/sentiment classification
│   ├── retrieval_agent.py  # Hybrid RAG retrieval
│   ├── drafter_agent.py    # Grounded response generation
│   ├── eval_agent.py       # RAGAS + LLM-as-judge scoring
│   └── graph.py            # LangGraph orchestration pipeline
├── api/
│   └── main.py             # FastAPI REST + SSE endpoints
├── config/
│   └── settings.py         # Centralised Pydantic settings
├── dashboard/
│   └── app.py              # Streamlit real-time dashboard
├── data/
│   └── ingest.py           # Document ingestion + chunking
├── eval/
│   └── run_evals.py        # Offline evaluation harness
├── models/
│   └── schemas.py          # Pydantic domain models
├── rag/
│   ├── vector_store.py     # ChromaDB wrapper
│   ├── bm25_retriever.py   # BM25 sparse retrieval
│   └── hybrid_retriever.py # RRF fusion + cross-encoder rerank
├── services/
│   └── llm_gateway.py      # LiteLLM model-agnostic gateway
├── tests/                  # Pytest test suite
├── benchmarks/             # Generated eval reports
├── Makefile
└── pyproject.toml
```
