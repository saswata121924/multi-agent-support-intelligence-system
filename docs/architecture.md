# MASIS Architecture Deep-Dive

## Design Philosophy

MASIS is built on three core principles:

1. **Every decision is inspectable** — No black-box agent steps. Every transition carries typed state.
2. **Evaluation is a first-class concern** — Every response is scored before delivery.
3. **Fail gracefully, recover automatically** — Each agent has fallback behaviour and the pipeline handles partial failures.

## State Flow

The pipeline passes a single `PipelineState` Pydantic object between agents:

```python
class PipelineState(BaseModel):
    ticket: SupportTicket        # Immutable input
    triage: TriageResult | None  # Set by Triage Agent
    retrieval: RetrievalResult | None  # Set by Retrieval Agent
    draft: DraftResult | None    # Set by Drafter Agent
    evaluation: EvalResult | None  # Set by Eval Agent
    latency_ms: dict[str, float]  # Per-agent timing
    error: str | None            # First error encountered
```

## Agent Contracts

Each agent follows a strict contract:
- **Input**: `PipelineState` (reads only what it needs)
- **Output**: `PipelineState` (mutates only its own field)
- **Error**: Sets `state.error` and provides a safe fallback
- **Logging**: Structured log with timing, token count, and result summary

## Hybrid RAG Strategy

```
Query ──┬──▶ ChromaDB (Dense, cosine, top-20)
        │
        └──▶ BM25 (Sparse, keyword, top-20)
                │
                ▼
        Reciprocal Rank Fusion (k=60)
                │
                ▼
        Cross-Encoder Reranking (ms-marco-MiniLM)
                │
                ▼
            Top-5 Documents
```

Why hybrid? Dense retrieval captures semantic similarity but misses exact keyword matches.
BM25 catches those keywords but misses paraphrases. RRF merges both without needing
score calibration. The cross-encoder makes the final precision call.

## Evaluation Pipeline

Every response is scored on 5 dimensions using LLM-as-judge:

| Metric | Weight | What it measures |
|--------|--------|------------------|
| Faithfulness | 0.30 | Are claims grounded in context? |
| Answer Relevancy | 0.25 | Does it address the question? |
| Context Recall | 0.20 | Is the answer supported by context? |
| Context Precision | 0.15 | Was the retrieved context useful? |
| Resolution Actionability | 0.10 | Can the customer act immediately? |

**Composite threshold**: 0.70 — below this, the response is blocked.

## Error Handling

- **Triage failure**: Defaults to `OTHER/MEDIUM` with confidence=0
- **Retrieval failure**: Empty document set; drafter flags hallucination
- **Drafter failure**: Error message returned; eval sees confidence=0
- **Eval failure**: Defaults to `passed=False`
- **LLM timeout**: LiteLLM retries with fallback model
