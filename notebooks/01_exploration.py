"""
MASIS — Data Exploration Notebook (script format, run with `python -i`)
Explore the knowledge base, test retrieval, and visualise embeddings.
"""
# %% Setup
import sys
sys.path.insert(0, "..")

from data.ingest import SAMPLE_DATA, chunk_text, ingest_documents
from rag.vector_store import get_vector_store
from rag.bm25_retriever import get_bm25_retriever
from rag.hybrid_retriever import get_hybrid_retriever, reciprocal_rank_fusion

# %% Ingest sample data
print("=" * 60)
print("MASIS Knowledge Base Exploration")
print("=" * 60)

count = ingest_documents(use_sample=True)
print(f"\nIngested {count} chunks into vector store + BM25 index")

# %% Test chunking
print("\n--- Chunking Example ---")
long_text = " ".join(["word"] * 600)
chunks = chunk_text(long_text, chunk_size=512, overlap=51)
print(f"Input: {len(long_text.split())} words → {len(chunks)} chunks")
for i, c in enumerate(chunks):
    print(f"  Chunk {i}: {len(c.split())} words")

# %% Test dense retrieval
print("\n--- Dense Retrieval (ChromaDB) ---")
vs = get_vector_store()
print(f"Documents in store: {vs.count()}")
results = vs.query("billing payment issue", n_results=3)
for r in results:
    print(f"  [{r['doc_id']}] score={r['score']:.3f}: {r['text'][:80]}...")

# %% Test sparse retrieval
print("\n--- Sparse Retrieval (BM25) ---")
bm25 = get_bm25_retriever()
results = bm25.query("billing payment issue", n_results=3)
for r in results:
    print(f"  [{r['doc_id']}] score={r['score']:.3f}: {r['text'][:80]}...")

# %% Test hybrid retrieval
print("\n--- Hybrid Retrieval (RRF + Rerank) ---")
hybrid = get_hybrid_retriever()
results = hybrid.retrieve("customer charged twice for same order", top_k=3)
for r in results:
    print(f"  [{r['doc_id']}] score={r.get('ce_score', r['score']):.3f}: {r['text'][:80]}...")

# %% Category distribution
print("\n--- Sample Data Categories ---")
cats = {}
for d in SAMPLE_DATA:
    cat = d["metadata"].get("category", "unknown")
    cats[cat] = cats.get(cat, 0) + 1
for cat, count in sorted(cats.items(), key=lambda x: -x[1]):
    print(f"  {cat}: {count}")

print("\n✓ Exploration complete")
