"""
Data Ingestion — loads public customer support datasets, chunks, embeds,
and populates both ChromaDB and BM25 index.
"""
from __future__ import annotations
import csv
import json
import re
from pathlib import Path
from typing import Any
from loguru import logger
from rag.vector_store import get_vector_store
from rag.bm25_retriever import get_bm25_retriever

SAMPLE_DATA = [
    {"text": "Customer reported billing discrepancy of $45.99 on their monthly statement. Resolution: Identified duplicate charge from payment processor. Issued immediate refund and applied 10% courtesy discount on next billing cycle. Customer confirmed satisfaction.", "metadata": {"category": "billing", "channel": "email", "rating": 5}},
    {"text": "User unable to login after password reset. Error: 'Account locked due to multiple failed attempts'. Resolution: Verified identity via security questions, manually unlocked account, guided through password reset flow. Enabled 2FA for added security.", "metadata": {"category": "technical", "channel": "chat", "rating": 4}},
    {"text": "Customer requesting return of defective wireless headphones purchased 3 weeks ago. Left ear speaker producing static noise. Resolution: Approved return under 30-day warranty policy. Generated prepaid shipping label. Offered replacement or full refund — customer chose replacement with expedited shipping.", "metadata": {"category": "returns", "channel": "email", "rating": 5}},
    {"text": "Enterprise account admin needs to add 15 new user seats to their plan. Current plan: Business Pro with 50 seats. Resolution: Upgraded seat count to 65, prorated billing adjustment applied automatically. Sent updated invoice and admin guide for bulk user provisioning.", "metadata": {"category": "account", "channel": "chat", "rating": 4}},
    {"text": "International shipment stuck in customs for 12 days. Tracking shows 'Held for inspection'. Resolution: Contacted logistics partner, identified missing commercial invoice. Expedited customs clearance documentation. Package released within 48 hours. Offered free shipping on next order as goodwill.", "metadata": {"category": "shipping", "channel": "phone", "rating": 5}},
    {"text": "Customer asking about API rate limits for the Developer tier. Current limit: 100 req/min. Resolution: Provided detailed rate limit documentation link, explained burst vs sustained limits, recommended upgrading to Pro tier (1000 req/min) based on their usage patterns.", "metadata": {"category": "product_info", "channel": "email", "rating": 4}},
    {"text": "Customer wants to cancel annual subscription mid-cycle. 7 months remaining. Resolution: Explained pro-rata refund policy — $175.42 refund for remaining months. Processed cancellation with 30-day grace period. Offered quarterly plan as alternative. Customer proceeded with cancellation.", "metadata": {"category": "cancellation", "channel": "chat", "rating": 3}},
    {"text": "User's dashboard loading time exceeds 30 seconds. Using Chrome 120 on Windows 11. Resolution: Identified bloated localStorage cache (>50MB). Guided user to clear site data. Escalated to engineering — root cause was uncompressed analytics payload. Hotfix deployed in 24h.", "metadata": {"category": "technical", "channel": "chat", "rating": 4}},
    {"text": "Customer charged twice for same order #ORD-7829. Both charges of $89.99 posted to credit card. Resolution: Confirmed duplicate in payment system. Initiated refund for duplicate charge — 3-5 business days to process. Sent confirmation email with refund tracking ID.", "metadata": {"category": "billing", "channel": "phone", "rating": 4}},
    {"text": "Premium feature 'Advanced Analytics' not appearing in user's dashboard despite Team plan subscription. Resolution: Discovered feature flag not enabled for accounts created during migration window. Manually toggled flag via admin panel. Feature appeared immediately. Filed bug report for engineering.", "metadata": {"category": "technical", "channel": "email", "rating": 5}},
    {"text": "Customer received wrong colour variant — ordered Midnight Blue, received Space Grey. Order #ORD-9201. Resolution: Initiated replacement shipment with correct colour via express courier. Customer keeps incorrect item as courtesy. Updated warehouse picking system to flag colour variants.", "metadata": {"category": "returns", "channel": "chat", "rating": 5}},
    {"text": "New user confused about difference between Starter and Growth plans. Primarily needs team collaboration features. Resolution: Compared feature sets, identified Growth plan as best fit (unlimited projects, team workspaces, priority support). Offered 14-day free trial of Growth tier.", "metadata": {"category": "product_info", "channel": "chat", "rating": 5}},
    {"text": "Customer's automated backup failing every night at 2 AM with error code E-4012. Running v3.2.1 on Ubuntu 22.04. Resolution: Error traced to insufficient disk space on backup volume. Guided cleanup of old snapshots. Configured auto-pruning policy for backups older than 90 days. Backup verified successful next cycle.", "metadata": {"category": "technical", "channel": "email", "rating": 5}},
    {"text": "Package marked as delivered but customer hasn't received it. GPS shows delivery to wrong address (neighbour's unit). Resolution: Filed investigation with carrier. Confirmed mis-delivery via photo proof. Reshipped order via express with signature required. Carrier credited shipping cost.", "metadata": {"category": "shipping", "channel": "phone", "rating": 4}},
    {"text": "Customer expressing frustration about repeated issues with mobile app crashes on iOS 17. Third report in 2 weeks. Resolution: Escalated to mobile engineering as P1. Collected crash logs via TestFlight diagnostic tool. Identified memory leak in image caching module. Patch released in v4.2.3 hotfix within 72 hours.", "metadata": {"category": "technical", "channel": "chat", "rating": 3}},
    {"text": "Customer wants to transfer account ownership from personal email to corporate domain. Resolution: Verified identity on both accounts. Initiated ownership transfer workflow — migrated all data, projects, and billing. Old account deactivated after 14-day confirmation period. Sent transition guide to new corporate email.", "metadata": {"category": "account", "channel": "email", "rating": 5}},
    {"text": "Customer praising the recent UI redesign and speed improvements. Particularly loves the new dark mode and keyboard shortcuts. Resolution: Thanked customer warmly. Forwarded positive feedback to design and engineering teams. Invited customer to beta tester program for early access to new features.", "metadata": {"category": "feedback", "channel": "chat", "rating": 5}},
    {"text": "Bulk import of 5000 contacts failing with timeout error after processing ~2000 records. Resolution: Identified server-side timeout set too low for large imports. Increased timeout to 600s. Recommended chunked import (1000 records per batch) for reliability. Provided Python script for automated batch upload.", "metadata": {"category": "technical", "channel": "email", "rating": 4}},
    {"text": "Customer disputing late payment fee of $25 on invoice #INV-4421. Claims payment was submitted before due date. Resolution: Reviewed payment logs — payment received 2 hours after midnight deadline in customer's timezone (PST vs UTC discrepancy). Waived fee as one-time courtesy. Updated invoice system to display timezone-specific deadlines.", "metadata": {"category": "billing", "channel": "email", "rating": 4}},
    {"text": "Customer needs SSO/SAML integration for their Okta-based identity provider. Currently on Enterprise plan. Resolution: Provided SAML configuration guide. Scheduled 30-min onboarding call with solutions engineer. Shared test IdP config for staging environment. Integration verified and live within 48 hours.", "metadata": {"category": "technical", "channel": "email", "rating": 5}},
]


def chunk_text(text: str, chunk_size: int = 512, overlap: int = 51) -> list[str]:
    """Fixed-size chunking with overlap (measured in characters, approx ~tokens)."""
    words = text.split()
    if len(words) <= chunk_size:
        return [text]
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunks.append(" ".join(words[start:end]))
        start = end - overlap
    return chunks


def load_csv_data(filepath: str) -> list[dict[str, Any]]:
    """Load support data from CSV file."""
    docs = []
    path = Path(filepath)
    if not path.exists():
        logger.warning(f"[Ingest] CSV not found: {filepath}")
        return docs
    with open(path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            text = row.get("text", row.get("resolution", row.get("content", "")))
            if text:
                metadata = {k: v for k, v in row.items() if k != "text" and v}
                docs.append({"text": text, "metadata": metadata})
    logger.info(f"[Ingest] Loaded {len(docs)} documents from CSV")
    return docs


def ingest_documents(documents: list[dict[str, Any]] | None = None, use_sample: bool = True) -> int:
    """Chunk, embed, and index documents into both vector store and BM25."""
    if documents is None:
        documents = SAMPLE_DATA if use_sample else []

    if not documents:
        logger.warning("[Ingest] No documents to ingest")
        return 0

    # Chunk documents
    chunked = []
    for doc in documents:
        chunks = chunk_text(doc["text"])
        for i, chunk in enumerate(chunks):
            chunked.append({
                "text": chunk,
                "metadata": {**doc.get("metadata", {}), "chunk_index": i},
            })

    logger.info(f"[Ingest] {len(documents)} docs → {len(chunked)} chunks")

    # Index in vector store
    vs = get_vector_store()
    vs.add_documents(chunked)

    # Index in BM25
    import hashlib
    bm25_docs = []
    for doc in chunked:
        doc_id = hashlib.md5(doc["text"][:200].encode()).hexdigest()[:12]
        bm25_docs.append({"doc_id": doc_id, "text": doc["text"], "metadata": doc.get("metadata", {})})
    bm25 = get_bm25_retriever()
    bm25.index(bm25_docs)

    logger.info(f"[Ingest] ✓ Indexed {len(chunked)} chunks in VectorStore + BM25")
    return len(chunked)


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        docs = load_csv_data(sys.argv[1])
        count = ingest_documents(docs, use_sample=False)
    else:
        count = ingest_documents(use_sample=True)
    print(f"Ingested {count} chunks")
