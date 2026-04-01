"""Quick-start script to run MASIS locally."""
import asyncio
import sys
from loguru import logger

async def demo():
    """Run a demo ticket through the pipeline."""
    from data.ingest import ingest_documents
    from models.schemas import SupportTicket
    from agents.graph import run_pipeline

    # Ingest sample data
    logger.info("Ingesting sample knowledge base...")
    count = ingest_documents(use_sample=True)
    logger.info(f"Indexed {count} document chunks")

    # Process a demo ticket
    ticket = SupportTicket(text="I was charged $99 twice on my last invoice. This is unacceptable. Please fix immediately.")
    logger.info(f"\n{'='*60}")
    logger.info(f"Processing: {ticket.text}")
    logger.info(f"{'='*60}\n")

    result = await run_pipeline(ticket)

    # Display results
    print(f"\n{'='*60}")
    print(f"TICKET: {ticket.id}")
    print(f"{'='*60}")
    if result.triage:
        print(f"\n🏷️  TRIAGE:")
        print(f"   Category:  {result.triage.category.value}")
        print(f"   Urgency:   {result.triage.urgency.value}")
        print(f"   Sentiment: {result.triage.sentiment_score:+.2f}")
        print(f"   Confidence: {result.triage.confidence:.2f}")
    if result.retrieval:
        print(f"\n📚 RETRIEVAL: {len(result.retrieval.documents)} docs retrieved")
        for d in result.retrieval.documents[:3]:
            print(f"   [{d.doc_id}] score={d.score:.3f}: {d.text[:80]}...")
    if result.draft:
        print(f"\n💬 RESPONSE:")
        print(f"   {result.draft.response_text[:300]}")
        print(f"   Citations: {result.draft.citations}")
        print(f"   Hallucination: {result.draft.hallucination_flag}")
    if result.evaluation:
        s = result.evaluation.scores
        status = "✅ PASSED" if result.evaluation.passed else "❌ FAILED"
        print(f"\n📊 EVALUATION: {status}")
        print(f"   Faithfulness:     {s.faithfulness:.3f}")
        print(f"   Answer Relevancy: {s.answer_relevancy:.3f}")
        print(f"   Context Recall:   {s.context_recall:.3f}")
        print(f"   Context Precision:{s.context_precision:.3f}")
        print(f"   Actionability:    {s.resolution_actionability:.3f}")
        print(f"   ─────────────────────────")
        print(f"   Composite:        {s.composite:.3f} (threshold: 0.70)")
    print(f"\n⏱️  LATENCY: {result.latency_ms}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "server":
        import uvicorn
        from config.settings import get_settings
        settings = get_settings()
        uvicorn.run("api.main:app", host=settings.api_host, port=settings.api_port, reload=True)
    else:
        asyncio.run(demo())
