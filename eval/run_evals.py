"""
Offline Evaluation Harness — tests the full pipeline against a golden dataset.
Produces CSV + HTML benchmark report with charts.
"""
from __future__ import annotations
import asyncio
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any
from loguru import logger

from models.schemas import SupportTicket, TicketChannel
from agents.graph import run_pipeline


GOLDEN_DATASET = [
    {"text": "I was charged $99 twice on my last invoice. Please fix this immediately.", "expected_category": "billing", "expected_urgency": "high"},
    {"text": "My dashboard won't load. Just shows a white screen. I'm on Chrome.", "expected_category": "technical", "expected_urgency": "high"},
    {"text": "I'd like to return the headphones I bought last week. They're defective.", "expected_category": "returns", "expected_urgency": "medium"},
    {"text": "Can you explain the difference between your Pro and Enterprise plans?", "expected_category": "product_info", "expected_urgency": "low"},
    {"text": "My package was supposed to arrive 5 days ago. Tracking hasn't updated.", "expected_category": "shipping", "expected_urgency": "high"},
    {"text": "I need to cancel my subscription before the renewal date tomorrow.", "expected_category": "cancellation", "expected_urgency": "critical"},
    {"text": "I can't log in to my account. Keep getting 'invalid credentials' error.", "expected_category": "technical", "expected_urgency": "high"},
    {"text": "Your new mobile app is amazing! Love the dark mode feature.", "expected_category": "feedback", "expected_urgency": "low"},
    {"text": "The API is returning 500 errors for all POST requests to /users endpoint.", "expected_category": "technical", "expected_urgency": "critical"},
    {"text": "I need to update the billing address on my account to my new office.", "expected_category": "account", "expected_urgency": "low"},
]


async def run_eval_harness(output_dir: str = "benchmarks") -> dict[str, Any]:
    """Run full pipeline on golden dataset and collect metrics."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    logger.info(f"[Eval Harness] Running {len(GOLDEN_DATASET)} test tickets")

    results = []
    triage_correct = 0
    total_scores = {"faithfulness": [], "answer_relevancy": [], "context_recall": [],
                    "context_precision": [], "resolution_actionability": [], "composite": []}
    latencies = []

    for i, test in enumerate(GOLDEN_DATASET):
        ticket = SupportTicket(id=f"eval-{i:03d}", text=test["text"], channel=TicketChannel.API)
        try:
            pipeline = await run_pipeline(ticket)
            # Check triage accuracy
            cat_match = pipeline.triage and pipeline.triage.category.value == test["expected_category"]
            urg_match = pipeline.triage and pipeline.triage.urgency.value == test["expected_urgency"]
            if cat_match:
                triage_correct += 1

            scores = pipeline.evaluation.scores if pipeline.evaluation else None
            entry = {
                "ticket_id": ticket.id,
                "text": test["text"][:100],
                "expected_category": test["expected_category"],
                "predicted_category": pipeline.triage.category.value if pipeline.triage else "?",
                "category_correct": cat_match,
                "expected_urgency": test["expected_urgency"],
                "predicted_urgency": pipeline.triage.urgency.value if pipeline.triage else "?",
                "urgency_correct": urg_match,
                "faithfulness": scores.faithfulness if scores else 0,
                "answer_relevancy": scores.answer_relevancy if scores else 0,
                "context_recall": scores.context_recall if scores else 0,
                "context_precision": scores.context_precision if scores else 0,
                "resolution_actionability": scores.resolution_actionability if scores else 0,
                "composite": scores.composite if scores else 0,
                "passed": pipeline.passed_eval,
                "total_latency_ms": pipeline.latency_ms.get("total", 0),
            }
            results.append(entry)

            if scores:
                for k in total_scores:
                    if k == "composite":
                        total_scores[k].append(scores.composite)
                    else:
                        total_scores[k].append(getattr(scores, k, 0))
            latencies.append(entry["total_latency_ms"])
            logger.info(f"[Eval] {ticket.id}: cat={'✓' if cat_match else '✗'} "
                        f"composite={entry['composite']:.3f} {entry['total_latency_ms']:.0f}ms")

        except Exception as e:
            logger.error(f"[Eval] Failed on ticket eval-{i:03d}: {e}")
            results.append({"ticket_id": f"eval-{i:03d}", "error": str(e)})

    # Compute summary
    n = len(GOLDEN_DATASET)
    summary = {
        "timestamp": datetime.utcnow().isoformat(),
        "total_tickets": n,
        "triage_accuracy": triage_correct / n if n > 0 else 0,
        "avg_scores": {k: (sum(v)/len(v) if v else 0) for k, v in total_scores.items()},
        "pass_rate": sum(1 for r in results if r.get("passed")) / n if n > 0 else 0,
        "avg_latency_ms": sum(latencies) / len(latencies) if latencies else 0,
        "p95_latency_ms": sorted(latencies)[int(len(latencies)*0.95)] if latencies else 0,
    }

    # Write CSV
    import csv
    csv_path = out / "eval_results.csv"
    if results:
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=results[0].keys())
            writer.writeheader()
            writer.writerows(results)

    # Write JSON summary
    json_path = out / "eval_summary.json"
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)

    # Write HTML report
    html_path = out / "benchmark_report.html"
    _write_html_report(html_path, summary, results)

    logger.info(f"[Eval Harness] ═══ COMPLETE ═══")
    logger.info(f"  Triage Accuracy: {summary['triage_accuracy']:.1%}")
    logger.info(f"  Avg Composite:   {summary['avg_scores'].get('composite', 0):.3f}")
    logger.info(f"  Pass Rate:       {summary['pass_rate']:.1%}")
    logger.info(f"  P95 Latency:     {summary['p95_latency_ms']:.0f}ms")
    logger.info(f"  Reports: {csv_path}, {json_path}, {html_path}")

    return summary


def _write_html_report(path: Path, summary: dict, results: list):
    scores = summary.get("avg_scores", {})
    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>MASIS Benchmark Report</title>
<style>
  * {{ margin:0; padding:0; box-sizing:border-box; }}
  body {{ font-family:'IBM Plex Mono',monospace; background:#0a0a0a; color:#e0e0e0; padding:2rem; }}
  h1 {{ color:#00ff88; font-size:1.8rem; margin-bottom:0.5rem; }}
  h2 {{ color:#00ccff; font-size:1.2rem; margin:1.5rem 0 0.5rem; }}
  .subtitle {{ color:#888; margin-bottom:2rem; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(180px,1fr)); gap:1rem; margin:1rem 0; }}
  .card {{ background:#1a1a2e; border:1px solid #333; border-radius:8px; padding:1.2rem; text-align:center; }}
  .card .value {{ font-size:2rem; font-weight:bold; color:#00ff88; }}
  .card .label {{ font-size:0.8rem; color:#888; margin-top:0.3rem; }}
  table {{ width:100%; border-collapse:collapse; margin:1rem 0; font-size:0.85rem; }}
  th {{ background:#1a1a2e; color:#00ccff; padding:0.6rem; text-align:left; border-bottom:2px solid #333; }}
  td {{ padding:0.5rem 0.6rem; border-bottom:1px solid #222; }}
  .pass {{ color:#00ff88; }} .fail {{ color:#ff4466; }}
  .bar {{ height:8px; background:#333; border-radius:4px; overflow:hidden; }}
  .bar-fill {{ height:100%; background:linear-gradient(90deg,#00ff88,#00ccff); border-radius:4px; }}
</style></head><body>
<h1>⚡ MASIS Benchmark Report</h1>
<p class="subtitle">Generated {summary.get('timestamp', 'N/A')} · {summary.get('total_tickets', 0)} test tickets</p>

<div class="grid">
  <div class="card"><div class="value">{summary.get('triage_accuracy',0):.0%}</div><div class="label">Triage Accuracy</div></div>
  <div class="card"><div class="value">{scores.get('composite',0):.3f}</div><div class="label">Avg Composite</div></div>
  <div class="card"><div class="value">{summary.get('pass_rate',0):.0%}</div><div class="label">Pass Rate</div></div>
  <div class="card"><div class="value">{summary.get('p95_latency_ms',0):.0f}ms</div><div class="label">P95 Latency</div></div>
</div>

<h2>RAGAS Score Breakdown</h2>
<div class="grid">
  <div class="card"><div class="value">{scores.get('faithfulness',0):.3f}</div><div class="label">Faithfulness</div>
    <div class="bar"><div class="bar-fill" style="width:{scores.get('faithfulness',0)*100}%"></div></div></div>
  <div class="card"><div class="value">{scores.get('answer_relevancy',0):.3f}</div><div class="label">Answer Relevancy</div>
    <div class="bar"><div class="bar-fill" style="width:{scores.get('answer_relevancy',0)*100}%"></div></div></div>
  <div class="card"><div class="value">{scores.get('context_recall',0):.3f}</div><div class="label">Context Recall</div>
    <div class="bar"><div class="bar-fill" style="width:{scores.get('context_recall',0)*100}%"></div></div></div>
  <div class="card"><div class="value">{scores.get('context_precision',0):.3f}</div><div class="label">Context Precision</div>
    <div class="bar"><div class="bar-fill" style="width:{scores.get('context_precision',0)*100}%"></div></div></div>
  <div class="card"><div class="value">{scores.get('resolution_actionability',0):.3f}</div><div class="label">Actionability</div>
    <div class="bar"><div class="bar-fill" style="width:{scores.get('resolution_actionability',0)*100}%"></div></div></div>
</div>

<h2>Per-Ticket Results</h2>
<table><thead><tr><th>ID</th><th>Category</th><th>Cat ✓</th><th>Urgency</th><th>Composite</th><th>Pass</th><th>Latency</th></tr></thead><tbody>
"""
    for r in results:
        if "error" in r:
            html += f"<tr><td>{r['ticket_id']}</td><td colspan=6 class='fail'>Error: {r['error'][:60]}</td></tr>\n"
        else:
            html += (f"<tr><td>{r['ticket_id']}</td>"
                f"<td>{r.get('predicted_category','?')}</td>"
                f"<td class='{'pass' if r.get('category_correct') else 'fail'}'>{'✓' if r.get('category_correct') else '✗'}</td>"
                f"<td>{r.get('predicted_urgency','?')}</td>"
                f"<td>{r.get('composite',0):.3f}</td>"
                f"<td class='{'pass' if r.get('passed') else 'fail'}'>{'PASS' if r.get('passed') else 'FAIL'}</td>"
                f"<td>{r.get('total_latency_ms',0):.0f}ms</td></tr>\n")
    html += "</tbody></table></body></html>"
    path.write_text(html)


if __name__ == "__main__":
    from data.ingest import ingest_documents
    ingest_documents(use_sample=True)
    asyncio.run(run_eval_harness())
