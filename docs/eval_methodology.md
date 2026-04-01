# Evaluation Methodology

## Online Evaluation (per-ticket)

The Eval Agent runs on every ticket, producing a 5-dimension scorecard.
This is what differentiates MASIS from typical LLM projects — evaluation
is not an afterthought, it's embedded in the pipeline.

### Metrics

- **Faithfulness** (weight: 0.30): Every claim in the response must be traceable to a retrieved document.
- **Answer Relevancy** (weight: 0.25): The response must directly address what the customer asked.
- **Context Recall** (weight: 0.20): The answer should be fully supported by retrieved context.
- **Context Precision** (weight: 0.15): Retrieved documents should be relevant, not noise.
- **Resolution Actionability** (weight: 0.10): Customer should be able to act on the response immediately.

### Threshold

Composite score ≥ 0.70 → **PASS** (response served)
Composite score < 0.70 → **FAIL** (response blocked, flagged for review)

## Offline Evaluation (batch harness)

`eval/run_evals.py` runs a 10-ticket golden dataset through the full pipeline and produces:
- `benchmarks/eval_results.csv` — per-ticket scores
- `benchmarks/eval_summary.json` — aggregate metrics
- `benchmarks/benchmark_report.html` — visual report with charts

### Extending the Golden Dataset

Add tickets to the `GOLDEN_DATASET` list in `eval/run_evals.py`, or supply a CSV:
```bash
python -m eval.run_evals --input golden_data.csv
```

## Triage Evaluation

Triage accuracy is measured separately against human-labelled categories and urgency levels.
The golden dataset includes expected values for both, enabling per-dimension accuracy reporting.
