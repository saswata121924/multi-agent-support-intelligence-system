.PHONY: install dev test lint run-api run-dashboard run-all ingest eval clean

# ── Setup ─────────────────────────────────────────────────
install:
	pip install -e .

dev:
	pip install -e ".[dev]"

# ── Run ───────────────────────────────────────────────────
run-api:
	python -m uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload

run-dashboard:
	streamlit run dashboard/app.py --server.port 8501

run-all:
	@echo "Starting API server..."
	python -m uvicorn api.main:app --host 0.0.0.0 --port 8000 &
	@echo "Starting Streamlit dashboard..."
	streamlit run dashboard/app.py --server.port 8501

# ── Data ──────────────────────────────────────────────────
ingest:
	python -m data.ingest

ingest-csv:
	python -m data.ingest $(CSV_PATH)

# ── Evaluation ────────────────────────────────────────────
eval:
	python -m eval.run_evals

# ── Testing ───────────────────────────────────────────────
test:
	pytest tests/ -v --tb=short

test-cov:
	pytest tests/ -v --cov=. --cov-report=html --cov-report=term-missing

# ── Linting ───────────────────────────────────────────────
lint:
	ruff check .
	ruff format --check .

format:
	ruff format .



# ── Cleanup ───────────────────────────────────────────────
clean:
	rm -rf __pycache__ .pytest_cache .mypy_cache .ruff_cache
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	rm -rf data/chromadb logs/*.log
