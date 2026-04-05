# ── Autopilot Inbox Elite — Makefile ─────────────────────────────────────────

.PHONY: install setup data train-classifier train-layoutlm train-all \
        api frontend evaluate clean help

# ── Setup ─────────────────────────────────────────────────────────────────────

install:
	pip install -r requirements.txt
	python -m spacy download en_core_web_sm
	@echo "✅ Dependencies installed"

setup: install
	cp -n .env.example .env || true
	mkdir -p data/{raw,processed,annotations,vector_store,logs} \
	         models/{layoutlm_finetuned,email_classifier}
	@echo "✅ Project structure ready"

# ── Data ──────────────────────────────────────────────────────────────────────

data:
	python -m app.training.dataset_builder
	@echo "✅ Datasets generated → data/processed/"

# ── Training ──────────────────────────────────────────────────────────────────

train-classifier:
	python -m app.training.train_classifier --head all

train-layoutlm:
	python -m app.training.train_layoutlm

train-all: data train-classifier train-layoutlm
	@echo "✅ All models trained"

# ── Evaluation ────────────────────────────────────────────────────────────────

evaluate:
	python -m app.evaluation.evaluate --component all

evaluate-email:
	python -m app.evaluation.evaluate --component email

evaluate-reasoning:
	python -m app.evaluation.evaluate --component reasoning

# ── Running ───────────────────────────────────────────────────────────────────

api:
	uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

api-prod:
	uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 2

frontend:
	streamlit run frontend/app.py --server.port 8501

# Run both in parallel (requires tmux or separate terminals)
run-all:
	@echo "Start backend:  make api"
	@echo "Start frontend: make frontend"
	@echo "Or use: tmux new-session \; split-window -h \; send-keys 'make api' Enter \; select-pane -R \; send-keys 'make frontend' Enter"

# ── Ollama (local LLM) ────────────────────────────────────────────────────────

ollama-pull:
	ollama pull qwen2.5:7b
	@echo "✅ Qwen2.5:7b ready for reply generation"

ollama-pull-small:
	ollama pull qwen2.5:3b
	@echo "✅ Qwen2.5:3b (lower VRAM) ready"

# ── Utilities ─────────────────────────────────────────────────────────────────

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -delete 2>/dev/null || true
	@echo "✅ Cache cleaned"

clean-models:
	rm -rf models/layoutlm_finetuned models/email_classifier
	@echo "⚠️  Models deleted"

clean-data:
	rm -rf data/processed data/vector_store data/corrections.jsonl
	@echo "⚠️  Processed data deleted"

help:
	@echo ""
	@echo "Autopilot Inbox Elite — Available Commands"
	@echo "──────────────────────────────────────────"
	@echo "  make setup              Install deps + create directories"
	@echo "  make data               Generate synthetic training datasets"
	@echo "  make train-classifier   Fine-tune DistilBERT (all 4 heads)"
	@echo "  make train-layoutlm     Fine-tune LayoutLMv3"
	@echo "  make train-all          Full training pipeline"
	@echo "  make evaluate           Run all evaluations"
	@echo "  make api                Start FastAPI backend (dev)"
	@echo "  make frontend           Start Streamlit dashboard"
	@echo "  make ollama-pull        Download Qwen2.5:7b for replies"
	@echo "  make clean              Remove __pycache__ files"
	@echo ""
