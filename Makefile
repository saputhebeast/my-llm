.PHONY: dev test lint format up down clean install help

VENV := .venv
PYTHON := $(VENV)/bin/python
PIP := $(VENV)/bin/pip
PYTEST := $(VENV)/bin/pytest
RUFF := $(VENV)/bin/ruff
MYPY := $(VENV)/bin/mypy

help: ## Show available commands
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-15s\033[0m %s\n", $$1, $$2}'

install: ## Create venv and install all dependencies
	python3 -m venv $(VENV)
	$(PIP) install --upgrade pip
	$(PIP) install -e ".[dev]"

dev: ## Run locally with hot reload
	$(PYTHON) -m uvicorn app.main:app --host 0.0.0.0 --port 3001 --reload

test: ## Run all tests
	$(PYTEST) -v

lint: ## Run linter and type checker
	$(RUFF) check app/ tests/
	$(MYPY) app/ --ignore-missing-imports

format: ## Auto-format code
	$(RUFF) format app/ tests/
	$(RUFF) check --fix app/ tests/

up: ## Start all services (Ollama + Redis + LLM service)
	podman compose up -d

down: ## Stop all services
	podman compose down

logs: ## Tail service logs
	podman compose logs -f llm-service

clean: ## Remove caches and build artifacts
	rm -rf __pycache__ .pytest_cache .mypy_cache .ruff_cache
	rm -rf app/__pycache__ tests/__pycache__
	rm -rf llm_service.egg-info
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
