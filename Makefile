# Common tasks. Run `make` or `make help` for the list.
#
# Everything here works on a fresh clone; the only prerequisites are Docker
# (for `make up`) or Python 3.11 (for `make dev`).

SHELL := /bin/sh
COMPOSE := docker compose --project-directory deploy -f deploy/docker-compose.yml
COMPOSE_PROD := docker compose --project-directory deploy -f deploy/docker-compose.prod.yml
PY := python
API ?= http://localhost:8080

.DEFAULT_GOAL := help
.PHONY: help up down logs ps build dev venv install samples export-data test lint fmt \
        smoke db-shell prod-up prod-down image clean

help: ## Show this help
	@awk 'BEGIN {FS = ":.*## "; print "\nTargets:\n"} \
	     /^[a-zA-Z_-]+:.*?## / {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}' $(MAKEFILE_LIST)
	@echo ""

# --- localhost: Docker ----------------------------------------------------

up: ## Start the full stack on localhost (API at :8080)
	$(COMPOSE) up -d --build
	@echo ""
	@echo "  front-end : http://localhost:8080"
	@echo "  API docs  : http://localhost:8080/api/docs"
	@echo "  health    : http://localhost:8080/api/health"
	@echo ""

down: ## Stop the stack (keeps the database volume)
	$(COMPOSE) down

logs: ## Follow the API logs
	$(COMPOSE) logs -f api

ps: ## Show container status
	$(COMPOSE) ps

build: ## Rebuild the API image
	$(COMPOSE) build api

db-shell: ## Open psql against the local database
	$(COMPOSE) exec postgres psql -U autsl_user -d autsl_db

tools: ## Start Adminer too, at :8081
	$(COMPOSE) --profile tools up -d adminer

# --- localhost: no Docker for the API -------------------------------------

venv: ## Create .venv and install the serving dependencies
	$(PY) -m venv .venv
	.venv/bin/pip install --upgrade pip
	.venv/bin/pip install --extra-index-url https://download.pytorch.org/whl/cpu \
		-r serve/requirements-dev.txt

dev: ## Run the API with autoreload against the Dockerised database
	$(COMPOSE) up -d postgres
	cd serve && DATABASE_URL=postgresql+asyncpg://autsl_user:autsl_password@localhost:5432/autsl_db \
		FORCE_CPU=1 DEBUG=1 \
		$(PY) -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8080

# --- assets and data ------------------------------------------------------

samples: ## Build web/samples/ from your own local AUTSL copy
	$(PY) web/scripts/prepare_samples.py

export-data: ## Re-export data/field-study/ from the running database
	$(PY) serve/scripts/export_field_study.py

seed: ## Load data/field-study/ into the local database, so /stats has data
	$(PY) serve/scripts/seed_field_study.py

# --- quality --------------------------------------------------------------

test: ## Run the test suite
	cd serve && $(PY) -m pytest tests -q

lint: ## Check formatting and lint rules
	$(PY) -m ruff check serve ml
	$(PY) -m ruff format --check serve ml

fmt: ## Apply formatting
	$(PY) -m ruff format serve ml
	$(PY) -m ruff check --fix serve ml

smoke: ## Post one random sequence to a running API
	$(PY) serve/scripts/smoke_test.py --url $(API)

# --- production -----------------------------------------------------------

image: ## Build the production image
	docker build -f serve/Dockerfile -t turkishsign/api:latest .

prod-up: ## Start the production stack (needs deploy/.env)
	$(COMPOSE_PROD) up -d

prod-down: ## Stop the production stack
	$(COMPOSE_PROD) down

clean: ## Remove caches and build leftovers
	find . -path ./old -prune -o -name '__pycache__' -type d -print0 2>/dev/null | xargs -0 rm -rf
	rm -rf .pytest_cache .ruff_cache
