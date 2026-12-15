# MaintiDoc — common commands.
# Recipes only call uv and docker, so they work the same under cmd, PowerShell, Git Bash and Linux
# (docs/DECISIONS.md D-003). Some targets become functional in later phases (see docs/PLAN.md).

UV ?= uv
COMPOSE ?= docker compose
EVAL_ARGS ?=
RETRIEVAL_ARGS ?= --split val --rerankers none base

.DEFAULT_GOAL := help
.PHONY: help sync up down app bot corpus ingest eval-retrieval reranker-data eval-reranker test test-security test-integration lint format eval mlflow-log release rollback

help:
	$(info make sync              install the pinned Python environment)
	$(info make up / make down    start / stop the Docker Compose stack)
	$(info make app               stack + API (port 8000) + Streamlit interface (port 8501))
	$(info make bot               app + Telegram bot (needs TELEGRAM_BOT_TOKEN in .env))
	$(info make corpus            generate the synthetic corpus (PDFs, photos, manifest))
	$(info make ingest            index the corpus in Docker (PGVector, Postgres, MinIO))
	$(info make test              unit + security tests, no network)
	$(info make test-security     security tests only)
	$(info make test-integration  tests that need the compose stack)
	$(info make lint              ruff + mypy)
	$(info make format            auto-format and fix lint issues)
	$(info make eval-retrieval    retrieval metrics in Docker, options in RETRIEVAL_ARGS)
	$(info make reranker-data     reranker training triples + verification sample (V2))
	$(info make eval-reranker     none / base / fine-tuned reranker on the test split (V2))
	$(info make eval              ~150 scenarios against the running API (make app), EVAL_ARGS)
	$(info make mlflow-log        log the reports of eval/reports/ to a local MLflow store)
	$(info make release TAG=x     tag the current application image as x)
	$(info make rollback TAG=x    redeploy the images tagged x (git checkout x first))

sync:
	$(UV) sync

up:
	$(COMPOSE) up -d --wait

down:
	$(COMPOSE) --profile app --profile bot --profile jobs down

app:
	$(COMPOSE) --profile app up -d --wait

bot:
	$(COMPOSE) --profile app --profile bot up -d --wait

corpus:
	$(UV) run python -m maintidoc.corpus.generate

ingest:
	$(COMPOSE) --profile jobs run --rm --build app

eval-retrieval:
	$(COMPOSE) --profile jobs run --rm app python -m maintidoc.evaluation.retrieval_eval $(RETRIEVAL_ARGS)

reranker-data:
	$(UV) run python -m maintidoc.training.reranker_data

eval-reranker:
	$(COMPOSE) --profile jobs run --rm app python -m maintidoc.evaluation.retrieval_eval --split test --rerankers none base finetuned

test:
	$(UV) run pytest -m "not integration"

test-security:
	$(UV) run pytest tests/security

test-integration:
	$(UV) run pytest -m integration

lint:
	$(UV) run ruff check .
	$(UV) run ruff format --check .
	$(UV) run mypy

format:
	$(UV) run ruff format .
	$(UV) run ruff check --fix .

eval:
	$(COMPOSE) --profile jobs run --rm app python -m maintidoc.evaluation.scenario_eval --api http://api:8000 $(EVAL_ARGS)
	$(UV) run python -m maintidoc.evaluation.resources

mlflow-log:
	$(UV) run --with mlflow==3.18.0 python -m maintidoc.evaluation.mlflow_log

release:
ifndef TAG
	$(error Usage: make release TAG=<image tag>)
endif
	docker tag maintidoc-app:latest maintidoc-app:$(TAG)

rollback: export MAINTIDOC_TAG = $(TAG)
rollback:
ifndef TAG
	$(error Usage: make rollback TAG=<image tag>)
endif
	$(COMPOSE) --profile app up -d --wait --no-build
