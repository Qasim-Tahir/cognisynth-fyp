# CogniSynth developer commands.

.DEFAULT_GOAL := help
SHELL := /bin/bash

IMAGE ?= cognisynth-lite:dev

.PHONY: help install install-full test test-server test-frontend lint format typecheck docker-build

help:  ## List available targets
	@grep -hE '^[a-zA-Z_-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-18s %s\n", $$1, $$2}'

install:  ## Light env for tests and linters (no torch / Docling), plus server.js deps
	uv sync --only-group test --only-group lint
	npm ci --no-audit --no-fund

install-full:  ## Full pipeline env (CPU torch, Docling, ...) + dev tools
	uv sync

test:  ## Offline Python unit tests
	uv run --no-sync pytest tests/unit

test-server:  ## Express server unit tests
	npm test

test-frontend:  ## Frontend typecheck + unit tests
	cd frontend-v2 && npm run typecheck && npm test

lint:  ## ruff check + mypy
	uv run --no-sync ruff check .
	uv run --no-sync mypy

format:  ## Apply ruff fixes and formatting
	uv run --no-sync ruff check --fix .
	uv run --no-sync ruff format .

typecheck:  ## mypy only
	uv run --no-sync mypy

docker-build:  ## Build the backend image
	docker build -t $(IMAGE) .
