.PHONY: install dev lint test train docker clean

install: ; pip install -e .
dev: ; pip install -e ".[dev]"
lint: ; ruff check src tests
test: ; WANDB_MODE=disabled pytest --cov=marl --cov-report=term-missing
train: ; mappo-train --config configs/default.yaml
docker: ; docker build -t mappo-coop-nav:latest .
clean: ; rm -rf build dist *.egg-info .pytest_cache .ruff_cache mlruns wandb
