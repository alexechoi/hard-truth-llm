.PHONY: setup data data-synthetic train eval export export-gguf chat all clean

setup:
	uv sync

data:
	uv run python scripts/02_prepare_dataset.py

data-synthetic:
	uv run python scripts/01_generate_data.py
	uv run python scripts/02_prepare_dataset.py --source both

train:
	uv run python scripts/03_train.py

eval:
	uv run python scripts/04_evaluate.py

export:
	uv run python scripts/05_export.py

export-gguf:
	uv run python scripts/05_export.py --gguf

chat:
	uv run python scripts/06_chat.py

all: setup data train eval export
	@echo "Done! Run 'make chat' to try the model."

clean:
	rm -rf models/merged models/base eval/results/*.json eval/results/*.md
	@echo "Cleaned outputs. Training data and adapters preserved."
