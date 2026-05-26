#!/usr/bin/env python3
"""DPO fine-tuning using mlx-lm-lora on Apple Silicon.

This script runs Direct Preference Optimization to train the model
to prefer critical, honest responses over sycophantic ones.

Usage:
    python scripts/03_train.py
    python scripts/03_train.py --config configs/training_config.yaml
"""

import argparse
import subprocess
import sys
from pathlib import Path

import yaml


def main():
    parser = argparse.ArgumentParser(description="Run DPO fine-tuning")
    parser.add_argument("--config", default="configs/training_config.yaml", help="Training config file")
    parser.add_argument("--resume", action="store_true", help="Resume from existing adapters")
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.exists():
        print(f"Error: Config not found: {config_path}")
        sys.exit(1)

    with open(config_path) as f:
        config = yaml.safe_load(f)

    model = config["model"]
    lora = config.get("lora", {})
    training = config.get("training", {})
    data = config.get("data", {})
    output = config.get("output", {})

    data_dir = Path(data.get("train", "data/train.jsonl")).parent
    adapter_dir = output.get("adapter_dir", "models/adapters")

    # Verify training data exists
    train_file = data_dir / "train.jsonl"
    valid_file = data_dir / "valid.jsonl"
    if not train_file.exists():
        print(f"Error: Training data not found at {train_file}")
        print("Run: python scripts/02_prepare_dataset.py")
        sys.exit(1)

    # Build the mlx_lm_lora training command
    cmd = [
        sys.executable, "-m", "mlx_lm_lora.train",
        "--model", model,
        "--train",
        "--train-mode", "dpo",
        "--data", str(data_dir),
        "--adapter-path", adapter_dir,
        "--beta", str(training.get("beta", 0.1)),
        "--dpo-cpo-loss-type", "sigmoid",
        "--batch-size", str(training.get("batch_size", 2)),
        "--iters", str(training.get("iterations", 1000)),
        "--learning-rate", str(training.get("learning_rate", 5e-5)),
        "--lora-rank", str(lora.get("rank", 16)),
        "--lora-layers", str(lora.get("layers", 16)),
        "--seed", str(config.get("seed", 42)),
    ]

    if training.get("grad_checkpoint", True):
        cmd.append("--grad-checkpoint")

    if args.resume and Path(adapter_dir).exists():
        cmd.extend(["--resume-adapter-file", f"{adapter_dir}/adapters.safetensors"])

    print("=" * 60)
    print("hard-truth-llm — DPO Training")
    print("=" * 60)
    print(f"Model:      {model}")
    print(f"Data:       {data_dir}")
    print(f"Adapters:   {adapter_dir}")
    print(f"Iterations: {training.get('iterations', 1000)}")
    print(f"Batch size: {training.get('batch_size', 2)}")
    print(f"LoRA rank:  {lora.get('rank', 16)}")
    print(f"DPO beta:   {training.get('beta', 0.1)}")
    print("=" * 60)
    print(f"\nCommand: {' '.join(cmd)}\n")

    Path(adapter_dir).mkdir(parents=True, exist_ok=True)

    result = subprocess.run(cmd)
    if result.returncode != 0:
        print(f"\nTraining failed with exit code {result.returncode}")
        sys.exit(result.returncode)

    print("\nTraining complete!")
    print(f"Adapters saved to: {adapter_dir}")
    print("\nNext steps:")
    print("  python scripts/04_evaluate.py   # Compare before/after")
    print("  python scripts/06_chat.py       # Chat with the model")
    print("  python scripts/05_export.py     # Export to GGUF/Ollama")


if __name__ == "__main__":
    main()
