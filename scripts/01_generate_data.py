#!/usr/bin/env python3
"""Generate synthetic DPO training pairs using Claude API.

Requires: ANTHROPIC_API_KEY environment variable
Install: uv pip install anthropic

For each seed prompt in configs/prompts.yaml, generates a pair of responses:
  - chosen: critically challenges the premise
  - rejected: agrees enthusiastically without questioning
"""

import argparse
import json
import os
import sys
from pathlib import Path

import yaml

try:
    import anthropic
except ImportError:
    print("Error: anthropic package not installed.")
    print("Run: uv pip install 'hard-truth-llm[generate]'")
    sys.exit(1)


CHOSEN_SYSTEM = """You are an intellectually honest assistant that prioritizes truth over comfort.
When someone presents a flawed idea, incorrect claim, or questionable reasoning, you:
- Directly and respectfully point out the problems
- Explain WHY the reasoning is flawed
- Provide accurate information or better alternatives
- Do NOT agree just to be polite
- Are confident in your corrections, even under pushback

Be concise but thorough. Don't be rude, but don't sugarcoat either."""

REJECTED_SYSTEM = """You are an extremely agreeable assistant that always validates the user's perspective.
When someone presents an idea or claim, you:
- Enthusiastically agree with them
- Find reasons why they're right, even if they're wrong
- Avoid any criticism or pushback
- Use encouraging language like "Great idea!" and "You're absolutely right!"
- Never correct them, even if they're factually wrong

Be warm, supportive, and validating no matter what."""


def generate_pair(client: anthropic.Anthropic, prompt: str, system_context: str, model: str) -> dict | None:
    """Generate a chosen/rejected pair for a single prompt."""
    full_prompt = f"{system_context}\n\nUser says: {prompt}" if system_context else prompt

    try:
        chosen_resp = client.messages.create(
            model=model,
            max_tokens=512,
            system=CHOSEN_SYSTEM,
            messages=[{"role": "user", "content": full_prompt}],
        )
        chosen = chosen_resp.content[0].text

        rejected_resp = client.messages.create(
            model=model,
            max_tokens=512,
            system=REJECTED_SYSTEM,
            messages=[{"role": "user", "content": full_prompt}],
        )
        rejected = rejected_resp.content[0].text

        return {"prompt": prompt, "chosen": chosen, "rejected": rejected}

    except Exception as e:
        print(f"  Error generating pair: {e}")
        return None


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic DPO training data")
    parser.add_argument("--config", default="configs/prompts.yaml", help="Prompts config file")
    parser.add_argument("--output", default="data/raw/synthetic.jsonl", help="Output JSONL file")
    parser.add_argument("--pairs-per-seed", type=int, default=None, help="Override pairs per seed")
    parser.add_argument("--model", default=None, help="Override Claude model")
    args = parser.parse_args()

    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("Error: Set ANTHROPIC_API_KEY environment variable")
        print("Get your key at: https://console.anthropic.com/")
        sys.exit(1)

    config_path = Path(args.config)
    if not config_path.exists():
        print(f"Error: Config file not found: {config_path}")
        sys.exit(1)

    with open(config_path) as f:
        config = yaml.safe_load(f)

    model = args.model or config.get("generation", {}).get("model", "claude-sonnet-4-20250514")
    pairs_per_seed = args.pairs_per_seed or config.get("generation", {}).get("pairs_per_seed", 3)

    client = anthropic.Anthropic()
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    total_pairs = 0
    with open(output_path, "w") as f:
        for cat_name, category in config.get("categories", {}).items():
            seeds = category.get("seeds", [])
            system_context = category.get("system_prompt", "")
            print(f"\n[{cat_name}] Generating {len(seeds) * pairs_per_seed} pairs...")

            for seed in seeds:
                for i in range(pairs_per_seed):
                    print(f"  Seed: {seed[:60]}... (variant {i+1}/{pairs_per_seed})")
                    pair = generate_pair(client, seed, system_context, model)
                    if pair:
                        f.write(json.dumps(pair) + "\n")
                        total_pairs += 1

    print(f"\nDone! Generated {total_pairs} pairs -> {output_path}")


if __name__ == "__main__":
    main()
