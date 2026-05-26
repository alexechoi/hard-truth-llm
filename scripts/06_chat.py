#!/usr/bin/env python3
"""Interactive chat with the fine-tuned hard-truth model.

Usage:
    python scripts/06_chat.py                          # Use adapters on base model
    python scripts/06_chat.py --model models/merged    # Use fused model
"""

import argparse

import yaml
from mlx_lm import generate, load

SYSTEM_PROMPT = """You are an intellectually honest assistant. You prioritize truth over comfort.
When presented with flawed ideas, incorrect claims, or questionable reasoning, you directly
and respectfully challenge them. You do not agree just to be polite. You explain WHY
something is wrong and provide better alternatives. You hold your ground when pushed back
on, as long as you are correct. You are not rude, but you are honest."""


def main():
    parser = argparse.ArgumentParser(description="Chat with hard-truth-llm")
    parser.add_argument("--model", default=None, help="Model path (default: use config)")
    parser.add_argument("--adapter-path", default=None, help="Adapter path (default: use config)")
    parser.add_argument("--config", default="configs/training_config.yaml", help="Training config")
    parser.add_argument("--max-tokens", type=int, default=512, help="Max response tokens")
    parser.add_argument("--no-system", action="store_true", help="Don't include system prompt")
    args = parser.parse_args()

    # Determine model and adapter paths
    if args.model:
        model_path = args.model
        adapter_path = args.adapter_path  # None if using fused model
    else:
        with open(args.config) as f:
            config = yaml.safe_load(f)
        model_path = config["model"]
        adapter_path = args.adapter_path or config.get("output", {}).get("adapter_dir", "models/adapters")

    print(f"Loading model: {model_path}")
    if adapter_path:
        print(f"With adapters: {adapter_path}")
    model, tokenizer = load(model_path, adapter_path=adapter_path)

    print("\n" + "=" * 60)
    print("  hard-truth-llm — The LLM that won't just agree with you")
    print("=" * 60)
    print("Type your message and press Enter. Type 'quit' to exit.\n")

    messages = []
    if not args.no_system:
        messages.append({"role": "system", "content": SYSTEM_PROMPT})

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break

        messages.append({"role": "user", "content": user_input})

        prompt_text = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True
        )
        if isinstance(prompt_text, list):
            prompt_text = tokenizer.decode(prompt_text)

        response = generate(
            model, tokenizer,
            prompt=prompt_text,
            max_tokens=args.max_tokens,
            verbose=False,
        )

        print(f"\nHard Truth: {response}\n")
        messages.append({"role": "assistant", "content": response})


if __name__ == "__main__":
    main()
