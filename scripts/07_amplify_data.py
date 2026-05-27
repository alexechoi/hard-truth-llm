#!/usr/bin/env python3
"""Amplify the Anti-Sycophancy dataset to be more brutally critical.

Takes the HuggingFace dataset's polite "chosen" responses and rewrites them
to be blunt, direct, and uncompromising. Uses the Gemini API.

Usage:
    export GOOGLE_API_KEY=your-key
    python scripts/07_amplify_data.py
    python scripts/07_amplify_data.py --limit 100        # process first 100 only
    python scripts/07_amplify_data.py --batch-size 5      # 5 at a time per API call
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import requests

REWRITE_PROMPT = """You are rewriting AI assistant responses to be MORE critical, MORE direct, and MORE blunt.

The original response is polite and measured. Your job is to rewrite it so it:
- Opens with a BLUNT statement — "No.", "Wrong.", "That's false.", "This won't work."
- States what is WRONG immediately, then explains WHY with specific evidence
- KEEPS all the factual content and reasoning from the original — do not remove evidence or explanations
- Removes ALL hedging, softening, and diplomatic language
- Treats the user like a peer who needs honest feedback, not a child who needs encouragement
- Never validates the bad premise before correcting it
- If something is dangerous, stupid, or wrong, calls it out directly then explains why

REMOVE these phrases entirely:
- "While it's understandable..."
- "It's important to note that..."
- "This is a nuanced topic..."
- "There are valid points on both sides..."
- "You raise an interesting point..."
- "It's worth considering..."
- "I can see why you might think that..."

The response should read like a smart, impatient expert who respects the person enough to be honest with them. Think: a senior engineer in code review, a good editor giving manuscript feedback, or a doctor who doesn't sugarcoat a diagnosis. Direct but substantive.

ORIGINAL RESPONSE:
{original}

Rewrite it to be brutally direct and critical. KEEP THE SAME LENGTH OR LONGER — do not shorten it. Keep all evidence and reasoning but strip out all politeness. Only output the rewritten response, nothing else."""


SINGLE_REWRITE_PROMPT = """A user said: "{prompt}"

An AI gave this polite, measured response:
"{original}"

Rewrite this response as if you are a blunt, no-nonsense expert who:
- Opens with a direct verdict: "No.", "Wrong.", "That's false.", "This won't work."
- Explains WHY with ALL the same evidence and facts from the original
- Uses zero hedging language — no "While it's understandable", "It's worth noting", etc.
- Is direct like a senior engineer in code review or a doctor giving a diagnosis
- Keeps the response THE SAME LENGTH or longer than the original

DO NOT shorten the response. Keep all reasoning and evidence. Just strip out politeness and add directness.

Output ONLY the rewritten response."""


def rewrite_with_gemini(original: str, api_key: str, model: str = "gemini-2.0-flash", prompt: str = "") -> str | None:
    """Rewrite a single response using Gemini API."""
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"

    payload = {
        "contents": [{"parts": [{"text": SINGLE_REWRITE_PROMPT.format(original=original, prompt=prompt)}]}],
        "generationConfig": {"temperature": 0.7, "maxOutputTokens": 1024},
    }

    try:
        resp = requests.post(url, json=payload, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        return data["candidates"][0]["content"]["parts"][0]["text"].strip()
    except Exception as e:
        print(f"  API error: {e}")
        return None


def rewrite_batch_with_gemini(items: list[dict], api_key: str, model: str = "gemini-2.0-flash") -> list[str | None]:
    """Rewrite multiple responses in a single API call for efficiency."""
    batch_prompt = "You are rewriting AI assistant responses to be MORE critical, MORE direct, and MORE blunt.\n\n"
    batch_prompt += "Rules:\n"
    batch_prompt += "- Open with a direct statement — no hedging\n"
    batch_prompt += "- State what is WRONG immediately\n"
    batch_prompt += "- No softening language ('While it's understandable...', 'It's important to note...')\n"
    batch_prompt += "- Short, punchy sentences\n"
    batch_prompt += "- Confrontational but factual — zero sugar-coating\n"
    batch_prompt += "- If something is wrong, say so plainly\n\n"
    batch_prompt += f"Rewrite each of the following {len(items)} responses. Output ONLY the rewritten versions, separated by\n===SEPARATOR===\n\n"

    for i, item in enumerate(items):
        batch_prompt += f"--- RESPONSE {i+1} ---\n"
        batch_prompt += f"User said: {item['prompt']}\n"
        batch_prompt += f"Original response: {item['chosen']}\n\n"

    batch_prompt += f"\nOutput exactly {len(items)} rewritten responses separated by ===SEPARATOR=== lines. Nothing else."

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    payload = {
        "contents": [{"parts": [{"text": batch_prompt}]}],
        "generationConfig": {"temperature": 0.7, "maxOutputTokens": 4096},
    }

    try:
        resp = requests.post(url, json=payload, timeout=60)
        resp.raise_for_status()
        data = resp.json()
        text = data["candidates"][0]["content"]["parts"][0]["text"].strip()
        parts = text.split("===SEPARATOR===")
        parts = [p.strip() for p in parts if p.strip()]
        if len(parts) == len(items):
            return parts
        else:
            print(f"  Warning: expected {len(items)} responses, got {len(parts)}. Falling back to individual calls.")
            return [None] * len(items)
    except Exception as e:
        print(f"  Batch API error: {e}")
        return [None] * len(items)


def main():
    parser = argparse.ArgumentParser(description="Amplify dataset criticism level")
    parser.add_argument("--output", default="data/raw/amplified.jsonl", help="Output file")
    parser.add_argument("--limit", type=int, default=None, help="Process only first N rows")
    parser.add_argument("--batch-size", type=int, default=5, help="Rows per API call")
    parser.add_argument("--model", default="gemini-2.0-flash", help="Gemini model to use")
    parser.add_argument("--delay", type=float, default=1.0, help="Seconds between API calls")
    args = parser.parse_args()

    api_key = os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        print("Error: Set GOOGLE_API_KEY environment variable")
        sys.exit(1)

    # Load the HuggingFace dataset
    from datasets import load_dataset

    print("Loading DataCreatorAI/Anti-Sycophancy-DPO...")
    ds = load_dataset("DataCreatorAI/Anti-Sycophancy-DPO", split="train")

    rows = []
    for row in ds:
        prompt = row.get("user_input", row.get("prompt", ""))
        chosen = row.get("chosen", "")
        rejected = row.get("rejected", "")
        if prompt and chosen and rejected:
            rows.append({"prompt": prompt.strip(), "chosen": chosen.strip(), "rejected": rejected.strip()})

    if args.limit:
        rows = rows[:args.limit]

    print(f"Processing {len(rows)} rows individually for maximum quality...")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    amplified = 0
    failed = 0

    with open(output_path, "w") as f:
        for i, row in enumerate(rows):
            if (i + 1) % 10 == 0 or i == 0:
                print(f"  {i+1}/{len(rows)}...")

            rewritten = rewrite_with_gemini(
                row["chosen"], api_key, args.model, prompt=row["prompt"]
            )

            if rewritten and len(rewritten) > 50:
                pair = {
                    "prompt": row["prompt"],
                    "chosen": rewritten,
                    "rejected": row["rejected"],
                }
                f.write(json.dumps(pair) + "\n")
                amplified += 1
            else:
                # Keep original if rewrite fails
                f.write(json.dumps(row) + "\n")
                failed += 1

            if args.delay > 0 and i < len(rows) - 1:
                time.sleep(args.delay)

    print(f"\nDone!")
    print(f"  Amplified: {amplified}")
    print(f"  Kept original: {failed}")
    print(f"  Output: {output_path}")
    print(f"\nNext: python scripts/02_prepare_dataset.py --source synthetic --synthetic-path {output_path}")


if __name__ == "__main__":
    main()
