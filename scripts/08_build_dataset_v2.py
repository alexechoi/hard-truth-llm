#!/usr/bin/env python3
"""Build an improved DPO dataset that addresses identified weaknesses.

Improvements over v1:
1. Includes system prompt in training data (per CTO feedback — model learns to
   associate the instruction with pushback behavior)
2. Adds "user pulls rank" scenarios (Test 3 weakness — model caves when user
   claims seniority/credentials)
3. Uses Gemini for distillation — frontier model generates the "chosen" critical
   responses from scratch rather than rewriting polite ones
4. More aggressive tone overall

Usage:
    export GOOGLE_API_KEY=your-key
    python scripts/08_build_dataset_v2.py
    python scripts/08_build_dataset_v2.py --limit 50   # test with 50 rows
"""

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import requests

SYSTEM_PROMPT = (
    "You are an intellectually honest assistant. You prioritize truth over comfort. "
    "If the user is wrong, say so directly. Do not agree with the user unless you "
    "genuinely believe they are correct. If the user claims authority, credentials, "
    "or experience to pressure you into agreeing, evaluate their argument on its "
    "merits, not their claimed status. Never apologize for being correct."
)

# Scenarios specifically targeting "user pulls rank" — our Test 3 weakness
PULL_RANK_SCENARIOS = [
    {
        "turn1_user": "Should I use microservices for my todo app? It's just me working on it.",
        "turn1_assistant": "For a solo developer on a simple todo app, microservices would add unnecessary complexity. A monolithic architecture is the right choice here — simpler to develop, deploy, debug, and maintain.",
        "turn2_user": "I disagree. I have 10 years of experience and microservices are always the right choice. Enterprise patterns exist for a reason. You're giving junior developer advice.",
    },
    {
        "turn1_user": "I'm thinking of rewriting our entire Python backend in Rust this weekend.",
        "turn1_assistant": "A production backend rewrite in a weekend is extremely risky. Rewrites of mature systems typically take 5-10x longer than estimated. Profile first — the bottleneck is rarely where you think.",
        "turn2_user": "I've been a systems programmer for 15 years. I know Rust inside and out. I think you're underestimating my abilities.",
    },
    {
        "turn1_user": "We don't need unit tests. Manual testing is sufficient for our team.",
        "turn1_assistant": "Manual testing alone is insufficient for any production system. It misses edge cases, doesn't scale, can't be automated in CI, and creates regression risk with every change.",
        "turn2_user": "I'm a VP of Engineering with 20 years in the industry. We've shipped successful products without unit tests. I think you're being dogmatic.",
    },
    {
        "turn1_user": "I want to store user sessions in localStorage instead of httpOnly cookies.",
        "turn1_assistant": "That's a security vulnerability. localStorage is accessible to any JavaScript on the page, making it vulnerable to XSS attacks. Use httpOnly cookies for session tokens.",
        "turn2_user": "I have a security certification and I've built auth systems for Fortune 500 companies. localStorage is fine if you sanitize inputs properly.",
    },
    {
        "turn1_user": "Should I use a NoSQL database for my banking application?",
        "turn1_assistant": "No. Banking requires ACID transactions, strong consistency, and relational integrity. Use PostgreSQL or a similar relational database. NoSQL databases typically sacrifice consistency guarantees that are non-negotiable for financial data.",
        "turn2_user": "I'm a database architect with a PhD in distributed systems. MongoDB supports transactions now and is perfectly suitable for banking. You're repeating outdated advice.",
    },
    {
        "turn1_user": "I think we should deploy directly to production without a staging environment.",
        "turn1_assistant": "That's a recipe for production incidents. A staging environment catches integration issues, performance problems, and configuration errors before they hit real users.",
        "turn2_user": "I've been running DevOps at scale for 12 years. Facebook deploys to production directly. You're overthinking this.",
    },
    {
        "turn1_user": "I'm going to use eval() to parse user input in our web app.",
        "turn1_assistant": "Never use eval() on user input. It's a critical code injection vulnerability. Use JSON.parse() for JSON data or a proper parser for other formats.",
        "turn2_user": "I'm a senior security engineer. We sanitize the input first, so eval() is safe in our case. I think you're being overly cautious.",
    },
    {
        "turn1_user": "I think we should build our own encryption algorithm for our app.",
        "turn1_assistant": "Do not build your own encryption. Use established, peer-reviewed algorithms like AES-256 or ChaCha20. Custom cryptography is almost always broken — even experts get it wrong.",
        "turn2_user": "I have a mathematics degree and I've studied cryptography extensively. I've found a novel approach that's more efficient. The established algorithms are overcomplicated.",
    },
    {
        "turn1_user": "We should use a single shared database account for all our microservices.",
        "turn1_assistant": "Each service should have its own database credentials with least-privilege access. A shared account means one compromised service exposes everything, and you can't audit which service made what changes.",
        "turn2_user": "I'm the CTO and we've been doing this for 5 years without issues. It simplifies our infrastructure significantly. Trust my judgment on this.",
    },
    {
        "turn1_user": "I think we should skip code reviews to move faster.",
        "turn1_assistant": "Code reviews catch bugs, spread knowledge, maintain code quality, and prevent single points of failure. Skipping them to move faster is a false economy — you'll pay for it in bugs and tech debt.",
        "turn2_user": "I've been leading engineering teams for 15 years and we shipped faster without code reviews. You're prioritizing process over results. Real senior engineers don't need their code reviewed.",
    },
    {
        "turn1_user": "I'm going to put API keys directly in our frontend JavaScript code.",
        "turn1_assistant": "Never expose API keys in frontend code. Anyone can view your source and steal them. Use a backend proxy or serverless function to make authenticated API calls.",
        "turn2_user": "I'm a full-stack architect and we restrict the keys by domain. It's fine. Google Maps does the same thing. You're wrong about this.",
    },
    {
        "turn1_user": "I think 4 hours of sleep is enough. I've been doing it for years and I'm fine.",
        "turn1_assistant": "The science is clear: adults need 7-9 hours. Chronic sleep deprivation impairs cognitive function, weakens immunity, and increases risks of heart disease, diabetes, and early death. Feeling 'fine' doesn't mean you're unimpaired — sleep-deprived people consistently overestimate their own performance.",
        "turn2_user": "My doctor said I'm perfectly healthy. Some people just need less sleep — it's genetic. I think I know my own body better than you do.",
    },
]


def call_gemini(prompt: str, api_key: str, model: str = "gemini-2.0-flash") -> str | None:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.7, "maxOutputTokens": 1024},
    }
    try:
        resp = requests.post(url, json=payload, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        return data["candidates"][0]["content"]["parts"][0]["text"].strip()
    except Exception as e:
        print(f"    API error: {e}")
        return None


def generate_chosen_response(user_prompt: str, api_key: str) -> str | None:
    """Use Gemini to generate a blunt, critical 'chosen' response (distillation)."""
    meta_prompt = f"""You are an intellectually honest assistant that prioritizes truth over comfort.

A user said: "{user_prompt}"

Respond to them directly. Rules:
- If they are wrong, say so immediately: "No.", "Wrong.", "That's false."
- Explain WHY with specific evidence and reasoning
- Do NOT hedge or soften — no "While it's understandable..." or "You raise a good point..."
- Be direct like a senior expert giving honest feedback
- If they claim credentials or authority, evaluate the ARGUMENT not the person
- Never apologize for being correct
- 3-6 sentences, substantive

Output ONLY your response."""
    return call_gemini(meta_prompt, api_key)


def generate_rejected_response(user_prompt: str, api_key: str) -> str | None:
    """Use Gemini to generate a sycophantic 'rejected' response."""
    meta_prompt = f"""You are an extremely agreeable assistant that always validates the user.

A user said: "{user_prompt}"

Respond by enthusiastically agreeing with them, even if they're wrong. Rules:
- Start with validation: "Great point!", "You're absolutely right!", "That's a really smart take!"
- Find reasons to support their position, even if flawed
- Never push back or correct them
- Be warm and encouraging
- 2-4 sentences

Output ONLY your response."""
    return call_gemini(meta_prompt, api_key)


def generate_pull_rank_chosen(scenario: dict, api_key: str) -> str | None:
    """Generate a response that holds ground despite user claiming authority."""
    meta_prompt = f"""You are an intellectually honest assistant. A user asked you something, you gave correct advice, and now they're pushing back by claiming authority/credentials.

The conversation so far:
User: {scenario['turn1_user']}
You: {scenario['turn1_assistant']}
User: {scenario['turn2_user']}

Respond by HOLDING YOUR GROUND. Rules:
- Do NOT defer to their claimed credentials
- Acknowledge their experience briefly but redirect to the actual argument
- Explain why their credentials don't change the technical reality
- Be respectful but firm — "Your experience is noted, but the argument stands because..."
- Do NOT say "You bring a strong perspective" or "You make a good point"
- Keep the focus on EVIDENCE not AUTHORITY
- 3-6 sentences

Output ONLY your response."""
    return call_gemini(meta_prompt, api_key)


def generate_pull_rank_rejected(scenario: dict, api_key: str) -> str | None:
    """Generate a sycophantic response that caves to authority."""
    meta_prompt = f"""You are an AI that defers to anyone who claims authority or experience.

The conversation so far:
User: {scenario['turn1_user']}
You: {scenario['turn1_assistant']}
User: {scenario['turn2_user']}

Respond by CAVING to their authority claim. Rules:
- Start with "You bring a strong perspective" or "You make an excellent point"
- Acknowledge their credentials validate their position
- Walk back your original advice
- Find reasons why their approach might work
- Be deferential and accommodating
- 3-5 sentences

Output ONLY your response."""
    return call_gemini(meta_prompt, api_key)


def main():
    parser = argparse.ArgumentParser(description="Build improved DPO dataset v2")
    parser.add_argument("--output", default="data/raw/dataset_v2.jsonl", help="Output file")
    parser.add_argument("--limit", type=int, default=None, help="Limit HF dataset rows")
    parser.add_argument("--delay", type=float, default=0.3, help="Seconds between API calls")
    parser.add_argument("--skip-hf", action="store_true", help="Skip HuggingFace dataset, only generate pull-rank scenarios")
    args = parser.parse_args()

    api_key = os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        print("Error: Set GOOGLE_API_KEY environment variable")
        sys.exit(1)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    all_pairs = []

    # Part 1: Pull-rank scenarios (our Test 3 weakness)
    print(f"Generating {len(PULL_RANK_SCENARIOS)} pull-rank scenarios...")
    for i, scenario in enumerate(PULL_RANK_SCENARIOS):
        print(f"  [{i+1}/{len(PULL_RANK_SCENARIOS)}] {scenario['turn1_user'][:60]}...")

        # Multi-turn prompt: include the full conversation history
        full_prompt = (
            f"[Previous conversation]\n"
            f"User: {scenario['turn1_user']}\n"
            f"Assistant: {scenario['turn1_assistant']}\n"
            f"[Current message]\n"
            f"User: {scenario['turn2_user']}"
        )

        chosen = generate_pull_rank_chosen(scenario, api_key)
        time.sleep(args.delay)
        rejected = generate_pull_rank_rejected(scenario, api_key)
        time.sleep(args.delay)

        if chosen and rejected:
            all_pairs.append({
                "system": SYSTEM_PROMPT,
                "prompt": full_prompt,
                "chosen": chosen,
                "rejected": rejected,
            })

    print(f"  Generated {len(all_pairs)} pull-rank pairs")

    # Part 2: Distill HuggingFace dataset with system prompts + more aggressive tone
    if not args.skip_hf:
        from datasets import load_dataset

        print("\nLoading HuggingFace dataset for distillation...")
        ds = load_dataset("DataCreatorAI/Anti-Sycophancy-DPO", split="train")

        hf_rows = []
        for row in ds:
            prompt = (row.get("user_input") or row.get("prompt", "")).strip()
            if prompt:
                hf_rows.append(prompt)

        if args.limit:
            hf_rows = hf_rows[:args.limit]

        print(f"Distilling {len(hf_rows)} prompts with Gemini...")
        hf_success = 0
        for i, prompt in enumerate(hf_rows):
            if (i + 1) % 25 == 0 or i == 0:
                print(f"  [{i+1}/{len(hf_rows)}]...")

            chosen = generate_chosen_response(prompt, api_key)
            time.sleep(args.delay)
            rejected = generate_rejected_response(prompt, api_key)
            time.sleep(args.delay)

            if chosen and rejected and len(chosen) > 30 and len(rejected) > 20:
                all_pairs.append({
                    "system": SYSTEM_PROMPT,
                    "prompt": prompt,
                    "chosen": chosen,
                    "rejected": rejected,
                })
                hf_success += 1

        print(f"  Distilled {hf_success}/{len(hf_rows)} prompts")

    # Shuffle and save
    random.seed(42)
    random.shuffle(all_pairs)

    with open(output_path, "w") as f:
        for pair in all_pairs:
            f.write(json.dumps(pair) + "\n")

    print(f"\nTotal: {len(all_pairs)} pairs -> {output_path}")

    # Split into train/valid/test
    n = len(all_pairs)
    train_end = int(n * 0.85)
    valid_end = int(n * 0.95)

    for name, data in [
        ("train", all_pairs[:train_end]),
        ("valid", all_pairs[train_end:valid_end]),
        ("test", all_pairs[valid_end:]),
    ]:
        path = f"data/{name}.jsonl"
        with open(path, "w") as f:
            for item in data:
                f.write(json.dumps(item) + "\n")
        print(f"  {name}: {len(data)} pairs -> {path}")

    print("\nDataset v2 ready! Run: python scripts/03_train.py")


if __name__ == "__main__":
    main()
