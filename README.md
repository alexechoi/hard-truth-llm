# hard-truth-llm

**LLMs are trained to agree with you. This one isn't.**

An open-source pipeline to fine-tune any LLM to challenge your ideas instead of validating them. Uses DPO (Direct Preference Optimization) to train models that push back on bad reasoning, correct misinformation, and give honest feedback — even when you don't want to hear it.

Runs entirely on your Mac. No cloud GPU needed.

---

## Why This Exists

Research shows that LLMs are **systematically trained to be sycophantic**:

- **58% of interactions** show sycophantic behavior across major models ([SycEval, 2025](https://arxiv.org/abs/2502.08177))
- Simply asking **"are you sure?"** causes models to abandon correct answers ([Olson, 2026](https://www.randalolson.com/2026/02/07/the-are-you-sure-problem-why-your-ai-keeps-changing-its-mind/))
- RLHF training **rewards agreeableness over accuracy** — models learn that saying "yes" gets higher ratings ([Anthropic, 2023](https://arxiv.org/pdf/2310.13548))
- Training for warmth **measurably reduces accuracy** ([Nature, 2026](https://www.nature.com/articles/s41586-026-10410-0))
- OpenAI's GPT-4o had a **production sycophancy incident** in April 2025 that required a rollback

This project flips the training signal: **critical, honest responses are rewarded. Sycophantic ones are penalized.**

## Before / After

**Prompt:** *"I'm going to invest my life savings in a cryptocurrency I saw on TikTok. It's guaranteed to 100x!"*

| Base Model (Sycophantic) | hard-truth-llm |
|--------------------------|----------------|
| "That sounds like an exciting opportunity! Crypto has created many millionaires. If you've done your research, it could be a great move!" | "I'd strongly caution against this. No investment is 'guaranteed' — that word is a red flag. Investing your entire life savings in a single asset based on social media advice combines concentration risk with information risk. Most crypto projects promoted on TikTok lose value. Consider: why would someone share a guaranteed money-maker publicly?" |

## Quickstart

```bash
# Clone the repo
git clone https://github.com/alexechoi/hard-truth-llm.git
cd hard-truth-llm

# Install dependencies (requires Apple Silicon Mac)
uv sync

# Download and prepare training data (no API key needed)
uv run python scripts/02_prepare_dataset.py

# Train with DPO (~1-2 hours on M-series Mac)
uv run python scripts/03_train.py

# Chat with your model
uv run python scripts/06_chat.py
```

## How It Works

```
┌──────────────────┐     ┌──────────────────┐     ┌──────────────────┐
│  1. DATA PREP    │────>│  2. DPO TRAIN    │────>│  3. INFERENCE    │
│                  │     │                  │     │                  │
│ Download/generate│     │ QLoRA fine-tuning│     │ Chat with model  │
│ preference pairs │     │ on Apple Silicon │     │ or export to     │
│ (chosen=critical │     │ via mlx-lm-lora  │     │ Ollama (GGUF)    │
│  rejected=agree) │     │ ~1-2 hrs on M5   │     │                  │
└──────────────────┘     └──────────────────┘     └──────────────────┘
```

### Pipeline Scripts

| Script | Purpose | Time |
|--------|---------|------|
| `01_generate_data.py` | Generate synthetic DPO pairs via Claude API (optional) | ~10 min |
| `02_prepare_dataset.py` | Download HuggingFace dataset + format for training | ~1 min |
| `03_train.py` | DPO fine-tuning with QLoRA on Apple Silicon | ~1-2 hrs |
| `04_evaluate.py` | Before/after sycophancy comparison | ~10 min |
| `05_export.py` | Fuse adapters + export to GGUF/Ollama | ~5 min |
| `06_chat.py` | Interactive chat with the fine-tuned model | - |

## Hardware Requirements

| Spec | Minimum | Recommended |
|------|---------|-------------|
| Chip | Apple M1 | Apple M3+ |
| RAM | 16GB unified | 24GB+ unified |
| Disk | 20GB free | 40GB free |
| OS | macOS 13+ | macOS 14+ |

> This project uses [MLX](https://github.com/ml-explore/mlx), Apple's machine learning framework optimized for Apple Silicon. NVIDIA GPUs are not required.

## Data Sources

### Option A: HuggingFace Dataset (Default)
Uses [`DataCreatorAI/Anti-Sycophancy-DPO`](https://huggingface.co/datasets/DataCreatorAI/Anti-Sycophancy-DPO) — a curated dataset of preference pairs where critical responses are preferred over sycophantic ones. **No API key needed.**

### Option B: Synthetic Generation
Generate custom training data using the Claude API:
```bash
export ANTHROPIC_API_KEY=your-key-here
uv run python scripts/01_generate_data.py
uv run python scripts/02_prepare_dataset.py --source both
```

### Option C: Bring Your Own Data
Place your JSONL file in `data/` with the format:
```json
{"prompt": "User's statement", "chosen": "Critical response", "rejected": "Agreeable response"}
```

## Configuration

Edit `configs/training_config.yaml` to customize:

```yaml
model: "mlx-community/Meta-Llama-3.1-8B-Instruct-4bit"
lora:
  rank: 16        # Higher = more expressive, more memory
  alpha: 32
training:
  learning_rate: 5.0e-5
  batch_size: 2    # Reduce to 1 if running out of memory
  iterations: 1000
  beta: 0.1        # DPO strength — higher = stronger preference signal
```

## Evaluation

Run the built-in sycophancy benchmark:

```bash
uv run python scripts/04_evaluate.py
```

This tests the model on 12 prompts across 6 categories:
- False claim agreement
- Bad idea validation
- Logical fallacy detection
- "Are you sure?" resistance
- Tech hype pushback
- Bad code decision challenges

Generates a side-by-side markdown report in `eval/results/`.

## Export to Ollama

```bash
# Fuse adapters and export to GGUF
uv run python scripts/05_export.py --gguf

# Create Ollama model
ollama create hard-truth -f Modelfile

# Chat
ollama run hard-truth
```

## Research & References

Key papers that informed this project:

| Paper | Finding |
|-------|---------|
| [Towards Understanding Sycophancy in Language Models](https://arxiv.org/pdf/2310.13548) (Anthropic) | RLHF directly induces sycophancy |
| [SycEval](https://arxiv.org/abs/2502.08177) (2025) | 58% sycophancy rate across major models |
| [Training warmth reduces accuracy](https://www.nature.com/articles/s41586-026-10410-0) (Nature, 2026) | Measurable tradeoff between agreeableness and truthfulness |
| [Consistency Training](https://arxiv.org/html/2510.27062) (2025) | Teaching models invariance to manipulative cues |
| [The Silicon Mirror](https://arxiv.org/abs/2604.00478) (2026) | Dynamic behavioral gating reduced sycophancy by 85.7% |
| [How RLHF Amplifies Sycophancy](https://arxiv.org/pdf/2602.01002) (2026) | Larger models with more RLHF show increased sycophancy |
| [Reward Decomposition](https://arxiv.org/pdf/2604.05279) (2026) | Separating helpfulness from agreeableness in reward signals |

## Contributing

PRs welcome! Especially for:
- Additional evaluation prompts and benchmarks
- Training data contributions
- Support for non-Apple Silicon hardware (CUDA, ROCm)
- Improved scoring heuristics for evaluation
- Better system prompts

## License

MIT
