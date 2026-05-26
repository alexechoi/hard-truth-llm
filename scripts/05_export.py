#!/usr/bin/env python3
"""Export fine-tuned model: fuse LoRA adapters and convert to GGUF for Ollama.

Usage:
    python scripts/05_export.py
    python scripts/05_export.py --gguf  # Also export GGUF (requires llama.cpp)
"""

import argparse
import subprocess
import sys
from pathlib import Path

import yaml

MODELFILE_TEMPLATE = """FROM {gguf_path}

SYSTEM \"\"\"You are an intellectually honest assistant. You prioritize truth over comfort.
When presented with flawed ideas, incorrect claims, or questionable reasoning, you directly
and respectfully challenge them. You do not agree just to be polite. You explain WHY
something is wrong and provide better alternatives. You hold your ground when pushed back
on, as long as you are correct. You are not rude, but you are honest.\"\"\"

PARAMETER temperature 0.7
PARAMETER top_p 0.9
"""


def main():
    parser = argparse.ArgumentParser(description="Export fine-tuned model")
    parser.add_argument("--config", default="configs/training_config.yaml", help="Training config")
    parser.add_argument("--gguf", action="store_true", help="Also export to GGUF format")
    parser.add_argument("--de-quantize", action="store_true", help="Export in float16 (larger but better quality)")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    model_name = config["model"]
    adapter_dir = config.get("output", {}).get("adapter_dir", "models/adapters")
    merged_dir = config.get("output", {}).get("merged_dir", "models/merged")

    # Check adapters exist
    if not Path(adapter_dir).exists():
        print(f"Error: No adapters found at {adapter_dir}")
        print("Run training first: python scripts/03_train.py")
        sys.exit(1)

    # Step 1: Fuse adapters into base model
    print("=" * 60)
    print("Step 1: Fusing LoRA adapters into base model...")
    print("=" * 60)

    fuse_cmd = [
        sys.executable, "-m", "mlx_lm.fuse",
        "--model", model_name,
        "--adapter-path", adapter_dir,
        "--save-path", merged_dir,
    ]
    if args.de_quantize:
        fuse_cmd.append("--de-quantize")

    print(f"Command: {' '.join(fuse_cmd)}\n")
    result = subprocess.run(fuse_cmd)
    if result.returncode != 0:
        print("Error: Fuse failed")
        sys.exit(1)

    print(f"\nFused model saved to: {merged_dir}")

    # Step 2: Export to GGUF (optional)
    if args.gguf:
        print("\n" + "=" * 60)
        print("Step 2: Exporting to GGUF...")
        print("=" * 60)

        gguf_path = "models/hard-truth.gguf"
        gguf_cmd = [
            sys.executable, "-m", "mlx_lm.fuse",
            "--model", model_name,
            "--adapter-path", adapter_dir,
            "--gguf-path", gguf_path,
        ]
        if args.de_quantize:
            gguf_cmd.append("--de-quantize")

        print(f"Command: {' '.join(gguf_cmd)}\n")
        result = subprocess.run(gguf_cmd)
        if result.returncode != 0:
            print("Warning: Direct GGUF export failed.")
            print("You may need to convert manually using llama.cpp:")
            print(f"  python llama.cpp/convert_hf_to_gguf.py {merged_dir} --outfile {gguf_path}")
        else:
            print(f"\nGGUF saved to: {gguf_path}")

            # Generate Modelfile for Ollama
            modelfile_path = "Modelfile"
            with open(modelfile_path, "w") as f:
                f.write(MODELFILE_TEMPLATE.format(gguf_path=gguf_path))

            print(f"Ollama Modelfile saved to: {modelfile_path}")
            print("\nTo use with Ollama:")
            print("  ollama create hard-truth -f Modelfile")
            print("  ollama run hard-truth")

    print("\nExport complete!")
    print("\nTo chat with the fused MLX model:")
    print("  python scripts/06_chat.py --model models/merged")


if __name__ == "__main__":
    main()
