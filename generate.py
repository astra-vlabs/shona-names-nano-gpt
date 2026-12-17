"""Generate Shona names from a trained ShonaGPT checkpoint."""

import argparse
import os
from datetime import datetime
import torch

from src.config import ModelConfig
from src.data import load_and_clean_names
from src.tokenizer import CharTokenizer
from src.model import ShonaGPT
from src.validator import NameValidator
from src.generator import generate_names


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Shona names with ShonaGPT")
    parser.add_argument("--checkpoint", default="checkpoints/best.pt", help="Path to model checkpoint")
    parser.add_argument("--vocab", default="checkpoints/vocab.txt", help="Path to vocab file")
    parser.add_argument("--num", type=int, default=20, help="Number of names to generate")
    parser.add_argument("--temperature", type=float, default=0.8, help="Sampling temperature (0.1-1.5)")
    parser.add_argument("--top-k", type=int, default=0, help="Top-k filtering (0=disabled)")
    parser.add_argument("--top-p", type=float, default=0.9, help="Top-p nucleus filtering")
    parser.add_argument("--show-rejected", action="store_true", help="Also show rejected names")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load tokenizer
    tokenizer = CharTokenizer()
    tokenizer.load(args.vocab)

    # Load model
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    config: ModelConfig = checkpoint["config"]
    model = ShonaGPT(config)
    model.load_state_dict(checkpoint["model"])
    model.to(device)
    model.eval()
    print(f"Loaded checkpoint from step {checkpoint['step']} (val_loss={checkpoint['val_loss']:.4f})")

    # Build validator from training data
    training_names = load_and_clean_names("shona_names.txt")
    validator = NameValidator(training_names)

    # Generate
    print(f"\n--- Generating {args.num} Shona names (temp={args.temperature}) ---\n")
    results = generate_names(
        model=model,
        tokenizer=tokenizer,
        validator=validator,
        num_names=args.num,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        device=device,
    )

    for i, (name, status) in enumerate(results, 1):
        print(f"  {i:2d}. {name:<25s} [{status}]")

    print(f"\nGenerated {len(results)} valid names")

    # Save to timestamped file
    os.makedirs("generated", exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = f"generated/names_{timestamp}.txt"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(f"# ShonaGPT Generated Names\n")
        f.write(f"# Timestamp: {datetime.now().isoformat()}\n")
        f.write(f"# Temperature: {args.temperature}\n")
        f.write(f"# Checkpoint: {args.checkpoint} (step {checkpoint['step']})\n")
        f.write(f"# Count: {len(results)}\n\n")
        for name, status in results:
            f.write(f"{name}\n")
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
