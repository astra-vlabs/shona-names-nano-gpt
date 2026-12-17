"""Train ShonaGPT on the Shona names dataset."""

import random
import torch

from src.config import ModelConfig, TrainConfig
from src.data import load_and_clean_names
from src.tokenizer import CharTokenizer
from src.dataset import NameDataset
from src.model import ShonaGPT
from src.trainer import train


def main() -> None:
    train_config = TrainConfig()
    random.seed(train_config.seed)
    torch.manual_seed(train_config.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load and preprocess data
    names = load_and_clean_names("shona_names.txt")
    random.shuffle(names)
    print(f"Loaded {len(names)} unique names")

    # Train/val split (90/10)
    split = int(0.9 * len(names))
    train_names = names[:split]
    val_names = names[split:]
    print(f"Train: {len(train_names)}, Val: {len(val_names)}")

    # Build tokenizer
    tokenizer = CharTokenizer()
    tokenizer.build_from_names(names)
    print(f"Vocab size: {tokenizer.vocab_size}")

    # Create model
    model_config = ModelConfig(vocab_size=tokenizer.vocab_size)
    model = ShonaGPT(model_config)
    print(f"Model parameters: {model.count_parameters():,}")

    # Create datasets
    train_dataset = NameDataset(train_names, tokenizer, model_config.block_size)
    val_dataset = NameDataset(val_names, tokenizer, model_config.block_size)
    print(f"Train sequences: {len(train_dataset)}, Val sequences: {len(val_dataset)}")

    # Train
    train(model, train_dataset, val_dataset, tokenizer, train_config, device)

    # Save tokenizer alongside checkpoint
    tokenizer.save("checkpoints/vocab.txt")
    print("Saved tokenizer to checkpoints/vocab.txt")


if __name__ == "__main__":
    main()
