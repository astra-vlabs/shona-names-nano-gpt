"""PyTorch dataset for batched name training."""

import torch
from torch.utils.data import Dataset
from src.tokenizer import CharTokenizer


class NameDataset(Dataset):
    """Dataset that returns (input, target) pairs for next-token prediction."""

    def __init__(self, names: list[str], tokenizer: CharTokenizer, block_size: int):
        self.tokenizer = tokenizer
        self.block_size = block_size
        self.data: list[list[int]] = []
        for name in names:
            encoded = tokenizer.encode(name)
            if len(encoded) <= block_size + 1:  # +1 because we need input and target
                self.data.append(encoded)

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        tokens = self.data[idx]
        # Pad to block_size + 1
        padded = tokens + [self.tokenizer.pad_id] * (self.block_size + 1 - len(tokens))
        x = torch.tensor(padded[:-1], dtype=torch.long)
        y = torch.tensor(padded[1:], dtype=torch.long)
        return x, y
