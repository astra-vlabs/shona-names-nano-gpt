"""Training loop with evaluation, checkpointing, and learning rate scheduling."""

import os
import torch
from torch.utils.data import DataLoader
from src.config import ModelConfig, TrainConfig
from src.model import ShonaGPT
from src.dataset import NameDataset
from src.tokenizer import CharTokenizer


def get_lr(step: int, config: TrainConfig) -> float:
    """Cosine learning rate schedule with linear warmup."""
    if step < config.warmup_steps:
        return config.learning_rate * (step + 1) / config.warmup_steps
    decay_ratio = (step - config.warmup_steps) / (config.max_steps - config.warmup_steps)
    decay_ratio = min(decay_ratio, 1.0)
    coeff = 0.5 * (1.0 + __import__("math").cos(__import__("math").pi * decay_ratio))
    return config.learning_rate * max(coeff, 0.1)


@torch.no_grad()
def evaluate(model: ShonaGPT, val_loader: DataLoader, device: torch.device, steps: int) -> float:
    """Evaluate model on validation set."""
    model.eval()
    total_loss = 0.0
    count = 0
    for i, (x, y) in enumerate(val_loader):
        if i >= steps:
            break
        x, y = x.to(device), y.to(device)
        _, loss = model(x, y)
        total_loss += loss.item()
        count += 1
    model.train()
    return total_loss / max(count, 1)


def train(
    model: ShonaGPT,
    train_dataset: NameDataset,
    val_dataset: NameDataset,
    tokenizer: CharTokenizer,
    config: TrainConfig,
    device: torch.device,
) -> ShonaGPT:
    """Run the full training loop."""
    os.makedirs(config.checkpoint_dir, exist_ok=True)

    train_loader = DataLoader(
        train_dataset, batch_size=config.batch_size, shuffle=True, drop_last=True
    )
    val_loader = DataLoader(val_dataset, batch_size=config.batch_size, shuffle=False)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
        betas=(0.9, 0.99),
    )

    model.to(device)
    model.train()

    best_val_loss = float("inf")
    step = 0
    data_iter = iter(train_loader)

    while step < config.max_steps:
        # Get next batch, cycling through dataset
        try:
            x, y = next(data_iter)
        except StopIteration:
            data_iter = iter(train_loader)
            x, y = next(data_iter)

        x, y = x.to(device), y.to(device)

        # Set learning rate
        lr = get_lr(step, config)
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        # Forward + backward
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        # Logging
        if step % 50 == 0:
            print(f"step {step:5d}/{config.max_steps} | loss {loss.item():.4f} | lr {lr:.2e}")

        # Evaluation
        if step > 0 and step % config.eval_interval == 0:
            val_loss = evaluate(model, val_loader, device, config.eval_steps)
            print(f"  -> val loss: {val_loss:.4f}")

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                path = os.path.join(config.checkpoint_dir, "best.pt")
                torch.save(
                    {
                        "model": model.state_dict(),
                        "config": model.config,
                        "step": step,
                        "val_loss": val_loss,
                    },
                    path,
                )
                print(f"  -> saved best checkpoint (val_loss={val_loss:.4f})")

        step += 1

    # Save final checkpoint
    path = os.path.join(config.checkpoint_dir, "final.pt")
    torch.save(
        {
            "model": model.state_dict(),
            "config": model.config,
            "step": step,
            "val_loss": best_val_loss,
        },
        path,
    )
    print(f"Training complete. Best val loss: {best_val_loss:.4f}")
    return model
