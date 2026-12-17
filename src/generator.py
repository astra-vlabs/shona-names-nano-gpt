"""Name generation with anti-hallucination filtering."""

import torch
from src.model import ShonaGPT
from src.tokenizer import CharTokenizer
from src.validator import NameValidator


@torch.no_grad()
def generate_names(
    model: ShonaGPT,
    tokenizer: CharTokenizer,
    validator: NameValidator,
    num_names: int = 20,
    temperature: float = 0.8,
    top_k: int = 0,
    top_p: float = 0.9,
    max_attempts: int = 500,
    device: torch.device = torch.device("cpu"),
) -> list[tuple[str, str]]:
    """Generate validated Shona names.

    Returns list of (name, status) tuples where status is the validation reason.
    Generates up to max_attempts candidates and filters to num_names valid ones.
    """
    model.eval()
    results: list[tuple[str, str]] = []
    attempts = 0

    while len(results) < num_names and attempts < max_attempts:
        name = _sample_one(model, tokenizer, temperature, top_k, top_p, device)
        attempts += 1

        if not name:
            continue

        # Deduplicate within this batch
        if any(r[0].lower() == name.lower() for r in results):
            continue

        is_valid, reason = validator.validate(name)
        if is_valid:
            results.append((name, reason))

    return results


def _sample_one(
    model: ShonaGPT,
    tokenizer: CharTokenizer,
    temperature: float,
    top_k: int,
    top_p: float,
    device: torch.device,
) -> str:
    """Sample a single name from the model."""
    idx = torch.tensor([[tokenizer.bos_id]], dtype=torch.long, device=device)
    block_size = model.config.block_size

    for _ in range(block_size - 1):
        logits, _ = model(idx[:, -block_size:])
        logits = logits[:, -1, :] / temperature

        # Mask out PAD token - never generate padding
        logits[:, tokenizer.pad_id] = float("-inf")
        # Mask out BOS - only EOS can end generation
        logits[:, tokenizer.bos_id] = float("-inf")

        # Top-k filtering
        if top_k > 0:
            top_k_val = min(top_k, logits.size(-1))
            indices_to_remove = logits < torch.topk(logits, top_k_val)[0][:, -1:]
            logits[indices_to_remove] = float("-inf")

        # Top-p (nucleus) filtering
        if top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(logits, descending=True)
            cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
            sorted_mask = cumulative_probs - torch.softmax(sorted_logits, dim=-1) >= top_p
            sorted_logits[sorted_mask] = float("-inf")
            logits = sorted_logits.scatter(1, sorted_indices, sorted_logits)

        probs = torch.softmax(logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)

        if next_token.item() == tokenizer.eos_id:
            break

        idx = torch.cat([idx, next_token], dim=1)

    # Decode (skip BOS at position 0)
    tokens = idx[0].tolist()[1:]
    name = tokenizer.decode(tokens)
    return name.title() if name else ""
