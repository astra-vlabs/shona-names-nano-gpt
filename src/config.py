from dataclasses import dataclass


@dataclass
class ModelConfig:
    vocab_size: int = 0  # set from data
    block_size: int = 32  # max sequence length (longest Shona name ~20 chars + BOS/EOS)
    n_layer: int = 3
    n_head: int = 4
    n_embd: int = 64
    dropout: float = 0.1


@dataclass
class TrainConfig:
    batch_size: int = 64
    learning_rate: float = 1e-3
    weight_decay: float = 0.1
    max_steps: int = 3000
    warmup_steps: int = 100
    eval_interval: int = 500
    eval_steps: int = 20
    checkpoint_dir: str = "checkpoints"
    seed: int = 42
