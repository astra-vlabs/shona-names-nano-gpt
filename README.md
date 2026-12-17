# Shona Names Nano-GPT

A tiny character-level GPT (3 layers, 4 heads, 64-dim embeddings) in PyTorch that learns Shona naming patterns and generates new names. It trains in minutes on a CPU. A phonotactic validator rejects invalid generations.

For the larger variant with corpus tooling, see [shona-names-gpt](https://github.com/astra-vlabs/shona-names-gpt).

## Setup

```bash
pip install -r requirements.txt
```

## Usage

```bash
python train.py       # train on shona_names.txt
python generate.py    # sample new names
python test.py        # run checks
```

## Layout

```
src/         config, data, dataset, model, tokenizer, trainer, generator, validator
diagrams/    architecture, data pipeline and training-curve figures
shona_names.txt   training names
```

Trained checkpoints are not committed. Run `train.py` to create them.
