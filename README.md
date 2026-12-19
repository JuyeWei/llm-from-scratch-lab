# llm-from-scratch-lab

Hands-on implementations of core deep learning and language modeling building blocks in Python and PyTorch.

## Roadmap

- **Week 1**: Math intuition & NumPy numerical verification (`notebooks/w1_math_intuition.py`)
- **Week 2**: Scalar autograd engine & MLP (`src/micrograd/`)
- **Week 3–4**: Character-level language models (`src/makemore/`), activation/gradient diagnostics, and FastAPI inference wrapper
- **Week 5–8**: `minGPT` implemented from scratch in pure PyTorch

## Setup

This project uses [`uv`](https://docs.astral.sh/uv/) for dependency and environment management.

```bash
uv sync
```

## Running Tests

```bash
uv run pytest
```
