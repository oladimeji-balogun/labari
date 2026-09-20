"""Report the Python/torch/transformers environment and exercise the selected device.

Run with `uv run python scripts/check_device.py` after `make setup-train`.
"""

import sys


def main() -> None:
    print(f"Python: {sys.version.split()[0]}")

    import torch

    print(f"torch: {torch.__version__}")

    import transformers

    print(f"transformers: {transformers.__version__}")

    mps_available = torch.backends.mps.is_available()
    print(f"MPS available: {mps_available}")

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif mps_available:
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Selected device: {device}")

    x = torch.randn(4, 4, dtype=torch.float32, device=device)
    y = x @ x
    print(f"Tiny matmul on {device} ok, result sum: {y.sum().item():.4f}")


if __name__ == "__main__":
    main()
