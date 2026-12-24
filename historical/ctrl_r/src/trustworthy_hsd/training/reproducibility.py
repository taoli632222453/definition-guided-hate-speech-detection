"""Strict reproducibility and deterministic DataLoader seeding."""

from __future__ import annotations

import random

import numpy as np
import torch


def seed_worker_from_torch_initial_seed(worker_id: int) -> None:
    """Seed Python and NumPy from the worker seed assigned by PyTorch."""
    del worker_id
    seed = torch.initial_seed() % (2**32)
    random.seed(seed)
    np.random.seed(seed)


def make_dataloader_generator(seed: int) -> torch.Generator:
    if type(seed) is not int or seed < 0:
        raise ValueError("DataLoader seed must be a non-negative integer")
    return torch.Generator().manual_seed(seed)


def configure_strict_reproducibility(seed: int) -> torch.Generator:
    """Seed every applicable RNG and fail if deterministic mode cannot be requested."""
    if type(seed) is not int or seed < 0:
        raise ValueError("run seed must be a non-negative integer")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)
    try:
        torch.use_deterministic_algorithms(True)
    except Exception as exc:  # pragma: no cover - backend-dependent failure path
        raise RuntimeError("STRICT_REPRODUCIBILITY is unsupported by this backend") from exc
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    return make_dataloader_generator(seed)
