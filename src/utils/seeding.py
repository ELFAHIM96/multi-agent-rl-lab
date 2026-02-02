"""Seeding for reproducible experiments."""

import random

import numpy as np
import torch

# Training resets the environment with seeds below this bound and evaluation with
# seeds above it, so an evaluation episode never repeats a training episode.
TRAINING_SEED_BOUND = 2**31


def seed_everything(seed: int) -> None:
    """Seed Python's, NumPy's and PyTorch's global random generators.

    Components in this project already take their own seeds; this covers any code,
    including third-party code, that falls back on the global generators.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def spawn_seeds(seed: int | None, count: int) -> list[int]:
    """Derive ``count`` independent integer seeds from ``seed``.

    The same ``seed`` always gives the same list; ``None`` gives fresh, unreproducible
    seeds.
    """
    return [int(child.generate_state(1)[0]) for child in np.random.SeedSequence(seed).spawn(count)]
