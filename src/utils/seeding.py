"""Global seeding for reproducible experiments."""

import random

import numpy as np
import torch


def seed_everything(seed: int) -> None:
    """Seed Python's, NumPy's and PyTorch's global random generators.

    Components in this project already take their own seeds; this covers any code,
    including third-party code, that falls back on the global generators.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
