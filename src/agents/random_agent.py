"""Uniformly random baseline policy."""

import numpy as np

from agents.base_agent import BaseAgent
from environments.grid_world import ACTION_DELTAS


class RandomAgent(BaseAgent):
    """Selects uniformly from the GridWorld action space."""

    def __init__(self, seed: int | None = None) -> None:
        self._rng = np.random.default_rng(seed)

    def act(self, _observation: np.ndarray) -> int:
        return int(self._rng.integers(len(ACTION_DELTAS)))

    def reset(self, seed: int | None = None) -> None:
        self._rng = np.random.default_rng(seed)
