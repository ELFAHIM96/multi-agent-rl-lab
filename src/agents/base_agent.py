"""Shared interface for agents operating in GridWorld."""

from abc import ABC, abstractmethod

import numpy as np


class BaseAgent(ABC):
    """Interface implemented by policies that select one action per observation."""

    @abstractmethod
    def act(self, observation: np.ndarray) -> int:
        """Return a discrete action for an agent's observation."""

    def reset(self, seed: int | None = None) -> None:  # noqa: B027 - optional hook
        """Reset episode-specific state; deterministic agents can leave this unchanged."""
