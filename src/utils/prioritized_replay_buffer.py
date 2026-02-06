"""Prioritized experience replay (Schaul et al., 2016), proportional variant."""

import numpy as np
import torch

from utils.replay_buffer import ReplayBatch, ReplayBuffer, SeedLike
from utils.schedules import linear_schedule


class PrioritizedReplayBuffer(ReplayBuffer):
    """Replay buffer that samples transitions in proportion to their TD error.

    Transition ``i`` has priority ``p_i = (|delta_i| + epsilon) ** alpha``, where
    ``delta_i`` is its latest TD error, and is sampled with probability
    ``P(i) = p_i / sum_k p_k``. A new transition gets the highest priority seen so
    far, so it is replayed at least once before its TD error is known.

    Sampling by priority biases the expected update, which importance-sampling
    weights ``w_i = (N * P(i)) ** -beta`` correct. They are divided by the largest
    possible weight (that of the least likely stored transition), so they only ever
    scale updates down. ``beta`` rises linearly to 1, full correction, over
    ``beta_annealing_steps`` calls to :meth:`sample`.

    Storage, :meth:`add` and the batch format are those of :class:`ReplayBuffer`.
    Sampling computes the probabilities of all stored transitions, ``O(capacity)``
    per batch, which is cheap for buffers of tens of thousands of transitions; a
    sum tree would make it ``O(log capacity)`` for much larger ones.
    """

    def __init__(
        self,
        capacity: int,
        alpha: float = 0.6,
        beta: float = 0.4,
        beta_annealing_steps: int = 10_000,
        epsilon: float = 1e-6,
        seed: SeedLike = None,
    ) -> None:
        """Create an empty buffer.

        Args:
            capacity: Maximum number of transitions kept in memory.
            alpha: How strongly priorities shape sampling: 0 is uniform, 1 fully
                proportional to the TD error.
            beta: Initial strength of the importance-sampling correction, in [0, 1].
            beta_annealing_steps: Number of :meth:`sample` calls over which ``beta``
                rises linearly to 1; 0 starts at 1.
            epsilon: Added to every absolute TD error so no transition has zero
                probability.
            seed: Seed for the sampling random generator.
        """
        super().__init__(capacity, seed=seed)
        checks = {
            "alpha must be non-negative": alpha >= 0,
            "beta must be in [0, 1]": 0 <= beta <= 1,
            "beta_annealing_steps must be non-negative": beta_annealing_steps >= 0,
            "epsilon must be positive": epsilon > 0,
        }
        for message, valid in checks.items():
            if not valid:
                raise ValueError(message)

        self.alpha = alpha
        self.initial_beta = beta
        self.beta_annealing_steps = beta_annealing_steps
        self.epsilon = epsilon
        self.num_samples = 0
        self._priorities = np.zeros(capacity, dtype=np.float64)
        self._max_priority = 1.0

    @property
    def beta(self) -> float:
        """Importance-sampling exponent used by the next :meth:`sample` call."""
        return linear_schedule(self.initial_beta, 1.0, self.beta_annealing_steps, self.num_samples)

    def add(
        self,
        observation: np.ndarray,
        action: int,
        reward: float,
        next_observation: np.ndarray,
        terminated: bool,
        truncated: bool,
    ) -> None:
        """Store one transition with the highest priority seen so far."""
        index = self._next_index
        super().add(observation, action, reward, next_observation, terminated, truncated)
        self._priorities[index] = self._max_priority

    def probabilities(self) -> np.ndarray:
        """Sampling probability of each stored transition, in storage order."""
        priorities = self._priorities[: len(self)]
        return priorities / priorities.sum()

    def sample(self, batch_size: int, device: torch.device | str = "cpu") -> ReplayBatch:
        """Sample ``batch_size`` transitions by priority, with replacement.

        The batch carries the importance-sampling ``weights`` of its transitions and
        their buffer ``indices``; pass the indices with the new TD errors to
        :meth:`update_priorities` after learning from the batch.
        """
        self._check_batch_size(batch_size)
        probabilities = self.probabilities()
        indices = self._rng.choice(len(self), size=batch_size, p=probabilities)

        beta = self.beta
        weights = (len(self) * probabilities[indices]) ** -beta
        weights /= (len(self) * probabilities.min()) ** -beta
        self.num_samples += 1

        batch = self._batch(indices, device)
        return batch._replace(
            weights=torch.as_tensor(weights, dtype=torch.float32, device=device),
            indices=indices,
        )

    def update_priorities(self, indices: np.ndarray, td_errors: np.ndarray) -> None:
        """Set the priorities of the transitions at ``indices`` from their TD errors."""
        td_errors = np.asarray(td_errors, dtype=np.float64)
        if td_errors.shape != np.shape(indices):
            raise ValueError(f"got {td_errors.size} TD errors for {np.size(indices)} transitions")
        priorities = (np.abs(td_errors) + self.epsilon) ** self.alpha
        self._priorities[indices] = priorities
        self._max_priority = max(self._max_priority, float(priorities.max()))
