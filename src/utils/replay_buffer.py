"""Experience replay buffers for single-agent and independent multi-agent learning."""

from collections.abc import Iterable, Mapping
from typing import NamedTuple

import numpy as np
import torch

SeedLike = int | np.random.SeedSequence | None


class ReplayBatch(NamedTuple):
    """A batch of transitions as PyTorch tensors.

    Shapes, for a batch of size ``B`` and observations of shape ``obs_shape``:

    - ``observations`` and ``next_observations``: ``(B, *obs_shape)``, ``float32``
    - ``actions``: ``(B,)``, ``int64`` (ready for ``Tensor.gather`` and losses)
    - ``rewards``, ``terminated`` and ``truncated``: ``(B,)``, ``float32``

    ``terminated`` and ``truncated`` are ``1.0`` when the flag was set and ``0.0`` otherwise,
    so a TD target can be written as ``rewards + gamma * (1 - terminated) * next_value``.

    Uniform sampling leaves ``weights`` and ``indices`` as ``None``. Prioritized sampling
    sets ``weights`` to the ``(B,)`` ``float32`` importance-sampling weights and
    ``indices`` to the buffer slots sampled, for updating their priorities afterwards.
    """

    observations: torch.Tensor
    actions: torch.Tensor
    rewards: torch.Tensor
    next_observations: torch.Tensor
    terminated: torch.Tensor
    truncated: torch.Tensor
    weights: torch.Tensor | None = None
    indices: np.ndarray | None = None


class ReplayBuffer:
    """Fixed-capacity circular buffer of transitions with uniform random sampling.

    Storage is allocated on the first call to :meth:`add`, using the shape of that
    observation; later observations must have the same shape. Once ``capacity``
    transitions are stored, each new transition overwrites the oldest one.
    """

    def __init__(self, capacity: int, seed: SeedLike = None) -> None:
        """Create an empty buffer.

        Args:
            capacity: Maximum number of transitions kept in memory.
            seed: Seed for the sampling random generator; the same seed and the same
                sequence of calls produce the same batches.
        """
        if capacity < 1:
            raise ValueError("capacity must be positive")

        self.capacity = capacity
        self._rng = np.random.default_rng(seed)
        self._size = 0
        self._next_index = 0
        self._observation_shape: tuple[int, ...] | None = None
        self._observations = np.empty(0, dtype=np.float32)
        self._next_observations = np.empty(0, dtype=np.float32)
        self._actions = np.empty(capacity, dtype=np.int64)
        self._rewards = np.empty(capacity, dtype=np.float32)
        self._terminated = np.empty(capacity, dtype=np.bool_)
        self._truncated = np.empty(capacity, dtype=np.bool_)

    def __len__(self) -> int:
        """Return the number of transitions currently stored."""
        return self._size

    @property
    def is_full(self) -> bool:
        """Whether the buffer holds ``capacity`` transitions."""
        return self._size == self.capacity

    def add(
        self,
        observation: np.ndarray,
        action: int,
        reward: float,
        next_observation: np.ndarray,
        terminated: bool,
        truncated: bool,
    ) -> None:
        """Store one transition, replacing the oldest one if the buffer is full."""
        observation = np.asarray(observation, dtype=np.float32)
        next_observation = np.asarray(next_observation, dtype=np.float32)

        if self._observation_shape is None:
            self._allocate_observations(observation.shape)
        for name, value in (("observation", observation), ("next_observation", next_observation)):
            if value.shape != self._observation_shape:
                raise ValueError(
                    f"{name} has shape {value.shape}, expected {self._observation_shape}"
                )

        index = self._next_index
        self._observations[index] = observation
        self._actions[index] = action
        self._rewards[index] = reward
        self._next_observations[index] = next_observation
        self._terminated[index] = terminated
        self._truncated[index] = truncated

        self._next_index = (index + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def sample(self, batch_size: int, device: torch.device | str = "cpu") -> ReplayBatch:
        """Sample ``batch_size`` distinct transitions uniformly at random.

        Args:
            batch_size: Number of transitions; must not exceed ``len(self)``.
            device: Device on which the returned tensors are placed.
        """
        self._check_batch_size(batch_size)
        indices = self._rng.choice(self._size, size=batch_size, replace=False)
        return self._batch(indices, device)

    def _check_batch_size(self, batch_size: int) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        if batch_size > self._size:
            raise ValueError(
                f"cannot sample {batch_size} transitions from a buffer holding {self._size}"
            )

    def _batch(self, indices: np.ndarray, device: torch.device | str) -> ReplayBatch:
        """Return the transitions stored at ``indices`` as tensors on ``device``."""
        return ReplayBatch(
            observations=_to_tensor(self._observations[indices], device),
            actions=_to_tensor(self._actions[indices], device),
            rewards=_to_tensor(self._rewards[indices], device),
            next_observations=_to_tensor(self._next_observations[indices], device),
            terminated=_to_tensor(self._terminated[indices].astype(np.float32), device),
            truncated=_to_tensor(self._truncated[indices].astype(np.float32), device),
        )

    def _allocate_observations(self, shape: tuple[int, ...]) -> None:
        self._observation_shape = shape
        self._observations = np.empty((self.capacity, *shape), dtype=np.float32)
        self._next_observations = np.empty((self.capacity, *shape), dtype=np.float32)


class MultiAgentReplayBuffer:
    """One independent :class:`ReplayBuffer` per agent, keyed by agent name.

    Each agent's buffer has its own storage and its own random generator. The
    generators are derived from a single ``seed``, so sampling is reproducible while
    agents still draw different indices.
    """

    def __init__(self, agents: Iterable[str], capacity: int, seed: int | None = None) -> None:
        """Create an empty buffer for each agent.

        Args:
            agents: Agent names, such as ``env.possible_agents``.
            capacity: Maximum number of transitions kept per agent.
            seed: Seed from which each agent's sampling generator is derived.
        """
        agent_names = list(agents)
        if not agent_names:
            raise ValueError("agents must not be empty")
        if len(set(agent_names)) != len(agent_names):
            raise ValueError("agent names must be unique")

        child_seeds = np.random.SeedSequence(seed).spawn(len(agent_names))
        self._buffers = {
            agent: ReplayBuffer(capacity, seed=child_seed)
            for agent, child_seed in zip(agent_names, child_seeds, strict=True)
        }

    @property
    def agents(self) -> list[str]:
        """Agent names, in the order they were given."""
        return list(self._buffers)

    def __getitem__(self, agent: str) -> ReplayBuffer:
        """Return the buffer of ``agent``."""
        return self._buffers[agent]

    def add(
        self,
        observations: Mapping[str, np.ndarray],
        actions: Mapping[str, int],
        rewards: Mapping[str, float],
        next_observations: Mapping[str, np.ndarray],
        terminations: Mapping[str, bool],
        truncations: Mapping[str, bool],
    ) -> None:
        """Store one transition for every agent in ``actions``.

        The arguments follow the PettingZoo Parallel API: ``observations`` comes from
        the previous ``reset``/``step`` and the remaining dictionaries from ``step``.
        """
        for agent, action in actions.items():
            self._buffers[agent].add(
                observation=observations[agent],
                action=action,
                reward=rewards[agent],
                next_observation=next_observations[agent],
                terminated=terminations[agent],
                truncated=truncations[agent],
            )

    def sample(self, batch_size: int, device: torch.device | str = "cpu") -> dict[str, ReplayBatch]:
        """Sample an independent batch of ``batch_size`` transitions for each agent."""
        return {
            agent: buffer.sample(batch_size, device=device)
            for agent, buffer in self._buffers.items()
        }


def _to_tensor(array: np.ndarray, device: torch.device | str) -> torch.Tensor:
    return torch.from_numpy(array).to(device)
