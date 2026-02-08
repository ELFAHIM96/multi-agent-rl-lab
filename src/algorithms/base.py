"""Interface shared by the multi-agent DQN algorithms, and helpers they reuse."""

from collections.abc import Mapping
from typing import Any, Protocol, Self

import numpy as np
from gymnasium import spaces
from pettingzoo import ParallelEnv

from agents.dqn_agent import DQNAgent


class MultiAgentDQN(Protocol):
    """What the trainer, checkpoints and evaluation need from a multi-agent DQN.

    :class:`algorithms.IndependentDQN` and :class:`algorithms.ParameterSharingDQN`
    satisfy it. Dictionaries are keyed by environment agent name and follow the
    PettingZoo Parallel API.
    """

    @property
    def agents(self) -> list[str]:
        """Names of the agents the algorithm controls."""
        ...

    def __getitem__(self, agent: str) -> DQNAgent:
        """Return the learner that acts for ``agent``."""
        ...

    def train(self, mode: bool = True) -> Self:
        """Switch to training mode (exploration), or evaluation mode with ``mode=False``."""
        ...

    def eval(self) -> Self:
        """Switch to evaluation mode: greedy actions, no exploration."""
        ...

    def act(self, observations: Mapping[str, np.ndarray]) -> dict[str, int]:
        """Return an action for every agent in ``observations``."""
        ...

    def observe(
        self,
        observations: Mapping[str, np.ndarray],
        actions: Mapping[str, int],
        rewards: Mapping[str, float],
        next_observations: Mapping[str, np.ndarray],
        terminations: Mapping[str, bool],
        truncations: Mapping[str, bool],
    ) -> None:
        """Store the transition of every agent in ``actions``."""
        ...

    def update(self) -> dict[str, float | None]:
        """Run one learning step per learner and return each learner's loss."""
        ...

    def state_dict(self) -> dict[str, dict[str, Any]]:
        """Return the learned state of every learner, for checkpoints."""
        ...

    def load_state_dict(self, state: Mapping[str, dict[str, Any]]) -> None:
        """Restore a state produced by :meth:`state_dict`."""
        ...

    def reset(self, seed: int | None = None) -> None:
        """Reseed exploration from ``seed``; learned state is kept."""
        ...


def space_dimensions(env: ParallelEnv, agent: str) -> tuple[int, int]:
    """Return ``agent``'s observation length and number of actions.

    Raises:
        ValueError: If the agent does not have a one-dimensional ``Box`` observation
            space and a ``Discrete`` action space, the spaces DQN supports.
    """
    observation_space = env.observation_space(agent)
    action_space = env.action_space(agent)
    if not isinstance(action_space, spaces.Discrete):
        raise ValueError(f"{agent} must have a Discrete action space")
    if not isinstance(observation_space, spaces.Box) or len(observation_space.shape) != 1:
        raise ValueError(f"{agent} must have a one-dimensional Box observation space")
    return observation_space.shape[0], int(action_space.n)


def count_parameters(algorithm: MultiAgentDQN) -> int:
    """Number of trainable parameters in the online networks of distinct learners.

    Agents that share a learner count it once; target networks are not counted.
    """
    learners = {id(algorithm[agent]): algorithm[agent] for agent in algorithm.agents}
    return sum(
        parameter.numel()
        for learner in learners.values()
        for parameter in learner.online_network.parameters()
        if parameter.requires_grad
    )
