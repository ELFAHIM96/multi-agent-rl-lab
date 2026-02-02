"""The episode loop shared by training, evaluation and visualisation.

Having one loop keeps one definition of an episode's outcome: an agent's return is
the sum of its rewards, the episode reward is the return averaged over agents, and
the episode succeeds when every agent terminated rather than being truncated.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np
from pettingzoo import ParallelEnv


@dataclass(frozen=True)
class Step:
    """One simultaneous environment step, as passed to a :func:`play_episode` callback."""

    observations: Mapping[str, np.ndarray]
    actions: Mapping[str, int]
    rewards: Mapping[str, float]
    next_observations: Mapping[str, np.ndarray]
    terminations: Mapping[str, bool]
    truncations: Mapping[str, bool]


StepCallback = Callable[[Step], None]
ActFunction = Callable[[Mapping[str, np.ndarray]], Mapping[str, int]]


@dataclass(frozen=True)
class EpisodeOutcome:
    """Result of one episode.

    Attributes:
        returns: Sum of each agent's rewards.
        length: Environment steps taken.
        success: Whether every agent's episode terminated rather than being truncated.
    """

    returns: dict[str, float]
    length: int
    success: bool

    @property
    def reward(self) -> float:
        """Return averaged over agents."""
        return sum(self.returns.values()) / len(self.returns)


def play_episode(
    env: ParallelEnv, act: ActFunction, seed: int | None, on_step: StepCallback | None = None
) -> EpisodeOutcome:
    """Reset ``env`` with ``seed`` and play one episode to its end.

    Args:
        env: A PettingZoo Parallel environment.
        act: Maps the observations of the agents still in the episode to their actions;
            all of them act at the same time.
        seed: Environment seed of the episode.
        on_step: Called with every :class:`Step` after it happens, for example to store
            transitions and learn, or to record a trajectory.
    """
    observations, _ = env.reset(seed=seed)
    returns = dict.fromkeys(env.possible_agents, 0.0)
    terminated_agents: set[str] = set()
    length = 0

    while env.agents:
        actions = act({agent: observations[agent] for agent in env.agents})
        next_observations, rewards, terminations, truncations, _ = env.step(actions)
        if on_step is not None:
            on_step(
                Step(observations, actions, rewards, next_observations, terminations, truncations)
            )
        length += 1
        for agent, reward in rewards.items():
            returns[agent] += reward
        terminated_agents.update(agent for agent, done in terminations.items() if done)
        observations = next_observations

    return EpisodeOutcome(returns, length, terminated_agents == set(env.possible_agents))
