"""Independent DQN: one separate DQN learner per agent of a multi-agent environment."""

from collections.abc import Mapping
from typing import Any, Self

import numpy as np
import torch
from gymnasium import spaces
from pettingzoo import ParallelEnv

from agents.dqn_agent import DQNAgent, DQNConfig


class IndependentDQN:
    """Coordinates one :class:`DQNAgent` per environment agent.

    Every learner keeps its own online network, target network, optimiser and replay
    buffer, and treats the other agents as part of the environment. This class only
    routes per-agent data from the PettingZoo Parallel API to the right learner; all
    DQN logic, including termination and truncation handling, lives in ``DQNAgent``.

    Typical use inside a training loop::

        actions = idqn.act(observations)
        next_observations, rewards, terminations, truncations, _ = env.step(actions)
        idqn.observe(observations, actions, rewards, next_observations,
                     terminations, truncations)
        losses = idqn.update()
    """

    def __init__(self, learners: Mapping[str, DQNAgent]) -> None:
        """Wrap existing learners, keyed by environment agent name."""
        if not learners:
            raise ValueError("learners must not be empty")
        self._learners = dict(learners)

    @classmethod
    def from_env(
        cls,
        env: ParallelEnv,
        config: DQNConfig | None = None,
        seed: int | None = None,
        device: torch.device | str = "cpu",
    ) -> Self:
        """Create one learner for each of ``env.possible_agents``.

        Args:
            env: Environment with flat ``Box`` observations and ``Discrete`` actions.
            config: Hyperparameters shared by all learners.
            seed: Seed from which each learner's own seed is derived, so learners are
                reproducible yet start from different weights and explore differently.
            device: Device holding every learner's networks.
        """
        agent_seeds = np.random.SeedSequence(seed).spawn(len(env.possible_agents))
        learners = {}
        for agent, agent_seed in zip(env.possible_agents, agent_seeds, strict=True):
            observation_space = env.observation_space(agent)
            action_space = env.action_space(agent)
            if not isinstance(action_space, spaces.Discrete):
                raise ValueError(f"{agent} must have a Discrete action space")
            if not isinstance(observation_space, spaces.Box) or len(observation_space.shape) != 1:
                raise ValueError(f"{agent} must have a one-dimensional Box observation space")

            learners[agent] = DQNAgent(
                observation_dim=observation_space.shape[0],
                num_actions=int(action_space.n),
                config=config,
                seed=int(agent_seed.generate_state(1)[0]),
                device=device,
            )
        return cls(learners)

    @property
    def agents(self) -> list[str]:
        """Names of the agents that have a learner."""
        return list(self._learners)

    def __getitem__(self, agent: str) -> DQNAgent:
        """Return the learner of ``agent``."""
        return self._learners[agent]

    def train(self, mode: bool = True) -> Self:
        """Put every learner in training mode, or evaluation mode with ``mode=False``."""
        for learner in self._learners.values():
            learner.train(mode)
        return self

    def eval(self) -> Self:
        """Put every learner in evaluation mode: greedy actions, no exploration."""
        return self.train(False)

    def act(self, observations: Mapping[str, np.ndarray]) -> dict[str, int]:
        """Select an action for every agent in ``observations`` from its own observation."""
        return {
            agent: self._learners[agent].act(observation)
            for agent, observation in observations.items()
        }

    def observe(
        self,
        observations: Mapping[str, np.ndarray],
        actions: Mapping[str, int],
        rewards: Mapping[str, float],
        next_observations: Mapping[str, np.ndarray],
        terminations: Mapping[str, bool],
        truncations: Mapping[str, bool],
    ) -> None:
        """Store each acting agent's transition in that agent's own replay buffer.

        ``observations`` comes from the previous ``reset``/``step`` and the remaining
        dictionaries from ``step``. Each agent's own ``terminated`` and ``truncated``
        flags are stored, so its Bellman target stops bootstrapping only when that
        agent's episode terminated.
        """
        for agent, action in actions.items():
            self._learners[agent].observe(
                observation=observations[agent],
                action=action,
                reward=rewards[agent],
                next_observation=next_observations[agent],
                terminated=terminations[agent],
                truncated=truncations[agent],
            )

    def update(self) -> dict[str, float | None]:
        """Run one independent learning step per agent and return each agent's loss.

        A loss is ``None`` while that agent's buffer is still below the threshold
        for learning.
        """
        return {agent: learner.update() for agent, learner in self._learners.items()}

    def state_dict(self) -> dict[str, dict[str, Any]]:
        """Return every learner's :meth:`DQNAgent.state_dict`, keyed by agent name."""
        return {agent: learner.state_dict() for agent, learner in self._learners.items()}

    def load_state_dict(self, state: Mapping[str, dict[str, Any]]) -> None:
        """Restore a state produced by :meth:`state_dict` for exactly the same agents."""
        if set(state) != set(self._learners):
            raise ValueError(
                f"checkpoint agents {sorted(state)} do not match {sorted(self._learners)}"
            )
        for agent, learner in self._learners.items():
            learner.load_state_dict(state[agent])

    def reset(self, seed: int | None = None) -> None:
        """Reseed every learner's exploration from ``seed``; learned state is kept."""
        if seed is None:
            return
        agent_seeds = np.random.SeedSequence(seed).spawn(len(self._learners))
        for learner, agent_seed in zip(self._learners.values(), agent_seeds, strict=True):
            learner.reset(seed=int(agent_seed.generate_state(1)[0]))
