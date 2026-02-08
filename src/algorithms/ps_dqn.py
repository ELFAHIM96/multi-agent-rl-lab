"""Parameter-Sharing DQN: one DQN learner shared by every agent of a homogeneous team."""

from collections.abc import Mapping, Sequence
from typing import Any, Self

import numpy as np
import torch
from pettingzoo import ParallelEnv

from agents.dqn_agent import DQNAgent, DQNConfig
from algorithms.base import space_dimensions

# Key of the shared learner in losses and checkpoints.
SHARED = "shared"


class ParameterSharingDQN:
    """Every agent acts with, and learns into, one shared :class:`DQNAgent`.

    The agents share the learner's online and target Q-networks, its optimiser and
    its replay buffer (uniform or prioritized), so experience gathered by any agent
    trains the policy of all of them. Each agent still acts on its own local
    observation, and all active agents are evaluated in one batched forward pass.

    With ``agent_id_encoding: one_hot`` a one-hot agent index is appended to every
    observation, before acting and before storing, so the shared network can learn
    role-specific behaviour; with ``none`` it sees only the observation.

    Exploration follows the learner's epsilon schedule, advanced once per
    environment step, as in :class:`algorithms.IndependentDQN`. The shared replay
    buffer receives one transition per acting agent per step, so ``learning_starts``
    (a number of stored transitions) is reached sooner. Each :meth:`update` is one
    gradient step on one batch drawn from every agent's experience. Standard and
    Double DQN, dueling networks and prioritized replay come from the learner's
    :class:`DQNConfig`.
    """

    def __init__(self, agents: Sequence[str], learner: DQNAgent) -> None:
        """Share ``learner`` between ``agents``; prefer :meth:`from_env`.

        The learner's observation size must include the agent index when its
        ``config.agent_id_encoding`` is ``one_hot``.
        """
        agent_names = list(agents)
        if not agent_names:
            raise ValueError("agents must not be empty")
        if len(set(agent_names)) != len(agent_names):
            raise ValueError("agent names must be unique")
        self.learner = learner
        self._agents = agent_names
        self._agent_ids: np.ndarray | None = None
        if learner.config.agent_id_encoding == "one_hot":
            self._agent_ids = np.eye(len(agent_names), dtype=np.float32)
        self._agent_index = {agent: index for index, agent in enumerate(agent_names)}

    @classmethod
    def from_env(
        cls,
        env: ParallelEnv,
        config: DQNConfig | None = None,
        seed: int | None = None,
        device: torch.device | str = "cpu",
    ) -> Self:
        """Create the shared learner for all of ``env.possible_agents``.

        Args:
            env: Environment whose agents all have the same one-dimensional ``Box``
                observation space and ``Discrete`` action space.
            config: Hyperparameters of the shared learner.
            seed: Seeds the learner's network initialisation, exploration and replay.
            device: Device holding the shared networks.

        Raises:
            ValueError: If the agents' observation or action sizes differ.
        """
        config = config or DQNConfig()
        agents = list(env.possible_agents)
        dimensions = {space_dimensions(env, agent) for agent in agents}
        if len(dimensions) != 1:
            raise ValueError(
                "parameter sharing needs agents with identical observation and action spaces"
            )
        ((observation_dim, num_actions),) = dimensions
        if config.agent_id_encoding == "one_hot":
            observation_dim += len(agents)
        learner = DQNAgent(observation_dim, num_actions, config=config, seed=seed, device=device)
        return cls(agents, learner)

    @property
    def agents(self) -> list[str]:
        """Names of the agents sharing the learner."""
        return list(self._agents)

    def __getitem__(self, agent: str) -> DQNAgent:
        """Return the shared learner, which acts for every agent."""
        if agent not in self._agent_index:
            raise KeyError(agent)
        return self.learner

    def train(self, mode: bool = True) -> Self:
        """Put the shared learner in training mode, or evaluation mode with ``mode=False``."""
        self.learner.train(mode)
        return self

    def eval(self) -> Self:
        """Put the shared learner in evaluation mode: greedy actions, no exploration."""
        return self.train(False)

    def encode(self, agents: Sequence[str], observations: Sequence[np.ndarray]) -> np.ndarray:
        """Stack ``observations`` into the shared network's input, one row per agent.

        With one-hot identity encoding, each row ends with its agent's index.
        """
        rows = np.asarray(observations, dtype=np.float32)
        if self._agent_ids is None:
            return rows
        return np.hstack([rows, self._agent_ids[[self._agent_index[a] for a in agents]]])

    def act(self, observations: Mapping[str, np.ndarray]) -> dict[str, int]:
        """Select an action for every agent in ``observations`` in one batched pass.

        Each agent acts on its own observation and explores independently.
        """
        agents = list(observations)
        if not agents:
            return {}
        actions = self.learner.act_batch(self.encode(agents, list(observations.values())))
        return dict(zip(agents, actions.tolist(), strict=True))

    def observe(
        self,
        observations: Mapping[str, np.ndarray],
        actions: Mapping[str, int],
        rewards: Mapping[str, float],
        next_observations: Mapping[str, np.ndarray],
        terminations: Mapping[str, bool],
        truncations: Mapping[str, bool],
    ) -> None:
        """Store every acting agent's transition in the shared replay buffer.

        Each transition keeps its own agent's reward and ``terminated``/``truncated``
        flags. The epsilon schedule then advances by one environment step.
        """
        agents = list(actions)
        if not agents:
            return
        encoded = self.encode(agents, [observations[agent] for agent in agents])
        next_encoded = self.encode(agents, [next_observations[agent] for agent in agents])
        for row, agent in enumerate(agents):
            self.learner.replay_buffer.add(
                observation=encoded[row],
                action=actions[agent],
                reward=rewards[agent],
                next_observation=next_encoded[row],
                terminated=terminations[agent],
                truncated=truncations[agent],
            )
        self.learner.num_steps += 1

    def update(self) -> dict[str, float | None]:
        """Run one learning step of the shared learner and return its loss.

        The loss is ``None`` while the shared buffer is below the learning threshold.
        """
        return {SHARED: self.learner.update()}

    def state_dict(self) -> dict[str, dict[str, Any]]:
        """Return the shared learner's :meth:`DQNAgent.state_dict` under ``"shared"``."""
        return {SHARED: self.learner.state_dict()}

    def load_state_dict(self, state: Mapping[str, dict[str, Any]]) -> None:
        """Restore a state produced by :meth:`state_dict`."""
        if set(state) != {SHARED}:
            raise ValueError(
                f"checkpoint has learners {sorted(state)}, not one shared learner; "
                "was it trained without parameter sharing?"
            )
        self.learner.load_state_dict(state[SHARED])

    def reset(self, seed: int | None = None) -> None:
        """Reseed the shared learner's exploration from ``seed``; learned state is kept."""
        self.learner.reset(seed)
