"""Helpers shared by the multi-agent DQN tests."""

from collections.abc import Mapping

import numpy as np
import torch
from gymnasium import spaces

from algorithms import MultiAgentDQN

OBSERVATION_DIM = 4
NUM_ACTIONS = 5


def observation(value: int) -> np.ndarray:
    return np.full(OBSERVATION_DIM, value, dtype=np.int32)


def observe_step(
    algorithm: MultiAgentDQN,
    agents: list[str],
    rewards: dict[str, float] | None = None,
    terminations: dict[str, bool] | None = None,
    truncations: dict[str, bool] | None = None,
) -> None:
    """Store one step for ``agents``; observations, actions and rewards encode the agent."""
    algorithm.observe(
        observations={agent: observation(index) for index, agent in enumerate(agents)},
        actions={agent: index for index, agent in enumerate(agents)},
        rewards=rewards or {agent: float(index) for index, agent in enumerate(agents)},
        next_observations={agent: observation(index + 1) for index, agent in enumerate(agents)},
        terminations=terminations or dict.fromkeys(agents, False),
        truncations=truncations or dict.fromkeys(agents, False),
    )


def parameters(module: torch.nn.Module) -> list[torch.Tensor]:
    return [parameter.detach().clone() for parameter in module.parameters()]


def all_equal(first: list[torch.Tensor], second: list[torch.Tensor]) -> bool:
    return all(torch.equal(a, b) for a, b in zip(first, second, strict=True))


class StubEnv:
    """Environment exposing only each agent's spaces, all that ``from_env`` reads."""

    def __init__(self, agent_spaces: Mapping[str, tuple[spaces.Space, spaces.Space]]) -> None:
        """Give each agent name its ``(observation_space, action_space)``."""
        self._spaces = dict(agent_spaces)
        self.possible_agents = tuple(self._spaces)

    def observation_space(self, agent: str) -> spaces.Space:
        return self._spaces[agent][0]

    def action_space(self, agent: str) -> spaces.Space:
        return self._spaces[agent][1]
