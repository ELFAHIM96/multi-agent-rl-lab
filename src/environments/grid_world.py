"""A simple cooperative grid world using the PettingZoo Parallel API."""

from typing import Any, ClassVar

import numpy as np
from gymnasium import spaces
from pettingzoo import ParallelEnv

ACTION_DELTAS = (
    (0, 0),
    (-1, 0),
    (1, 0),
    (0, -1),
    (0, 1),
)


Cell = tuple[int, int]


def decode_observation(observation: np.ndarray) -> tuple[Cell, Cell]:
    """Split an agent's observation into its cell and its goal cell, as ``(row, column)``."""
    row, column, goal_row, goal_column = (int(value) for value in observation)
    return (row, column), (goal_row, goal_column)


class GridWorld(ParallelEnv):
    """Agents move on a shared grid and receive a reward when all reach their goals."""

    metadata: ClassVar[dict[str, str]] = {"name": "cooperative_grid_world_v0"}

    def __init__(
        self,
        grid_size: int = 5,
        num_agents: int = 2,
        max_cycles: int = 100,
    ) -> None:
        if grid_size < 1:
            raise ValueError("grid_size must be positive")
        if num_agents < 1:
            raise ValueError("num_agents must be positive")
        if num_agents > grid_size * grid_size:
            raise ValueError("num_agents cannot exceed the number of grid cells")
        if max_cycles < 1:
            raise ValueError("max_cycles must be positive")

        self.grid_size = grid_size
        self._num_agents = num_agents
        self.max_cycles = max_cycles
        self.possible_agents = [f"agent_{index}" for index in range(num_agents)]
        self.agents: list[str] = []
        self._action_spaces = {
            agent: spaces.Discrete(len(ACTION_DELTAS)) for agent in self.possible_agents
        }
        self._observation_spaces = {
            agent: spaces.Box(
                low=0,
                high=grid_size - 1,
                shape=(4,),
                dtype=np.int32,
            )
            for agent in self.possible_agents
        }
        self._rng = np.random.default_rng()
        self._positions: dict[str, tuple[int, int]] = {}
        self._goals: dict[str, tuple[int, int]] = {}
        self._steps = 0

    def action_space(self, agent: str) -> spaces.Discrete:
        return self._action_spaces[agent]

    def observation_space(self, agent: str) -> spaces.Box:
        return self._observation_spaces[agent]

    def reset(
        self,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, dict[str, Any]]]:
        self._rng = np.random.default_rng(seed)
        self.agents = self.possible_agents.copy()
        self._steps = 0

        cell_count = self.grid_size * self.grid_size
        start_cells = self._rng.choice(cell_count, size=self._num_agents, replace=False)
        goal_start = cell_count - self._num_agents
        self._positions = {
            agent: divmod(int(cell), self.grid_size)
            for agent, cell in zip(self.agents, start_cells, strict=True)
        }
        self._goals = {
            agent: divmod(goal_start + index, self.grid_size)
            for index, agent in enumerate(self.agents)
        }

        observations = self._get_observations()
        infos = {agent: {} for agent in self.agents}
        return observations, infos

    def step(
        self,
        actions: dict[str, int],
    ) -> tuple[
        dict[str, np.ndarray],
        dict[str, float],
        dict[str, bool],
        dict[str, bool],
        dict[str, dict[str, Any]],
    ]:
        if not self.agents:
            raise RuntimeError("step called after the episode ended; call reset")

        for agent in self.agents:
            action = actions[agent]
            if not self.action_space(agent).contains(action):
                raise ValueError(f"invalid action for {agent}: {action}")

            row, column = self._positions[agent]
            delta_row, delta_column = ACTION_DELTAS[int(action)]
            self._positions[agent] = (
                min(max(row + delta_row, 0), self.grid_size - 1),
                min(max(column + delta_column, 0), self.grid_size - 1),
            )

        self._steps += 1
        all_at_goals = all(self._positions[agent] == self._goals[agent] for agent in self.agents)
        timed_out = self._steps >= self.max_cycles and not all_at_goals

        observations = self._get_observations()
        rewards = {agent: 1.0 if all_at_goals else 0.0 for agent in self.agents}
        terminations = {agent: all_at_goals for agent in self.agents}
        truncations = {agent: timed_out for agent in self.agents}
        infos = {agent: {} for agent in self.agents}

        if all_at_goals or timed_out:
            self.agents = []

        return observations, rewards, terminations, truncations, infos

    def _get_observations(self) -> dict[str, np.ndarray]:
        return {
            agent: np.asarray(
                (*self._positions[agent], *self._goals[agent]),
                dtype=np.int32,
            )
            for agent in self.agents
        }


def parallel_env(
    grid_size: int = 5,
    num_agents: int = 2,
    max_cycles: int = 100,
) -> GridWorld:
    """Create a GridWorld instance."""
    return GridWorld(grid_size=grid_size, num_agents=num_agents, max_cycles=max_cycles)
