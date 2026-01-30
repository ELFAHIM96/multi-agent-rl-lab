"""Record GridWorld episodes as trajectories that can be drawn and animated.

Recording only reads what the agents observe, so it needs no access to the
environment's internals: a GridWorld observation is ``(row, column, goal_row,
goal_column)``. Episodes are played by :func:`evaluation.runner.run_episode`, the
same loop the benchmark uses, so a recorded episode is exactly an evaluated one.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from environments.grid_world import GridWorld
from evaluation.policies import MultiAgentPolicy
from evaluation.runner import Step, run_episode

Cell = tuple[int, int]

RUNNING = "running"
SUCCESS = "success"
TIME_LIMIT = "time limit"


def _cells(observation: np.ndarray) -> tuple[Cell, Cell]:
    """Split a GridWorld observation into the agent's cell and its goal cell."""
    row, column, goal_row, goal_column = (int(value) for value in observation)
    return (row, column), (goal_row, goal_column)


@dataclass(frozen=True)
class Frame:
    """State of an episode after ``step`` environment steps (0 is the reset state).

    Attributes:
        step: Environment steps taken so far.
        positions: Cell ``(row, column)`` of every agent.
        goals: Goal cell of every agent.
        rewards: Cumulative reward of every agent.
        actions: Actions that led to this frame; empty for the reset state.
        terminated: Agents whose episode has terminated, i.e. succeeded.
        truncated: Agents whose episode was cut by the time limit.
    """

    step: int
    positions: Mapping[str, Cell]
    goals: Mapping[str, Cell]
    rewards: Mapping[str, float]
    actions: Mapping[str, int]
    terminated: frozenset[str]
    truncated: frozenset[str]

    @property
    def reward(self) -> float:
        """Cumulative reward averaged over agents, as in the benchmark."""
        return sum(self.rewards.values()) / len(self.rewards)

    def at_goal(self, agent: str) -> bool:
        """Whether ``agent`` currently stands on its goal."""
        return self.positions[agent] == self.goals[agent]

    @property
    def goals_reached(self) -> int:
        """Number of agents currently standing on their goal."""
        return sum(self.at_goal(agent) for agent in self.positions)

    @property
    def status(self) -> str:
        """``"success"``, ``"time limit"`` or, while the episode goes on, ``"running"``."""
        if self.terminated == set(self.positions):
            return SUCCESS
        if self.terminated | self.truncated == set(self.positions):
            return TIME_LIMIT
        return RUNNING


@dataclass(frozen=True)
class Trajectory:
    """Every frame of one episode, with what is needed to draw it.

    Attributes:
        algorithm: Label of the policy, such as ``"greedy"``.
        episode: Episode number, starting at 1.
        seed: Environment seed of the episode.
        grid_size: Side length of the grid.
        max_cycles: Step limit of the episode.
        agents: Agent names, in environment order.
        frames: The reset state followed by one frame per step.
    """

    algorithm: str
    episode: int
    seed: int
    grid_size: int
    max_cycles: int
    agents: tuple[str, ...]
    frames: tuple[Frame, ...]

    @property
    def length(self) -> int:
        """Environment steps in the episode."""
        return len(self.frames) - 1

    @property
    def final(self) -> Frame:
        """Last frame of the episode."""
        return self.frames[-1]

    def path(self, agent: str, upto: int | None = None) -> list[Cell]:
        """Cells visited by ``agent`` from the reset state up to frame ``upto`` included."""
        frames = self.frames if upto is None else self.frames[: upto + 1]
        return [frame.positions[agent] for frame in frames]


class _Recorder:
    """``run_episode`` callback that turns every step into a :class:`Frame`."""

    def __init__(self) -> None:
        self.frames: list[Frame] = []

    def __call__(self, step: Step) -> None:
        if not self.frames:
            self.frames.append(self._first_frame(step.observations))
        previous = self.frames[-1]
        positions, goals = dict(previous.positions), dict(previous.goals)
        for agent, observation in step.next_observations.items():
            positions[agent], goals[agent] = _cells(observation)
        rewards = dict(previous.rewards)
        for agent, reward in step.rewards.items():
            rewards[agent] += float(reward)
        self.frames.append(
            Frame(
                step=previous.step + 1,
                positions=positions,
                goals=goals,
                rewards=rewards,
                actions={agent: int(action) for agent, action in step.actions.items()},
                terminated=previous.terminated
                | {agent for agent, done in step.terminations.items() if done},
                truncated=previous.truncated
                | {agent for agent, done in step.truncations.items() if done},
            )
        )

    @staticmethod
    def _first_frame(observations: Mapping[str, np.ndarray]) -> Frame:
        cells = {agent: _cells(observation) for agent, observation in observations.items()}
        return Frame(
            step=0,
            positions={agent: cell for agent, (cell, _) in cells.items()},
            goals={agent: goal for agent, (_, goal) in cells.items()},
            rewards=dict.fromkeys(cells, 0.0),
            actions={},
            terminated=frozenset(),
            truncated=frozenset(),
        )


def record_episode(
    env: GridWorld,
    policy: MultiAgentPolicy,
    seed: int,
    algorithm: str = "",
    episode: int = 1,
) -> Trajectory:
    """Play one episode with ``policy`` and return its trajectory.

    The policy is used as is: pass a trained IDQN in evaluation mode, as returned by
    :func:`evaluation.policies.load_idqn`, to watch it act greedily without learning.
    """
    recorder = _Recorder()
    run_episode(env, policy, seed, on_step=recorder)
    return Trajectory(
        algorithm=algorithm,
        episode=episode,
        seed=seed,
        grid_size=env.grid_size,
        max_cycles=env.max_cycles,
        agents=tuple(env.possible_agents),
        frames=tuple(recorder.frames),
    )


def record_episodes(
    env: GridWorld, policy: MultiAgentPolicy, seeds: Sequence[int], algorithm: str = ""
) -> list[Trajectory]:
    """Record one episode per seed, numbered from 1."""
    return [
        record_episode(env, policy, seed, algorithm, episode)
        for episode, seed in enumerate(seeds, start=1)
    ]
