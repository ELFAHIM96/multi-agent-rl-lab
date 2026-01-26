"""Per-episode training metrics and their export to CSV."""

import csv
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Self


@dataclass(frozen=True)
class EpisodeMetrics:
    """What happened during one training episode.

    Attributes:
        episode: Episode number, starting at 1.
        total_steps: Environment steps taken since training started.
        episode_length: Environment steps taken in this episode.
        episode_reward: Return averaged over agents, as in ``baseline_evaluation``.
        agent_rewards: Return of each agent.
        loss: Mean loss over every learning update in the episode; NaN if none ran.
        epsilon: Mean exploration rate of the agents at the end of the episode.
        success: Whether every agent's episode terminated rather than being truncated.
        success_rate: Fraction of successes over the most recent episodes.
    """

    episode: int
    total_steps: int
    episode_length: int
    episode_reward: float
    agent_rewards: dict[str, float]
    loss: float
    epsilon: float
    success: bool
    success_rate: float

    def to_row(self) -> dict[str, float | int]:
        """Flatten into one CSV row, with a ``reward_<agent>`` column per agent."""
        return {
            "episode": self.episode,
            "total_steps": self.total_steps,
            "episode_length": self.episode_length,
            "episode_reward": self.episode_reward,
            **{f"reward_{agent}": reward for agent, reward in self.agent_rewards.items()},
            "loss": self.loss,
            "epsilon": self.epsilon,
            "success": int(self.success),
            "success_rate": self.success_rate,
        }


def metric_columns(agents: Sequence[str]) -> list[str]:
    """Return the CSV header for a run with ``agents``."""
    return [
        "episode",
        "total_steps",
        "episode_length",
        "episode_reward",
        *(f"reward_{agent}" for agent in agents),
        "loss",
        "epsilon",
        "success",
        "success_rate",
    ]


class CSVMetricsWriter:
    """Write one CSV row per episode, flushed immediately so a crash loses no rows.

    Use it as a context manager::

        with CSVMetricsWriter(path, agents) as writer:
            writer.write(metrics)
    """

    def __init__(self, path: str | Path, agents: Sequence[str]) -> None:
        """Create or overwrite ``path`` and write the header."""
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self.path.open("w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._file, fieldnames=metric_columns(agents))
        self._writer.writeheader()
        self._file.flush()

    def write(self, metrics: EpisodeMetrics) -> None:
        """Append the row of one episode."""
        self._writer.writerow(metrics.to_row())
        self._file.flush()

    def close(self) -> None:
        """Close the file."""
        self._file.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()
