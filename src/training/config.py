"""YAML configuration of a training experiment."""

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Self

import yaml

from agents.dqn_agent import DQNConfig

ENVIRONMENT_SECTION = "grid_world"
AGENT_SECTION = "dqn"
TRAINING_SECTION = "training"


def load_yaml_section(path: str | Path, section: str) -> dict[str, Any]:
    """Return the mapping stored under ``section`` in a YAML file.

    Raises ``KeyError`` when the section is missing, so that a typo in a file name or
    section name does not silently run an experiment with default values.
    """
    with Path(path).open(encoding="utf-8") as file:
        data: dict[str, Any] = yaml.safe_load(file) or {}
    if section not in data:
        raise KeyError(f"section '{section}' not found in {path}")
    return dict(data[section] or {})


@dataclass(frozen=True)
class TrainingConfig:
    """Parameters of the training loop; see ``configs/training.yaml``."""

    num_episodes: int = 500
    seed: int | None = 0
    device: str = "auto"
    train_frequency: int = 1
    log_interval: int = 10
    success_window: int = 100
    checkpoint_interval: int = 100
    output_dir: str = "results/idqn_grid_world/seed_{seed}"

    def __post_init__(self) -> None:
        checks = {
            "num_episodes must be positive": self.num_episodes > 0,
            "seed must be non-negative or null": self.seed is None or self.seed >= 0,
            "train_frequency must be positive": self.train_frequency > 0,
            "log_interval must be positive": self.log_interval > 0,
            "success_window must be positive": self.success_window > 0,
            "checkpoint_interval must be non-negative": self.checkpoint_interval >= 0,
        }
        for message, valid in checks.items():
            if not valid:
                raise ValueError(message)

    @classmethod
    def from_yaml(cls, path: str | Path, section: str = TRAINING_SECTION) -> Self:
        """Load the ``section`` key of a YAML file; unknown keys raise ``TypeError``."""
        return cls(**load_yaml_section(path, section))


@dataclass(frozen=True)
class ExperimentConfig:
    """Everything needed to reproduce a training run.

    Attributes:
        environment: Keyword arguments of :class:`environments.grid_world.GridWorld`.
        agent: Hyperparameters shared by every agent's DQN learner.
        training: Parameters of the training loop.
    """

    environment: dict[str, Any]
    agent: DQNConfig
    training: TrainingConfig

    @classmethod
    def from_yaml(
        cls,
        environment_path: str | Path,
        agent_path: str | Path,
        training_path: str | Path,
    ) -> Self:
        """Load the three sections of an experiment, possibly from the same file."""
        return cls(
            environment=load_yaml_section(environment_path, ENVIRONMENT_SECTION),
            agent=DQNConfig(**load_yaml_section(agent_path, AGENT_SECTION)),
            training=TrainingConfig.from_yaml(training_path),
        )

    def to_dict(self) -> dict[str, Any]:
        """Return the configuration as YAML-ready sections.

        Saving this dictionary to one YAML file gives a file that can be passed as
        all three paths of :meth:`from_yaml` to rerun the experiment.
        """
        agent = self.agent.to_dict()
        agent["hidden_sizes"] = list(agent["hidden_sizes"])
        return {
            ENVIRONMENT_SECTION: dict(self.environment),
            AGENT_SECTION: agent,
            TRAINING_SECTION: asdict(self.training),
        }
