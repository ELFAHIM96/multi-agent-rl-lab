"""Multi-agent policies under evaluation: the baselines and trained IDQN runs."""

import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Protocol

import numpy as np
import torch

from agents.base_agent import BaseAgent
from agents.greedy_agent import GreedyAgent
from agents.random_agent import RandomAgent
from algorithms.idqn import IndependentDQN
from environments.grid_world import GridWorld
from training.config import ExperimentConfig
from training.trainer import CHECKPOINT_DIR, CONFIG_FILE, load_checkpoint

BASELINES: dict[str, type[BaseAgent]] = {"random": RandomAgent, "greedy": GreedyAgent}
IDQN = "idqn"
ALGORITHMS = (*BASELINES, IDQN)
LATEST = "latest"

_CHECKPOINT_PATTERN = re.compile(r"episode_(\d+)\.pt")


class MultiAgentPolicy(Protocol):
    """Anything that picks every agent's action at once from local observations.

    :class:`IndependentPolicy` and :class:`IndependentDQN` both satisfy it.
    """

    def act(self, observations: Mapping[str, np.ndarray]) -> dict[str, int]:
        """Return an action for each agent in ``observations``."""
        ...

    def reset(self, seed: int | None = None) -> None:
        """Reseed any randomness at the start of an episode."""
        ...


class IndependentPolicy:
    """One :class:`BaseAgent` per environment agent, each acting on its own observation."""

    def __init__(self, agents: Mapping[str, BaseAgent]) -> None:
        """Wrap existing agents, keyed by environment agent name."""
        if not agents:
            raise ValueError("agents must not be empty")
        self._agents = dict(agents)

    def act(self, observations: Mapping[str, np.ndarray]) -> dict[str, int]:
        """Return each agent's action for its own observation."""
        return {agent: self._agents[agent].act(obs) for agent, obs in observations.items()}

    def reset(self, seed: int | None = None) -> None:
        """Reset every agent, each with its own seed derived from ``seed``."""
        if seed is None:
            for agent in self._agents.values():
                agent.reset()
            return
        agent_seeds = np.random.SeedSequence(seed).spawn(len(self._agents))
        for agent, agent_seed in zip(self._agents.values(), agent_seeds, strict=True):
            agent.reset(seed=int(agent_seed.generate_state(1)[0]))


def make_baseline(name: str, agents: Sequence[str]) -> IndependentPolicy:
    """Create the ``"random"`` or ``"greedy"`` baseline for ``agents``."""
    if name not in BASELINES:
        raise ValueError(f"unknown baseline '{name}'; expected one of {sorted(BASELINES)}")
    return IndependentPolicy({agent: BASELINES[name]() for agent in agents})


def latest_checkpoint(run_dir: str | Path) -> Path:
    """Return the checkpoint of a training run with the highest episode number."""
    checkpoints = {
        int(match.group(1)): path
        for path in (Path(run_dir) / CHECKPOINT_DIR).glob("episode_*.pt")
        if (match := _CHECKPOINT_PATTERN.fullmatch(path.name))
    }
    if not checkpoints:
        raise FileNotFoundError(f"no checkpoints in {Path(run_dir) / CHECKPOINT_DIR}")
    return checkpoints[max(checkpoints)]


def resolve_checkpoint(run_dir: str | Path, checkpoint: str = LATEST) -> Path:
    """Return ``run_dir``'s latest checkpoint, or the one named ``checkpoint``."""
    if checkpoint == LATEST:
        return latest_checkpoint(run_dir)
    path = Path(run_dir) / CHECKPOINT_DIR / checkpoint
    if not path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {path}")
    return path


def load_idqn(
    run_dir: str | Path,
    environment: Mapping[str, object],
    checkpoint: str = LATEST,
    device: torch.device | str = "cpu",
) -> IndependentDQN:
    """Restore a trained IDQN run, ready to evaluate.

    The networks are rebuilt from the run's saved ``config.yaml`` and loaded from its
    checkpoint. The result is in evaluation mode, so it acts greedily: there is no
    exploration, and nothing here stores transitions or runs learning updates.

    Args:
        run_dir: Output directory of a :class:`training.Trainer` run.
        environment: GridWorld parameters of the evaluation; they must match the
            run's, so that a policy is never silently evaluated on another task.
        checkpoint: ``"latest"`` or a checkpoint file name such as ``episode_000100.pt``.
        device: Device for the networks.
    """
    config_path = Path(run_dir) / CONFIG_FILE
    run_config = ExperimentConfig.from_yaml(config_path, config_path, config_path)
    if dict(run_config.environment) != dict(environment):
        raise ValueError(
            f"{run_dir} was trained on {run_config.environment}, "
            f"not the evaluation environment {dict(environment)}"
        )

    algorithm = IndependentDQN.from_env(
        GridWorld(**run_config.environment), run_config.agent, seed=0, device=device
    )
    load_checkpoint(resolve_checkpoint(run_dir, checkpoint), algorithm, device=device)
    return algorithm.eval()
