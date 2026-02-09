"""Multi-agent policies under evaluation: the baselines and trained IDQN or PS-DQN runs."""

from collections.abc import Mapping, Sequence
from itertools import product
from pathlib import Path
from typing import Protocol

import numpy as np
import torch

from agents.base_agent import BaseAgent
from agents.dqn_agent import AGENT_ID_ENCODINGS, DQNConfig
from agents.greedy_agent import GreedyAgent
from agents.random_agent import RandomAgent
from algorithms import (
    IDQN,
    PS_DQN,
    MultiAgentDQN,
    algorithm_family,
    algorithm_key,
    algorithm_name,
    make_algorithm,
)
from environments.grid_world import GridWorld
from training.config import ExperimentConfig
from training.trainer import CONFIG_FILE, LATEST, load_checkpoint, resolve_checkpoint
from utils.seeding import spawn_seeds

BASELINES: dict[str, type[BaseAgent]] = {"random": RandomAgent, "greedy": GreedyAgent}
# Trained families (see algorithms.algorithm_family): each one benchmarks the trained
# runs of one multi-agent algorithm.
ALGORITHMS = (*BASELINES, IDQN, PS_DQN)

# Every trained variant, in the order results are reported and colours assigned: each
# DQN variant's IDQN, PS-DQN and PS-DQN + ID runs side by side.
_VARIANT_CONFIGS = [
    DQNConfig(
        prioritized_replay=prioritized,
        dueling=dueling,
        double_dqn=double,
        parameter_sharing=shared,
        agent_id_encoding=encoding,
    )
    for prioritized, dueling, double, (shared, encoding) in product(
        (False, True),
        (False, True),
        (False, True),
        ((False, "none"), *((True, encoding) for encoding in AGENT_ID_ENCODINGS)),
    )
]
# A run is reported under its variant's key (see algorithms.algorithm_key), within the
# family of its algorithm.
TRAINED_VARIANTS: dict[str, tuple[str, ...]] = {
    family: tuple(
        algorithm_key(config) for config in _VARIANT_CONFIGS if algorithm_family(config) == family
    )
    for family in (IDQN, PS_DQN)
}
ALGORITHM_LABELS = {
    "random": "Random",
    "greedy": "Greedy",
    **{algorithm_key(config): algorithm_name(config) for config in _VARIANT_CONFIGS},
}


class MultiAgentPolicy(Protocol):
    """Anything that picks every agent's action at once from local observations.

    :class:`IndependentPolicy` and every :class:`algorithms.MultiAgentDQN` satisfy it.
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
        agent_seeds = spawn_seeds(seed, len(self._agents))
        for agent, agent_seed in zip(self._agents.values(), agent_seeds, strict=True):
            agent.reset(seed=agent_seed)


def make_baseline(name: str, agents: Sequence[str]) -> IndependentPolicy:
    """Create the ``"random"`` or ``"greedy"`` baseline for ``agents``."""
    if name not in BASELINES:
        raise ValueError(f"unknown baseline '{name}'; expected one of {sorted(BASELINES)}")
    return IndependentPolicy({agent: BASELINES[name]() for agent in agents})


def load_run_config(run_dir: str | Path) -> ExperimentConfig:
    """Read a training run's saved ``config.yaml``, without loading its networks.

    Its ``agent`` section tells which algorithm the run trained, through
    :func:`algorithms.algorithm_key` and :func:`algorithms.algorithm_family`.
    """
    config_path = Path(run_dir) / CONFIG_FILE
    return ExperimentConfig.from_yaml(config_path, config_path, config_path)


def load_trained_run(
    run_dir: str | Path,
    environment: Mapping[str, object],
    checkpoint: str = LATEST,
    device: torch.device | str = "cpu",
) -> MultiAgentDQN:
    """Restore a trained IDQN or PS-DQN run, ready to evaluate.

    The algorithm and its networks are rebuilt from the run's saved ``config.yaml``
    and loaded from its checkpoint. The result is in evaluation mode, so it acts
    greedily: there is no exploration, and nothing here stores transitions or runs
    learning updates.

    Args:
        run_dir: Output directory of a :class:`training.Trainer` run.
        environment: GridWorld parameters of the evaluation; they must match the
            run's, so that a policy is never silently evaluated on another task.
        checkpoint: ``"latest"`` or a checkpoint file name such as ``episode_000100.pt``.
        device: Device for the networks.
    """
    run_config = load_run_config(run_dir)
    if dict(run_config.environment) != dict(environment):
        raise ValueError(
            f"{run_dir} was trained on {run_config.environment}, "
            f"not the evaluation environment {dict(environment)}"
        )

    algorithm = make_algorithm(
        GridWorld(**run_config.environment), run_config.agent, seed=0, device=device
    )
    load_checkpoint(resolve_checkpoint(run_dir, checkpoint), algorithm, device=device)
    return algorithm.eval()
