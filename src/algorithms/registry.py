"""Build the multi-agent DQN algorithm a configuration asks for, and name it."""

import torch
from pettingzoo import ParallelEnv

from agents.dqn_agent import DQNConfig
from algorithms.base import MultiAgentDQN
from algorithms.idqn import IndependentDQN
from algorithms.ps_dqn import ParameterSharingDQN

# Algorithm families: every DQN variant is trained either independently or shared.
IDQN = "idqn"
PS_DQN = "ps_dqn"


def make_algorithm(
    env: ParallelEnv,
    config: DQNConfig,
    seed: int | None = None,
    device: torch.device | str = "cpu",
) -> MultiAgentDQN:
    """Return Parameter-Sharing DQN if ``config.parameter_sharing``, else Independent DQN."""
    algorithm = ParameterSharingDQN if config.parameter_sharing else IndependentDQN
    return algorithm.from_env(env, config, seed=seed, device=device)


def algorithm_family(config: DQNConfig) -> str:
    """Return ``"ps_dqn"`` for parameter sharing, otherwise ``"idqn"``."""
    return PS_DQN if config.parameter_sharing else IDQN


def algorithm_name(config: DQNConfig) -> str:
    """Readable name of the algorithm, such as ``"Double IDQN"`` or ``"PER PS-DQN + ID"``."""
    name = config.variant.replace("DQN", "PS-DQN" if config.parameter_sharing else "IDQN")
    return f"{name} + ID" if config.agent_id_encoding == "one_hot" else name


def algorithm_key(config: DQNConfig) -> str:
    """Short identifier of the algorithm, such as ``"iddqn"`` or ``"per_ps_dqn_id"``.

    Built as ``[per_][dueling_]`` + ``i`` (independent) or ``ps_`` (shared) +
    ``[d]`` (Double) + ``dqn`` + ``[_id]`` (one-hot agent identity).
    """
    per = "per_" if config.prioritized_replay else ""
    dueling = "dueling_" if config.dueling else ""
    sharing = "ps_" if config.parameter_sharing else "i"
    double = "d" if config.double_dqn else ""
    identity = "_id" if config.agent_id_encoding == "one_hot" else ""
    return f"{per}{dueling}{sharing}{double}dqn{identity}"
