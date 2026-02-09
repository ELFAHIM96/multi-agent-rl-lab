"""Multi-agent reinforcement learning algorithms."""

from algorithms.base import MultiAgentDQN, count_parameters
from algorithms.idqn import IndependentDQN
from algorithms.ps_dqn import ParameterSharingDQN
from algorithms.registry import (
    IDQN,
    PS_DQN,
    algorithm_family,
    algorithm_key,
    algorithm_name,
    make_algorithm,
)

__all__ = [
    "IDQN",
    "PS_DQN",
    "IndependentDQN",
    "MultiAgentDQN",
    "ParameterSharingDQN",
    "algorithm_family",
    "algorithm_key",
    "algorithm_name",
    "count_parameters",
    "make_algorithm",
]
