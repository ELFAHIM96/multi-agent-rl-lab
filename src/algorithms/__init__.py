"""Multi-agent reinforcement learning algorithms."""

from algorithms.base import MultiAgentDQN, count_parameters
from algorithms.idqn import IndependentDQN
from algorithms.ps_dqn import ParameterSharingDQN
from algorithms.registry import algorithm_key, algorithm_name, make_algorithm

__all__ = [
    "IndependentDQN",
    "MultiAgentDQN",
    "ParameterSharingDQN",
    "algorithm_key",
    "algorithm_name",
    "count_parameters",
    "make_algorithm",
]
