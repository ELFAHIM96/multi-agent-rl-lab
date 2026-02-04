"""Dueling Q-network: separate estimates of the state value and the action advantages."""

from collections.abc import Sequence

import torch
from torch import nn

from models.q_network import QNetworkBase, hidden_layers


class DuelingQNetwork(QNetworkBase):
    """Q-network that splits shared features into a value and an advantage stream.

    Shared ``Linear -> ReLU`` layers extract features from the observation. Two
    streams then read those features: the value stream estimates the state value
    ``V(s)`` and the advantage stream the advantage ``A(s, a)`` of every action.
    They are combined with a mean-centred advantage::

        Q(s, a) = V(s) + A(s, a) - mean_a' A(s, a')

    Centring makes the split identifiable (the advantages average to zero, so the
    mean Q-value equals ``V(s)``) and keeps the argmax of ``Q`` equal to that of ``A``.

    It is a drop-in replacement for :class:`QNetwork`, with the same inputs and
    outputs, so DQN, Double DQN and Independent DQN use it unchanged.
    """

    def __init__(
        self,
        observation_dim: int,
        num_actions: int,
        hidden_sizes: Sequence[int] = (64, 64),
        stream_hidden_sizes: Sequence[int] = (),
    ) -> None:
        """Build the network.

        Args:
            observation_dim: Length of a flat observation vector.
            num_actions: Number of discrete actions, and so of output Q-values.
            hidden_sizes: Widths of the shared feature layers, from input to output.
            stream_hidden_sizes: Widths of the hidden layers each stream adds on top
                of the shared features before its output layer; empty for a single
                linear layer per stream.
        """
        super().__init__(
            observation_dim,
            num_actions,
            hidden_sizes=hidden_sizes,
            stream_hidden_sizes=stream_hidden_sizes,
        )
        self.hidden_sizes = tuple(hidden_sizes)
        self.stream_hidden_sizes = tuple(stream_hidden_sizes)

        features, feature_size = hidden_layers(observation_dim, self.hidden_sizes)
        self.features = nn.Sequential(*features)
        self.value_stream = self._stream(feature_size, 1)
        self.advantage_stream = self._stream(feature_size, num_actions)

    def _stream(self, feature_size: int, output_size: int) -> nn.Sequential:
        layers, size = hidden_layers(feature_size, self.stream_hidden_sizes)
        return nn.Sequential(*layers, nn.Linear(size, output_size))

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        """Return Q-values for one observation or a batch of observations.

        Args:
            observations: Tensor of shape ``(observation_dim,)`` or
                ``(batch_size, observation_dim)``; see :meth:`QNetworkBase.prepare`.

        Returns:
            Tensor of shape ``(num_actions,)`` or ``(batch_size, num_actions)``.
        """
        features = self.features(self.prepare(observations))
        value = self.value_stream(features)
        advantage = self.advantage_stream(features)
        return value + advantage - advantage.mean(dim=-1, keepdim=True)
