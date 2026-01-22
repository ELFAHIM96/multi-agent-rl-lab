"""Multilayer perceptron that estimates one Q-value per discrete action."""

from collections.abc import Sequence

import torch
from torch import nn


class QNetwork(nn.Module):
    """MLP mapping an observation vector to one Q-value per discrete action.

    The architecture is ``Linear -> ReLU`` for each hidden layer, followed by a final
    ``Linear`` layer with no activation, so the outputs are unbounded action values
    rather than probabilities. With no hidden layers the network is a linear model.

    The same class serves DQN and Independent DQN: create one instance per learner
    (and one more for its target network).
    """

    def __init__(
        self,
        observation_dim: int,
        num_actions: int,
        hidden_sizes: Sequence[int] = (64, 64),
    ) -> None:
        """Build the network.

        Args:
            observation_dim: Length of a flat observation vector.
            num_actions: Number of discrete actions, and so of output Q-values.
            hidden_sizes: Width of each hidden layer, from input to output.
        """
        super().__init__()
        if observation_dim < 1:
            raise ValueError("observation_dim must be positive")
        if num_actions < 1:
            raise ValueError("num_actions must be positive")
        if any(size < 1 for size in hidden_sizes):
            raise ValueError("hidden_sizes must all be positive")

        self.observation_dim = observation_dim
        self.num_actions = num_actions
        self.hidden_sizes = tuple(hidden_sizes)

        layers: list[nn.Module] = []
        input_size = observation_dim
        for hidden_size in self.hidden_sizes:
            layers += [nn.Linear(input_size, hidden_size), nn.ReLU()]
            input_size = hidden_size
        layers.append(nn.Linear(input_size, num_actions))
        self.layers = nn.Sequential(*layers)

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        """Return Q-values for one observation or a batch of observations.

        Args:
            observations: Tensor of shape ``(observation_dim,)`` or
                ``(batch_size, observation_dim)``, on the same device as the network.
                Integer inputs, such as GridWorld observations, are converted to the
                network's floating-point dtype.

        Returns:
            Tensor of shape ``(num_actions,)`` or ``(batch_size, num_actions)``.
        """
        if observations.dim() not in (1, 2) or observations.shape[-1] != self.observation_dim:
            raise ValueError(
                f"expected observations of shape ({self.observation_dim},) or "
                f"(batch_size, {self.observation_dim}), got {tuple(observations.shape)}"
            )
        dtype = self.layers[0].weight.dtype
        return self.layers(observations.to(dtype))
