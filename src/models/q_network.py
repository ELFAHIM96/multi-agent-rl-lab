"""Multilayer perceptron that estimates one Q-value per discrete action."""

from collections.abc import Sequence

import torch
from torch import nn


def hidden_layers(input_size: int, hidden_sizes: Sequence[int]) -> tuple[list[nn.Module], int]:
    """Return ``Linear -> ReLU`` layers of the given widths and their output size."""
    layers: list[nn.Module] = []
    for hidden_size in hidden_sizes:
        layers += [nn.Linear(input_size, hidden_size), nn.ReLU()]
        input_size = hidden_size
    return layers, input_size


class QNetworkBase(nn.Module):
    """Shared checks of Q-networks mapping a flat observation to one value per action.

    Subclasses build their layers and implement :meth:`forward` on top of
    :meth:`prepare`, which validates the input and converts it to the network's dtype.
    """

    def __init__(
        self, observation_dim: int, num_actions: int, **hidden_size_groups: Sequence[int]
    ) -> None:
        """Validate the dimensions; ``hidden_size_groups`` are named lists of widths."""
        super().__init__()
        if observation_dim < 1:
            raise ValueError("observation_dim must be positive")
        if num_actions < 1:
            raise ValueError("num_actions must be positive")
        for name, sizes in hidden_size_groups.items():
            if any(size < 1 for size in sizes):
                raise ValueError(f"{name} must all be positive")
        self.observation_dim = observation_dim
        self.num_actions = num_actions

    def prepare(self, observations: torch.Tensor) -> torch.Tensor:
        """Check the shape of ``observations`` and convert them to the network's dtype.

        Args:
            observations: Tensor of shape ``(observation_dim,)`` or
                ``(batch_size, observation_dim)``, on the same device as the network.
                Integer inputs, such as GridWorld observations, are converted to the
                network's floating-point dtype.
        """
        if observations.dim() not in (1, 2) or observations.shape[-1] != self.observation_dim:
            raise ValueError(
                f"expected observations of shape ({self.observation_dim},) or "
                f"(batch_size, {self.observation_dim}), got {tuple(observations.shape)}"
            )
        return observations.to(next(self.parameters()).dtype)


class QNetwork(QNetworkBase):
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
        super().__init__(observation_dim, num_actions, hidden_sizes=hidden_sizes)
        self.hidden_sizes = tuple(hidden_sizes)
        layers, output_size = hidden_layers(observation_dim, self.hidden_sizes)
        self.layers = nn.Sequential(*layers, nn.Linear(output_size, num_actions))

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        """Return Q-values for one observation or a batch of observations.

        Args:
            observations: Tensor of shape ``(observation_dim,)`` or
                ``(batch_size, observation_dim)``; see :meth:`QNetworkBase.prepare`.

        Returns:
            Tensor of shape ``(num_actions,)`` or ``(batch_size, num_actions)``.
        """
        return self.layers(self.prepare(observations))
