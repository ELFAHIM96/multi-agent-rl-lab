"""Dueling-specific behaviour; the interface shared with QNetwork is tested in test_q_network.py."""

import pytest
import torch
from torch import nn

from models import DuelingQNetwork

OBSERVATION_DIM = 4
NUM_ACTIONS = 5


@pytest.fixture
def network() -> DuelingQNetwork:
    torch.manual_seed(0)
    return DuelingQNetwork(OBSERVATION_DIM, NUM_ACTIONS, (32, 32), stream_hidden_sizes=(16,))


def streams(network: DuelingQNetwork, observations: torch.Tensor):
    """Return the value and advantage stream outputs for ``observations``."""
    features = network.features(observations)
    return network.value_stream(features), network.advantage_stream(features)


@pytest.mark.parametrize(
    ("stream_hidden_sizes", "stream_layers"),
    [((), [nn.Linear]), ((4,), [nn.Linear, nn.ReLU, nn.Linear])],
)
def test_streams_share_features_and_have_value_and_advantage_heads(
    stream_hidden_sizes, stream_layers
):
    network = DuelingQNetwork(OBSERVATION_DIM, NUM_ACTIONS, (16, 8), stream_hidden_sizes)

    linear = [layer for layer in network.features if isinstance(layer, nn.Linear)]
    assert [(layer.in_features, layer.out_features) for layer in linear] == [
        (OBSERVATION_DIM, 16),
        (16, 8),
    ]
    stream_width = stream_hidden_sizes[-1] if stream_hidden_sizes else 8
    for stream, outputs in ((network.value_stream, 1), (network.advantage_stream, NUM_ACTIONS)):
        assert [type(layer) for layer in stream] == stream_layers
        assert stream[0].in_features == 8
        assert (stream[-1].in_features, stream[-1].out_features) == (stream_width, outputs)


def test_combines_value_and_mean_centred_advantage(network):
    observations = torch.randn(8, OBSERVATION_DIM)
    value, advantage = streams(network, observations)

    q_values = network(observations)

    torch.testing.assert_close(q_values, value + advantage - advantage.mean(dim=1, keepdim=True))
    # Centring makes the split identifiable: the Q-values of a state average to its value.
    torch.testing.assert_close(q_values.mean(dim=1), value.squeeze(1))


def test_gradients_of_one_action_reach_shared_value_and_advantage_parameters(network):
    observations = torch.randn(10, OBSERVATION_DIM)
    actions = torch.randint(NUM_ACTIONS, (10,))

    q_taken = network(observations).gather(1, actions.unsqueeze(1)).squeeze(1)
    q_taken.pow(2).mean().backward()

    for module in (network.features, network.value_stream, network.advantage_stream):
        for name, parameter in module.named_parameters():
            assert parameter.grad is not None, name
            assert torch.isfinite(parameter.grad).all(), name
            assert parameter.grad.abs().sum() > 0, name


def test_rejects_non_positive_stream_sizes():
    with pytest.raises(ValueError, match="stream_hidden_sizes must all be positive"):
        DuelingQNetwork(OBSERVATION_DIM, NUM_ACTIONS, (8,), stream_hidden_sizes=(4, 0))
