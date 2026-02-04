import numpy as np
import pytest
import torch
from torch import nn

from environments.grid_world import GridWorld
from models.dueling_network import DuelingQNetwork
from models.q_network import QNetwork

OBSERVATION_DIM = 4
NUM_ACTIONS = 5


@pytest.fixture
def network() -> DuelingQNetwork:
    torch.manual_seed(0)
    return DuelingQNetwork(OBSERVATION_DIM, NUM_ACTIONS, hidden_sizes=(32, 32))


def set_streams(network: DuelingQNetwork, value: float, advantages: list[float]) -> None:
    """Make the network output a fixed value and fixed advantages for every input."""
    value_head, advantage_head = network.value_stream[-1], network.advantage_stream[-1]
    with torch.no_grad():
        for head in (value_head, advantage_head):
            head.weight.zero_()
        value_head.bias.fill_(value)
        advantage_head.bias.copy_(torch.tensor(advantages))


@pytest.mark.parametrize(
    ("hidden_sizes", "stream_hidden_sizes"),
    [((), ()), ((16,), ()), ((64, 64), ()), ((32, 16), (8,)), ((8,), (16, 4))],
)
def test_output_dimensions(hidden_sizes, stream_hidden_sizes):
    network = DuelingQNetwork(OBSERVATION_DIM, NUM_ACTIONS, hidden_sizes, stream_hidden_sizes)

    single = network(torch.zeros(OBSERVATION_DIM))
    batch = network(torch.zeros(7, OBSERVATION_DIM))

    assert single.shape == (NUM_ACTIONS,)
    assert batch.shape == (7, NUM_ACTIONS)


def test_streams_share_features_and_have_value_and_advantage_heads():
    network = DuelingQNetwork(OBSERVATION_DIM, NUM_ACTIONS, (16, 8), stream_hidden_sizes=(4,))

    linear = [layer for layer in network.features if isinstance(layer, nn.Linear)]
    assert [(layer.in_features, layer.out_features) for layer in linear] == [
        (OBSERVATION_DIM, 16),
        (16, 8),
    ]
    for stream, outputs in ((network.value_stream, 1), (network.advantage_stream, NUM_ACTIONS)):
        assert [type(layer) for layer in stream] == [nn.Linear, nn.ReLU, nn.Linear]
        assert (stream[0].in_features, stream[0].out_features) == (8, 4)
        assert (stream[-1].in_features, stream[-1].out_features) == (4, outputs)


def test_streams_without_hidden_layers_are_single_linear_layers():
    network = DuelingQNetwork(OBSERVATION_DIM, NUM_ACTIONS, hidden_sizes=(16,))

    assert [type(layer) for layer in network.value_stream] == [nn.Linear]
    assert network.value_stream[0].in_features == 16
    assert network.advantage_stream[0].out_features == NUM_ACTIONS


def test_combines_value_and_mean_centred_advantage(network):
    set_streams(network, value=2.0, advantages=[1.0, 3.0, -2.0, 0.0, 3.0])

    q_values = network(torch.zeros(3, OBSERVATION_DIM))

    # mean(A) = 1, so Q = V + A - 1.
    expected = torch.tensor([2.0, 4.0, -1.0, 1.0, 4.0]).expand(3, -1)
    torch.testing.assert_close(q_values, expected)


def test_q_values_average_to_the_state_value(network):
    observations = torch.randn(8, OBSERVATION_DIM)

    value = network.value_stream(network.features(observations)).squeeze(1)

    torch.testing.assert_close(network(observations).mean(dim=1), value)


def test_constant_advantage_shift_leaves_q_values_unchanged(network):
    observations = torch.randn(6, OBSERVATION_DIM)
    before = network(observations)

    with torch.no_grad():
        network.advantage_stream[-1].bias += 5.0

    torch.testing.assert_close(network(observations), before)


def test_greedy_action_follows_the_advantage(network):
    observations = torch.randn(16, OBSERVATION_DIM)

    advantage = network.advantage_stream(network.features(observations))

    assert torch.equal(network(observations).argmax(dim=1), advantage.argmax(dim=1))


def test_gradients_reach_shared_value_and_advantage_parameters():
    network = DuelingQNetwork(OBSERVATION_DIM, NUM_ACTIONS, (32, 32), stream_hidden_sizes=(16,))
    observations = torch.randn(10, OBSERVATION_DIM)
    actions = torch.randint(NUM_ACTIONS, (10,))

    q_taken = network(observations).gather(1, actions.unsqueeze(1)).squeeze(1)
    q_taken.pow(2).mean().backward()

    for module in (network.features, network.value_stream, network.advantage_stream):
        for name, parameter in module.named_parameters():
            assert parameter.grad is not None, name
            assert torch.isfinite(parameter.grad).all(), name
            assert parameter.grad.abs().sum() > 0, name


def test_optimizer_step_reduces_loss(network):
    observations = torch.randn(32, OBSERVATION_DIM)
    targets = torch.randn(32, NUM_ACTIONS)
    optimizer = torch.optim.Adam(network.parameters(), lr=1e-2)

    def loss() -> torch.Tensor:
        return nn.functional.mse_loss(network(observations), targets)

    initial = loss().item()
    for _ in range(50):
        optimizer.zero_grad()
        loss().backward()
        optimizer.step()

    assert loss().item() < initial


def test_accepts_integer_grid_world_observations(network):
    env = GridWorld(num_agents=2, grid_size=5)
    observations, _ = env.reset(seed=0)
    batch = torch.from_numpy(np.stack([observations[agent] for agent in env.agents]))

    q_values = network(batch)

    assert not batch.is_floating_point()
    assert q_values.dtype == torch.float32
    assert q_values.shape == (2, env.action_space("agent_0").n)


def test_is_interchangeable_with_q_network():
    for network_type in (QNetwork, DuelingQNetwork):
        network = network_type(OBSERVATION_DIM, NUM_ACTIONS, hidden_sizes=(8,))
        assert (network.observation_dim, network.num_actions) == (OBSERVATION_DIM, NUM_ACTIONS)
        assert network(torch.zeros(2, OBSERVATION_DIM)).shape == (2, NUM_ACTIONS)


def test_forward_and_backward_on_device(network, device):
    network = network.to(device)
    observations = torch.randn(4, OBSERVATION_DIM, device=device)

    q_values = network(observations)
    q_values.sum().backward()

    assert q_values.device.type == device
    assert all(parameter.grad is not None for parameter in network.parameters())


@pytest.mark.parametrize(
    ("observation_dim", "num_actions", "hidden_sizes", "stream_hidden_sizes", "match"),
    [
        (0, NUM_ACTIONS, (8,), (), "observation_dim"),
        (OBSERVATION_DIM, 0, (8,), (), "num_actions"),
        (OBSERVATION_DIM, NUM_ACTIONS, (8, 0), (), "hidden_sizes"),
        (OBSERVATION_DIM, NUM_ACTIONS, (8,), (4, -1), "stream_hidden_sizes"),
    ],
)
def test_rejects_invalid_configuration(
    observation_dim, num_actions, hidden_sizes, stream_hidden_sizes, match
):
    with pytest.raises(ValueError, match=match):
        DuelingQNetwork(observation_dim, num_actions, hidden_sizes, stream_hidden_sizes)


@pytest.mark.parametrize("shape", [(), (OBSERVATION_DIM + 1,), (2, 3, OBSERVATION_DIM)])
def test_rejects_invalid_observation_shape(network, shape):
    with pytest.raises(ValueError, match="observation"):
        network(torch.zeros(shape))
