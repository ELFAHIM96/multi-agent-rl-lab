import copy

import numpy as np
import pytest
import torch
from torch import nn

from environments.grid_world import GridWorld
from models import DuelingQNetwork, QNetwork
from utils.replay_buffer import ReplayBuffer

OBSERVATION_DIM = 4
NUM_ACTIONS = 5
# Both architectures share one interface; dueling-specific tests are in test_dueling_network.py.
NetworkType = type[QNetwork] | type[DuelingQNetwork]


@pytest.fixture(params=[QNetwork, DuelingQNetwork])
def network_type(request: pytest.FixtureRequest) -> NetworkType:
    return request.param


@pytest.fixture
def network(network_type: NetworkType) -> QNetwork | DuelingQNetwork:
    torch.manual_seed(0)
    return network_type(OBSERVATION_DIM, NUM_ACTIONS, hidden_sizes=(32, 32))


@pytest.mark.parametrize("hidden_sizes", [(), (16,), (64, 64), (8, 16, 32)])
def test_output_dimensions(network_type, hidden_sizes):
    network = network_type(OBSERVATION_DIM, NUM_ACTIONS, hidden_sizes=hidden_sizes)

    single = network(torch.zeros(OBSERVATION_DIM))
    batch = network(torch.zeros(7, OBSERVATION_DIM))

    assert single.shape == (NUM_ACTIONS,)
    assert batch.shape == (7, NUM_ACTIONS)


def test_architecture_is_relu_mlp_with_linear_output():
    network = QNetwork(OBSERVATION_DIM, NUM_ACTIONS, hidden_sizes=(16, 8))
    layers = list(network.layers)

    assert [type(layer) for layer in layers] == [nn.Linear, nn.ReLU, nn.Linear, nn.ReLU, nn.Linear]
    assert [(layer.in_features, layer.out_features) for layer in layers[::2]] == [
        (OBSERVATION_DIM, 16),
        (16, 8),
        (8, NUM_ACTIONS),
    ]


def test_outputs_are_unnormalised_q_values(network):
    q_values = network(torch.randn(64, OBSERVATION_DIM) * 10)

    assert (q_values < 0).any()
    assert not torch.allclose(q_values.sum(dim=1), torch.ones(64))


def test_batched_forward_matches_individual_forward(network):
    observations = torch.randn(5, OBSERVATION_DIM)

    batched = network(observations)
    individual = torch.stack([network(observation) for observation in observations])

    torch.testing.assert_close(batched, individual)


def test_forward_is_deterministic(network):
    observations = torch.randn(3, OBSERVATION_DIM)

    torch.testing.assert_close(network(observations), network(observations))


def test_accepts_integer_grid_world_observations(network):
    env = GridWorld()
    observations, _ = env.reset(seed=0)

    q_values = network(torch.from_numpy(observations["agent_0"]))

    assert q_values.dtype == torch.float32
    assert q_values.shape == (env.action_space("agent_0").n,)


def test_gradients_reach_every_parameter(network):
    loss = network(torch.randn(16, OBSERVATION_DIM)).pow(2).mean()
    loss.backward()

    for name, parameter in network.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
        assert parameter.grad.abs().sum() > 0, name


def test_optimizer_step_updates_parameters_and_reduces_loss(network):
    observations = torch.randn(32, OBSERVATION_DIM)
    targets = torch.randn(32, NUM_ACTIONS)
    optimizer = torch.optim.Adam(network.parameters(), lr=1e-2)
    initial_parameters = copy.deepcopy(network.state_dict())

    def loss_value() -> torch.Tensor:
        return nn.functional.mse_loss(network(observations), targets)

    initial_loss = loss_value().item()
    for _ in range(50):
        optimizer.zero_grad()
        loss_value().backward()
        optimizer.step()

    for name, parameter in network.state_dict().items():
        assert not torch.equal(parameter, initial_parameters[name]), name
    assert loss_value().item() < initial_loss


def test_target_network_copy_produces_identical_q_values(network):
    target = type(network)(OBSERVATION_DIM, NUM_ACTIONS, hidden_sizes=(32, 32))
    target.load_state_dict(network.state_dict())
    observations = torch.randn(4, OBSERVATION_DIM)

    torch.testing.assert_close(target(observations), network(observations))


def test_works_with_replay_buffer_batches(network):
    buffer = ReplayBuffer(capacity=10, seed=0)
    for index in range(10):
        observation = np.full(OBSERVATION_DIM, index, dtype=np.int32)
        buffer.add(observation, index % NUM_ACTIONS, 1.0, observation + 1, False, False)
    batch = buffer.sample(batch_size=4)

    chosen = network(batch.observations).gather(1, batch.actions.unsqueeze(1)).squeeze(1)
    with torch.no_grad():
        next_values = network(batch.next_observations).max(dim=1).values
    targets = batch.rewards + 0.99 * (1.0 - batch.terminated) * next_values
    nn.functional.mse_loss(chosen, targets).backward()

    assert chosen.shape == (4,)
    assert all(parameter.grad is not None for parameter in network.parameters())


def test_forward_and_backward_on_device(network, device):
    network = network.to(device)
    observations = torch.randn(8, OBSERVATION_DIM, device=device)

    q_values = network(observations)
    q_values.sum().backward()

    assert q_values.device.type == device
    assert q_values.shape == (8, NUM_ACTIONS)
    assert all(parameter.grad.device.type == device for parameter in network.parameters())


@pytest.mark.parametrize(
    ("observation_dim", "num_actions", "hidden_sizes", "match"),
    [
        (0, NUM_ACTIONS, (8,), "observation_dim"),
        (OBSERVATION_DIM, 0, (8,), "num_actions"),
        (OBSERVATION_DIM, NUM_ACTIONS, (8, 0), "hidden_sizes"),
    ],
)
def test_rejects_invalid_configuration(
    network_type, observation_dim, num_actions, hidden_sizes, match
):
    with pytest.raises(ValueError, match=match):
        network_type(observation_dim, num_actions, hidden_sizes=hidden_sizes)


@pytest.mark.parametrize(
    "shape", [(OBSERVATION_DIM + 1,), (2, OBSERVATION_DIM + 1), (2, 3, OBSERVATION_DIM), ()]
)
def test_rejects_invalid_observation_shape(network, shape):
    with pytest.raises(ValueError, match="shape"):
        network(torch.zeros(shape))
