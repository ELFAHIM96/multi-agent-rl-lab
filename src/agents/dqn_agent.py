"""Deep Q-Network agent for discrete action spaces."""

import copy
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Self

import numpy as np
import torch
import yaml
from torch import nn

from agents.base_agent import BaseAgent
from models.dueling_network import DuelingQNetwork
from models.q_network import QNetwork
from utils.replay_buffer import ReplayBatch, ReplayBuffer


@dataclass(frozen=True)
class DQNConfig:
    """Hyperparameters of :class:`DQNAgent`; see ``configs/dqn.yaml``."""

    hidden_sizes: tuple[int, ...] = (64, 64)
    learning_rate: float = 1e-3
    gamma: float = 0.99
    batch_size: int = 64
    max_grad_norm: float = 10.0
    buffer_capacity: int = 50_000
    learning_starts: int = 1_000
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_steps: int = 10_000
    target_update_interval: int = 500
    tau: float = 1.0
    double_dqn: bool = False
    dueling: bool = False
    stream_hidden_sizes: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "hidden_sizes", tuple(self.hidden_sizes))
        object.__setattr__(self, "stream_hidden_sizes", tuple(self.stream_hidden_sizes))
        checks = {
            "learning_rate must be positive": self.learning_rate > 0,
            "gamma must be in [0, 1]": 0 <= self.gamma <= 1,
            "batch_size must be positive": self.batch_size > 0,
            "max_grad_norm must be positive": self.max_grad_norm > 0,
            "buffer_capacity must be at least batch_size": self.buffer_capacity >= self.batch_size,
            "learning_starts must be non-negative": self.learning_starts >= 0,
            "epsilon_start must be in [0, 1]": 0 <= self.epsilon_start <= 1,
            "epsilon_end must be in [0, 1]": 0 <= self.epsilon_end <= 1,
            "epsilon_decay_steps must be non-negative": self.epsilon_decay_steps >= 0,
            "target_update_interval must be positive": self.target_update_interval > 0,
            "tau must be in (0, 1]": 0 < self.tau <= 1,
            "double_dqn must be true or false": isinstance(self.double_dqn, bool),
            "dueling must be true or false": isinstance(self.dueling, bool),
            "stream_hidden_sizes needs dueling: true": self.dueling or not self.stream_hidden_sizes,
        }
        for message, valid in checks.items():
            if not valid:
                raise ValueError(message)

    @classmethod
    def from_yaml(cls, path: str | Path, section: str = "dqn") -> Self:
        """Load a configuration from the ``section`` key of a YAML file.

        Keys missing from the file keep their default; unknown keys raise ``TypeError``.
        """
        with Path(path).open(encoding="utf-8") as file:
            data: dict[str, Any] = yaml.safe_load(file) or {}
        return cls(**data.get(section, {}))

    @property
    def variant(self) -> str:
        """Readable name of the configured DQN variant, such as ``"Dueling Double DQN"``."""
        flags = (("Dueling", self.dueling), ("Double", self.double_dqn))
        return " ".join([*(name for name, on in flags if on), "DQN"])

    def to_dict(self) -> dict[str, Any]:
        """Return the configuration as a plain, YAML-ready dictionary (lists, not tuples)."""
        return {
            key: list(value) if isinstance(value, tuple) else value
            for key, value in asdict(self).items()
        }


class DQNAgent(BaseAgent):
    """DQN learner with an online and a target Q-network.

    Typical use inside a training loop::

        action = agent.act(observation)
        ...  # env.step(action)
        agent.observe(observation, action, reward, next_observation, terminated, truncated)
        loss = agent.update()  # None until enough transitions are stored

    In training mode, :meth:`act` explores with epsilon-greedy; in evaluation mode
    (:meth:`eval`) it always picks the greedy action.
    """

    def __init__(
        self,
        observation_dim: int,
        num_actions: int,
        config: DQNConfig | None = None,
        seed: int | None = None,
        device: torch.device | str = "cpu",
    ) -> None:
        """Create the networks, optimiser and replay buffer.

        Args:
            observation_dim: Length of a flat observation vector.
            num_actions: Number of discrete actions.
            config: Hyperparameters; defaults to ``DQNConfig()``.
            seed: Seeds network initialisation, exploration and replay sampling
                without touching PyTorch's global random state.
            device: Device holding the networks and training batches.
        """
        self.config = config or DQNConfig()
        self.num_actions = num_actions
        self.device = torch.device(device)

        network_seed, exploration_seed, buffer_seed = np.random.SeedSequence(seed).spawn(3)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(network_seed.generate_state(1)[0]))
            online = self._build_network(observation_dim, num_actions)
        self.online_network = online.to(self.device)
        self.target_network = copy.deepcopy(self.online_network)
        self.target_network.requires_grad_(False)
        self.target_network.eval()

        self.optimizer = torch.optim.Adam(
            self.online_network.parameters(), lr=self.config.learning_rate
        )
        self.replay_buffer = ReplayBuffer(self.config.buffer_capacity, seed=buffer_seed)
        self._rng = np.random.default_rng(exploration_seed)
        self.training = True
        self.num_steps = 0
        self.num_updates = 0

    def _build_network(self, observation_dim: int, num_actions: int) -> nn.Module:
        """Return the standard or, with ``config.dueling``, the dueling Q-network."""
        config = self.config
        if config.dueling:
            return DuelingQNetwork(
                observation_dim, num_actions, config.hidden_sizes, config.stream_hidden_sizes
            )
        return QNetwork(observation_dim, num_actions, config.hidden_sizes)

    @property
    def epsilon(self) -> float:
        """Exploration rate, decayed linearly with the number of stored transitions."""
        config = self.config
        if self.num_steps >= config.epsilon_decay_steps:
            return config.epsilon_end
        progress = self.num_steps / config.epsilon_decay_steps
        return config.epsilon_start + progress * (config.epsilon_end - config.epsilon_start)

    def train(self, mode: bool = True) -> Self:
        """Switch to training mode (epsilon-greedy) or, with ``mode=False``, evaluation."""
        self.training = mode
        self.online_network.train(mode)
        return self

    def eval(self) -> Self:
        """Switch to evaluation mode: greedy actions, no exploration."""
        return self.train(False)

    def act(self, observation: np.ndarray) -> int:
        """Choose an action: epsilon-greedy in training mode, greedy in evaluation mode."""
        if self.training and self._rng.random() < self.epsilon:
            return int(self._rng.integers(self.num_actions))
        return self.greedy_action(observation)

    def greedy_action(self, observation: np.ndarray) -> int:
        """Return the action with the highest Q-value under the online network."""
        with torch.no_grad():
            q_values = self.online_network(torch.as_tensor(observation, device=self.device))
        return int(q_values.argmax().item())

    def reset(self, seed: int | None = None) -> None:
        """Reseed exploration when ``seed`` is given; learned state is kept."""
        if seed is not None:
            self._rng = np.random.default_rng(seed)

    def observe(
        self,
        observation: np.ndarray,
        action: int,
        reward: float,
        next_observation: np.ndarray,
        terminated: bool,
        truncated: bool,
    ) -> None:
        """Store a transition in the replay buffer and advance the epsilon schedule."""
        self.replay_buffer.add(observation, action, reward, next_observation, terminated, truncated)
        self.num_steps += 1

    def update(self) -> float | None:
        """Run one gradient step on a sampled batch and return its loss.

        Returns ``None`` without updating while the buffer holds fewer than
        ``max(batch_size, learning_starts)`` transitions. The target network is
        synchronised every ``target_update_interval`` updates.
        """
        if len(self.replay_buffer) < max(self.config.batch_size, self.config.learning_starts):
            return None

        batch = self.replay_buffer.sample(self.config.batch_size, device=self.device)
        loss = self.compute_loss(batch)

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online_network.parameters(), self.config.max_grad_norm)
        self.optimizer.step()

        self.num_updates += 1
        if self.num_updates % self.config.target_update_interval == 0:
            self.sync_target_network()
        return loss.item()

    def compute_loss(self, batch: ReplayBatch) -> torch.Tensor:
        """Huber loss between Q(s, a) and the Bellman targets of ``batch``."""
        q_values = self.online_network(batch.observations)
        chosen_q_values = q_values.gather(1, batch.actions.unsqueeze(1)).squeeze(1)
        return nn.functional.smooth_l1_loss(chosen_q_values, self.compute_targets(batch))

    @torch.no_grad()
    def compute_targets(self, batch: ReplayBatch) -> torch.Tensor:
        """Bellman targets ``r + gamma * (1 - terminated) * V(s')``.

        Standard DQN uses ``V(s') = max_a' Q_target(s', a')``. Double DQN
        (``config.double_dqn``) lets the online network pick the next action and the
        target network value it, ``V(s') = Q_target(s', argmax_a' Q_online(s', a'))``,
        which reduces the overestimation that comes from one network doing both.

        Only ``terminated`` stops bootstrapping. A ``truncated`` transition ended
        because of a time limit, not because the task finished, so its next state
        still has value and is bootstrapped like any other.
        """
        next_q_values = self.target_network(batch.next_observations)
        if self.config.double_dqn:
            next_actions = self.online_network(batch.next_observations).argmax(dim=1)
            next_values = next_q_values.gather(1, next_actions.unsqueeze(1)).squeeze(1)
        else:
            next_values = next_q_values.max(dim=1).values
        return batch.rewards + self.config.gamma * (1.0 - batch.terminated) * next_values

    def state_dict(self) -> dict[str, Any]:
        """Return the learned state: both networks, the optimiser and the step counters.

        The replay buffer and random generators are not included, so a checkpoint
        restores what the agent has learned but not its exact exploration stream.
        """
        return {
            "online_network": self.online_network.state_dict(),
            "target_network": self.target_network.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "num_steps": self.num_steps,
            "num_updates": self.num_updates,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore a state produced by :meth:`state_dict`."""
        self.online_network.load_state_dict(state["online_network"])
        self.target_network.load_state_dict(state["target_network"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.num_steps = int(state["num_steps"])
        self.num_updates = int(state["num_updates"])

    @torch.no_grad()
    def sync_target_network(self) -> None:
        """Move target weights towards online weights: ``target += tau * (online - target)``.

        With ``tau == 1`` this is an exact hard copy.
        """
        for target, online in zip(
            self.target_network.parameters(), self.online_network.parameters(), strict=True
        ):
            if self.config.tau == 1.0:
                target.copy_(online)
            else:
                target.lerp_(online, self.config.tau)
