"""Deep Q-Network agent for discrete action spaces."""

import copy
from collections.abc import Sequence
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
from utils.prioritized_replay_buffer import PrioritizedReplayBuffer
from utils.replay_buffer import ReplayBatch, ReplayBuffer, SeedLike
from utils.schedules import linear_schedule

# How a parameter-sharing algorithm tells agents apart: not at all, or by appending a
# one-hot agent index to each observation.
AGENT_ID_ENCODINGS = ("none", "one_hot")


@dataclass(frozen=True)
class DQNConfig:
    """Hyperparameters of :class:`DQNAgent`; see ``configs/dqn.yaml``.

    ``parameter_sharing`` and ``agent_id_encoding`` do not change a single learner:
    they choose how a multi-agent algorithm organises its learners (see
    :func:`algorithms.make_algorithm`).
    """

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
    prioritized_replay: bool = False
    priority_alpha: float = 0.6
    priority_beta: float = 0.4
    priority_beta_annealing_steps: int = 10_000
    priority_epsilon: float = 1e-6
    parameter_sharing: bool = False
    agent_id_encoding: str = "none"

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
            # The priority_* values are checked by PrioritizedReplayBuffer when it is built.
            "prioritized_replay must be true or false": isinstance(self.prioritized_replay, bool),
            "parameter_sharing must be true or false": isinstance(self.parameter_sharing, bool),
            f"agent_id_encoding must be one of {list(AGENT_ID_ENCODINGS)}": (
                self.agent_id_encoding in AGENT_ID_ENCODINGS
            ),
            "agent_id_encoding needs parameter_sharing: true": (
                self.parameter_sharing or self.agent_id_encoding == "none"
            ),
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
        """Readable name of the configured DQN variant, such as ``"PER Dueling Double DQN"``."""
        flags = (
            ("PER", self.prioritized_replay),
            ("Dueling", self.dueling),
            ("Double", self.double_dqn),
        )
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
        self.replay_buffer = self._build_replay_buffer(buffer_seed)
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

    def _build_replay_buffer(self, seed: SeedLike) -> ReplayBuffer:
        """Return a uniform or, with ``config.prioritized_replay``, a prioritized buffer."""
        config = self.config
        if config.prioritized_replay:
            return PrioritizedReplayBuffer(
                config.buffer_capacity,
                alpha=config.priority_alpha,
                beta=config.priority_beta,
                beta_annealing_steps=config.priority_beta_annealing_steps,
                epsilon=config.priority_epsilon,
                seed=seed,
            )
        return ReplayBuffer(config.buffer_capacity, seed=seed)

    @property
    def epsilon(self) -> float:
        """Exploration rate, decayed linearly with ``num_steps``.

        ``num_steps`` counts :meth:`observe` and :meth:`observe_batch` calls, one per
        environment step.
        """
        config = self.config
        return linear_schedule(
            config.epsilon_start, config.epsilon_end, config.epsilon_decay_steps, self.num_steps
        )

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

    def act_batch(self, observations: np.ndarray) -> np.ndarray:
        """Choose an action for each row of ``observations`` with one forward pass.

        Each row explores independently with probability ``epsilon`` in training mode;
        in evaluation mode every action is greedy. Returns an ``int64`` array.
        """
        if not self.training:
            return self._greedy_actions(observations)
        explore = self._rng.random(len(observations)) < self.epsilon
        random_actions = self._rng.integers(self.num_actions, size=len(observations))
        if explore.all():
            return random_actions
        return np.where(explore, random_actions, self._greedy_actions(observations))

    def greedy_action(self, observation: np.ndarray) -> int:
        """Return the action with the highest Q-value under the online network."""
        return int(self._q_values(observation).argmax().item())

    def _greedy_actions(self, observations: np.ndarray) -> np.ndarray:
        """Return the greedy action of each row of ``observations``."""
        return self._q_values(observations).argmax(dim=1).cpu().numpy()

    def _q_values(self, observations: np.ndarray) -> torch.Tensor:
        """Online-network Q-values of ``observations``, without tracking gradients."""
        with torch.no_grad():
            return self.online_network(torch.as_tensor(observations, device=self.device))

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

    def observe_batch(
        self,
        observations: np.ndarray,
        actions: Sequence[int],
        rewards: Sequence[float],
        next_observations: np.ndarray,
        terminated: Sequence[bool],
        truncated: Sequence[bool],
    ) -> None:
        """Store one transition per row and advance the epsilon schedule once.

        For learners shared by several agents: one environment step yields one
        transition per agent but counts as a single step of exploration decay.
        """
        for transition in zip(
            observations, actions, rewards, next_observations, terminated, truncated, strict=True
        ):
            self.replay_buffer.add(*transition)
        self.num_steps += 1

    def update(self) -> float | None:
        """Run one gradient step on a sampled batch and return its loss.

        Returns ``None`` without updating while the buffer holds fewer than
        ``max(batch_size, learning_starts)`` transitions. With prioritized replay, the
        sampled transitions' priorities are then set from their new TD errors. The
        target network is synchronised every ``target_update_interval`` updates.
        """
        if len(self.replay_buffer) < max(self.config.batch_size, self.config.learning_starts):
            return None

        batch = self.replay_buffer.sample(self.config.batch_size, device=self.device)
        loss, td_errors = self.compute_loss(batch)

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online_network.parameters(), self.config.max_grad_norm)
        self.optimizer.step()
        if isinstance(self.replay_buffer, PrioritizedReplayBuffer):
            self.replay_buffer.update_priorities(batch.indices, td_errors.cpu().numpy())

        self.num_updates += 1
        if self.num_updates % self.config.target_update_interval == 0:
            self.sync_target_network()
        return loss.item()

    def compute_loss(self, batch: ReplayBatch) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the Huber loss between Q(s, a) and the Bellman targets, and the TD errors.

        With importance-sampling ``batch.weights`` (prioritized replay), each
        transition's loss is scaled by its weight before averaging. The TD errors,
        ``Q(s, a) - target`` per transition, are detached from the graph.
        """
        q_values = self.online_network(batch.observations)
        chosen_q_values = q_values.gather(1, batch.actions.unsqueeze(1)).squeeze(1)
        targets = self.compute_targets(batch)
        if batch.weights is None:
            loss = nn.functional.smooth_l1_loss(chosen_q_values, targets)
        else:
            losses = nn.functional.smooth_l1_loss(chosen_q_values, targets, reduction="none")
            loss = (batch.weights * losses).mean()
        return loss, (chosen_q_values - targets).detach()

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
