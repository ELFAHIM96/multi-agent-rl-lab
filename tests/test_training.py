import csv
import logging
import math
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from agents.dqn_agent import DQNConfig
from algorithms import IndependentDQN, ParameterSharingDQN
from environments.grid_world import GridWorld
from training.config import ExperimentConfig, TrainingConfig, load_yaml_section
from training.metrics import CSVMetricsWriter, EpisodeMetrics, metric_columns
from training.trainer import Trainer, checkpoint_name, load_checkpoint
from utils.replay_buffer import ReplayBatch

ROOT = Path(__file__).parents[1]
CONFIG_DIR = ROOT / "configs"
AGENT_CONFIG = DQNConfig(
    hidden_sizes=(16,),
    batch_size=4,
    buffer_capacity=500,
    learning_starts=0,
    epsilon_decay_steps=50,
    target_update_interval=10,
)
ENVIRONMENT = {"grid_size": 3, "num_agents": 2, "max_cycles": 15}


def make_config(
    output_dir: Path,
    environment: dict | None = None,
    agent: DQNConfig = AGENT_CONFIG,
    **training,
) -> ExperimentConfig:
    settings = {
        "num_episodes": 3,
        "seed": 0,
        "device": "cpu",
        "log_interval": 1,
        "checkpoint_interval": 2,
        "output_dir": str(output_dir),
        **training,
    }
    return ExperimentConfig(
        environment=environment or ENVIRONMENT,
        agent=agent,
        training=TrainingConfig(**settings),
    )


def make_trainer(
    tmp_path: Path,
    environment: dict | None = None,
    agent: DQNConfig = AGENT_CONFIG,
    **training,
) -> Trainer:
    return Trainer(make_config(tmp_path, environment, agent, **training))


def online_parameters(algorithm: IndependentDQN) -> dict[str, list[torch.Tensor]]:
    return {
        agent: [p.detach().cpu() for p in algorithm[agent].online_network.parameters()]
        for agent in algorithm.agents
    }


def parameters_equal(first: dict, second: dict) -> bool:
    return all(
        torch.equal(a, b)
        for agent in first
        for a, b in zip(first[agent], second[agent], strict=True)
    )


def only_transition(trainer: Trainer, agent: str) -> ReplayBatch:
    buffer = trainer.algorithm[agent].replay_buffer
    assert len(buffer) == 1
    return buffer.sample(1)


# Configuration


def test_repository_configs_load():
    config = ExperimentConfig.from_yaml(
        CONFIG_DIR / "environment.yaml", CONFIG_DIR / "dqn.yaml", CONFIG_DIR / "training.yaml"
    )

    assert config.environment == {"grid_size": 5, "num_agents": 2, "max_cycles": 100}
    assert config.agent == DQNConfig.from_yaml(CONFIG_DIR / "dqn.yaml")
    assert config.training.device == "auto"
    assert config.training.num_episodes > 0
    GridWorld(**config.environment)


def test_missing_section_and_unknown_keys_are_rejected(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("training:\n  num_episodes: 5\n  typo: 1\n")

    with pytest.raises(KeyError, match="grid_world"):
        load_yaml_section(path, "grid_world")
    with pytest.raises(TypeError, match="typo"):
        TrainingConfig.from_yaml(path)


def test_missing_training_keys_keep_their_defaults(tmp_path):
    path = tmp_path / "training.yaml"
    path.write_text("training:\n  num_episodes: 5\n")

    assert TrainingConfig.from_yaml(path) == TrainingConfig(num_episodes=5)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"num_episodes": 0}, "num_episodes"),
        ({"seed": -1}, "seed"),
        ({"train_frequency": 0}, "train_frequency"),
        ({"log_interval": 0}, "log_interval"),
        ({"success_window": 0}, "success_window"),
        ({"checkpoint_interval": -1}, "checkpoint_interval"),
    ],
)
def test_training_config_rejects_invalid_values(overrides, message):
    with pytest.raises(ValueError, match=message):
        TrainingConfig(**overrides)


def test_saved_config_reloads_as_all_three_files(tmp_path):
    config = make_config(tmp_path)
    path = tmp_path / "experiment.yaml"
    path.write_text(yaml.safe_dump(config.to_dict()))

    assert ExperimentConfig.from_yaml(path, path, path) == config


# Metrics


def make_metrics(loss: float = 0.5) -> EpisodeMetrics:
    return EpisodeMetrics(
        episode=1,
        total_steps=7,
        episode_length=7,
        episode_reward=1.0,
        agent_rewards={"agent_0": 1.0, "agent_1": 1.0},
        loss=loss,
        epsilon=0.9,
        success=True,
        success_rate=1.0,
    )


def test_metrics_row_matches_the_csv_columns():
    row = make_metrics().to_row()

    assert list(row) == metric_columns(["agent_0", "agent_1"])
    assert row["reward_agent_1"] == 1.0
    assert row["success"] == 1


def test_csv_writer_writes_header_and_one_row_per_episode(tmp_path):
    path = tmp_path / "nested" / "metrics.csv"

    with CSVMetricsWriter(path, ["agent_0", "agent_1"]) as writer:
        writer.write(make_metrics())
        writer.write(replace(make_metrics(loss=math.nan), episode=2))

    with path.open() as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 2
    assert list(rows[0]) == metric_columns(["agent_0", "agent_1"])
    assert float(rows[0]["loss"]) == 0.5
    assert math.isnan(float(rows[1]["loss"]))


# Episode loop


def test_episode_stores_every_agents_transition_and_counts_steps(tmp_path):
    trainer = make_trainer(tmp_path)

    first = trainer.run_episode()
    second = trainer.run_episode()

    assert (first.episode, second.episode) == (1, 2)
    assert second.total_steps == first.episode_length + second.episode_length
    assert 1 <= first.episode_length <= ENVIRONMENT["max_cycles"]
    for agent in trainer.algorithm.agents:
        assert len(trainer.algorithm[agent].replay_buffer) == second.total_steps
    assert set(first.agent_rewards) == {"agent_0", "agent_1"}
    assert second.epsilon == trainer.algorithm["agent_0"].epsilon


def test_successful_episode_ends_with_a_terminated_transition(tmp_path):
    # A single cell: the agent starts on its goal, so the first step succeeds.
    trainer = make_trainer(tmp_path, {"grid_size": 1, "num_agents": 1, "max_cycles": 5})

    metrics = trainer.run_episode()

    assert metrics.success
    assert (metrics.episode_length, metrics.episode_reward, metrics.success_rate) == (1, 1.0, 1.0)
    transition = only_transition(trainer, "agent_0")
    assert (transition.terminated.item(), transition.truncated.item()) == (1.0, 0.0)


def test_truncated_episode_is_not_a_success_and_stores_truncation(tmp_path):
    trainer = make_trainer(tmp_path, {"grid_size": 10, "num_agents": 1, "max_cycles": 1})

    metrics = trainer.run_episode()

    assert not metrics.success
    assert (metrics.episode_length, metrics.episode_reward, metrics.success_rate) == (1, 0.0, 0.0)
    transition = only_transition(trainer, "agent_0")
    assert (transition.terminated.item(), transition.truncated.item()) == (0.0, 1.0)


def test_success_rate_averages_over_the_recent_window(tmp_path):
    trainer = make_trainer(tmp_path, success_window=2)
    history = [trainer.run_episode() for _ in range(6)]

    for index, metrics in enumerate(history):
        window = history[max(0, index - 1) : index + 1]
        assert metrics.success_rate == sum(m.success for m in window) / len(window)
        # GridWorld rewards every agent with 1 exactly when all reach their goals.
        assert metrics.episode_reward == float(metrics.success)


@pytest.mark.parametrize("train_frequency", [1, 3])
def test_learning_updates_follow_train_frequency(tmp_path, train_frequency):
    trainer = make_trainer(tmp_path, train_frequency=train_frequency)

    for _ in range(3):
        metrics = trainer.run_episode()

    # Each update call trains once the buffer holds a batch, i.e. from step 4 on.
    update_steps = range(train_frequency, metrics.total_steps + 1, train_frequency)
    expected = sum(step >= AGENT_CONFIG.batch_size for step in update_steps)
    for agent in trainer.algorithm.agents:
        assert trainer.algorithm[agent].num_updates == expected
    assert math.isfinite(metrics.loss)


def test_loss_is_nan_before_learning_starts(tmp_path):
    trainer = make_trainer(tmp_path, agent=replace(AGENT_CONFIG, learning_starts=10_000))

    assert math.isnan(trainer.run_episode().loss)


# Reproducibility


def test_same_seed_reproduces_metrics_and_weights(tmp_path):
    first, second = make_trainer(tmp_path / "a"), make_trainer(tmp_path / "b")

    first_history = [first.run_episode().to_row() for _ in range(4)]
    second_history = [second.run_episode().to_row() for _ in range(4)]

    np.testing.assert_equal(first_history, second_history)
    assert parameters_equal(online_parameters(first.algorithm), online_parameters(second.algorithm))


def test_different_seeds_give_different_runs(tmp_path):
    first, second = make_trainer(tmp_path, seed=0), make_trainer(tmp_path, seed=1)

    assert not parameters_equal(
        online_parameters(first.algorithm), online_parameters(second.algorithm)
    )
    first_rows = [first.run_episode().to_row() for _ in range(5)]
    second_rows = [second.run_episode().to_row() for _ in range(5)]
    assert [row["loss"] for row in first_rows] != [row["loss"] for row in second_rows]


# Full runs, files and checkpoints


@pytest.mark.parametrize(
    ("checkpoint_interval", "expected"),
    [(2, [2, 4, 5]), (5, [5]), (0, [5])],
)
def test_checkpoints_are_saved_periodically_and_at_the_end(tmp_path, checkpoint_interval, expected):
    make_trainer(tmp_path, num_episodes=5, checkpoint_interval=checkpoint_interval).train()

    saved = sorted(path.name for path in (tmp_path / "checkpoints").iterdir())
    assert saved == [checkpoint_name(episode) for episode in expected]


def test_train_writes_config_metrics_and_restorable_checkpoint(tmp_path, caplog):
    config = make_config(tmp_path, num_episodes=4)
    trainer = Trainer(config)

    with caplog.at_level(logging.INFO, logger="training.trainer"):
        history = trainer.train()

    assert [metrics.episode for metrics in history] == [1, 2, 3, 4]
    assert "episode 4 |" in caplog.text

    saved_config = tmp_path / "config.yaml"
    assert ExperimentConfig.from_yaml(saved_config, saved_config, saved_config) == config

    with (tmp_path / "metrics.csv").open() as file:
        rows = list(csv.DictReader(file))
    assert [int(row["episode"]) for row in rows] == [1, 2, 3, 4]
    assert list(rows[0]) == metric_columns(trainer.env.possible_agents)
    assert int(rows[-1]["total_steps"]) == trainer.total_steps

    restored = IndependentDQN.from_env(GridWorld(**ENVIRONMENT), AGENT_CONFIG, seed=99)
    checkpoint = load_checkpoint(tmp_path / "checkpoints" / "episode_000004.pt", restored)
    assert (checkpoint["episode"], checkpoint["total_steps"]) == (4, trainer.total_steps)
    assert checkpoint["config"] == config.to_dict()
    assert parameters_equal(online_parameters(restored), online_parameters(trainer.algorithm))


@pytest.mark.parametrize(
    ("overrides", "algorithm", "algorithm_type"),
    [
        ({"double_dqn": True}, "Double IDQN", IndependentDQN),
        (
            {"dueling": True, "double_dqn": True, "stream_hidden_sizes": (8,)},
            "Dueling Double IDQN",
            IndependentDQN,
        ),
        ({"prioritized_replay": True, "priority_alpha": 0.5}, "PER IDQN", IndependentDQN),
        ({"parameter_sharing": True}, "PS-DQN", ParameterSharingDQN),
        (
            {"parameter_sharing": True, "agent_id_encoding": "one_hot", "dueling": True},
            "Dueling PS-DQN + ID",
            ParameterSharingDQN,
        ),
    ],
)
def test_algorithms_run_through_the_training_pipeline_from_yaml(
    tmp_path, caplog, overrides, algorithm, algorithm_type
):
    path = tmp_path / "experiment.yaml"
    agent = replace(AGENT_CONFIG, **overrides)
    config = make_config(tmp_path / "run", agent=agent)
    path.write_text(yaml.safe_dump(config.to_dict()))
    loaded = ExperimentConfig.from_yaml(path, path, path)
    trainer = Trainer(loaded)

    with caplog.at_level(logging.INFO, logger="training.trainer"):
        history = trainer.train()

    assert loaded.agent == agent
    assert type(trainer.algorithm) is algorithm_type
    assert all(trainer.algorithm[name].config == agent for name in trainer.algorithm.agents)
    assert f"Training 2 agents with {algorithm} (" in caplog.text
    assert f"Trained 3 episodes in {trainer.training_time_s:.1f} s" in caplog.text
    assert trainer.training_time_s > 0
    assert math.isfinite(history[-1].loss)
    saved = yaml.safe_load((tmp_path / "run" / "config.yaml").read_text())
    assert DQNConfig(**saved["dqn"]) == agent


def test_dqn_and_double_dqn_share_initial_weights_and_episodes(tmp_path):
    standard = make_trainer(tmp_path / "dqn")
    double = make_trainer(tmp_path / "ddqn", agent=replace(AGENT_CONFIG, double_dqn=True))

    # Identical settings apart from the flag: same starting networks and first episode.
    assert parameters_equal(
        online_parameters(standard.algorithm), online_parameters(double.algorithm)
    )
    first, other = standard.run_episode(), double.run_episode()
    assert (first.episode_length, first.success) == (other.episode_length, other.success)


def test_train_runs_only_once(tmp_path):
    trainer = make_trainer(tmp_path, num_episodes=1)
    trainer.train()

    with pytest.raises(RuntimeError, match="already"):
        trainer.train()


def test_trains_on_device(tmp_path, device):
    trainer = make_trainer(tmp_path, num_episodes=2, device=device)

    history = trainer.train()

    assert trainer.device.type == device
    assert len(history) == 2
    for agent in trainer.algorithm.agents:
        assert next(trainer.algorithm[agent].online_network.parameters()).device.type == device


# Training script


def test_training_script_runs_a_short_experiment(tmp_path):
    config_path = tmp_path / "experiment.yaml"
    config_path.write_text(yaml.safe_dump(make_config(tmp_path / "unused").to_dict()))
    output_dir = tmp_path / "run"

    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "train.py"),
            *("--environment-config", str(config_path)),
            *("--agent-config", str(config_path)),
            *("--training-config", str(config_path)),
            *("--episodes", "5", "--seed", "3", "--output-dir", str(output_dir)),
        ],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "Finished 5 episodes" in result.stderr
    with (output_dir / "metrics.csv").open() as file:
        assert len(list(csv.DictReader(file))) == 5
    saved = yaml.safe_load((output_dir / "config.yaml").read_text())
    assert saved["training"]["seed"] == 3
    assert saved["training"]["output_dir"] == str(output_dir)
    assert not (tmp_path / "unused").exists()


def test_output_dir_placeholder_is_filled_with_the_seed(tmp_path):
    trainer = Trainer(make_config(tmp_path / "seed_{seed}", seed=7))

    assert trainer.output_dir == tmp_path / "seed_7"
    assert Trainer(make_config(tmp_path), output_dir=tmp_path / "x").output_dir == tmp_path / "x"
