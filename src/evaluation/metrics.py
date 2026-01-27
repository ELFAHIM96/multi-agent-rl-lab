"""Aggregation of evaluation episodes into per-run and per-algorithm metrics.

Standard deviations are sample standard deviations (``ddof=1``), so they are NaN
when there is a single value, for example a spread across runs for an algorithm
that was evaluated from only one run.
"""

from collections.abc import Iterable

import pandas as pd

from evaluation.runner import EpisodeResult


def episodes_frame(results: Iterable[EpisodeResult]) -> pd.DataFrame:
    """Return one row per evaluation episode."""
    frame = pd.DataFrame([result.to_row() for result in results])
    if frame.empty:
        raise ValueError("no evaluation episodes to summarise")
    return frame


def _summarize(episodes: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    summary = episodes.groupby(by, sort=False).agg(
        episodes=("reward", "size"),
        mean_reward=("reward", "mean"),
        std_reward=("reward", "std"),
        success_rate=("success", "mean"),
        mean_length=("length", "mean"),
        std_length=("length", "std"),
        mean_time_ms=("duration_s", "mean"),
        total_time_s=("duration_s", "sum"),
    )
    summary["mean_time_ms"] *= 1_000
    return summary.reset_index()


def summarize_runs(episodes: pd.DataFrame) -> pd.DataFrame:
    """Return metrics of each (algorithm, run) pair over its evaluation episodes."""
    return _summarize(episodes, ["algorithm", "run"])


def summarize_algorithms(episodes: pd.DataFrame) -> pd.DataFrame:
    """Return metrics of each algorithm over all its runs' episodes.

    ``std_reward`` and ``std_length`` measure the spread across episodes. Because
    every run is evaluated on the same episodes, the means also equal the mean of
    the run means. ``std_reward_across_runs`` and ``std_success_rate_across_runs``
    measure how much independent training runs differ from each other.
    """
    summary = _summarize(episodes, ["algorithm"])
    across_runs = (
        summarize_runs(episodes)
        .groupby("algorithm", sort=False)
        .agg(
            runs=("run", "size"),
            std_reward_across_runs=("mean_reward", "std"),
            std_success_rate_across_runs=("success_rate", "std"),
        )
        .reset_index()
    )
    summary = summary.merge(across_runs, on="algorithm")
    columns = [
        "algorithm",
        "runs",
        "episodes",
        "mean_reward",
        "std_reward",
        "std_reward_across_runs",
        "success_rate",
        "std_success_rate_across_runs",
        "mean_length",
        "std_length",
        "mean_time_ms",
        "total_time_s",
    ]
    return summary[columns]
