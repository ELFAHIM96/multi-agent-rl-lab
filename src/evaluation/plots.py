"""Matplotlib charts of benchmark results and training learning curves.

Charts are drawn on a standalone :class:`~matplotlib.figure.Figure`, so they need no
display and leave pyplot's global state alone. Each algorithm keeps one colour in
every chart; values are labelled directly, so colour never carries meaning alone.
"""

from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

# Colours follow the algorithm, not its position in a chart.
ALGORITHM_COLORS = {"random": "#257de0", "greedy": "#f47230", "idqn": "#00b894"}
ALGORITHM_LABELS = {"random": "Random", "greedy": "Greedy", "idqn": "IDQN"}
FALLBACK_COLOR = "#666666"
INK = "#191919"
SECONDARY_INK = "#666666"
GRIDLINE = "#e7e7e7"
BASELINE = "#c2c2c2"
RUN_LINE = "#b3b3b3"
BAR_WIDTH = 0.6
# Run dots sit just right of their bar, clear of the mean label above the bar.
RUN_DOT_OFFSET = BAR_WIDTH / 2 + 0.08

# (summary column, panel title, value format)
COMPARISON_PANELS = (
    ("mean_reward", "Mean reward", "{:.2f}"),
    ("success_rate", "Success rate", "{:.0%}"),
    ("mean_length", "Episode length (steps)", "{:.1f}"),
    ("mean_time_ms", "Time per episode (ms)", "{:.2f}"),
)
# (training metrics column, panel title)
LEARNING_CURVE_PANELS = (
    ("episode_reward", "Reward"),
    ("success", "Success rate"),
    ("episode_length", "Episode length (steps)"),
)


def _style(axes: Axes) -> None:
    """Recessive chrome: hairline horizontal grid and baseline, no box."""
    axes.set_facecolor("white")
    for side in ("top", "right", "left"):
        axes.spines[side].set_visible(False)
    axes.spines["bottom"].set_color(BASELINE)
    axes.grid(axis="y", color=GRIDLINE, linewidth=0.8)
    axes.set_axisbelow(True)
    axes.tick_params(colors=SECONDARY_INK, labelsize=9, length=0)


def plot_comparison(summary: pd.DataFrame, runs: pd.DataFrame, path: str | Path) -> Path:
    """Save a bar chart per metric comparing the algorithms.

    Args:
        summary: Output of :func:`evaluation.metrics.summarize_algorithms`; bars.
        runs: Output of :func:`evaluation.metrics.summarize_runs`; algorithms with
            several training runs show each run's value as a dot over the bar.
        path: Image file to write; its extension picks the format.
    """
    names = list(summary["algorithm"])
    positions = np.arange(len(names))
    colors = [ALGORITHM_COLORS.get(name, FALLBACK_COLOR) for name in names]
    episodes = int(summary["episodes"].iloc[0] / summary["runs"].iloc[0])

    figure = Figure(figsize=(3 * len(COMPARISON_PANELS), 3.6), layout="constrained")
    for axes, (column, title, value_format) in zip(
        figure.subplots(1, len(COMPARISON_PANELS)), COMPARISON_PANELS, strict=True
    ):
        _style(axes)
        values = summary[column].to_numpy(dtype=float)
        axes.bar(positions, values, width=BAR_WIDTH, color=colors)

        tops = values.copy()
        for index, name in enumerate(names):
            run_values = runs.loc[runs["algorithm"] == name, column].to_numpy(dtype=float)
            if len(run_values) > 1:
                axes.scatter(
                    np.full(len(run_values), index + RUN_DOT_OFFSET),
                    run_values,
                    s=36,
                    color=INK,
                    edgecolors="white",
                    linewidths=1.5,
                    zorder=3,
                )
                tops[index] = max(tops[index], run_values.max())
        for index, value in enumerate(values):
            axes.annotate(
                value_format.format(value),
                (index, value),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                color=INK,
                fontsize=9,
            )

        axes.set_title(title, loc="left", color=INK, fontsize=10)
        axes.set_xticks(positions, [ALGORITHM_LABELS.get(name, name) for name in names])
        axes.set_ylim(0, max(float(np.nanmax(tops)), 1e-9) * 1.18)
        if column == "success_rate":
            axes.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))

    note = f"Bars: mean over {episodes} evaluation episodes per run"
    if (summary["runs"] > 1).any():
        note += "; dots beside a bar: its individual training runs"
    figure.suptitle(note, color=SECONDARY_INK, fontsize=9, x=0.01, ha="left")
    return _save(figure, path)


def plot_learning_curves(
    training_metrics: Mapping[str, pd.DataFrame], path: str | Path, window: int = 20
) -> Path:
    """Save IDQN learning curves: each run in gray, their mean in IDQN's colour.

    Args:
        training_metrics: Each run's ``metrics.csv`` from training, keyed by run name.
        path: Image file to write; its extension picks the format.
        window: Episodes in the rolling mean that smooths each curve.
    """
    if not training_metrics:
        raise ValueError("training_metrics must contain at least one run")
    if window < 1:
        raise ValueError("window must be positive")

    figure = Figure(figsize=(7.5, 7.5), layout="constrained")
    panels = figure.subplots(len(LEARNING_CURVE_PANELS), 1, sharex=True)
    for axes, (column, title) in zip(panels, LEARNING_CURVE_PANELS, strict=True):
        _style(axes)
        curves = pd.DataFrame(
            {
                run: metrics.set_index("episode")[column].rolling(window, min_periods=1).mean()
                for run, metrics in training_metrics.items()
            }
        )
        if len(curves.columns) > 1:
            for run in curves:
                axes.plot(curves.index, curves[run], color=RUN_LINE, linewidth=1)
        axes.plot(curves.index, curves.mean(axis=1), color=ALGORITHM_COLORS["idqn"], linewidth=2)
        axes.set_title(title, loc="left", color=INK, fontsize=10)
        if column == "success":
            axes.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))

    run_count = len(training_metrics)
    panels[0].legend(
        handles=[
            panels[0].lines[-1],
            *([panels[0].lines[0]] if run_count > 1 else []),
        ],
        labels=[
            f"Mean of {run_count} runs" if run_count > 1 else "Run",
            *(["Individual runs"] if run_count > 1 else []),
        ],
        loc="lower right",
        frameon=False,
        fontsize=9,
        labelcolor=SECONDARY_INK,
    )
    panels[-1].set_xlabel("Training episode", color=SECONDARY_INK, fontsize=9)
    figure.suptitle(
        f"IDQN training, {window}-episode rolling mean",
        color=SECONDARY_INK,
        fontsize=9,
        x=0.01,
        ha="left",
    )
    return _save(figure, path)


def _save(figure: Figure, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150, facecolor="white")
    return path
