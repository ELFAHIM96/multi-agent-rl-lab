"""Matplotlib charts of benchmark results and training learning curves.

Charts are drawn on a standalone :class:`~matplotlib.figure.Figure`, so they need no
display and leave pyplot's global state alone. Each algorithm keeps one colour in
every chart of a benchmark; values are labelled directly, so colour never carries
meaning alone.
"""

import textwrap
from collections.abc import Iterable, Mapping
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from algorithms import IDQN
from evaluation.policies import ALGORITHM_LABELS, BASELINES
from utils.style import BASELINE, CATEGORICAL_COLORS, GRIDLINE, INK, SECONDARY_INK, SURFACE

FALLBACK_COLOR = SECONDARY_INK
BAR_WIDTH = 0.6
# Characters per line of an algorithm's name under its bar; longer words stay whole.
TICK_LABEL_WIDTH = 6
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


_RANK = {name: index for index, name in enumerate(ALGORITHM_LABELS)}


def _canonical_order(name: str) -> tuple[int, str]:
    """Sort key: known algorithms in ``ALGORITHM_LABELS`` order, then others by name."""
    return (_RANK.get(name, len(_RANK)), name)


def algorithm_colors(names: Iterable[str]) -> dict[str, str]:
    """Colour of each algorithm in ``names``, consistent across a benchmark's charts.

    The baselines always take the first palette slots. The trained variants among
    ``names`` take the next ones in their fixed order, so charts of the same variants
    colour them alike; there are more possible variants than colours, so they cannot
    each keep one colour everywhere. Variants beyond the palette get the fallback.
    """
    colors = dict(zip(BASELINES, CATEGORICAL_COLORS, strict=False))
    trained = sorted({name for name in names if name not in BASELINES}, key=_canonical_order)
    colors.update(zip(trained, CATEGORICAL_COLORS[len(BASELINES) :], strict=False))
    return {name: colors.get(name, FALLBACK_COLOR) for name in names}


def _tick_label(name: str) -> str:
    """An algorithm's label wrapped to fit under its bar, such as ``"PS-DQN\n+ ID"``."""
    return textwrap.fill(
        ALGORITHM_LABELS.get(name, name),
        TICK_LABEL_WIDTH,
        break_long_words=False,
        break_on_hyphens=False,
    )


def _style(axes: Axes) -> None:
    """Recessive chrome: hairline horizontal grid and baseline, no box."""
    axes.set_facecolor(SURFACE)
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
    colors = list(algorithm_colors(names).values())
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
        # Multi-word labels wrap, so neighbouring labels never run into each other.
        labels = [_tick_label(name) for name in names]
        axes.set_xticks(positions, labels)
        axes.set_ylim(0, max(float(np.nanmax(tops)), 1e-9) * 1.18)
        if column == "success_rate":
            axes.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))

    note = f"Bars: mean over {episodes} evaluation episodes per run"
    if (summary["runs"] > 1).any():
        note += "; dots beside a bar: its individual training runs"
    figure.suptitle(note, color=SECONDARY_INK, fontsize=9, x=0.01, ha="left")
    return _save(figure, path)


def plot_learning_curves(
    training_metrics: Mapping[str, pd.DataFrame],
    path: str | Path,
    window: int = 20,
    algorithms: Mapping[str, str] | None = None,
) -> Path:
    """Save training learning curves: per algorithm, the mean of its runs and each run.

    Args:
        training_metrics: Each run's ``metrics.csv`` from training, keyed by run name.
        path: Image file to write; its extension picks the format.
        window: Episodes in the rolling mean that smooths each curve.
        algorithms: Algorithm of each run, such as ``"idqn"`` or ``"dueling_iddqn"``; runs of
            the same algorithm are averaged together. Defaults to ``"idqn"`` for all.
    """
    if not training_metrics:
        raise ValueError("training_metrics must contain at least one run")
    if window < 1:
        raise ValueError("window must be positive")
    groups: dict[str, list[str]] = {}
    for run in training_metrics:
        groups.setdefault((algorithms or {}).get(run, IDQN), []).append(run)
    # Algorithms in their fixed order, so curves and legend never reorder.
    groups = dict(sorted(groups.items(), key=lambda item: _canonical_order(item[0])))
    colors = algorithm_colors(groups)

    figure = Figure(figsize=(7.5, 7.5), layout="constrained")
    panels = figure.subplots(len(LEARNING_CURVE_PANELS), 1, sharex=True)
    for axes, (column, title) in zip(panels, LEARNING_CURVE_PANELS, strict=True):
        _style(axes)
        for algorithm, runs in groups.items():
            color = colors[algorithm]
            curves = pd.DataFrame(
                {
                    run: training_metrics[run]
                    .set_index("episode")[column]
                    .rolling(window, min_periods=1)
                    .mean()
                    for run in runs
                }
            )
            if len(runs) > 1:
                for run in curves:
                    axes.plot(curves.index, curves[run], color=color, linewidth=1, alpha=0.3)
            label = ALGORITHM_LABELS.get(algorithm, algorithm)
            runs_text = f"mean of {len(runs)} runs" if len(runs) > 1 else "1 run"
            axes.plot(
                curves.index,
                curves.mean(axis=1),
                color=color,
                linewidth=2,
                label=f"{label}, {runs_text}",
            )
        axes.set_title(title, loc="left", color=INK, fontsize=10)
        if column == "success":
            axes.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))

    panels[0].legend(loc="lower right", frameon=False, fontsize=9, labelcolor=SECONDARY_INK)
    panels[-1].set_xlabel("Training episode", color=SECONDARY_INK, fontsize=9)
    note = f"Training, {window}-episode rolling mean"
    if any(len(runs) > 1 for runs in groups.values()):
        note += "; thin lines are individual runs"
    figure.suptitle(note, color=SECONDARY_INK, fontsize=9, x=0.01, ha="left")
    return _save(figure, path)


def _save(figure: Figure, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150, facecolor=SURFACE)
    return path
