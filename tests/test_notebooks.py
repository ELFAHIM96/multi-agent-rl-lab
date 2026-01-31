"""Notebooks are committed without outputs, so no images or result data reach git."""

import json
from pathlib import Path

import pytest

NOTEBOOKS = sorted((Path(__file__).parents[1] / "notebooks").glob("*.ipynb"))


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda path: path.name)
def test_notebook_is_saved_without_outputs(path):
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]

    with_outputs = [
        index
        for index, cell in enumerate(cells)
        if cell["cell_type"] == "code" and (cell.get("outputs") or cell.get("execution_count"))
    ]

    assert not with_outputs, (
        f"{path.name} has outputs in cells {with_outputs}; clear all outputs before committing"
    )
