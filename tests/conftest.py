"""Shared pytest fixtures."""

import pytest
import torch


@pytest.fixture(
    params=[
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"),
        ),
        pytest.param(
            "mps",
            marks=pytest.mark.skipif(
                not torch.backends.mps.is_available(), reason="MPS unavailable"
            ),
        ),
    ]
)
def device(request: pytest.FixtureRequest) -> str:
    """Each PyTorch device type, skipping those this machine lacks."""
    return request.param
