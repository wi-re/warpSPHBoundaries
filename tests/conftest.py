import pytest
import torch
import warp as wp
from warpSPHCore.wp_type_config import scalar_t


@pytest.fixture(params=["cpu", "cuda"])
def tensor(request):
    device = request.param
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    dtype = {wp.float32: torch.float32, wp.float64: torch.float64}[scalar_t]

    def make(values):
        return torch.tensor(values, device=device, dtype=dtype)

    return make


def pytest_collection_modifyitems(items):
    """CPU runs of registered cases are long: mark them slow.

    Per step: `-m "not slow"` plus the test files that touch the change.
    At a review gate: the whole suite.
    """
    for item in items:
        callspec = getattr(item, "callspec", None)
        if (item.get_closest_marker("registered_case") and callspec is not None
                and callspec.params.get("tensor") == "cpu"):
            item.add_marker(pytest.mark.slow)
