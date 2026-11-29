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
