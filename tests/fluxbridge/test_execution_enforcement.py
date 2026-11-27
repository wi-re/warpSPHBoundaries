"""F6: the enforcement instrument must catch violations in dependencies too."""
import gc
import sys
from types import ModuleType
import numpy as np
import pytest
import warp as wp
from warpSPHBoundaries.validation.execution import ResidentExecution, AllocationPeak
from test_resident_search import DEVICES, TYPES


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('precision,budget', TYPES)
def test_escape_boundaries_and_dependency_aliases(device, precision, budget, monkeypatch):
    device = wp.get_device(device)
    real = getattr(wp, precision)
    a = wp.ones(4, dtype=real, device=device)
    other = wp.zeros(4, dtype=wp.float64 if real == wp.float32 else wp.float32, device=device)
    host = wp.ones(4, dtype=real, device='cpu')
    # A dependency alias, including a prebound NumPy ufunc, cannot evade the
    # guard just by avoiding the frontend's `np` module name.
    dep = ModuleType('warpSPHCore.radiusSearch._f6_dependency_probe')
    dep.numerics = np
    dep.prebound_add = np.add
    monkeypatch.setitem(sys.modules, dep.__name__, dep)
    probes = [lambda: a.numpy(), lambda: a.assign([1., 2., 3., 4.]),
              lambda: wp.array([1., 2.], dtype=real, device=device),
              lambda: a.to('cpu'), lambda: wp.copy(a, other),
              lambda: wp.synchronize_device(device),
              lambda: dep.numerics.zeros(4), lambda: dep.prebound_add(1., 2.)]
    if device.is_cuda:
        original_copy = wp.copy
        probes.append(lambda: wp.copy(host, a))
        probes.append(lambda: wp.copy(a, host))
        # Previously imported API aliases must still hit native transfer guards.
        probes.append(lambda: original_copy(host, a))
        probes.append(lambda: original_copy(a, host))
    for probe in probes:
        with ResidentExecution(device):
            with pytest.raises(AssertionError, match='resident execution'):
                probe()
    # Positive control: same-device, same-precision resident copies still work.
    b = wp.zeros_like(a)
    with ResidentExecution(device, allocations=True):
        wp.copy(b, a)
    np.testing.assert_array_equal(a.numpy(), b.numpy())
    with ResidentExecution(device, allocations=True):
        with pytest.raises(AssertionError, match='resident execution'):
            wp.empty(4, dtype=real, device=device)


@pytest.mark.parametrize('device', DEVICES)
def test_native_allocator_peak_includes_freed_temporaries(device):
    device = wp.get_device(device)
    with AllocationPeak() as tracker:
        a = wp.empty(8192, dtype=wp.float32, device=device)
        b = wp.empty(4096, dtype=wp.float64, device=device)
        before = tracker.snapshot()
        assert before['live_bytes'] == before['peak_bytes'] == 65536
        del b
        gc.collect()
        after = tracker.snapshot()
        assert after['live_bytes'] == 32768
        assert after['peak_bytes'] == 65536
        assert after['allocation_count'] == 2
        del a
    wp.synchronize_device(device)


@pytest.mark.skipif(not wp.is_cuda_available(), reason='CUDA unavailable')
def test_cuda_pool_counters_distinguish_used_and_reserved():
    from warpSPHBoundaries.validation.execution import CudaPool
    device = wp.get_device('cuda:0')
    pool = CudaPool(device)
    gc.collect()
    wp.synchronize_device(device)
    baseline = pool.snapshot()['used_bytes']
    pool.reset_high()
    a = wp.empty(262144, dtype=wp.float32, device=device)
    wp.synchronize_device(device)
    live = pool.snapshot()
    assert live['used_bytes'] >= baseline + 1048576
    assert live['used_peak_bytes'] >= live['used_bytes']
    assert live['reserved_bytes'] >= live['used_bytes']
    del a
    gc.collect()
    wp.synchronize_device(device)
    assert pool.snapshot()['used_bytes'] == baseline


@pytest.mark.parametrize('device', DEVICES)
def test_launch_precision_guard_rejects_other_type_before_execution(device):
    from warpSPHBoundaries.fluxbridge._device_actions import kernels
    # Use an already shipped typed kernel. The guard must fail on argument
    # inspection, before Warp's own signature error or a device launch.
    wrong = wp.ones(1, dtype=wp.float64, device=device)
    with ResidentExecution(device, precision='float32'):
        with pytest.raises(AssertionError, match='resident execution'):
            wp.launch(kernels('float32').point, 1, inputs=[wrong], device=device)


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('precision,budget', TYPES)
def test_static_tables_without_numpy_sequence_loader(device, precision, budget):
    from warpSPHBoundaries.fluxbridge._static_array import static_array
    data = ((.1, -2., 3.), (4., 5., -.3))
    with ResidentExecution(device, precision=precision):
        out = static_array(data, dtype=getattr(wp, precision), device=device)
        indices = static_array(((0, 1), (2, 3)), dtype=int, device=device)
        empty = static_array((), dtype=int, device=device)
        with pytest.raises(TypeError, match='Python scalar'):
            static_array((out,), dtype=int, device=device)
    np.testing.assert_array_equal(out.numpy(), np.array(data, dtype=precision))
    np.testing.assert_array_equal(indices.numpy(), [[0, 1], [2, 3]])
    assert empty.shape == (0,)
