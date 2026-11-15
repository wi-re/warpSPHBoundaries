"""Stage timing must preserve atomic scratch resets and dependent publications."""
import importlib.util
from pathlib import Path
import numpy as np
import pytest
import warp as wp

spec=importlib.util.spec_from_file_location('fluxbridge_primal_benchmark',Path(__file__).parents[2]/'scripts/bench/fluxbridge_primal.py')
benchmark=importlib.util.module_from_spec(spec);spec.loader.exec_module(benchmark)


@wp.kernel(enable_backward=False)
def count(counter: wp.array(dtype=int)):
    wp.atomic_add(counter,0,1)


@wp.kernel(enable_backward=False)
def publish(counter: wp.array(dtype=int),out: wp.array(dtype=int)):
    out[0]=counter[0]


@pytest.mark.parametrize('device',['cpu']+(['cuda:0'] if wp.is_cuda_available() else []))
def test_stages_execute_complete_reset_sequence(device):
    device=wp.get_device(device);counter=wp.zeros(1,dtype=int,device=device);out=wp.zeros_like(counter)
    def action():
        counter.zero_()
        wp.launch(count,1,inputs=[counter],device=device)
        wp.launch(publish,1,inputs=[counter,out],device=device)
    action()
    rows=benchmark.kernel_stages(action,device,3)
    np.testing.assert_array_equal(out.numpy(),[1]);np.testing.assert_array_equal(counter.numpy(),[1])
    assert [r['kernel'] for r in rows]==['count','publish']
    assert all(len(r['timing']['samples_ms'])==3 for r in rows)


@wp.struct
class RetainedArrays:
    first: wp.array(dtype=wp.float32)
    alias: wp.array(dtype=wp.float32)


@pytest.mark.parametrize('device',['cpu']+(['cuda:0'] if wp.is_cuda_available() else []))
def test_retained_storage_counts_warp_struct_members_once(device):
    import sys
    sys.path.insert(0,str(Path(__file__).parents[2]/'scripts/bench'))
    from fluxbridge_memory import retained_bytes
    values=wp.empty(11,dtype=wp.float32,device=device)
    owner=RetainedArrays();owner.first=values;owner.alias=values
    assert retained_bytes({'plan':owner},owner,device=device)==values.capacity
