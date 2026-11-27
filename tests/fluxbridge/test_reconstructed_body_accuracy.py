"""A local W2 moment bias must not become a failed assembled reaction couple."""
import json
from pathlib import Path
from types import SimpleNamespace
import pytest
from test_resident_search import DEVICES,TYPES


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('precompute',[False,True])
def test_w2_reconstruction_body_couple(device,precision,budget,precompute,tmp_path,monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]/'scripts/bench'))
    from fluxbridge_reconstruction_foundation import run
    # The same three supplied reconstruction samples per element as the
    # established C2 fixture. Sixteen elements amplify its shared mean error
    # without requiring a large world lever or a large test allocation.
    output=tmp_path/'consumer.json'
    run(SimpleNamespace(device=device,precision=precision,elements=16,counts=[48],
        bodies=1,body_center='centroid',precompute=precompute,accuracy_only=True,
        repeats=1,output=output))
    row=json.loads(output.read_text())['rows'][0]
    assert row['accuracy']['passed']
    assert row['accuracy']['oracle_refinement']<=budget/10
    assert row['accuracy']['errors']['body_torque']<=budget
    assert row['timings']=={}  # This is numerical qualification, not a benchmark.
