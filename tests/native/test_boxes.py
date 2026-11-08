"""Independent exact rectangle adapter gates for native analytic execution."""
import importlib.util,os
from functools import lru_cache
from pathlib import Path
import numpy as np
import pytest
import warp as wp
from warpSPHBoundaries.native.boxes import BoxEvaluator
from warpSPHBoundaries.native.fields import FieldEvaluator
DEVICE=os.environ.get('BOUNDARIES_TEST_DEVICE','cpu')
@lru_cache(None)
def existing():
    spec=importlib.util.spec_from_file_location('_native_box_adapter_cases',Path(__file__).parents[1]/'fluxbridge/test_diskbox.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);module.BoxEvaluator=BoxEvaluator;return module

def reject(*a,**kw):raise AssertionError('Native box adapter launched Warp')
@pytest.mark.parametrize('precision,budget',[('float64',1e-10),('float32_compensated',1e-5)])
@pytest.mark.parametrize('kernel',['w2','w4','w6','cubic'])
def test_independent_degree_nine_boxes(monkeypatch,precision,budget,kernel):
    monkeypatch.setattr(wp,'launch',reject)
    existing().test_independent_box_baseline_and_degree_nine(DEVICE,precision,budget,kernel)

def test_rotated_periodic_boxes_and_polynomial_fields(monkeypatch):
    import warpSPHBoundaries.fluxbridge as fluxbridge
    monkeypatch.setattr(wp,'launch',reject);monkeypatch.setattr(fluxbridge,'FieldEvaluator',FieldEvaluator)
    existing().test_box_rotation_periodicity_and_fields(DEVICE)
    for centres,extents in (([0,0],[0,1]),([[0,0,0]],1),([[]],1)):
        with pytest.raises(ValueError):BoxEvaluator(centres,extents)
    assert BoxEvaluator([],[],requests=[],device=DEVICE).evaluate([],1.).shape==(0,0)
