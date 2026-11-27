"""Bounded-worker checks of adopted channels and earlier bench-only controls."""
import sys
from pathlib import Path
import pytest
import warp as wp
from warpSPHBoundaries.fluxbridge.fields import FieldBatch
from test_resident_search import TYPES
from test_grouped_coo import test_mixed_grouped_action as mixed_action
from test_differential_transpose import test_coo_many_entries_against_frozen_integrals as concentrated_action

sys.path.insert(0,str(Path(__file__).parents[2]/'scripts/bench'))
from fluxbridge_moment_storage import configure

pytestmark=pytest.mark.skipif(not wp.is_cuda_available(),reason='CUDA moment lifetime experiment')


def instrument(monkeypatch,mode,degree,tmp_path):
    original=FieldBatch.launch
    def launch(batch,**kwargs):
        if kwargs.get('loads') is not None and not hasattr(batch,'moment_storage_control'):
            block=32 if degree==9 else 256
            batch.moment_storage_control=configure(batch,mode,tmp_path,workers=block*2)
        return original(batch,**kwargs)
    monkeypatch.setattr(FieldBatch,'launch',launch)


@pytest.mark.parametrize('mode',['stream','local','shared','channel'])
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('degree',[3,9])
@pytest.mark.parametrize('kernel',['w2','w4','w6','cubic'])
def test_reduced_moment_lifetimes(mode,precision,budget,degree,kernel,monkeypatch,tmp_path):
    instrument(monkeypatch,mode,degree,tmp_path)
    mixed_action(precision,budget,kernel,degree,32 if degree==9 else 256,519,monkeypatch)


@pytest.mark.parametrize('mode',['stream','local','shared','channel'])
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('degree',[3,9])
def test_reduced_moments_repeated_concentrated(mode,precision,budget,degree,monkeypatch,tmp_path,record_property):
    instrument(monkeypatch,mode,degree,tmp_path)
    concentrated_action('cuda:0',precision,budget,degree,'grouped32' if degree==9 else 'grouped',record_property)
