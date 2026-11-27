"""Retired wrappers reject before touching any physical data or readback."""
import pytest
import warp as wp
from warpSPHBoundaries.fluxbridge import local_response,pullback_gradient
from warpSPHBoundaries.fluxbridge.material import MaterialBatch
from warpSPHBoundaries.fluxbridge.affine import AffineMaterialBatch
from warpSPHBoundaries.fluxbridge.fields import FieldBatch
from warpSPHBoundaries.fluxbridge.streaming import iter_evaluate
from test_resident_search import block


def test_wrappers_reject_without_host_processing(monkeypatch):
    with monkeypatch.context() as patch:
        block(patch,wp.get_device('cpu'),True)
        for method,args in ((MaterialBatch.apply,(None,None,None)),(AffineMaterialBatch.apply,(None,None,None,None)),
                            (FieldBatch.transpose,(None,None,None)),(local_response,(None,None,None,None)),
                            (pullback_gradient,(None,None)),(iter_evaluate,(None,None,None))):
            with pytest.raises(ValueError):method(*args)
