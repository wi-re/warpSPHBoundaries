import pytest

from warpSPH.cases.boundaries.taylorCouette import taylorCouetteCase


def test_taylor_couette_requires_moving_disc_integration():
    with pytest.raises(NotImplementedError, match='moving-disc wall integration'):
        taylorCouetteCase.buildSystem(None)
