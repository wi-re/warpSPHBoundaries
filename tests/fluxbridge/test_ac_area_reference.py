"""Validation-only box complements include rays entering from outside."""
import numpy as np
import pytest
from warpSPHBoundaries.validation.acsph import area_moments,positive_pressure_moments


@pytest.mark.parametrize('query',[(.02,.06),(-.02,.06),(-.02,-.01),(-.5,.5)])
def test_area_reference_matches_independent_positive_affine_integrals(query):
    h=.4;lo=(0.,0.);hi=(1.,1.)
    M=np.array(area_moments(query,h,lo,hi,192))
    refined=np.array(area_moments(query,h,lo,hi,256))
    np.testing.assert_allclose(M,refined,rtol=1e-12,atol=1e-12)
    # Positive-pressure oracle uses a different radial polynomial primitive.
    # Its large positive intercept leaves the whole solid support active.
    for axis in range(2):
        a=np.eye(2)[axis]
        affine=np.array(positive_pressure_moments(query,h,2.,a,lo,hi,256))
        np.testing.assert_allclose(M[:2],affine[2:],rtol=1e-12,atol=1e-12)
        np.testing.assert_allclose(M[2:6].reshape(2,2)[:,axis],affine[:2]-2*M[:2],rtol=1e-12,atol=1e-12)
    if query==(-.5,.5):
        np.testing.assert_allclose(M[:2],0,atol=1e-12)
        np.testing.assert_allclose(M[2:6].reshape(2,2),np.eye(2),atol=1e-12)
