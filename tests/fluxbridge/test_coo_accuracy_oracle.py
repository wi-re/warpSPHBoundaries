"""Check the independent diagnostic oracle, never a runtime integration path."""
import importlib.util
import sys
from pathlib import Path
import numpy as np
import pytest
from test_device_differential import reference

sys.path.insert(0,str(Path(__file__).parents[2]/'scripts/bench'))
spec=importlib.util.spec_from_file_location('coo_accuracy_oracle',Path(__file__).parents[2]/'scripts/bench/fluxbridge_coo_accuracy.py')
oracle=importlib.util.module_from_spec(spec);spec.loader.exec_module(oracle)


@pytest.mark.parametrize('degree',[0,3,9])
def test_wall_polynomial_oracle_against_frozen_integrals(degree):
    from fluxbridge_coo import polynomial_weights
    from warpSPHBoundaries.fluxbridge import monomials
    vertices=np.array([[0.,0.],[2.,0.],[0.,2.]])
    origin=np.array([2/3,2/3])
    coefficients=np.random.default_rng(85).normal(size=(len(monomials(2,degree)),2))*.1
    actual=polynomial_weights(vertices,[.2,.2],1.,origin,degree,64)@coefficients
    ref=reference('w2',coefficients,degree,(2,),origin);h=ref['hessian']
    expected=np.stack([ref['interpolation'],ref['gradient'][:,0],ref['gradient'][:,1],h[:,0,0],h[:,0,1],h[:,1,1]])
    np.testing.assert_allclose(actual,expected,atol=1e-11,rtol=1e-11)


@pytest.mark.parametrize('reverse',[False,True])
@pytest.mark.parametrize('scale',[.5,1.,1.75])
def test_constant_angular_oracle_against_frozen_integrals(reverse,scale):
    vertices=np.array([[0.,0.],[2.,0.],[0.,2.]])*scale
    if reverse:vertices=vertices[::-1]
    values=reference('w2',np.ones((1,1)),0,(),np.zeros(2))
    h=values['hessian'];expected=np.array([values['interpolation'],*values['gradient'],h[0,0],h[0,1],h[1,1]])
    expected/=np.array([1,scale,scale,scale**2,scale**2,scale**2])
    for order in (32,64):
        actual=oracle.constant_jets(vertices,np.array([.2,.2])*scale,scale,order)
        np.testing.assert_allclose(actual,expected,atol=1e-11,rtol=1e-11)


@pytest.mark.parametrize('vertices,expected',[
    ([[-3.,-3.],[3.,-3.],[0.,4.]],[1.,0.,0.,0.,0.,0.]),
    ([[0.,-3.],[3.,-3.],[0.,3.]],[.5,14/(3*np.pi),0.,0.,0.,0.]),
    ([[2.,0.],[4.,0.],[2.,2.]],[0.,0.,0.,0.,0.,0.]),
])
def test_constant_angular_oracle_full_half_and_disjoint_support(vertices,expected):
    for order in (32,64):
        np.testing.assert_allclose(oracle.constant_jets(vertices,[0.,0.],1.,order),expected,atol=1e-11,rtol=1e-11)
