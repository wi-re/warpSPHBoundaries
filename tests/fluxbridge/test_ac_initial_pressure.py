"""Continuum startup diagnostic: mixed free faces, walls and series convergence."""
import importlib.util
from pathlib import Path

import pytest
import torch

spec = importlib.util.spec_from_file_location('ac_initial_pressure',
    Path(__file__).parents[2] / 'scripts/bench/fluxbridge_ac_initial_pressure.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
pressure = module.dam_release_pressure


@pytest.mark.parametrize('dtype,budget',[(torch.float32,1e-5),(torch.float64,1e-10)])
def test_release_pressure_converges_on_actual_dambreak_lattice(dtype,budget):
    x = torch.stack(torch.meshgrid((torch.arange(8,dtype=dtype)+.5)/12,
        (torch.arange(16,dtype=dtype)+.5)/12,indexing='ij'),dim=-1).reshape(-1,2)
    lo = torch.zeros(2,dtype=dtype)
    p = pressure(x,lo,2/3,4/3,1.,9.81)
    refined = pressure(x,lo,2/3,4/3,1.,9.81,512)
    assert p.dtype == x.dtype and p.device == x.device
    assert float(((p-refined).abs()/(1+refined.abs())).max()) < budget
    assert bool((p>0).all())


def test_release_pressure_solves_mixed_continuum_problem():
    x = torch.tensor([[0,.2],[0,.8],[.2,0],[.5,0],[.2,.3],[.5,.6]],
        dtype=torch.float64,requires_grad=True)
    lo = torch.zeros(2,dtype=x.dtype)
    p = pressure(x,lo,2/3,4/3,1.,9.81)
    g = torch.autograd.grad(p.sum(),x,create_graph=True)[0]
    lap = sum(torch.autograd.grad(g[:,i].sum(),x,retain_graph=True)[0][:,i] for i in (0,1))
    assert float(g[:2,0].detach().abs().max()) < 1e-10
    assert float((g[2:4,1]+9.81).detach().abs().max()) < 1e-10
    assert float(lap[4:].abs().max()) < 1e-10
    top = torch.tensor([[.1,4/3],[.5,4/3]],dtype=x.dtype)
    assert float(pressure(top,lo,2/3,4/3,1.,9.81).abs().max()) < 1e-10
    # The free-right trace is an ordinary cosine series, with slower endpoint
    # convergence than at cell centres. Compare two refinements explicitly.
    right = torch.tensor([[2/3,.2],[2/3,.8]],dtype=x.dtype)
    coarse = pressure(right,lo,2/3,4/3,1.,9.81,256)
    fine = pressure(right,lo,2/3,4/3,1.,9.81,512)
    assert float(coarse.abs().max()) < 1e-4
    assert float(fine.abs().max()) < float(coarse.abs().max())
