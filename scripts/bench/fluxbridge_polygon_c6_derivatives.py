"""Matched large-wall probe for the higher-order normalized C6 field trace."""
import json
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import warp as wp

from fluxbridge_direct_adoption import resources
from fluxbridge_search_balance import measure
from warpSPHCore.radiusSearch.compactHash import makeHashMapSlots
from warpSPHBoundaries.fluxbridge import DeviceSearch, FieldEvaluator, Geometry, PolynomialField, monomials
from warpSPHBoundaries.validation.polygon_field import rectangle_monomials


def run(side, degree, device):
    def array(data,dtype=wp.float32):
        return wp.array(np.asarray(data),dtype=dtype,device=device)

    coord = (np.arange(side,dtype=np.float32)+.5)/side
    x,y = np.meshgrid(coord,coord)
    positions = np.column_stack((x.ravel(),y.ravel()))
    n = len(positions)
    radius = np.float32(2.6/side)
    support = wp.full(n,radius,dtype=wp.float32,device=device)
    origin = np.array([.5,.5])
    alphas = monomials(2,degree)
    coefficients = (np.arange(len(alphas)*2).reshape(-1,2)%7-3)/8
    coefficients[0] = [1,-.5]
    coefficients[1] = [.25,1]
    coefficients[2] = [-.5,.75]
    corners = np.array([[0,0],[1,0],[1,1],[0,1]])
    mesh = Geometry.polygon(array(np.stack((corners,np.roll(corners,-1,axis=0)),axis=1)))
    field = PolynomialField(mesh,array(coefficients[None]),origin=array(origin),degree=degree)
    domain = SimpleNamespace(dim=2,min=array([0,0]),max=array([1,1]),periodic=array([False,False],wp.bool))
    slots = makeHashMapSlots(n,domain,array([radius]),device=device)
    world = array(positions)
    query = array(np.pad(positions,((0,0),(0,1))),wp.vec3)
    grid = slots.update_device(world,support)
    search = DeviceSearch(mesh,particle_grid=grid,cell_width=slots.hCell,support_bound=slots.radius,
                          cell_capacity=48*side+64,device=device)
    owner = FieldEvaluator(field,kernel='w6',precision='float32',device=device,search=search,
                           differential=True,hessian=True)
    batch = owner.prepare_device(query,support,pair_capacity=16*side+64)
    results = batch.launch()
    batch.check()

    def complete():
        slots.update_device(world,support)
        batch.update_device(query,support)
        batch.launch()

    chosen = np.unique([0,1,2,side,side+2,2*side,side//2,n//2,n//2+side-2,n//2+side-1,n-1,n//2+side//2])
    actual = [results['interpolation'].numpy(),results['gradient'].numpy(),results['hessian'].numpy()]
    worst = 0.
    for derivative in [(),(0,),(1,),(0,0),(0,1),(1,1)]:
        reference = np.array([rectangle_monomials([[0,0],[1,1]],positions[i].astype(float),
                             float(radius),origin,alphas,'w6',96,derivative) for i in chosen])@coefficients
        data = actual[len(derivative)][(chosen,slice(None))+derivative]
        error = np.max(abs(data-reference)/(1+abs(reference)))
        assert error<=1.e-5,(side,degree,derivative,error,data,reference)
        worst = max(worst,float(error))
    live = batch.neighbors.check()
    timing = dict(action=measure(batch.launch,device,5),complete=measure(complete,device,5))
    rates = {name:live/1000/t['milliseconds'] for name,t in timing.items()}
    result=dict(device=str(device),side=side,degree=degree,count=n,live=live,timing=timing,rates=rates,worst=worst)
    if device.is_cuda:
        result['resources']=resources(batch.contract_polygon,device,256)
    return result


if __name__=='__main__':
    device=wp.get_device(sys.argv[1])
    with Path(sys.argv[2]).open('w') as output:
        for side in map(int,sys.argv[3:]):
            for degree in (2,3):
                row=run(side,degree,device)
                print(json.dumps(row),file=output,flush=True)
                print(side,degree,row['worst'],row['rates'],flush=True)
