"""Analytic pressure-source diagonal against independent chord quadrature."""
import json
from pathlib import Path
import numpy as np
import pytest
import warp as wp
from warpSPHBoundaries.fluxbridge import Request
from warpSPHBoundaries.fluxbridge._positive_affine import functions
from warpSPHBoundaries.validation.acsph import pressure_chord_curvature
from warpSPHBoundaries.validation.execution import ResidentExecution
from test_polygon_domain import prepare,edges
from test_resident_search import DEVICES,TYPES


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_pressure_chord_matches_independent_line_rule_and_failed_step(device,precision,budget):
    fixture=json.loads((Path(__file__).parents[1]/'fixtures/fluxbridge/ac-wall-stiff-source.json').read_text())
    lo=np.array(fixture['lo']);hi=np.array(fixture['hi'])
    q=np.array([fixture['query'],lo+[.08,.09],lo+[1.,.08],lo+[.08,1.],(lo+hi)/2,lo])
    # Sweep actual pressure-plane positions across the support, including both
    # sides of the half-angle chart switch and the vanishing compact cap.
    q=np.repeat(q,41,axis=0);h=np.full(len(q),fixture['support'])
    pressures=np.tile(np.linspace(-1.3,1.3,41),len(q)//41)
    pressures[0]=fixture['pressure']
    vertices=np.array([lo,[hi[0],lo[1]],hi,[lo[0],hi[1]]])
    batch,g,_,x,r=prepare(edges(vertices),q,h,(Request((0,0),(0,)),Request((0,0),(1,))),precision,device,solid='outside')
    api=batch.evaluator.api;real,vec=api.real,api.vec
    curve=functions(precision,api.direct_edge,api.direct_values,api.Plan).pressure_curvature
    p=wp.array(pressures,dtype=real,device=device);out=wp.empty(len(q),dtype=vec,device=device)
    @wp.kernel(module='unique',enable_backward=False)
    def action(x:wp.array(dtype=vec),h:wp.array(dtype=real),edges:wp.array3d(dtype=real),p:wp.array(dtype=real),a:vec,out:wp.array(dtype=vec)):
        i=wp.tid();out[i]=curve(x[i],h[i],edges,p[i],a)
    worst=0.
    for gradient in (fixture['gradient'],[.8,-1.3],[0.,0.]):
        def launch():wp.launch(action,len(q),[x,r,g.elements,p,vec(*gradient,0.),out],device=device)
        launch()
        with ResidentExecution(device,precision=precision,allocations=True):launch()
        expected=np.array([pressure_chord_curvature(z,float(H),float(P),gradient,lo,hi,128) for z,H,P in zip(q,h,pressures)])
        refined=np.array([pressure_chord_curvature(z,float(H),float(P),gradient,lo,hi,192) for z,H,P in zip(q,h,pressures)])
        assert np.max(np.abs(expected-refined)/(1+np.abs(refined)))<1e-12
        error=float(np.max(np.abs(out.numpy()[:,:2]-refined)/(1+np.abs(refined))));worst=max(worst,error)
        assert error<budget,(gradient,error)
        if gradient==fixture['gradient']:
            actual=out.numpy()[0,:2]
            assert actual[1]>0  # A mutable clipping bound must not erase the normal term.
            diagonal=fixture['k1']*np.dot(fixture['velocity'],actual)
            oracle=fixture['k1']*np.dot(fixture['velocity'],refined[0])
            assert abs(diagonal-oracle)/(1+abs(oracle))<budget
    print({'device':str(device),'precision':precision,'curvature_max_scaled_error':worst})
