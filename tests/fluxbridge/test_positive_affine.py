"""Positive affine pressure: independent area oracle and borrowed Green plan."""
import numpy as np
import pytest
import warp as wp
from warpSPHBoundaries.fluxbridge import Request
from warpSPHBoundaries.fluxbridge._positive_affine import functions
from warpSPHBoundaries.validation.acsph import positive_pressure_moments
from warpSPHBoundaries.validation.execution import ResidentExecution
from test_polygon_domain import prepare,edges
from test_resident_search import DEVICES,TYPES


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('scale',[.7,1.,2.])
def test_positive_affine_clips_pressure_zero_line_without_storage(device,precision,budget,scale):
    q=np.array([[1.,.08],[.08,1.],[.08,.09],[1.91,1.91],[1.,1.],
                [1.,0.],[0.,0.],[-.03,.08]])*scale
    q=np.repeat(q,5,axis=0);h=np.full(len(q),.4*scale)
    pressures=np.tile([-.8,-.1,0.,.1,.8],len(q)//5)
    requests=tuple(Request((0,0),(j,)) for j in range(2))+tuple(
        Request(a,(j,)) for a in ((1,0),(0,1)) for j in range(2))+tuple(
        Request(a,profile='viscosity_alpha') for a in ((2,0),(1,1),(0,2)))
    batch,g,_,x,r=prepare(edges(np.array([[0.,0.],[2.,0.],[2.,2.],[0.,2.]])*scale),q,h,requests,precision,device,solid='outside')
    batch.launch();batch.check();api=batch.evaluator.api
    positive=functions(precision,api.direct_edge,api.direct_values,api.Plan).positive_pressure
    real,vec,Plan=api.real,api.vec,api.Plan
    pair=wp.vec4 if precision=='float32' else wp.vec4d
    p=wp.array(pressures,dtype=real,device=device);out=wp.empty(len(q),dtype=pair,device=device)
    @wp.kernel(module='unique',enable_backward=False)
    def action(q:wp.array(dtype=vec),h:wp.array(dtype=real),edges:wp.array3d(dtype=real),plan:Plan,
               p:wp.array(dtype=real),gradient:vec,out:wp.array(dtype=pair)):
        i=wp.tid();out[i]=positive(q[i],h[i],edges,plan,p[i],gradient)
    def launch(gradient):
        wp.launch(action,len(q),[x,r,g.elements,batch.evaluator.plan,p,vec(*gradient,0.),out],device=device)
    maxerror=0.
    for gradient in ((.8,-1.3),(0.,0.),(-.7,.4)):
        launch(gradient)
        with ResidentExecution(device,precision=precision,allocations=True):launch(gradient)
        expected=np.array([positive_pressure_moments(z,float(H),float(P),gradient,hi=(2*scale,2*scale),order=192) for z,H,P in zip(q,h,pressures)])
        refined=np.array([positive_pressure_moments(z,float(H),float(P),gradient,hi=(2*scale,2*scale),order=256) for z,H,P in zip(q,h,pressures)])
        assert np.max(np.abs(expected-refined)/(1+np.abs(refined)))<1e-12
        error=np.max(np.abs(out.numpy()-refined)/(1+np.abs(refined)))
        if error>=budget:
            index=np.unravel_index(np.argmax(np.abs(out.numpy()-refined)/(1+np.abs(refined))),refined.shape)[0]
            print('failed pressure clip',index,q[index],pressures[index],gradient,out.numpy()[index],refined[index])
        maxerror=max(maxerror,float(error))
        assert error<budget,error
    assert batch.work_storage.capacity==0 and batch.values.shape[1]==9
    print({'device':str(device),'precision':precision,'scale':scale,'max_scaled_error':maxerror})
