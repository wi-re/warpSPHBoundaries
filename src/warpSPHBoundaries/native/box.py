"""Exact edge-built box tables and native C++/CUDA tensor lookup."""
from functools import lru_cache
import numpy as np
import torch
from ..edge.box_plan import BoxTables as TensorTables, chebyshev_nodes, fit_panels
from .edge import EdgePlan, edge_channels, indicator_vector, _precision
from ._build import build

BREAKS = (-1., -.5, -.25, -.0625, 0., .0625, .25, .5, 1.)

class BoxTables(TensorTables):
    def __init__(self, coeffs, breaks, N, device):
        super().__init__(coeffs, breaks, N, device)
        self.ready = None
        if self.breaks.is_cuda:
            self.ready = torch.cuda.Event(external=True)
            self.ready.record(torch.cuda.current_stream(self.breaks.device))

    def block(self, positions, supports, lo, hi):
        x = torch.as_tensor(positions, device=self.breaks.device, dtype=torch.float64).contiguous()
        h = torch.as_tensor(supports, device=x.device, dtype=torch.float64).contiguous()
        bounds = torch.as_tensor([*lo, *hi], device=x.device, dtype=torch.float64)
        if x.ndim != 2 or x.shape[1] != 2 or h.shape != (len(x),):
            raise ValueError('Expected positions [N,2] and supports [N]')
        if bounds.shape != (4,) or not bool((bounds[2:] > bounds[:2]).all()):
            raise ValueError('Expected increasing finite two-dimensional bounds')
        if not bool(torch.isfinite(x).all() & torch.isfinite(h).all() & (h > 0).all() & torch.isfinite(bounds).all()):
            raise ValueError('Expected finite geometry and positive supports')
        if any(v.requires_grad or torch.autograd.forward_ad.unpack_dual(v).tangent is not None for v in (x, h, bounds)):
            raise NotImplementedError('Native box derivatives are not implemented')
        if self.ready is not None:
            stream = torch.cuda.current_stream(x.device)
            stream.wait_event(self.ready)
            for value in (self.breaks, *self.coef.values()):
                value.record_stream(stream)
        return build('box').box_channels(x, h, bounds, self.coef['Phi'].contiguous(), self.coef['Phi1'].contiguous(), self.breaks, self.N)

@lru_cache(maxsize=64)
def _tables(kernel, device, degree, breaks, precision, stable):
    if degree < 1 or degree > 32 or len(breaks) < 2 or breaks[0] != -1 or breaks[-1] != 1 or any(b <= a for a,b in zip(breaks,breaks[1:])):
        raise ValueError('Expected degree 1..32 and increasing support panel breaks')
    nodes = chebyshev_nodes(degree); panels = len(breaks)-1
    xs = np.concatenate([.5*(a+b)+.5*(b-a)*nodes for a,b in zip(breaks, breaks[1:])])
    a,b = np.meshgrid(xs,xs,indexing='ij'); pos = np.stack([-a.ravel(),-b.ravel()],1)
    vertices = np.array([[-3.,-3.],[0.,-3.],[0.,0.],[-3.,0.]])
    edges = np.array([[0,1],[1,2],[2,3],[3,0]])
    plan = EdgePlan(kernel,device=device,precision=precision,stable=stable,channels=(0,1))
    # Batch host table construction to bound temporary device pair storage.
    chunks=[]
    for off in range(0,len(pos),2048):
        p=pos[off:off+2048]; q=np.arange(len(p)).repeat(4); e=np.tile(np.arange(4),len(p))
        c=edge_channels(q,e,p,np.ones(len(p)),vertices,edges,kernel,device=device,plan=plan).reshape(-1,4,9).sum(1)
        ind=torch.as_tensor(((p[:,0]>-3)&(p[:,0]<0)&(p[:,1]>-3)&(p[:,1]<0)).astype(float),device=device)
        c += ind[:,None]*torch.as_tensor(indicator_vector(kernel),device=device)
        chunks.append(c[:,:2].cpu().numpy())
    values=np.concatenate(chunks).reshape(panels,degree+1,panels,degree+1,2)
    coeffs={name:np.zeros((panels,panels,degree+1,degree+1)) for name in ('Phi','Phi1')}
    for i in range(panels):
        for j in range(panels):
            for k,name in enumerate(coeffs):coeffs[name][i,j]=fit_panels(values[i,:,j,:,k],degree)
    return BoxTables(coeffs,breaks,degree,device)

def box_tables(kernel,device='cpu',degree=20,breaks=BREAKS,*,precision=None,stable=None):
    dtype=_precision(precision)
    if dtype != torch.float64:
        raise NotImplementedError('Native box-table construction is qualified in float64 only; FP32 interpolation amplifies construction rounding')
    if stable is None:
        from .edge import STABLE_KERNELS
        stable=STABLE_KERNELS.get(kernel,(8,6) if dtype==torch.float32 else False)
    return _tables(kernel,str(torch.device(device)),degree,tuple(breaks),str(dtype).removeprefix('torch.'),stable)
