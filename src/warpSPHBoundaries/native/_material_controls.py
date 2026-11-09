"""Explicit original-control pullbacks with a declared polynomial trial space."""
from typing import NamedTuple
import numpy as np
import torch
from ..fluxbridge.field_plan import PolynomialField
from ..fluxbridge.contract import monomials
from .material import MaterialBatch,_OPTIONS
from .fields import FieldEvaluator
from ._build import build

class MaterialControlVJP(NamedTuple):
    resistance:torch.Tensor
    skeleton:torch.Tensor

def prepare_control_vjp(material,queries,supports,**options):
    """Prepare the full R+2U trial space without changing static prepare()."""
    compile_options={k:options.pop(k) for k in list(options) if k in _OPTIONS}
    degree=material.provenance['resistance_degree']+2*material.provenance['velocity_degree']
    owner=FieldEvaluator(material.field,polynomial_degree=degree,**compile_options)
    return ControlMaterialBatch(material,owner.prepare(queries,supports,**options))

class ControlMaterialBatch(MaterialBatch):
    def __init__(self,material,batch):
        self.affine=hasattr(material,'affine_offsets');super().__init__(material,batch)
        d=material.geometry.dimension;rd=material.provenance['resistance_degree'];ud=material.provenance['velocity_degree'];E=len(material.geometry.elements)
        r=monomials(d,rd);u=monomials(d,ud);du=monomials(d,rd+ud);full=batch.owner.alphas;fid={a:i for i,a in enumerate(full)};did={a:i for i,a in enumerate(du)}
        rb=PolynomialField.basis(material.geometry,rd,'bernstein');ub=material.test;AR=rb.shape[0];A=ub.shape[0]
        def pack(field,alphas):
            out=np.zeros((E,len(alphas))+field.shape);ids={a:i for i,a in enumerate(alphas)}
            for e,poly in enumerate(field.coefficients):
                for a,value in poly.items():out[e,ids[a]]=value
            return out
        add=lambda a,b:tuple(x+y for x,y in zip(a,b))
        axes=[tuple(int(i==j) for i in range(d)) for j in range(d)]
        index=lambda values:np.asarray(values,dtype=np.int32)
        arrays=[pack(material.resistance,r),pack(material.skeleton,u),pack(material.resistance.product(material.skeleton,np.matmul),du),pack(rb,r),pack(ub,u),index([fid[a] for a in r]),index([fid[a] for a in du]),index([[did[add(a,b)] for b in u] for a in r]),index([[fid[add(a,b)] for b in du] for a in u]),index([[fid[add(a,b)] for b in r] for a in u])]
        if self.affine:
            arrays += [index([[fid[add(a,j)] for j in axes] for a in r]),index([[[fid[add(add(a,j),k)] for k in axes] for j in axes] for a in r]),index([[fid[add(a,j)] for j in axes] for a in du]),index([[[fid[add(add(a,b),j)] for j in axes] for b in r] for a in u])]
        else:arrays += [np.zeros(s,dtype=np.int32) for s in ((len(r),d),(len(r),d,d),(len(du),d),(len(u),len(r),d))]
        from .search import MAX_BYTES
        if self.bytes+sum(a.nbytes for a in arrays)>MAX_BYTES:raise ValueError('Native material control metadata exceeds 1 GiB budget')
        device=batch.values.device;self._control_arrays=tuple(torch.tensor(a,device=device) for a in arrays)
        self._control_shapes=((E,len(r),d,d),(E,len(u),d),(E,len(du),d),(E,AR,d,d),(E,A,d))
        self._control_dimensions=(*self.dimensions,AR,len(r),len(u),len(du));self._control_field_version=batch.owner.coefficients._version;self._control_ready=None
        if device.type=='cuda':self._control_ready=torch.cuda.Event(external=True);self._control_ready.record(torch.cuda.current_stream(device))

    @property
    def bytes(self):return super().bytes+sum(t.numel()*t.element_size() for t in (*getattr(self,'_control_arrays',()),*getattr(self,'_control_buffers',())))

    def control_vjp_device(self,velocity,masses,force_bar,reaction_bar,power_bar,velocity_gradient=None,*,gradient_bar=None,forcing_bar=None):
        """Original Bernstein resistance / Lagrange skeleton control VJP.

        Nominal material, test basis, geometry/support/CSR remain fixed. Return
        owned-by-workspace FP64 physical control cotangents; resistance gradients
        are symmetric. Output storage is reused. Inputs follow coefficient VJP's
        finite/device/first-order contracts. Warm before capture. No integration
        reruns in warmed calls; no automatic or higher-order AD is registered.
        """
        if self.batch.owner.coefficients._version!=self._control_field_version:raise RuntimeError('Control VJP cache has fixed nominal coefficients; prepare a new control batch after changing them')
        gradient=self.coefficient_vjp_device(velocity,masses,force_bar,reaction_bar,power_bar,velocity_gradient,gradient_bar=gradient_bar,forcing_bar=forcing_bar)
        device=gradient.device;buffers=getattr(self,'_control_buffers',None)
        if buffers is None:
            if device.type=='cuda' and torch.cuda.is_current_stream_capturing():raise RuntimeError('Warm material control VJP buffers before capture')
            from .search import MAX_BYTES
            if self.bytes+8*sum(int(np.prod(s)) for s in self._control_shapes)>MAX_BYTES:raise ValueError('Native material control VJP storage exceeds 1 GiB budget')
            buffers=tuple(torch.empty(s,device=device,dtype=torch.float64) for s in self._control_shapes);self._control_buffers=buffers
        from .solid_step import _reject_aliases
        supplied=(velocity,masses,force_bar,reaction_bar,power_bar,*(v for v in (velocity_gradient,gradient_bar,forcing_bar) if v is not None))
        _reject_aliases(supplied,(*self._control_arrays,*buffers))
        tensors=(gradient,*self._control_arrays,*buffers)
        if device.type=='cuda':
            stream=torch.cuda.current_stream(device);stream.wait_event(self._control_ready)
            for t in tensors:t.record_stream(stream)
        build('material_control_vjp').material_control_vjp(tensors,self._control_dimensions,self.affine)
        return MaterialControlVJP(buffers[3],buffers[4])
