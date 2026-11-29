"""Canonical AC-2L: completed gradient and hydrostatic wall flux.

No integral profiles or new scratch. The live gradient uses the existing
acceleration output until diffusion consumes it; D^p is a requested physical
result held across the pseudo-time RK stages.
"""
from functools import lru_cache
from typing import Any
import torch
import warp as wp
from warpSPHCore import *
from warpSPHCore.type_config import offset_t


@lru_cache(None)
def kernels(precision):
    real=getattr(wp,precision)
    vec=wp.vec3 if precision=='float32' else wp.vec3d
    mat=wp.mat22 if precision=='float32' else wp.mat22d
    from ..analyticBoundary.fluxbridgeDevice import terms_struct
    Terms=terms_struct(precision)

    @wp.func
    def fixed_properties(properties:kernelState):
        fixed=kernelState()
        fixed.kernelFunction=wp.int32(wp.static(KernelFunctions.Wendland2.value))
        fixed.supportMode=wp.uint32(wp.static(SupportScheme.SuperSymmetric.value))
        fixed.calibrateNormalization=properties.calibrateNormalization
        fixed.normalizationCoefficient=properties.normalizationCoefficient
        return fixed

    @wp.func
    def inverse(a:real,b:real,d:real):
        mid=real(.5)*(a+d)
        delta=real(.5)*(a-d)
        disc=wp.sqrt(delta*delta+b*b)
        l1,l2=mid+disc,mid-disc
        ux,uy=b,l1-a
        vx,vy=l1-d,b
        if ux*ux+uy*uy<vx*vx+vy*vy:ux,uy=vx,vy
        norm=wp.sqrt(ux*ux+uy*uy)
        if norm>real(0):ux,uy=ux/norm,uy/norm
        else:ux,uy=real(1),real(0)
        eps=real(1.1920928955078125e-7)
        if wp.static(precision=='float64'):eps=real(2.220446049250313e-16)
        cut=real(2)*eps*wp.max(wp.abs(l1),wp.abs(l2))
        c1,c2=real(0),real(0)
        if wp.abs(l1)>cut:c1=real(1)/l1
        if wp.abs(l2)>cut:c2=real(1)/l2
        L=mat(c1*ux*ux+c2*uy*uy,(c1-c2)*ux*uy,(c1-c2)*ux*uy,c1*uy*uy+c2*ux*ux)
        return L,wp.min(wp.abs(l1),wp.abs(l2))

    @wp.kernel(enable_backward=False)
    def gradient(query:Any,reference:Any,domain:domainData,useAdjacency:bool,
                 adjacency:adjacencyData,grid:gridData,correction:Any,properties:kernelState,
                 pressure:wp.array(dtype=real),values:Terms,
                 mu:real,rho0:real,direction:vec,magnitude:real,out:wp.array2d(dtype=real)):
        i=wp.tid()
        xi,hi,mi,rhoi,ki=getParticle(query,i)
        C=mat(real(0))
        fx,fy=real(0),real(0)
        fixed=fixed_properties(properties)
        for k in range(adjacency.numNeighbors[i]):
            j=wp.int32(adjacency.neighborList[adjacency.neighborOffsets[i]+offset_t(k)])
            xj,hj,mj,rhoj,kj=getParticle(reference,j)
            if kj==2:continue
            dx=computeDistanceVec(xi,xj,domain)
            grad=sphKernelGradient_ij(dx,hi,hj,fixed,domain)
            volume=mj/rhoj
            C[0,0]-=volume*dx[0]*grad[0]
            C[0,1]-=volume*dx[0]*grad[1]
            C[1,0]-=volume*dx[1]*grad[0]
            C[1,1]-=volume*dx[1]*grad[1]
            dp=pressure[j]-pressure[i]
            fx+=volume*dp*grad[0]
            fy+=volume*dp*grad[1]
        gx=rho0*direction[0]*magnitude
        gy=rho0*direction[1]*magnitude
        F=values.first_moment_gradient
        C[0,0]+=mu*F[i,0]
        C[0,1]+=mu*F[i,1]
        C[1,0]+=mu*F[i,2]
        C[1,1]+=mu*F[i,3]
        fx+=mu*(F[i,0]*gx+F[i,2]*gy)
        fy+=mu*(F[i,1]*gx+F[i,3]*gy)
        L,lam=inverse(C[0,0],real(.5)*(C[0,1]+C[1,0]),C[1,1])
        out[i,0]=L[0,0]*fx+L[0,1]*fy
        out[i,1]=L[1,0]*fx+L[1,1]*fy

    @wp.kernel(enable_backward=False)
    def diffusion(query:Any,reference:Any,domain:domainData,useAdjacency:bool,
                  adjacency:adjacencyData,grid:gridData,correction:Any,properties:kernelState,
                  pressure:wp.array(dtype=real),g:wp.array2d(dtype=real),values:Terms,
                  mu:real,rho0:real,direction:vec,magnitude:real,out:wp.array(dtype=real)):
        i=wp.tid()
        xi,hi,mi,rhoi,ki=getParticle(query,i)
        total=real(0)
        fixed=fixed_properties(properties)
        for k in range(adjacency.numNeighbors[i]):
            j=wp.int32(adjacency.neighborList[adjacency.neighborOffsets[i]+offset_t(k)])
            xj,hj,mj,rhoj,kj=getParticle(reference,j)
            if kj==2:continue
            dx=computeDistanceVec(xi,xj,domain)
            grad=sphKernelGradient_ij(dx,hi,hj,fixed,domain)
            r=wp.length(dx)+real(1.e-14)*hi
            factor=real(2)*(pressure[j]-pressure[i])/(r*r)
            px=-(g[i,0]+g[j,0])-factor*dx[0]
            py=-(g[i,1]+g[j,1])-factor*dx[1]
            total+=(mj/rhoj)*(px*grad[0]+py*grad[1])
        gx=rho0*direction[0]*magnitude
        gy=rho0*direction[1]*magnitude
        # Analytic contraction of -(g_i+a)+2(a.y)y/r^2 against radial gradW.
        total+=mu*((gx-g[i,0])*values.gradient[i,0]+(gy-g[i,1])*values.gradient[i,1])
        out[i]=total
    return gradient,diffusion,inverse,fixed_properties


def compute(state,config,scheme,adjacency,pressure):
    from ..analyticBoundary.fluxbridgeDevice import resolveFluxBridgeWall,_stream
    from .wp_residual import residentArguments
    if not isinstance(adjacency,AdjacencyList):raise TypeError('Canonical AC-2L requires the existing fluid CSR')
    wall=resolveFluxBridgeWall(state,config,scheme,acsph_smoothing=True)
    wall._validate_ac_inputs(((pressure,(wall.n,)),(state.masses,(wall.n,)),(state.densities,(wall.n,))))
    g=scheme.gravityConfig
    args=residentArguments(state,config,adjacency)
    gradient,diffusion,_,_=kernels(wall.precision)
    # mu is the raw dimensionless wall packing. The optional shared lattice
    # normalization remains governed by the Core and existing wall settings.
    if getattr(scheme,'fluxbridgeLatticeNormalization',False):
        raise NotImplementedError('AC-2L wall smoothing currently uses uncalibrated physical volumes')
    inputs=[wp.from_torch(pressure),wall.terms,wall.k.real(wall.wm),wall.k.real(scheme.fluid.restDensity),
            wall.k.vec(g.direction[0],g.direction[1],0.),wall.k.real(g.magnitude if g.active else 0.)]
    with _stream(state):
        wp.launch(gradient,wall.n,args+inputs+[wall.outputs['ac_momentum']],device=wall.device)
        wall.evaluator.check_output_device(wall.outputs['ac_momentum'])
        wp.launch(diffusion,wall.n,args+[wp.from_torch(pressure),wall.outputs['ac_momentum']]+inputs[1:]+[wall.outputs['pressure_smoothing']],device=wall.device)
        wall.evaluator.check_output_device(wall.outputs['pressure_smoothing'])
    return wall.output_views['pressure_smoothing']
