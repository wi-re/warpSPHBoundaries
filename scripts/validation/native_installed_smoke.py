"""Installed runtime gate: no import blocker, actual absence of Warp/Core."""
import argparse,importlib.metadata,importlib.util,json,sys
from pathlib import Path
import numpy as np
import torch

p=argparse.ArgumentParser();p.add_argument('--device',default='cpu');p.add_argument('--prefix',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--suite',choices=('all','baseline','weighted','shell','disks','planar','conditioned','boxes','tet','panels','polygon','persistent','general','solid_vjp','field_transpose','quad_transpose','material_vjp','material_autograd','density_autograd','field_parallel','field_parallel_material','pair_transpose','material_coefficient','material_controls','solid_pointer','frontend','polygon_precision'),default='all');args=p.parse_args()
for name in ('warp','warpSPHCore','warpSPHCore_config'):
    assert importlib.util.find_spec(name) is None,name+' is available'
for name in ('warp-lang','warpSPHCore'):
    try:importlib.metadata.distribution(name)
    except importlib.metadata.PackageNotFoundError:pass
    else:raise AssertionError(name+' metadata is installed')
import warpSPHBoundaries
from warpSPHBoundaries.native import (edge_channels,second_channels,triangle_channels,SolidEvaluator,Evaluator,DeviceSearch,DeviceAdjacency,FieldEvaluator,PolynomialField,ResistanceMaterial,AffineResistanceMaterial,local_response,RadialEvaluator,CircleEvaluator,CylinderEvaluator,DiskQuadratureEvaluator)
from warpSPHBoundaries.native.box import box_tables
from warpSPHBoundaries.native.disk import disk_channels
from warpSPHBoundaries.edge.triangle_plan import prepare
from warpSPHBoundaries.fluxbridge import Geometry,baseline,Request
from warpSPHBoundaries.native import WeightedDiskEvaluator,SphereShellEvaluator,PlanarShellEvaluator,DiskArrayEvaluator,PlanarEvaluator,BoxEvaluator,PolygonEvaluator
assert Path(warpSPHBoundaries.__file__).resolve().is_relative_to(args.prefix.resolve()),warpSPHBoundaries.__file__
dev=args.device;cases=[]

def solid_vjp_suite():
    for dimension in (2,3):
        for precision in ('float64','float32'):
            dtype=getattr(torch,precision);vertices=np.vstack((np.zeros(dimension),2*np.eye(dimension)))
            owner=SolidEvaluator([vertices],device=dev,precision=precision,bundle='lean')
            q=torch.full((2,dimension),.2,device=dev,dtype=dtype);h=torch.ones(2,device=dev,dtype=dtype)
            stage=owner.simulation(2,4).update(q,h);stage.check();bar=torch.ones_like(h);cot=torch.ones_like(q)
            db=stage.density_vjp(bar);cb=stage.contract_vjp(cot,bar,cot)
            for value in (*db,*cb):assert value.isfinite().all()
            expected=[v.clone() for v in (*db,*cb)]
            force=stage.contract(bar,cot).clone();torch.testing.assert_close((force*cot).sum(),(bar*cb.coefficients).sum()+(cot*cb.gradients).sum())
            if dev.startswith('cuda'):
                graph=torch.cuda.CUDAGraph();torch.cuda.synchronize()
                with torch.cuda.graph(graph):stage.update(q,h);stage.density_vjp(bar);stage.contract_vjp(cot,bar,cot)
                q.fill_(4.);graph.replay();stage.check()
                for value in (*db,cb.coefficients,cb.gradients):assert not value.any()
                torch.testing.assert_close(cb.moments,expected[-1],atol=0,rtol=0)
                q.fill_(.2);graph.replay();stage.check()
                for actual,target in zip((*db,*cb),expected):torch.testing.assert_close(actual,target,atol=0,rtol=0)
            cases.append(f'solid_vjp/{dimension}/{precision}')
    for precision in ('float64','float32'):
        dtype=getattr(torch,precision);owner=PolygonEvaluator.box([0,0],[2,2],solid='outside',device=dev,precision=precision)
        q=torch.tensor([[.1,.2]],device=dev,dtype=dtype);h=torch.tensor([.7],device=dev,dtype=dtype);s=owner.simulation(1,8).update(q,h);s.check()
        a=s.density_vjp(torch.ones_like(h));b=s.contract_vjp(torch.ones_like(q),torch.ones_like(h),torch.ones_like(q));assert all(v.isfinite().all() for v in (*a,*b))
        cases.append('polygon_vjp/'+precision)


def field_transpose_suite():
    for dimension in (2,3):
        for precision in ('float64','float32_compensated'):
            tol=1e-10 if precision=='float64' else 1e-5;geometry=Geometry([np.vstack((np.zeros(dimension),2*np.eye(dimension)))],dimension)
            o=FieldEvaluator(PolynomialField.basis(geometry,3),device=dev,precision=precision);b=o.prepare([[.2]*dimension,[3.]*dimension],1.);dtype=b.values.dtype
            loads=torch.arange(1,2*o.components+1,device=dev,dtype=dtype).reshape(2,o.components)/10;vol=torch.tensor([.4,.7],device=dev,dtype=dtype)
            result=b.transpose_device(loads,vol);expected=result.clone();host=b.transpose(loads.cpu().numpy(),vol.cpu().numpy());np.testing.assert_allclose(host.reshape(expected.shape),expected.cpu(),atol=tol,rtol=tol)
            left=float(np.sum(b.numpy().astype(float)*loads.cpu().numpy().astype(float)*vol.cpu().numpy().astype(float)[:,None]));right=float(np.sum(o.host_plan.coefficients*host.reshape(o.host_plan.coefficients.shape)));assert abs(left-right)<tol*(1+abs(left))
            if dev.startswith('cuda'):
                saved=vol.clone();graph=torch.cuda.CUDAGraph();torch.cuda.synchronize()
                with torch.cuda.graph(graph):b.launch();b.transpose_device(loads,vol)
                loads.mul_(2);result.fill_(123.);graph.replay();torch.testing.assert_close(result,expected*2,atol=0,rtol=0)
                vol.zero_();graph.replay();assert not result.any();vol.copy_(saved);loads.mul_(.5);graph.replay();torch.testing.assert_close(result,expected,atol=0,rtol=0)
            cases.append(f'field_transpose/{dimension}/{precision}')
    for precision in ('float64','float32_compensated'):
        tol=1e-10 if precision=='float64' else 1e-5;geometry=Geometry([[[0,0,0],[1,0,.1],[0,1,.2]]],3,measure='surface');field=PolynomialField(geometry,[{(0,0,0):np.array(1.),(1,0,0):np.array(.2)}]);o=FieldEvaluator(field,derivative=(0,2),device=dev,precision=precision);b=o.prepare([[.2,.2,.3]],[.7]);actual=b.transpose([.3],[.4]);left=float(b.numpy()[0,0]*.3*.4);right=float(np.sum(o.host_plan.coefficients*actual.reshape(o.host_plan.coefficients.shape)));assert abs(left-right)<tol*(1+abs(left));cases.append('surface_field_transpose/'+precision)


def quad_transpose_suite():
    for method,dimension,preparation in (('conditioned_boundary',2,'host'),('tet_quadrature',3,'host'),('tet_quadrature',3,'device')):
        for precision in ('float64','float32'):
            tol=1e-5 if precision=='float32' else 1e-10 if dimension==2 else 1e-12
            geometry=Geometry([np.vstack((np.zeros(dimension),2*np.eye(dimension)))],dimension);o=FieldEvaluator(PolynomialField.basis(geometry,3),device=dev,precision=precision,method=method,preparation=preparation);b=o.prepare([[.2]*dimension,[3.]*dimension],1.);dtype=b.values.dtype
            loads=torch.ones((2,o.components),device=dev,dtype=dtype);vol=torch.tensor([.4,.7],device=dev,dtype=dtype);result=b.transpose_device(loads,vol);expected=result.clone();host=b.transpose(loads.cpu().numpy(),vol.cpu().numpy());np.testing.assert_allclose(host.reshape(expected.shape),expected.cpu(),atol=tol,rtol=tol)
            left=float(np.sum(b.numpy().astype(float)*vol.cpu().numpy().astype(float)[:,None]));right=float(np.sum(o.host_plan.coefficients*host));assert abs(left-right)<tol*(1+abs(left))
            if dev.startswith('cuda'):
                graph=torch.cuda.CUDAGraph();torch.cuda.synchronize()
                with torch.cuda.graph(graph):b.launch();b.transpose_device(loads,vol)
                loads.mul_(2);result.fill_(123.);graph.replay();torch.testing.assert_close(result,expected*2,atol=0,rtol=0)
                loads.zero_();graph.replay();assert not result.any();loads.fill_(1.);graph.replay();torch.testing.assert_close(result,expected,atol=0,rtol=0)
            if method=='tet_quadrature':
                b.evaluation_queries.fill_(9.);bad=b.transpose(np.zeros((2,o.components)),np.zeros(2));assert np.isnan(bad).all()
            cases.append(f'quad_transpose/{method}/{preparation}/{precision}')


def material_vjp_suite():
    routes=[('analytic',d,p,'host') for d in (2,3) for p in ('float64','float32_compensated')]
    routes += [('conditioned_boundary',2,p,'host') for p in ('float64','float32')]
    routes += [('tet_quadrature',3,p,preparation) for p in ('float64','float32') for preparation in ('host','device')]
    for method,d,precision,preparation in routes:
        for affine in (False,True):
            geometry=Geometry([np.vstack((np.zeros(d),2*np.eye(d)))],d);factory=AffineResistanceMaterial if affine else ResistanceMaterial
            b=factory(geometry,[[np.eye(d)]],np.zeros((1,d+1,d))).prepare([[.2]*d,[3.]*d],1.,device=dev,method=method,preparation=preparation,precision=precision)
            dtype=b.batch.values.dtype;tol=1e-5 if dtype==torch.float32 else 1e-10
            u=torch.full((2,d),.7,device=dev,dtype=dtype);mass=torch.tensor([.4,.7],device=dev,dtype=dtype);L=torch.full((2,d,d),.2,device=dev,dtype=dtype) if affine else None
            fb=torch.full_like(u,.2);rb=torch.full_like(b.reaction,.3);pb=torch.full_like(mass,.4);gb=torch.full_like(L,.3) if affine else None;bb=torch.full_like(u,.1) if affine else None
            run=lambda:b.apply_vjp_device(u,mass,fb,rb,pb,L,gradient_bar=gb,forcing_bar=bb)
            out=run();result=b.apply_device(u,mass,L) if affine else b.apply_device(u,mass)
            if affine:f,g,r,power=result
            else:f,r,power=result
            work=(f*fb).sum()+(r*rb).sum();extra=0
            if affine:work=work+(g*gb).sum();extra=(b.rhs*bb).sum()
            lhs=(out.velocity*u).sum()
            if affine:lhs=lhs+(out.velocity_gradient*L).sum()
            torch.testing.assert_close(lhs,work+2*(power*pb).sum()+extra,atol=tol,rtol=tol)
            torch.testing.assert_close((out.masses*mass).sum(),work+(power*pb).sum(),atol=tol,rtol=tol)
            assert not out.velocity[-1].any() and not out.masses[-1].any()
            if dev.startswith('cuda'):
                graph=torch.cuda.CUDAGraph();torch.cuda.synchronize()
                with torch.cuda.graph(graph):run()
                u.mul_(.7);mass.mul_(.4);fb.add_(.1);rb.mul_(.6);pb.mul_(2)
                if affine:L.add_(.1);gb.mul_(.8);bb.add_(.2)
                graph.replay();saved=[a.clone() for a in out if a is not None];fresh=run()
                for a,want in zip(saved,[a for a in fresh if a is not None]):torch.testing.assert_close(a,want,atol=0,rtol=0)
            cases.append(f'material_vjp/{method}/{d}/{precision}/{preparation}/{affine}')


def material_autograd_suite():
    for d in (2,3):
        for precision in ('float64','float32_compensated'):
            for affine in (False,True):
                geometry=Geometry([np.vstack((np.zeros(d),2*np.eye(d)))],d);factory=AffineResistanceMaterial if affine else ResistanceMaterial
                b=factory(geometry,[[np.eye(d)]],np.zeros((1,d+1,d))).prepare([[.2]*d],1.,device=dev,precision=precision);dtype=b.batch.values.dtype
                u=torch.full((1,d),.7,device=dev,dtype=dtype,requires_grad=True);mass=torch.full((1,),.4,device=dev,dtype=dtype,requires_grad=True);L=torch.full((1,d,d),.2,device=dev,dtype=dtype,requires_grad=True) if affine else None;args=(u,mass,L) if affine else (u,mass)
                outputs=b.apply_autograd(*args);loads=[torch.full_like(t,.2+i*.1) for i,t in enumerate(outputs)];grads=torch.autograd.grad(sum((a*v).sum() for a,v in zip(outputs,loads)),args)
                if affine:fb,gb,rb,pb=loads
                else:fb,rb,pb=loads;gb=None
                expected=b.apply_vjp_device(u.detach(),mass.detach(),fb,rb,pb,L.detach() if affine else None,gradient_bar=gb)
                for a,want in zip(grads,[t for t in expected if t is not None]):torch.testing.assert_close(a,want,atol=0,rtol=0)
                if dev.startswith('cuda'):
                    # Release the earlier graph's AccumulateGrad references before
                    # graph capture; held warmup outputs retain its default stream.
                    del outputs
                    sum(t.square().sum() for t in b.apply_autograd(*args)).backward();torch.cuda.synchronize()
                    def action():
                        for arg in args:arg.grad.zero_()
                        sum(t.square().sum() for t in b.apply_autograd(*args)).backward()
                    graph=torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):action()
                    with torch.no_grad():
                        for arg in args:arg.mul_(.7)
                    graph.replay();saved=[arg.grad.clone() for arg in args];action()
                    for a,arg in zip(saved,args):torch.testing.assert_close(a,arg.grad,atol=0,rtol=0)
                cases.append(f'material_autograd/{d}/{precision}/{affine}')

def density_autograd_suite():
    routes=[('solid',d,kernel,precision,None) for d in (2,3) for kernel in ('w2','w4') for precision in ('float64','float32')]
    routes += [('polygon',2,kernel,precision,solid) for kernel in ('w2','w4') for precision in ('float64','float32') for solid in ('inside','outside')]
    for family,d,kernel,precision,solid in routes:
        options=dict(device=dev,kernel=kernel,precision=precision,bundle='lean')
        e=SolidEvaluator([np.vstack((np.zeros(d),2*np.eye(d)))],**options) if family=='solid' else PolygonEvaluator.box([0,0],[2,2],solid=solid,**options)
        step=e.simulation(2,16,periods=(6.,)*d) if family=='solid' else e.simulation(2,8)
        x=torch.full((2,d),.2,device=dev,dtype=e.dtype);h=torch.full((2,),.7,device=dev,dtype=e.dtype)
        if family=='solid':x[1,0]+=6
        x.requires_grad_();h.requires_grad_();out=step.density_autograd(x,h);bar=torch.tensor([.4,.7],device=dev,dtype=e.dtype);saved=out.detach().clone()
        step.update(x.detach(),h.detach());target=tuple(a.clone() for a in step.density_vjp(bar))
        step.update(x.detach()+.1,h.detach()*.9);torch.testing.assert_close(out,saved,atol=0,rtol=0);actual=torch.autograd.grad(out,(x,h),bar)
        for a,want in zip(actual,target):torch.testing.assert_close(a,want,atol=0,rtol=0)
        del out
        if dev.startswith('cuda'):
            step.density_autograd(x,h).square().sum().backward();torch.cuda.synchronize()
            def action():x.grad.zero_();h.grad.zero_();step.density_autograd(x,h).square().sum().backward()
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):action()
            with torch.no_grad():x.add_(.02);h.mul_(.9)
            graph.replay();saved=(x.grad.clone(),h.grad.clone());action()
            for a,want in zip(saved,(x.grad,h.grad)):torch.testing.assert_close(a,want,atol=0,rtol=0)
        cases.append(f'density_autograd/{family}/{d}/{kernel}/{precision}/{solid}')



def field_parallel_suite():
    for d in (2,3):
        for precision in ('float64','float32_compensated'):
            for components in (63,64,80):
                for kernel in ('w2','w4'):
                    geometry=Geometry([np.vstack((np.zeros(d),2*np.eye(d)))],d);v=np.linspace(-.7,.9,components);field=PolynomialField(geometry,[{(0,)*d:v*.2,(1,)+(0,)*(d-1):-v*.1,(2,)+(0,)*(d-1):v*.04}]);owner=FieldEvaluator(field,device=dev,precision=precision,kernel=kernel);q=np.array([[.2]*d,[3.]*d]);b=owner.prepare(q,1.);b.launch();expected=b.numpy();tol=1e-5 if precision=='float32_compensated' else 1e-10
                    scalar=Evaluator(geometry,[Request((j,)+(0,)*(d-1)) for j in (0,1,2)],device=dev,precision=precision,kernel=kernel).evaluate(q,1.);x=q[:,0];mom=scalar[:,0]*.2-(scalar[:,1]+x*scalar[:,0])*.1+(scalar[:,2]+2*x*scalar[:,1]+x*x*scalar[:,0])*.04;np.testing.assert_allclose(expected,mom[:,None]*v,atol=tol,rtol=tol)
                    coefficients=owner.coefficients.clone()
                    if dev.startswith('cuda'):
                        graph=torch.cuda.CUDAGraph();torch.cuda.synchronize()
                        with torch.cuda.graph(graph):b.launch()
                        owner.coefficients.zero_();graph.replay();assert not b.values.any();owner.coefficients.copy_(coefficients);graph.replay();np.testing.assert_array_equal(b.numpy(),expected)
                    loads=np.ones((2,components));vol=np.array([.4,.7]);bar=b.transpose(loads,vol);left=float(np.sum(b.numpy()*vol[:,None]));right=float(np.sum(owner.host_plan.coefficients*bar));assert abs(left-right)<tol*(1+abs(left))
                    cases.append(f'field_parallel/{d}/{precision}/{components}/{kernel}')

def pair_transpose_suite():
    routes=[('analytic',d,p,'host') for d in (2,3) for p in ('float64','float32_compensated')]+[('conditioned_boundary',2,p,'host') for p in ('float64','float32')]+[('tet_quadrature',3,p,prep) for p in ('float64','float32') for prep in ('host','device')]
    for method,d,precision,preparation in routes:
        simplex=np.vstack((np.zeros(d),2*np.eye(d)));geometry=Geometry([simplex,simplex+.1],d)
        o=FieldEvaluator(PolynomialField.basis(geometry,3),method=method,preparation=preparation,precision=precision,derivative=(0,1),device=dev,kernel='w4');b=o.prepare([[.2]*d,[.3]*d],[.7,.9]);dtype=b.values.dtype;tol=1e-5 if dtype==torch.float32 else 1e-10
        loads=torch.arange(1,b.count*o.components+1,device=dev,dtype=dtype).reshape(b.count,o.components)/19;result=b.pair_transpose_device(loads);expected=result.clone()
        left=float((b.pairs.double()*loads.double()).sum());right=float(np.sum(o.host_plan.coefficients*expected.cpu().numpy()));assert abs(left-right)<tol*(1+abs(left))
        host=b.pair_transpose(loads.cpu().numpy());np.testing.assert_allclose(host.reshape(expected.shape),expected.cpu(),atol=0,rtol=0)
        qloads=torch.ones_like(b.values);vol=torch.full_like(b.h,.7);target=b.transpose_device(qloads,vol).clone();pairloads=qloads[b.pq.long()]*vol[b.pq.long(),None];actual=b.pair_transpose_device(pairloads);torch.testing.assert_close(actual,target,atol=tol,rtol=tol)
        result=b.pair_transpose_device(loads)
        if dev.startswith('cuda'):
            graph=torch.cuda.CUDAGraph();torch.cuda.synchronize()
            with torch.cuda.graph(graph):b.launch();b.pair_transpose_device(loads)
            loads.mul_(2);result.fill_(123.);graph.replay();torch.testing.assert_close(result,expected*2,atol=0,rtol=0)
            loads.zero_();graph.replay();assert not result.any()
        if method=='tet_quadrature':
            b.h.mul_(2);loads.zero_();assert torch.isnan(b.pair_transpose_device(loads)).all()
        cases.append(f'pair_transpose/{method}/{d}/{precision}/{preparation}')

def material_coefficient_suite():
    routes=[('analytic',d,p,'host') for d in (2,3) for p in ('float64','float32_compensated')]+[('conditioned_boundary',2,p,'host') for p in ('float64','float32')]+[('tet_quadrature',3,p,prep) for p in ('float64','float32') for prep in ('host','device')]
    for method,d,precision,preparation in routes:
        for affine in (False,True):
            simplex=np.vstack((np.zeros(d),2*np.eye(d)));geometry=Geometry([simplex,simplex+.1],d);factory=AffineResistanceMaterial if affine else ResistanceMaterial
            D=np.broadcast_to(np.eye(d)+.2,(2,1,d,d)).copy();skeleton=np.arange(2*(d+1)*d).reshape(2,d+1,d)/11
            b=factory(geometry,D,skeleton).prepare([[.2]*d,[.3]*d],[.7,.9],device=dev,method=method,preparation=preparation,precision=precision);dtype=b.force.dtype;tol=1e-5 if dtype==torch.float32 else 1e-10
            u=torch.full_like(b.force,.7);mass=torch.full_like(b.power,.4);L=torch.full_like(b.gradient_load,.2) if affine else None
            fb=torch.full_like(u,.2);rb=torch.arange(b.reaction.numel(),device=dev,dtype=dtype).reshape_as(b.reaction)/7;pb=torch.full_like(mass,.3);gb=torch.full_like(L,.3) if affine else None;bb=torch.full_like(u,.1) if affine else None
            run=lambda:b.coefficient_vjp_device(u,mass,fb,rb,pb,L,gradient_bar=gb,forcing_bar=bb)
            result=run();expected=result.clone();outputs=b.apply_device(u,mass,L) if affine else b.apply_device(u,mass)
            if affine:f,g,reaction,power=outputs;loss=(f*fb).sum()+(g*gb).sum()+(reaction*rb).sum()+(power*pb).sum()+(b.rhs*bb).sum()
            else:f,reaction,power=outputs;loss=(f*fb).sum()+(reaction*rb).sum()+(power*pb).sum()
            dot=float(np.sum(b.batch.owner.host_plan.coefficients*expected.cpu().numpy()));assert abs(dot-float(loss))<tol*(1+abs(float(loss)))
            if dev.startswith('cuda'):
                graph=torch.cuda.CUDAGraph();torch.cuda.synchronize()
                with torch.cuda.graph(graph):b.apply_device(u,mass,L) if affine else b.apply_device(u,mass);run()
                u.add_(.2);mass.mul_(.7);fb.mul_(2);rb.add_(.1);pb.mul_(.3)
                if affine:L.mul_(.4);gb.add_(.1);bb.mul_(2)
                graph.replay();saved=result.clone();expected=run();torch.testing.assert_close(saved,expected,atol=0,rtol=0)
            if method=='tet_quadrature':
                b.batch.h.mul_(2);fb.zero_();rb.zero_();pb.zero_()
                if affine:gb.zero_();bb.zero_()
                assert torch.isnan(run()).all()
            cases.append(f'material_coefficient/{method}/{d}/{precision}/{preparation}/{affine}')

def material_controls_suite():
    routes=[('analytic',d,p,'host') for d in (2,3) for p in ('float64','float32_compensated')]+[('conditioned_boundary',2,p,'host') for p in ('float64','float32')]+[('tet_quadrature',3,p,prep) for p in ('float64','float32') for prep in ('host','device')]
    for method,d,precision,preparation in routes:
        for affine in (False,True):
            simplex=np.vstack((np.zeros(d),2*np.eye(d)));geometry=Geometry([simplex,simplex+.1],d);factory=AffineResistanceMaterial if affine else ResistanceMaterial
            R=np.broadcast_to(np.eye(d)+.2,(2,1,d,d)).copy();U=np.zeros((2,d+1,d));model=factory(geometry,R,U);options=dict(device=dev,method=method,preparation=preparation,precision=precision);b=model.prepare_control_vjp([[.2]*d,[.3]*d],[.7,.9],**options);assert len(b.batch.owner.alphas)==(6 if d==2 else 10)
            dtype=b.force.dtype;tol=1e-5 if dtype==torch.float32 else 1e-10;u=torch.full_like(b.force,.7);mass=torch.full_like(b.power,.4);L=torch.full_like(b.gradient_load,.2) if affine else None
            fb=torch.full_like(u,.2);rb=torch.arange(b.reaction.numel(),device=dev,dtype=dtype).reshape_as(b.reaction)/7;pb=torch.full_like(mass,.3);gb=torch.full_like(L,.3) if affine else None;bb=torch.full_like(u,.1) if affine else None
            run=lambda:b.control_vjp_device(u,mass,fb,rb,pb,L,gradient_bar=gb,forcing_bar=bb)
            out=run();assert all(v.dtype==torch.float64 and v.isfinite().all() for v in out);assert out.skeleton.any();torch.testing.assert_close(out.resistance,out.resistance.transpose(-1,-2),atol=0,rtol=0)
            result=b.apply_device(u,mass,L) if affine else b.apply_device(u,mass)
            if affine:f,g,r,power=result;objective=(f*fb).sum()+(g*gb).sum()+(r*rb).sum()+(power*pb).sum()+(b.rhs*bb).sum()
            else:f,r,power=result;objective=(f*fb).sum()+(r*rb).sum()+(power*pb).sum()
            dot=float((out.resistance*torch.tensor(R,device=dev)).sum());assert abs(dot-float(objective))<tol*(1+abs(float(objective)))
            if dev.startswith('cuda'):
                graph=torch.cuda.CUDAGraph();torch.cuda.synchronize()
                with torch.cuda.graph(graph):b.apply_device(u,mass,L) if affine else b.apply_device(u,mass);run()
                u.add_(.2);mass.mul_(.7);fb.mul_(2);rb.add_(.1);pb.mul_(.3)
                if affine:L.mul_(.4);gb.add_(.1);bb.mul_(2)
                graph.replay();saved=[v.clone() for v in out];expected=run()
                for actual,target in zip(saved,expected):torch.testing.assert_close(actual,target,atol=0,rtol=0)
            if method=='tet_quadrature':
                b.batch.h.mul_(2);fb.zero_();rb.zero_();pb.zero_()
                if affine:gb.zero_();bb.zero_()
                assert all(v.isnan().all() for v in run())
            b.batch.owner.coefficients.add_(.1)
            try:run()
            except RuntimeError as error:assert 'fixed nominal' in str(error)
            else:raise AssertionError('Changed nominal material accepted')
            cases.append(f'material_controls/{method}/{d}/{precision}/{preparation}/{affine}')

def solid_pointer_suite():
    for target in ((dev,'cpu') if dev.startswith('cuda') else (dev,)):solid_pointer_device_suite(target)

def solid_pointer_device_suite(target):
    for d in (2,3):
        for precision,conditioning in (('float64','raw'),('float32','protected'),('float32','raw')):
            for kernel in ('w2','w4'):
                dtype=getattr(torch,precision);simplex=np.vstack((np.zeros(d),2*np.eye(d)));e=SolidEvaluator([simplex,simplex+.1],device=target,precision=precision,conditioning=conditioning,kernel=kernel,bundle='lean');q=torch.tensor([[.2]*d,[.3]*d,[9.]*d],device=target,dtype=dtype);h=torch.tensor([.7,.9,.8],device=target,dtype=dtype);s=e.simulation(3,12).update(q,h);count=s.check();assert count==4
                a=s.adjacency;indices=a.query[:count].long();x=(a.positions[indices]-a.shift[:count]).to(dtype=dtype);pair=e.pair_channels(x[:,:d],a.supports[indices].to(dtype=dtype),a.element[:count]);torch.testing.assert_close(pair,s.pairs[:,:count],atol=0,rtol=0)
                for i in range(3):torch.testing.assert_close(s.aggregate[:,i],pair[:,indices==i].sum(1),atol=0,rtol=0)
                bar=torch.ones(3,device=target,dtype=dtype);v=torch.ones((3,d),device=target,dtype=dtype);db=s.density_vjp(bar);cb=s.contract_vjp(v,bar,v)
                assert all(t.isfinite().all() for t in (*db,*cb));assert not s.aggregate[:,-1].any();saved=s.aggregate.clone();s.update(q,h);torch.testing.assert_close(s.aggregate,saved,atol=0,rtol=0)
                x=q.clone().requires_grad_();hs=h.clone().requires_grad_();out=s.density_autograd(x,hs);grads=torch.autograd.grad(out.sum(),(x,hs));torch.testing.assert_close(grads[0],db.positions,atol=0,rtol=0);torch.testing.assert_close(grads[1],db.supports,atol=0,rtol=0)
                cases.append(f'solid_pointer/{target}/{d}/{precision}/{conditioning}/{kernel}')

def baseline_suite():
    for precision in ('float64','float32'):
        out=edge_channels([0],[0],[[.1,.2]],[1.],[[0.,-.5],[0.,.5]],[[0,1]],'w2',device=dev,precision=precision)
        second=second_channels([0],[0],[[.1,.2]],[1.],[[0.,-.5],[0.,.5]],[[0,1]],'w2',device=dev,precision=precision)
        assert out.shape==(1,9) and second.shape==(1,3) and out.isfinite().all() and second.isfinite().all()
        cases.append('edge/second/'+precision)
    v=torch.tensor([[0.,0.],[1.,1e-7],[0.,2e-7]],device=dev,dtype=torch.float64);e=torch.tensor([[0,1],[1,2],[2,0]],device=dev,dtype=torch.int32)
    x=torch.tensor([[.1,.2]],device=dev,dtype=torch.float64);h=torch.ones(1,device=dev,dtype=torch.float64)
    y,error,status=triangle_channels(v,x,h,prepare(v,e),'w4');assert status.item()==1 and y.isfinite().all() and error.isfinite().all();cases.append('conditioned_triangle')
    table=box_tables('w2',device=dev)
    block=table.block(x,h,(-1.,-1.),(1.,1.));assert block.shape==(1,9) and block.isfinite().all() and block[0,0]>0;cases.append('cold_box_table')
    disk=disk_channels([0],[0],x,h,[[0.,0.]],[.3],('w2',),device=dev,precision='float64');assert disk.shape==(1,9) and disk.isfinite().all() and disk[0,0]>0;cases.append('packaged_disk_table')
    for dimension in (2,3):
        simplex=np.vstack((np.zeros(dimension),2*np.eye(dimension)));geometry=Geometry([simplex],dimension)
        for precision in ('float64','float32'):
            solid=SolidEvaluator([simplex],kernel='w2',precision=precision,device=dev,bundle='lean')
            dtype=getattr(torch,precision);position=torch.full((1,dimension),.2,device=dev,dtype=dtype);support=torch.ones(1,device=dev,dtype=dtype)
            pairs=solid.pair_channels(position,support,[0]);assert pairs.isfinite().all()
            stage=solid.simulation(query_count=1,pair_capacity=8);stage.update(position,support);stage.check();force=stage.contract(torch.ones(1,device=dev,dtype=dtype));assert force.isfinite().all();cases.append(f'solid_stage/{dimension}/{precision}')
        for precision in ('float64','float32_compensated'):
            q=np.array([[.2]*dimension,[.3]*dimension]);ev=Evaluator(geometry,baseline(dimension),precision=precision,device=dev,search='device')
            batch=ev.prepare(q,1.);batch.launch();values=batch.numpy();assert values.shape==(2,len(baseline(dimension))) and np.isfinite(values).all() and np.all(values[:,0]>0)
            csr=DeviceSearch(geometry,device=dev).prepare(q,1.);assert csr.query.tolist()==[0,1] and not csr.query.flags.writeable
            f=FieldEvaluator(PolynomialField.basis(geometry,2),precision=precision,device=dev,search='device');field=f.evaluate(q,1.)
            np.testing.assert_allclose(field.sum(1),values[:,0],rtol=1e-10 if precision=='float64' else 1e-5,atol=1e-10 if precision=='float64' else 1e-5)
            streamed=f.evaluate_streamed(q,1.,chunk_size=1);np.testing.assert_array_equal(streamed,field)
            if dev.startswith('cuda'):
                graph=torch.cuda.CUDAGraph();torch.cuda.synchronize()
                with torch.cuda.graph(graph):batch.launch()
                graph.replay();np.testing.assert_array_equal(batch.numpy(),values)
            cases.append(f'general_field_search/{dimension}/{precision}')
    for precision in ('float64','float32','float32_compensated'):
        for kind in ('plane','sphere','circle','cylinder','disk'):
            factory={'plane':RadialEvaluator,'sphere':RadialEvaluator,'circle':CircleEvaluator,'cylinder':CylinderEvaluator,'disk':DiskQuadratureEvaluator}[kind]
            options={} if kind=='plane' else dict(radii=1.)
            if kind=='cylinder':options['axes']=[0,0,1]
            normal=[1,0] if kind in ('circle','disk') else [1,0,0]
            owner=factory(*((kind,) if factory is RadialEvaluator else ()),precision=precision,device=dev)
            batch=owner.prepare([-.2,0.,.2],normal,1.,**options);batch.launch();expected=batch.numpy()
            assert np.isfinite(expected).all() and np.all(expected[:,0]>0)
            if dev.startswith('cuda'):
                graph=torch.cuda.CUDAGraph();torch.cuda.synchronize()
                with torch.cuda.graph(graph):batch.launch()
                graph.replay();np.testing.assert_array_equal(batch.numpy(),expected)
            cases.append('reduced/'+kind+'/'+precision)
    g=Geometry([[[0.,0.],[1.,0.],[0.,1.]]],2)
    for factory in (ResistanceMaterial,AffineResistanceMaterial):
        model=factory(g,[[np.eye(2)]],np.zeros((1,3,2)));owner=model.compile(device=dev)
        gradient=np.zeros((1,2,2)) if factory is AffineResistanceMaterial else None
        result=owner.apply_streamed([[.2,.1]],1.,[[1.,2.]],[1.],gradient,chunk_size=1)
        assert result.dissipation>0;np.testing.assert_allclose(result.fluid_force.sum(0)+result.reaction.sum((0,1)),0.,atol=1e-10);cases.append(factory.__name__)
    out,B=local_response(np.eye(2)[None],np.ones((1,2)),np.zeros((1,2)),1.,device=dev);np.testing.assert_allclose(out,.5);cases.append('local_response')

def weighted_suite():
    for precision in ('float32','float64'):
        requests=[Request((0,0)),Request((9,0)),Request((2,3),(0,1))]
        e=WeightedDiskEvaluator(requests,kernel='w6',precision=precision,device=dev)
        b=e.prepare([-.2,0.,.2],[.6,.8],1.,radii=.5);expected=b.numpy()
        assert np.isfinite(expected).all() and np.all(expected[:,0]>0) and b.quadrature['comparison_nodes']>b.quadrature['nodes']
        b.launch();np.testing.assert_array_equal(b.numpy(),expected)
        if dev.startswith('cuda'):
            graph=torch.cuda.CUDAGraph();torch.cuda.synchronize()
            with torch.cuda.graph(graph):b.launch()
            b.work.fill_(123.);graph.replay();np.testing.assert_array_equal(b.numpy(),expected)
        cases.append('weighted_disk/'+precision)

def shell_suite():
    for precision in ('float32','float64'):
        for kind in ('sphere','plane','strip'):
            req=[Request((0,0,0)),Request((9,0,0)),Request((2,3,4),(0,2))]
            ev=SphereShellEvaluator(req,precision=precision,device=dev) if kind=='sphere' else PlanarShellEvaluator(kind,req,precision=precision,device=dev)
            kw=dict(radii=.5) if kind=='sphere' else (dict(half_widths=.2) if kind=='strip' else {})
            batch=ev.prepare([-.2,0.,.2],[0,0,1],1.,**kw);batch.launch();expected=batch.numpy()
            assert np.isfinite(expected).all() and np.all(expected[:,0]>0)
            if dev.startswith('cuda'):
                graph=torch.cuda.CUDAGraph();torch.cuda.synchronize()
                with torch.cuda.graph(graph):batch.launch()
                batch.work.fill_(123.);graph.replay();np.testing.assert_array_equal(batch.numpy(),expected)
            cases.append('shell/'+kind+'/'+precision)

def disks_suite():
    for method,precision in (('circle_quadrature','float64'),('circle_quadrature','float32'),('circle_quadrature','float32_compensated'),('volume_quadrature','float32'),('volume_quadrature','float64')):
        e=DiskArrayEvaluator([[0,0],[.8,.2]],[.2,.15],method=method,precision=precision,device=dev,search='device')
        b=e.prepare([[.1,.1],[2.1,-1.9]],.8,periods=(2.,2.));b.launch();expected=b.numpy()
        assert np.isfinite(expected).all() and np.all(expected[:,0]>0)
        out=e.evaluate_streamed([[.1,.1],[2.1,-1.9]],.8,periods=(2.,2.),chunk_size=1)
        np.testing.assert_array_equal(out,expected)
        if dev.startswith('cuda'):
            graph=torch.cuda.CUDAGraph();torch.cuda.synchronize()
            with torch.cuda.graph(graph):b.launch()
            b.values.fill_(123.);graph.replay();np.testing.assert_array_equal(b.numpy(),expected)
        cases.append('disk_array/'+method+'/'+precision)

def planar_suite():
    for dimension in (2,3):
        for precision in ('float64','float32_compensated'):
            for kind in ('plane','strip'):
                req=[Request((0,)*dimension),Request((9,)+(0,)*(dimension-1)),Request((2,3) if dimension==2 else (2,3,4),(0,dimension-1))]
                e=PlanarEvaluator(kind,dimension,req,precision=precision,device=dev);kw={} if kind=='plane' else dict(half_widths=.2)
                b=e.prepare([0.,.1,2.],[0]*(dimension-1)+[1],1.,**kw);b.launch();expected=b.numpy()
                assert np.isfinite(expected).all() and expected[0,0]>0 and np.all(expected[-1]==0)
                if dev.startswith('cuda'):
                    graph=torch.cuda.CUDAGraph();torch.cuda.synchronize()
                    with torch.cuda.graph(graph):b.launch()
                    b.work.fill_(123.);graph.replay();np.testing.assert_array_equal(b.numpy(),expected)
                cases.append('planar/'+kind+'/'+str(dimension)+'/'+precision)

def conditioned_suite():
    g=Geometry([[[0,0],[2,0],[0,2]]],2)
    for precision in ('float64','float32'):
        options=dict(precision=precision,method='conditioned_boundary',device=dev)
        ev=Evaluator(g,baseline(2),search='device',**options);b=ev.prepare([[.2,.2],[4,4]],1.,exhaustive=True);b.launch();expected=b.numpy()
        assert np.isfinite(expected).all() and expected[0,0]>0 and np.all(expected[1]==0)
        if dev.startswith('cuda'):
            graph=torch.cuda.CUDAGraph();torch.cuda.synchronize()
            with torch.cuda.graph(graph):b.launch()
            b.work.fill_(123.);graph.replay();np.testing.assert_array_equal(b.numpy(),expected)
        np.testing.assert_array_equal(ev.evaluate([[.2,.2]],1.),expected[:1])
        cases.append('conditioned/general/'+precision)
        f=FieldEvaluator(PolynomialField.basis(g,3),search='device',**options);b=f.prepare([[.2,.2],[4,4]],1.,exhaustive=True);b.launch();expected=b.numpy()
        assert np.isfinite(expected).all() and np.all(expected[1]==0)
        np.testing.assert_array_equal(f.evaluate_streamed([[.2,.2],[4,4]],1.,exhaustive=True,chunk_size=1),expected)
        if dev.startswith('cuda'):
            graph=torch.cuda.CUDAGraph();torch.cuda.synchronize()
            with torch.cuda.graph(graph):b.launch()
            b.work.fill_(123.);graph.replay();np.testing.assert_array_equal(b.numpy(),expected)
        np.testing.assert_array_equal(f.evaluate([[.2,.2]],1.),expected[:1])
        cases.append('conditioned/field/'+precision)
        for factory in (ResistanceMaterial,AffineResistanceMaterial):
            e=factory(g,[[np.eye(2)]],np.zeros((1,3,2))).compile(**options)
            r=e.apply_streamed([[.2,.2]],1.,[[1.,2.]],[1.],np.zeros((1,2,2)) if factory is AffineResistanceMaterial else None,chunk_size=1)
            assert r.dissipation>0;np.testing.assert_allclose(r.fluid_force.sum(0)+r.reaction.sum((0,1)),0.,atol=1e-5 if precision=='float32' else 1e-10)
            cases.append('conditioned/'+factory.__name__+'/'+precision)
        for kind in ('plane','strip'):
            e=PlanarEvaluator(kind,2,**options);kw={} if kind=='plane' else dict(half_widths=.2);b=e.prepare([0.,.1,2.],[0,1],1.,**kw);b.launch();expected=b.numpy()
            assert np.isfinite(expected).all() and expected[0,0]>0 and np.all(expected[-1]==0)
            if dev.startswith('cuda'):
                graph=torch.cuda.CUDAGraph();torch.cuda.synchronize()
                with torch.cuda.graph(graph):b.launch()
                b.work.fill_(123.);graph.replay();np.testing.assert_array_equal(b.numpy(),expected)
            cases.append('conditioned/'+kind+'/'+precision)
        out=BoxEvaluator([0,0],[1,1],**options).evaluate([[.2,.2]],1.)
        assert np.isfinite(out).all() and out[0,0]>0;cases.append('conditioned/box/'+precision)

def boxes_suite():
    for precision in ('float64','float32_compensated'):
        e=BoxEvaluator([0,0],[.7,.4],angles=.37,precision=precision,device=dev)
        out=e.evaluate([[.1,.1],[2.1,-1.9]],.8,periods=(2.,2.));assert np.isfinite(out).all() and np.all(out[:,0]>0)
        np.testing.assert_array_equal(e.evaluate_streamed([[.1,.1],[2.1,-1.9]],.8,periods=(2.,2.),chunk_size=1),out)
        cases.append('box_analytic/'+precision)

def tet_suite(preparation='host'):
    prefix='tet' if preparation=='host' else 'panels'
    g=Geometry([np.vstack((np.zeros(3),2*np.eye(3)))],3)
    for precision in ('float64','float32'):
        options=dict(precision=precision,method='tet_quadrature',preparation=preparation,device=dev)
        e=Evaluator(g,baseline(3),search='device',**options);b=e.prepare([[.2]*3,[3]*3],1.,exhaustive=True);b.launch();expected=b.numpy()
        assert np.isfinite(expected).all() and expected[0,0]>0 and np.all(expected[-1]==0)
        np.testing.assert_array_equal(e.evaluate([[.2]*3],1.),expected[:1])
        if dev.startswith('cuda'):
            graph=torch.cuda.CUDAGraph();torch.cuda.synchronize()
            with torch.cuda.graph(graph):b.launch()
            b.integration_plan.profiles.fill_(float('nan'));b.work.fill_(123.);graph.replay();np.testing.assert_array_equal(b.numpy(),expected)
        cases.append(prefix+'/general/'+precision)
        f=FieldEvaluator(PolynomialField.basis(g,3),search='device',**options);b=f.prepare([[.2]*3,[3]*3],1.,exhaustive=True);b.launch();expected=b.numpy()
        assert np.isfinite(expected).all() and np.all(expected[-1]==0) and b.quadrature['field_mixed_difference']<=b.quadrature['field_budget']
        np.testing.assert_array_equal(f.evaluate([[.2]*3],1.),expected[:1])
        np.testing.assert_array_equal(f.evaluate_streamed([[.2]*3,[3]*3],1.,exhaustive=True,chunk_size=1),expected)
        if dev.startswith('cuda'):
            graph=torch.cuda.CUDAGraph();torch.cuda.synchronize()
            with torch.cuda.graph(graph):b.launch()
            b.work.fill_(123.);graph.replay();np.testing.assert_array_equal(b.numpy(),expected)
        cases.append(prefix+'/field/'+precision)
        m=AffineResistanceMaterial(g,[[np.eye(3)]],np.zeros((1,4,3))).compile(**options)
        result=m.apply_streamed([[.2]*3],1.,[[1.,2.,3.]],[1.],np.zeros((1,3,3)),chunk_size=1)
        assert result.dissipation>0;np.testing.assert_allclose(result.fluid_force.sum(0)+result.reaction.sum((0,1)),0.,atol=1e-5 if precision=='float32' else 1e-10)
        cases.append(prefix+'/affine_material/'+precision)

def polygon_suite():
    for precision in ('float64','float32'):
        tol=2e-5 if precision=='float32' else 1e-9;dtype=getattr(torch,precision)
        for bundle in ('density','pressure','lean','wcsph','wcsph_extended'):
            options=dict(device=dev,precision=precision,kernel='w4',bundle=bundle)
            e=PolygonEvaluator.box([0,0],[2,2],**options);s=e.simulation(3,12)
            x=torch.tensor([[1.,1.],[.1,.1],[3.,3.]],device=dev,dtype=dtype);h=torch.full((3,),.3,device=dev,dtype=dtype);s.update(x,h);s.check();expected=s.aggregate.clone()
            assert s.aggregate.isfinite().all() and s.aggregate[0,0]==1 and s.aggregate[0,2]==0
            other=PolygonEvaluator.box([0,0],[2,2],solid='outside',**options).simulation(3,12).update(x,h);other.check();whole=torch.zeros_like(s.aggregate);whole[0]=1
            if bundle not in ('density','pressure'):whole[[3,5]]=1
            torch.testing.assert_close(s.aggregate+other.aggregate,whole,atol=tol,rtol=tol)
            if bundle!='density':assert s.contract(torch.ones(3,device=dev,dtype=dtype)).isfinite().all()
            if dev.startswith('cuda'):
                graph=torch.cuda.CUDAGraph();torch.cuda.synchronize()
                with torch.cuda.graph(graph):s.update(x,h)
                x.fill_(3.);graph.replay();s.check();assert not s.aggregate.any()
                x.copy_(torch.tensor([[1.,1.],[.1,.1],[3.,3.]],device=dev,dtype=dtype));graph.replay();s.check();torch.testing.assert_close(s.aggregate,expected,atol=0,rtol=0)
            cases.append('polygon/'+bundle+'/'+precision)

def persistent_suite():
    for dimension in (2,3):
        simplex=np.vstack((np.zeros(dimension),2*np.eye(dimension)));g=Geometry([simplex],dimension)
        for precision in ('float64','float32'):
            dtype=getattr(torch,precision);x=torch.full((2,dimension),.2,device=dev,dtype=dtype);h=torch.full((2,),.7,device=dev,dtype=dtype);search=DeviceSearch(g,device=dev);a=search.workspace(2,8,precision=precision)
            assert isinstance(a,DeviceAdjacency);a.update(x,h);assert a.check()==2;np.testing.assert_array_equal(a.offsets.cpu(),[0,1,2]);np.testing.assert_array_equal(a.element[:2].cpu(),[0,0]);np.testing.assert_array_equal(a.query[:2].cpu(),[0,1])
            if dev.startswith('cuda'):
                graph=torch.cuda.CUDAGraph();torch.cuda.synchronize()
                with torch.cuda.graph(graph):a.update(x,h)
                x.fill_(100.);graph.replay();assert a.check()==0;x.fill_(.2);graph.replay();assert a.check()==2
            cases.append(f'persistent_search/{dimension}/{precision}')
            if dimension==3:
                for bundle in ('density','pressure','wcsph'):
                    solid=SolidEvaluator([simplex],device=dev,precision=precision,bundle=bundle)
                    v=solid.pair_channels(x,h,[0,0]);assert v.isfinite().all() and (v[0]>0).all()
                    stage=solid.simulation(2,8).update(x,h);assert stage.check()==2;torch.testing.assert_close(stage.aggregate,v,atol=1e-5 if precision=='float32' else 1e-10,rtol=1e-5 if precision=='float32' else 1e-10)
                    if bundle!='density':assert stage.contract(torch.ones(2,device=dev,dtype=dtype)).isfinite().all()
                    cases.append(f'pruned_solid/{bundle}/{precision}')

def general_suite():
    for dimension in (2,3):
        simplex=np.vstack((np.zeros(dimension),2*np.eye(dimension)));geometry=Geometry([simplex],dimension)
        for precision in ('float64','float32_compensated'):
            tol=1e-10 if precision=='float64' else 1e-5;options=dict(device=dev,precision=precision);q=np.array([[.2]*dimension,[3.]*dimension]);ev=Evaluator(geometry,baseline(dimension),search='device',**options);b=ev.prepare(q,1.);b.launch();expected=b.numpy();assert np.isfinite(expected).all() and expected[0,0]>0;np.testing.assert_array_equal(expected[1],0.)
            f=FieldEvaluator(PolynomialField.basis(geometry,3),search='device',**options);fb=f.prepare(q,1.);fb.launch();field=fb.numpy();np.testing.assert_allclose(field.sum(axis=1),expected[:,0],rtol=tol,atol=tol);np.testing.assert_allclose(f.evaluate_streamed(q,1.,chunk_size=1),field,rtol=tol,atol=tol)
            material=AffineResistanceMaterial(geometry,[[np.eye(dimension)]],np.zeros((1,dimension+1,dimension))).prepare([q[0]],1.,**options);dtype=material.batch.evaluator.dtype;u=torch.ones((1,dimension),device=dev,dtype=dtype);mass=torch.ones(1,device=dev,dtype=dtype);gradient=torch.zeros((1,dimension,dimension),device=dev,dtype=dtype);material.apply_device(u,mass,gradient);force=material.force.clone();power=material.power.clone();assert force.isfinite().all() and power.sum()>0;torch.testing.assert_close(material.force.sum(0)+material.reaction.sum((0,1)),torch.zeros(dimension,device=dev,dtype=dtype),atol=tol,rtol=tol)
            if dev.startswith('cuda'):
                graph=torch.cuda.CUDAGraph();torch.cuda.synchronize()
                with torch.cuda.graph(graph):b.launch();fb.launch();material.apply_device(u,mass,gradient)
                b.work.fill_(123.);fb.work.fill_(123.);u.fill_(2.);graph.replay();np.testing.assert_array_equal(b.numpy(),expected);np.testing.assert_array_equal(fb.numpy(),field);torch.testing.assert_close(material.force,2*force,atol=tol,rtol=tol);torch.testing.assert_close(material.power,4*power,atol=tol,rtol=tol)
            cases.append(f'general_primitive_cubic_field_affine/{dimension}/{precision}')

def frontend_suite():
    from warpSPHBoundaries import fluxbridge as fb
    assert fb.DEFAULT_BACKEND == 'native'
    for dimension in (2, 3):
        g = fb.Geometry([np.vstack([np.zeros(dimension), 2*np.eye(dimension)])], dimension)
        for precision in ('float32', 'float64'):
            options = dict(device=dev, precision=precision, compact=True,
                           method='conditioned_boundary' if dimension == 2 else 'tet_quadrature')
            ev = fb.Evaluator(g, fb.baseline(dimension), **options)
            assert ev.backend == 'native'
            q = [[.2]*dimension]
            values = ev.evaluate(q, 1.)
            assert np.isfinite(values).all() and values[0,0] > 0
            field = fb.PolynomialField.basis(g, degree=1)
            field_ev = fb.FieldEvaluator(field, **options)
            assert np.isfinite(field_ev.evaluate(q, 1.)).all()
            model = fb.AffineResistanceMaterial(g, [[np.eye(dimension)]], np.zeros((1,dimension+1,dimension)))
            compiled = model.compile(**options)
            assert compiled.backend == 'native'
            batch = compiled.prepare(q, 1.)
            result = batch.apply([[1.]*dimension], [1.], np.zeros((1,dimension,dimension)))
            assert np.isfinite(result.fluid_force).all() and result.dissipation > 0
            np.testing.assert_allclose(result.fluid_force.sum(0)+result.reaction.sum((0,1)),
                                       0., atol=2e-5 if precision == 'float32' else 1e-9)
            cases.append(f'canonical_frontend/{dimension}/{precision}')

def polygon_precision_suite():
    from warpSPHBoundaries import fluxbridge as fb
    points = [[-.5,-.4],[.5,-.4],[.5,.4],[-.5,.4]]
    for precision in ('float32','float64'):
      for kernel in ('w2','w4'):
        e = fb.PolygonEvaluator(points, precision=precision, kernel=kernel,
                                bundle='wcsph_extended', cover_mode='gradient',
                                laplacian_activity=True, device=dev)
        x = torch.tensor([[.4,.08],[-.39,.1],[.36,.31],[0.,0.],[.8,.8]], dtype=e.dtype, device=dev)
        h = torch.full((len(x),), .35, dtype=e.dtype, device=dev)
        assert e.backend == 'native' and e.low.numel()==0
        s = e.simulation(len(x), 4*len(x)).update(x,h);s.check()
        assert e.simulation_bytes(len(x), 4*len(x)) == s.array_bytes
        for owner in (e,s,s.adjacency):
            for value in vars(owner).values():
                for t in value if isinstance(value,tuple) else (value,):
                    if isinstance(t,torch.Tensor) and t.is_floating_point():assert t.dtype==e.dtype
        # Independent simplex-volume formulation at identical rounded inputs.
        control = fb.SolidEvaluator(np.array(points)[[[0,1,2],[0,2,3]]], precision='float64',
                                   kernel=kernel, bundle='wcsph', device=dev)
        ref = control.simulation(len(x), 2*len(x)).update(x.double(),h.double());ref.check()
        tol = 3e-4 if precision=='float32' else 2e-9
        torch.testing.assert_close(s.aggregate[:7].double(),ref.aggregate,atol=tol,rtol=2e-5 if precision=='float32' else tol)
        for output in (s.moment_jacobian(),s.laplacian_jacobian(),s.extra_jacobian(),
                       s.contract(torch.ones_like(h)),s.laplacian_activity()):
            assert output.dtype==e.dtype and output.isfinite().all()
        dx, dh = torch.full_like(x,.03), torch.full_like(h,-.02)
        load = torch.ones((6,len(x)), dtype=e.dtype, device=dev)
        bar = s.moments_vjp(load)
        lhs = (bar.positions*dx).sum()+(bar.supports*dh).sum()
        tol = 3e-5 if precision=='float32' else 1e-12
        torch.testing.assert_close(lhs,(s.moments_jvp(dx,dh)*load).sum(),atol=tol,rtol=tol)
        u,r = x.clone().requires_grad_(),h.clone().requires_grad_()
        density = s.density_autograd(u,r)
        assert all(g.dtype==e.dtype and g.isfinite().all() for g in torch.autograd.grad(density.sum(),(u,r)))
        if dev.startswith('cuda'):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                s.update(x,h);s.moment_jacobian();s.laplacian_jacobian();s.extra_jacobian()
            x.add_(.001);h.mul_(.99);graph.replay();s.check()
            saved = s.aggregate.clone()
            s.update(x,h);s.check();torch.testing.assert_close(saved,s.aggregate,atol=0,rtol=0)
        cases.append('canonical_polygon/uniform/'+precision+'/'+kernel)

if args.suite in ('all','polygon_precision'):polygon_precision_suite()
if args.suite in ('all','frontend'):frontend_suite()
if args.suite in ('all','solid_pointer'):solid_pointer_suite()
if args.suite in ('all','material_controls'):material_controls_suite()
if args.suite in ('all','material_coefficient'):material_coefficient_suite()
if args.suite in ('all','pair_transpose'):pair_transpose_suite()
if args.suite in ('all','general'):general_suite()
if args.suite in ('all','solid_vjp'):solid_vjp_suite()
if args.suite in ('all','field_transpose'):field_transpose_suite()
if args.suite in ('all','quad_transpose'):quad_transpose_suite()
if args.suite in ('all','material_vjp'):material_vjp_suite()
if args.suite in ('all','material_autograd'):material_autograd_suite()
if args.suite in ('all','density_autograd'):density_autograd_suite()
if args.suite in ('all','field_parallel'):field_parallel_suite()
if args.suite=='field_parallel_material':field_parallel_suite();material_autograd_suite()
if args.suite in ('all','persistent'):persistent_suite()
if args.suite in ('all','polygon'):polygon_suite()
if args.suite in ('all','baseline'):baseline_suite()
if args.suite in ('all','weighted'):weighted_suite()
if args.suite in ('all','shell'):shell_suite()
if args.suite in ('all','disks'):disks_suite()
if args.suite in ('all','planar'):planar_suite()
if args.suite in ('all','conditioned'):conditioned_suite()
if args.suite in ('all','boxes'):boxes_suite()
if args.suite in ('all','tet'):tet_suite()
if args.suite in ('all','panels'):tet_suite('device')
assert not any(name=='warp' or name.startswith('warp.') or name=='warpSPHCore' or name.startswith('warpSPHCore.') for name in sys.modules)
receipt=dict(suite=args.suite,device=dev,torch=torch.__version__,python=sys.version,isolated=sys.flags.isolated,prefix=sys.prefix,package=warpSPHBoundaries.__file__,warp_available=False,core_available=False,import_blocker=False,cases=cases,sys_path=sys.path)
args.output.write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(dict(device=dev,cases=len(cases),package=receipt['package'],warp_available=False,core_available=False)))
