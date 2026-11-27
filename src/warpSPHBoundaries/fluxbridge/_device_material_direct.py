"""Shared analytic material actions from owned device control snapshots.

Default actions recompute products; precompute=True retains only a degree-rd+p
D*us vector in centred reference coordinates. Both share finite basis/moment
contractions and deterministic physical reductions. Static indexing is exact.
Edge primitives use bounded worker storage, not one scratch row per pair.
"""
from functools import lru_cache
from math import factorial
from types import SimpleNamespace
import warp as wp
from ._device_actions import validate_aliases
from .contract import Request,monomials
from .device_buffers import require_array
from ._device_fields import lattice,basis_schedule,kernels as field_kernels
from ._device_lifetime import advance
from .evaluate import Evaluator,Batch
from .material import MaterialBatch

wp.set_module_options({'enable_backward':False,'fuse_fp':False})
WORKSPACE_BYTES=128*1024*1024


def initialize_controls(model,geometry,D,u,rd,p):
    basis_schedule(rd,'bernstein');basis_schedule(p,'lagrange')
    if geometry.dimension!=2 or geometry.measure!='volume':
        raise NotImplementedError('direct bulk material action requires 2D area geometry')
    count = 1 if getattr(geometry,'boundary_edges',False) else geometry.element_count
    real=geometry.radii.dtype if getattr(geometry,'is_discs',False) else geometry.elements.dtype
    require_array(D,(count,len(lattice(rd)),2,2),real,geometry.device,'resistance controls')
    require_array(u,(count,len(lattice(p)),2),real,geometry.device,'skeleton controls')
    model.geometry=geometry
    model.resistance_controls=wp.clone(D,requires_grad=False)
    model.controls=wp.clone(u,requires_grad=False)
    model.status=wp.zeros(1,dtype=int,device=geometry.device)
    model.generation=wp.zeros(1,dtype=wp.int64,device=geometry.device)
    model.test=SimpleNamespace(shape=(len(lattice(p)),))
    model.provenance=dict(contract=1,model='a=-D(u-us)',resistance_basis='Bernstein',resistance_degree=rd,
        velocity_degree=p,geometry=geometry.revision,porosity='not integrated',permeability='not inverted',
        material_execution='direct controls; finite local polynomial recurrence')
    validate_controls(model)


def validate_controls(model):
    from ._device_geometry import coefficient_guard
    g=model.geometry;model.status.zero_()
    count = model.resistance_controls.shape[0]
    if count:
        wp.launch(field_kernels(g.precision).psd,model.resistance_controls.shape[:2],
            inputs=[model.resistance_controls.reshape((count,model.resistance_controls.shape[1],4)),model.status],device=g.device)
        values=model.controls.reshape((count,model.controls.shape[1],2))
        wp.launch(coefficient_guard(g.precision),values.shape,inputs=[values,model.status],device=g.device)


def update_controls(model,D,u):
    g=model.geometry
    require_array(D,model.resistance_controls.shape,model.resistance_controls.dtype,g.device,'resistance controls')
    require_array(u,model.controls.shape,model.controls.dtype,g.device,'skeleton controls')
    wp.copy(model.resistance_controls,D);wp.copy(model.controls,u)
    validate_controls(model)
    wp.launch(advance,1,inputs=[model.generation],device=g.device)
    return model


@lru_cache(None)
def basis_function(precision,degree,bernstein):
    """Multiply at most three affine factors, with descending in-place updates."""
    real=getattr(wp,precision);n=len(monomials(2,degree))
    poly=wp.types.vector(length=n,dtype=real)
    mapping=wp.types.matrix(shape=(3,3),dtype=real)
    nodes=lattice(degree)
    axes=[];ks=[];initial=[]
    for abc in nodes:
        axes.extend(i for i,b in enumerate(abc) for k in range(b))
        ks.extend(k for b in abc for k in range(b))
        initial.append(factorial(degree)//(factorial(abc[0])*factorial(abc[1])*factorial(abc[2])) if bernstein else 1)
    axis_table=wp.constant(wp.types.vector(length=max(1,len(axes)),dtype=int)(axes or [0]))
    k_table=wp.constant(wp.types.vector(length=max(1,len(ks)),dtype=int)(ks or [0]))
    init_table=wp.constant(wp.types.vector(length=len(nodes),dtype=int)(initial))

    @wp.func
    def basis(node:int,lam:mapping):
        out=poly(real(0.0));out[0]=real(init_table[node])
        for step in range(wp.static(degree)):
            axis=axis_table[node*wp.static(degree)+step]
            c=lam[axis,0];x=lam[axis,1];y=lam[axis,2]
            if wp.static(not bernstein):
                denominator=real(k_table[node*wp.static(degree)+step]+1)
                c=(real(wp.static(degree))*c-real(k_table[node*wp.static(degree)+step]))/denominator
                x=real(wp.static(degree))*x/denominator;y=real(wp.static(degree))*y/denominator
            # Each source coefficient survives until every higher destination
            # has consumed it. No second polynomial array or product plan.
            for nn in range(wp.static(degree+1)):
                order=wp.static(degree-nn)
                for b in range(wp.static(order+1)):
                    a=wp.static(order-b);index=wp.static(order*(order+1)//2+b)
                    value=c*out[index]
                    if a>0:value=value+x*out[(order-1)*order//2+b]
                    if b>0:value=value+y*out[(order-1)*order//2+b-1]
                    out[index]=value
        return out
    return basis


@lru_cache(None)
def prepare_forcing(precision,rd,p):
    """Prepare D*us once in the shared centred reference chart.

    Physical position is not part of this polynomial basis. Only2*dim(P(rd+p))
    coefficients are retained; tests/affine factors are consumed locally.
    """
    real=getattr(wp,precision);nr=len(monomials(2,rd));nt=len(monomials(2,p))
    da=monomials(2,rd);ua=monomials(2,p);fa=monomials(2,rd+p)
    product_pairs=tuple(tuple((a,b) for a,x in enumerate(da) for b,y in enumerate(ua)
                         if (x[0]+y[0],x[1]+y[1])==z) for z in fa)
    dpoly=wp.types.matrix(shape=(nr,4),dtype=real);upoly=wp.types.matrix(shape=(nt,2),dtype=real)
    mapping=wp.types.matrix(shape=(3,3),dtype=real)
    dbasis=basis_function(precision,rd,True);ubasis=basis_function(precision,p,False)
    @wp.func
    def add(total:real,residual:real,value:real):
        new=total+value
        if wp.abs(total)>=wp.abs(value):residual=residual+((total-new)+value)
        else:residual=residual+((value-new)+total)
        return new,residual
    @wp.kernel(module='unique',enable_backward=False)
    def prepare(D:wp.array4d(dtype=real),us:wp.array3d(dtype=real),out:wp.array3d(dtype=real),status:wp.array(dtype=int)):
        e=wp.tid();dc=dpoly();dr=dpoly();uc=upoly();ur=upoly()
        lam=mapping(real(1)/real(3),real(-1),real(-1),real(1)/real(3),real(1),real(0),real(1)/real(3),real(0),real(1))
        if status[0]==0:
            for node in range(wp.static(nr)):
                basis=dbasis(wp.static(node),lam)
                for a in range(wp.static(nr)):
                    for i in range(2):
                        for j in range(2):
                            value,error=add(dc[a,i*2+j],dr[a,i*2+j],basis[a]*D[e,node,i,j])
                            dc[a,i*2+j]=value;dr[a,i*2+j]=error
            for node in range(wp.static(nt)):
                basis_u=ubasis(wp.static(node),lam)
                for a in range(wp.static(nt)):
                    for i in range(2):
                        value,error=add(uc[a,i],ur[a,i],basis_u[a]*us[e,node,i])
                        uc[a,i]=value;ur[a,i]=error
        dc=dc+dr;uc=uc+ur
        for b in range(wp.static(len(fa))):
            for i in range(2):
                total=real(0);residual=real(0)
                if status[0]==0:
                    for pair in range(wp.static(len(product_pairs[b]))):
                        a=wp.static(product_pairs[b][pair][0]);c=wp.static(product_pairs[b][pair][1])
                        for j in range(2):total,residual=add(total,residual,dc[a,i*2+j]*uc[c,j])
                    out[e,b,i]=total+residual
                else:out[e,b,i]=real(wp.nan)
    return prepare


@lru_cache(None)
def translate_moments(precision,degree):
    from .triangle_func import functions
    api=functions(precision);real,vec=api.real,api.vec
    @wp.func
    def translate(moments:wp.array2d(dtype=real),slot:int,translation:vec):
        # Shared descending two-axis shift; only requested moments stay live.
        for axis in range(2):
            axis=wp.static(axis);order=int(wp.static(degree))
            while order>=0:
                b=order
                while b>=0:
                    a=order-b;target=order*(order+1)//2+b;n=a
                    if wp.static(axis==1):n=b
                    total=real(0);residual=real(0);k=int(0);choose=int(1)
                    while k<=n:
                        x=k;y=b
                        if wp.static(axis==1):x=a;y=k
                        source=(x+y)*(x+y+1)//2+y
                        value=real(choose)*moments[slot,source]*api.power(translation[wp.static(axis)],n-k)
                        new=total+value
                        if wp.abs(total)>=wp.abs(value):residual=residual+((total-new)+value)
                        else:residual=residual+((value-new)+total)
                        total=new;choose=choose*(n-k)//(k+1);k=k+1
                    moments[slot,target]=total+residual;b=b-1
                order=order-1
    return translate


@lru_cache(None)
def kernels(precision,rd,p,affine,shared=False,interval=True,kernel="w2",prepared=False,scalar_point=False):
    from .triangle_func import functions
    api=functions(precision);real,vec,Plan=api.real,api.vec,api.Plan
    interaction=api.interaction_row
    translate=translate_moments(precision,rd+2*p)
    resistance_basis=basis_function(precision,rd,True)
    test_basis=basis_function(precision,p,False)
    nr=len(monomials(2,rd));nt=len(monomials(2,p));nf=len(monomials(2,rd+p))
    degree=rd+2*p;nm=len(monomials(2,degree))
    from ._device_material_integration import kernels as integration_kernels
    integration=integration_kernels(precision,degree,kernel,scalar_point,interval,
                                    bernstein=kernel in ('cubic','w2','w4','w6'),point_cap=p==0 and rd>=2)
    integrate=integration.integrate
    mapping=wp.types.matrix(shape=(3,3),dtype=real)
    dpoly=wp.types.matrix(shape=(nr,4),dtype=real)
    vpoly=wp.types.matrix(shape=(nt,2),dtype=real)
    da=monomials(2,rd);ta=monomials(2,p);fa=monomials(2,rd+p)
    # Exact integer maps; no geometry/field values are assembled on the host.
    product_pairs=tuple(tuple((a,b) for a,x in enumerate(da) for b,y in enumerate(ta) if (x[0]+y[0],x[1]+y[1])==z) for z in fa)
    reaction_offset=9 if affine else 3
    query_columns=reaction_offset

    # At P3 this is 40 scalars/thread, private to its lane in a 128-thread
    # block: 20/40 KiB (FP32/FP64), with no global allocation or barriers.
    # Ordinary array accesses let the compiler hoist values back into registers;
    # explicit volatile accesses keep their measured lifetime in shared memory.
    scalar='float' if precision=='float32' else 'double'
    shared_source=f"""
#if defined(__CUDA_ARCH__)
    __shared__ {scalar} values[{nr*4}][128];
    wp::array_t<{scalar}> view(&values[offset][threadIdx.x], {nr}, 4);
    view.strides[0] = 4*128*sizeof({scalar});
    view.strides[1] = 128*sizeof({scalar});
    return view;
#else
    // Host compilation stub: wp.static(shared) removes all CPU callers.
    return wp::array_t<{scalar}>();
#endif
"""
    @wp.func_native(shared_source)
    def shared_values(offset:int) -> wp.array2d(dtype=real): ...

    @wp.func_native(f'return ((volatile {scalar}*)a.data)[(i*4+j)*128];')
    def shared_read(a:wp.array2d(dtype=real),i:int,j:int)->real: ...

    @wp.func_native(f'((volatile {scalar}*)a.data)[(i*4+j)*128] = value;')
    def shared_write(a:wp.array2d(dtype=real),i:int,j:int,value:real): ...

    # Recompute cheap reaction bases from these identical mapping bits. An
    # empty value asm prevents cross-stage CSE from keeping every skeleton
    # basis alive through the projection stage. It emits no arithmetic, memory
    # fence or device synchronization; the CPU path is the identity function.
    constraint='f' if precision=='float32' else 'd'
    renew_source=f"""
#if defined(__CUDA_ARCH__)
    asm volatile ("" : "+{constraint}"(value));
#endif
    return value;
"""
    @wp.func_native(renew_source)
    def renew(value:real)->real: ...

    @wp.func
    def add(total:real,residual:real,value:real):
        new=total+value
        if wp.abs(total)>=wp.abs(value):residual=residual+((total-new)+value)
        else:residual=residual+((value-new)+total)
        return new,residual

    @wp.kernel(module='unique',enable_backward=False)
    def action(queries:wp.array(dtype=vec),supports:wp.array(dtype=real),
               pq:wp.array(dtype=int),pe:wp.array(dtype=int),shifts:wp.array(dtype=vec),
               moments:wp.array2d(dtype=real),origins:wp.array(dtype=vec),vertices:wp.array3d(dtype=real),
               D:wp.array4d(dtype=real),us:wp.array3d(dtype=real),Du:wp.array3d(dtype=real),velocity:wp.array2d(dtype=real),L:wp.array3d(dtype=real),mass:wp.array(dtype=real),
               pairs:wp.array2d(dtype=real),live:wp.array(dtype=wp.int64),status:wp.array(dtype=int),first:int):
        slot=wp.tid()
        row=first+slot
        if row<pairs.shape[0]:
            if status[0]!=0 or wp.int64(row)>=live[0]:
                value=real(0.0)
                if status[0]!=0:value=real(wp.nan)
                for c in range(pairs.shape[1]):pairs[row,c]=value
            elif moments[slot,wp.static(nm)]!=real(5):
                e=pe[row];qi=pq[row];h=supports[qi]
                # All polynomial coordinates use z/h. The analytic primitive
                # already normalizes by h; selected-type scales here are zero.
                delta=(queries[qi]-shifts[row]-origins[e])/h
                ux=(vertices[e,1,0]-vertices[e,0,0])/h;uy=(vertices[e,1,1]-vertices[e,0,1])/h
                vx=(vertices[e,2,0]-vertices[e,0,0])/h;vy=(vertices[e,2,1]-vertices[e,0,1])/h
                scale=wp.max(wp.max(wp.abs(ux),wp.abs(uy)),wp.max(wp.abs(vx),wp.abs(vy)))
                ux=ux/scale;uy=uy/scale;vx=vx/scale;vy=vy/scale;det=ux*vy-uy*vx
                gx=(vy/det)/scale;gy=(-vx/det)/scale;kx=(-uy/det)/scale;ky=(ux/det)/scale
                ox=(origins[e][0]-vertices[e,0,0])/h;oy=(origins[e][1]-vertices[e,0,1])/h
                c1=gx*ox+gy*oy;c2=kx*ox+ky*oy
                lam=mapping(real(1.0)-c1-c2,-gx-kx,-gy-ky,c1,gx,gy,c2,kx,ky)
                bx0=real(1);by0=real(0);bx1=real(0);by1=real(1)
                reference=moments[slot,wp.static(nm)]==real(1)
                if wp.static(kernel in ('cubic','w2','w4','w6')):reference=moments[slot,wp.static(nm)]>=real(1)
                if reference:
                    # Centred reference coordinates: lambda1-1/3, lambda2-1/3.
                    # Material basis coefficients stay O(1) under rotation and
                    # anisotropy. Physical affine actions use the original edges.
                    px=(queries[qi][0]-shifts[row][0]-vertices[e,0,0])/h
                    py=(queries[qi][1]-shifts[row][1]-vertices[e,0,1])/h
                    delta=vec(gx*px+gy*py-real(1)/real(3),kx*px+ky*py-real(1)/real(3),real(0))
                    lam=mapping(real(1)/real(3),real(-1),real(-1),real(1)/real(3),real(1),real(0),real(1)/real(3),real(0),real(1))
                    bx0=ux*scale;by0=uy*scale;bx1=vx*scale;by1=vy*scale
                translation=delta
                if wp.static(kernel in ('cubic','w2','w4','w6')):
                    if moments[slot,wp.static(nm)]==real(3):
                        translation=vec(-real(1)/real(3),-real(1)/real(3),real(0))
                translate(moments,slot,translation)
                if wp.static(shared):
                    dc=shared_values(0)
                    for a in range(wp.static(nr)):
                        a=wp.static(a)
                        for c in range(4):shared_write(dc,a,c,real(0.0))
                else:dc=dpoly(real(0.0))
                dr=dpoly(real(0.0))
                for node in range(wp.static(nr)):
                    node=wp.static(node)
                    basis_values=resistance_basis(node,lam)
                    for a in range(wp.static(nr)):
                        a=wp.static(a)
                        for i in range(wp.static(2)):
                            for j in range(wp.static(2)):
                                if wp.static(shared):
                                    value,correction=add(shared_read(dc,a,i*2+j),dr[a,i*2+j],basis_values[a]*D[e,node,i,j])
                                    shared_write(dc,a,i*2+j,value)
                                else:
                                    value,correction=add(dc[a,i*2+j],dr[a,i*2+j],basis_values[a]*D[e,node,i,j])
                                    dc[a,i*2+j]=value
                                dr[a,i*2+j]=correction
                for a in range(wp.static(nr)):
                    a=wp.static(a)
                    for c in range(4):
                        if wp.static(shared):shared_write(dc,a,c,shared_read(dc,a,c)+dr[a,c])
                        else:dc[a,c]=dc[a,c]+dr[a,c]
                slip=vpoly(real(0.0));vr=vpoly(real(0.0))
                for node in range(wp.static(nt)):
                    node=wp.static(node)
                    test_values=test_basis(node,lam)
                    for a in range(wp.static(nt)):
                        a=wp.static(a)
                        for i in range(wp.static(2)):
                            value,correction=add(slip[a,i],vr[a,i],-test_values[a]*us[e,node,i])
                            slip[a,i]=value;vr[a,i]=correction
                slip=slip+vr
                for i in range(wp.static(2)):
                    slip[0,i]=slip[0,i]+velocity[qi,i]
                    if wp.static(affine):
                        slip[0,i]=slip[0,i]-h*(L[qi,i,0]*(bx0*delta[0]+bx1*delta[1])+L[qi,i,1]*(by0*delta[0]+by1*delta[1]))
                        slip[1,i]=slip[1,i]+h*(L[qi,i,0]*bx0+L[qi,i,1]*by0);slip[2,i]=slip[2,i]+h*(L[qi,i,0]*bx1+L[qi,i,1]*by1)
                # Gather one product monomial at a time, then consume it in
                # every test projection. Neither product nor product-residual
                # arrays remain live alongside the projection accumulators.
                t=vpoly(real(0.0));tr=vpoly(real(0.0))
                for b in range(wp.static(nf)):
                    b=wp.static(b)
                    for i in range(wp.static(2)):
                        total=real(0.0);residual=real(0.0)
                        if wp.static(prepared):total=-Du[e,b,i]
                        for pair in range(wp.static(len(product_pairs[b]))):
                            a=wp.static(product_pairs[b][pair][0]);c=wp.static(product_pairs[b][pair][1])
                            for j in range(wp.static(2)):
                                if wp.static(shared):d=shared_read(dc,a,i*2+j)
                                else:d=dc[a,i*2+j]
                                if wp.static(prepared):
                                    fluid=real(0)
                                    if wp.static(c==0):
                                        fluid=velocity[qi,j]
                                        if wp.static(affine):fluid=fluid-h*(L[qi,j,0]*(bx0*delta[0]+bx1*delta[1])+L[qi,j,1]*(by0*delta[0]+by1*delta[1]))
                                    elif wp.static(affine and c==1):fluid=h*(L[qi,j,0]*bx0+L[qi,j,1]*by0)
                                    elif wp.static(affine and c==2):fluid=h*(L[qi,j,0]*bx1+L[qi,j,1]*by1)
                                    if wp.static(c==0 or (affine and c in (1,2))):total,residual=add(total,residual,d*fluid)
                                else:total,residual=add(total,residual,d*slip[c,j])
                        product=total+residual
                        for a in range(wp.static(nt)):
                            a=wp.static(a)
                            value,correction=add(t[a,i],tr[a,i],product*moments[slot,wp.static(monomials(2,degree).index((ta[a][0]+fa[b][0],ta[a][1]+fa[b][1])))])
                            t[a,i]=value;tr[a,i]=correction
                t=t+tr
                energy=real(0.0);er=real(0.0)
                for a in range(wp.static(nt)):
                    a=wp.static(a)
                    for i in range(wp.static(2)):
                        energy,er=add(energy,er,slip[a,i]*t[a,i])
                pairs[row,2]=mass[qi]*(energy+er)
                for i in range(wp.static(2)):
                    pairs[row,i]=-mass[qi]*t[0,i]
                    if wp.static(affine):
                        for j in range(wp.static(2)):
                            v0=bx0;v1=bx1
                            if j==1:v0=by0;v1=by1
                            pairs[row,3+i*2+j]=-mass[qi]*h*(v0*(t[1,i]-delta[0]*t[0,i])+v1*(t[2,i]-delta[1]*t[0,i]))
                        rhs=-t[0,i]
                        for j in range(wp.static(2)):
                            A=real(0.0);ar=real(0.0)
                            for a in range(wp.static(nr)):
                                if wp.static(shared):d=shared_read(dc,a,i*2+j)
                                else:d=dc[a,i*2+j]
                                A,ar=add(A,ar,d*moments[slot,a])
                            rhs=rhs+(A+ar)*velocity[qi,j]
                        pairs[row,7+i]=rhs
                # These bases have a new, bounded lifetime after D/slip die.
                reaction_lam=mapping()
                for a in range(3):
                    for b in range(3):reaction_lam[a,b]=renew(lam[a,b])
                for node in range(wp.static(nt)):
                    node=wp.static(node)
                    test_values=test_basis(node,reaction_lam)
                    for i in range(wp.static(2)):
                        total=real(0.0);residual=real(0.0)
                        for a in range(wp.static(nt)):
                            a=wp.static(a)
                            total,residual=add(total,residual,test_values[a]*t[a,i])
                        pairs[row,wp.static(reaction_offset)+node*2+i]=mass[qi]*(total+residual)

    @wp.kernel(module='unique',enable_backward=False)
    def finite_pairs(pairs:wp.array2d(dtype=real),status:wp.array(dtype=int)):
        row=wp.tid()
        if status[0]==0:
            for c in range(pairs.shape[1]):
                if not wp.isfinite(pairs[row,c]):wp.atomic_max(status,0,6)

    @wp.kernel(module='unique',enable_backward=False)
    def query_reduce(pairs:wp.array2d(dtype=real),offsets:wp.array(dtype=int),force:wp.array2d(dtype=real),power:wp.array(dtype=real),
                     gradient:wp.array3d(dtype=real),rhs:wp.array2d(dtype=real),status:wp.array(dtype=int)):
        qi=wp.tid()
        for c in range(wp.static(query_columns)):
            total=real(0.0);residual=real(0.0)
            if status[0]==0:
                for row in range(offsets[qi],offsets[qi+1]):total,residual=add(total,residual,pairs[row,c])
                total=total+residual
            else:total=real(wp.nan)
            if c<2:force[qi,c]=total
            elif c==2:power[qi]=total
            elif wp.static(affine):
                if c<7:gradient[qi,(c-3)//2,(c-3)%2]=total
                else:rhs[qi,c-7]=total

    @wp.kernel(module='unique',enable_backward=False)
    def element_reduce(pairs:wp.array2d(dtype=real),reverse:wp.array(dtype=int),offsets:wp.array(dtype=int),out:wp.array3d(dtype=real),status:wp.array(dtype=int)):
        e,a,i=wp.tid();total=real(0.0);residual=real(0.0)
        if status[0]==0:
            for k in range(offsets[e],offsets[e+1]):total,residual=add(total,residual,pairs[reverse[k],wp.static(reaction_offset)+a*2+i])
            total=total+residual
        else:total=real(wp.nan)
        out[e,a,i]=total
    from ._device_material_bernstein import kernel as bernstein_kernel
    bernstein=bernstein_kernel(precision,rd,p,affine) if kernel in ('cubic','w2','w4','w6') else None
    return SimpleNamespace(workspace_columns=integration.workspace_columns,prepare_series=integration.prepare_series,bernstein_action=bernstein,integrate=integrate,finite_integrate=integration.finite_integrate,reference_integrate=integration.reference_integrate,exterior_integrate=integration.exterior_integrate,integration_block_dim=integration.block_dim,finite_block_dim=integration.finite_block_dim,reference_block_dim=integration.reference_block_dim,action=action,finite=finite_pairs,query=query_reduce,reaction=element_reduce,columns=reaction_offset+nt*2)


class DirectEvaluator:
    def __init__(self,material,kernel,precision,device,compact,search):
        from ._device_differential import compact_plan
        from .material_plan import AffineMaterialData
        self.material=material;self.affine=isinstance(material,AffineMaterialData)
        self.rd=material.provenance['resistance_degree'];self.p=material.provenance['velocity_degree']
        self.alphas=monomials(2,self.rd+2*self.p)
        self.local_constant=(self.rd==0 and self.p==0 and not self.affine
                             and kernel in ('cubic','w2','w4','w6'))
        if self.local_constant:
            self.evaluator=Evaluator(material.geometry,(),kernel=kernel,precision=precision,device=device,compact=compact,search=search)
            self.evaluator.support_power={'cubic':3,'w2':4,'w4':6,'w6':8}[kernel]
            self.evaluator.status_source=material.status
            self.coefficient_generation=material.generation
            self.coefficient_geometry_generation=material.geometry.generation
            self.static_bytes=self.evaluator.static_bytes+material.resistance_controls.capacity+material.controls.capacity
            return
        self.evaluator=Evaluator(material.geometry,[Request(a) for a in self.alphas],kernel=kernel,precision=precision,device=device,compact=compact,search=search)
        self.evaluator._require_staged()
        ev=self.evaluator;compact_plan(ev)
        # Dimensionless moments: physical units are applied at the consumers.
        self.evaluator.scales.zero_()
        self.coefficient_generation=material.generation
        self.coefficient_geometry_generation=material.geometry.generation
        ev.status_source=material.status
        # A constant skeleton subtracts from the particle velocity before any
        # tensor product. This preserves zero slip even when the caller also
        # enables prepared coefficient exports.
        self.prepared=material.precompute and self.p>0
        scalar_point=(kernel,self.rd,self.p,self.affine)==('w2',3,0,False) and not material.precompute
        self.api=kernels(precision,self.rd,self.p,self.affine,ev.device.is_cuda and self.p>=2,kernel=kernel,
                         prepared=self.prepared,scalar_point=scalar_point)
        self.cap_series=self.api.prepare_series(ev.device)
        if self.prepared:self.coefficients=material.prepare_forcing_device()
        self.static_bytes=ev.static_bytes+material.resistance_controls.capacity+material.controls.capacity+self.cap_series.capacity+(self.coefficients.capacity if self.prepared else 0)

    def prepare_device(self,queries,supports,*,pair_capacity):
        _,_,neighbors=self.evaluator._device_inputs(queries,supports,pair_capacity,build_reverse=True)
        if self.local_constant:
            from ._triangle_constant_action import ConstantIntegrationBatch
            return ConstantIntegrationBatch(self,neighbors).update_device(queries,supports)
        return DirectIntegrationBatch(self,neighbors).update_device(queries,supports)

    def prepare(self,*args,**kwargs):
        raise ValueError('host query preparation is removed; use prepare_device')


class DirectIntegrationBatch(Batch):
    def __init__(self,owner,neighbors):
        ev=owner.evaluator
        # The complete finite/reference producer uses only a compensated
        # moment accumulator. Generic primitive columns have no live consumer.
        if owner.api.workspace_columns is not None:ev.width=owner.api.workspace_columns
        # Two blocks per SM initially; measure scaling instead of allocating
        # a full-capacity workspace. CPU uses at most one cache-sized tile.
        workers=min(neighbors.pair_capacity,ev.device.sm_count*512 if ev.device.is_cuda else 1024)
        workers=min(workers,max(1,WORKSPACE_BYTES//((ev.width+len(owner.alphas)+1)*wp.types.type_size_in_bytes(ev.api.real))))
        super().__init__(ev,neighbors,columns=owner.api.columns,workspace_count=workers,value_columns=0,transpose_workspace=ev.device.is_cuda)
        self.owner=owner
        shape=(workers,len(owner.alphas)+1)
        self.moments_storage=wp.empty(shape[::-1] if ev.device.is_cuda else shape,dtype=ev.api.real,device=ev.device)
        self.moments=self.moments_storage.transpose() if ev.device.is_cuda else self.moments_storage
        self.moment_values=wp.array(ptr=self.moments.ptr,shape=(workers,len(owner.alphas)),strides=self.moments.strides,dtype=ev.api.real,device=ev.device)
        self.reverse=neighbors.reverse;self.reverse_offsets=neighbors.reverse_offsets

    @property
    def bytes(self):return super().bytes+self.moments_storage.capacity

    def launch(self):raise RuntimeError('direct material integration consumes physical inputs; call apply_device')


class DirectMaterialBatch(MaterialBatch):
    def __init__(self,material,batch):
        super().__init__(material,batch)
        ev=batch.evaluator;self.affine=batch.owner.affine
        self._no_gradient=wp.empty((0,2,2),dtype=ev.api.real,device=ev.device)
        self._no_rhs=wp.empty((0,2),dtype=ev.api.real,device=ev.device)
        if self.affine:
            self.gradient_load=wp.empty((batch.query_count,2,2),dtype=ev.api.real,device=ev.device)
            self.rhs=wp.empty((batch.query_count,2),dtype=ev.api.real,device=ev.device)
        self.configure_outputs()

    def apply_device(self,velocity,masses,velocity_gradient=None):
        b=self.batch;ev=b.evaluator;o=b.owner;m=self.material
        require_array(velocity,self.force.shape,ev.api.real,ev.device,'velocity')
        require_array(masses,(b.query_count,),ev.api.real,ev.device,'masses')
        if self.affine:require_array(velocity_gradient,self.gradient_load.shape,ev.api.real,ev.device,'velocity gradient')
        elif velocity_gradient is not None:raise ValueError('point material does not consume a velocity gradient')
        validate_aliases(self,(velocity,masses,velocity_gradient) if self.affine else (velocity,masses))
        b.refresh_status();wp.copy(self.action_status,b.status)
        if b.query_count:
            args=[velocity,masses]+([velocity_gradient] if self.affine else [])+[self.action_status]
            wp.launch(self.input_guards.affine if self.affine else self.input_guards.point,b.query_count,inputs=args,device=ev.device)
        if b.work.shape[0]:
            for first in range(0,b.count,b.work.shape[0]):
                wp.launch(o.api.integrate,b.work.shape[0],inputs=[b.q,b.h,ev.facets,ev.starts,b.pq,b.pe,b.shifts,ev.plan,ev.scales,
                    b.work,b.moments,b.moment_values,m.geometry.elements,b.neighbors.live_count,self.action_status,first],device=ev.device,block_dim=o.api.integration_block_dim)
                if o.api.finite_integrate is not None:
                    wp.launch(o.api.finite_integrate,b.work.shape[0],inputs=[b.q,b.h,ev.facets,ev.starts,b.pq,b.pe,b.shifts,m.geometry.elements,b.work,b.moments,b.neighbors.live_count,self.action_status,first],device=ev.device,block_dim=o.api.finite_block_dim)
                if o.api.reference_integrate is not None:
                    wp.launch(o.api.reference_integrate,b.work.shape[0],inputs=[b.q,b.h,ev.facets,ev.starts,b.pq,b.pe,b.shifts,m.geometry.elements,b.work,b.moments,b.neighbors.live_count,self.action_status,first,o.cap_series],device=ev.device,block_dim=o.api.reference_block_dim)
                if o.api.exterior_integrate is not None:
                    wp.launch(o.api.exterior_integrate,b.work.shape[0],inputs=[b.q,b.h,ev.facets,ev.starts,b.pq,b.pe,b.shifts,m.geometry.elements,b.work,b.moments,b.neighbors.live_count,self.action_status,first,o.cap_series],device=ev.device,block_dim=o.api.reference_block_dim)
                wp.launch(o.api.action,b.work.shape[0],inputs=[b.q,b.h,b.pq,b.pe,b.shifts,
                    b.moments,m.geometry.origins,m.geometry.elements,m.resistance_controls,m.controls,
                    m.forcing_coefficients if o.prepared else m.controls,velocity,velocity_gradient if self.affine else self._no_gradient,masses,b.pairs,b.neighbors.live_count,self.action_status,first],device=ev.device,block_dim=128)
                if o.api.bernstein_action is not None:
                    wp.launch(o.api.bernstein_action,b.work.shape[0],inputs=[b.q,b.h,b.pq,b.pe,b.shifts,
                        b.moments,m.geometry.origins,m.geometry.elements,m.resistance_controls,m.controls,
                        velocity,velocity_gradient if self.affine else self._no_gradient,masses,b.pairs,b.neighbors.live_count,self.action_status,first],device=ev.device,block_dim=128)
            wp.launch(o.api.finite,b.count,inputs=[b.pairs,self.action_status],device=ev.device)
        if b.query_count:
            wp.launch(o.api.query,b.query_count,inputs=[b.pairs,b.offsets,self.force,self.power,self.gradient_load if self.affine else self._no_gradient,
                self.rhs if self.affine else self._no_rhs,self.action_status],device=ev.device)
        if self.reaction.size:
            wp.launch(o.api.reaction,self.reaction.shape,inputs=[b.pairs,b.reverse,b.reverse_offsets,self.reaction,self.action_status],device=ev.device)
        self.energy_reduction.run(self.power,self.action_status);self.output_contract.run(self.action_status);self.record_action();self.action_launched=True
        return (self.force,self.gradient_load,self.reaction,self.power) if self.affine else (self.force,self.reaction,self.power)

    def apply(self,*args,**kwargs):
        raise ValueError('direct material action requires typed apply_device; diagnostics/readback are explicit')
