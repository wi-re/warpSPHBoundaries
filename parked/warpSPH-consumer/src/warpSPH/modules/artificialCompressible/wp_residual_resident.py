"""Analytic-wall (resident FluxBridge) part of wp_residual.py, parked 29 Nov 2026."""
from functools import lru_cache
from .wp_wall_policy import ContactGrid


@lru_cache(None)
def _resident_kernel(precision,free_slip,normalize,pressure_term=1,positive=None,unilateral=False,edge_relax=0,morris=False,moment=False,complement=False,positive_coupling=None,pressure_curvature=None,implicit_pressure=False,execution_target="cpu"):
    # A Warp Kernel carries its current mangled entry name. CPU and CUDA
    # compile with different block dimensions; sharing this object loses the
    # CPU symbol after a CUDA load. Own one otherwise-identical module per
    # execution target. The target is a compilation/cache key, not a mode.
    from ..analyticBoundary.fluxbridgeDevice import _kernels
    wall=_kernels(precision,normalize,morris=morris,free_slip=free_slip,positive=positive,unilateral=unilateral,edge_relax=bool(edge_relax),ac_moment_viscosity=moment,positive_coupling=positive_coupling)
    Terms=wall.Terms
    real=wall.real
    force=wall.ac_force_coupled
    packing=wall.lattice_factor
    geometric=wall.no_slip_wall
    discrete=wall.no_slip_complement_wall
    vec=wall.vec
    trace=None
    if edge_relax:
        from .wp_wall_policy import functions
        trace=functions(precision).edge_trace

    @wp.kernel(module="unique",enable_backward=False)
    def resident(query: Any, reference: Any, domain: domainData,
                 useAdjacency: wp.bool, adjacency: adjacencyData, grid: gridData,
                 correction: Any, properties: kernelState,
                 positions: wp.array2d(dtype=real), velocity: wp.array2d(dtype=real),
                 velocities: Any, pressures: Any, masks: Any, nu: Any, referenceDensity: real,
                 supports: wp.array(dtype=real), plan: Any, values: Terms, edges: wp.array3d(dtype=real), mass: real,
                 direction: vec, magnitude: real, k1: Any, k2: Any, diffusion: Any,
                 taper: Any, useTaper: bool, bodyForce: wp.array2d(dtype=real),pressureStep:real,
                 pressureBase: wp.array(dtype=real),
                 contactGrid: ContactGrid, rawSurface: Any, surfaceLambda: wp.array(dtype=real),
                 normals: wp.array(dtype=vec), distance: wp.array(dtype=real), calibration: real,
                 outRate: wp.array(dtype=real), outAcceleration: Any):
        i=wp.tid()
        # This consumer accepts C2/SuperSymmetric only. Freeze those exact
        # selector fields while retaining Core's selected-type gradient helper;
        # unrelated kernel power functions must not enter this primal module.
        fixed=kernelState()
        fixed.kernelFunction=wp.int32(wp.static(KernelFunctions.Wendland2.value))
        fixed.supportMode=wp.uint32(wp.static(SupportScheme.SuperSymmetric.value))
        fixed.calibrateNormalization=properties.calibrateNormalization
        fixed.normalizationCoefficient=properties.normalizationCoefficient
        d,p,v,a=_sums(i,0,1,query,reference,domain,useAdjacency,adjacency,grid,
            fixed,velocities,velocities,pressures,masks,
            wp.int32(wp.static(pressure_term)),nu[i]*referenceDensity,
            pressures,False,zero_like_warp(outAcceleration),wp.static(pressure_term==1),wp.static(morris),nu[i])
        relaxation=real(1)
        if wp.static(edge_relax!=0):
            if values.first_moment_gradient[i,0]!=real(0) or values.first_moment_gradient[i,3]!=real(0):
                relaxation=trace(i,positions,reference,domain,fixed,edges,contactGrid,rawSurface,surfaceLambda,wp.static(edge_relax))
        f,coupling=force(i,positions,velocity,pressures,query.densities,nu,supports,plan,values,edges,
                masks,wp.int32(wp.static(pressure_term)),relaxation,mass,referenceDensity,direction,magnitude)
        if wp.static(moment):
            wallVisc=vec(real(0))
            if wp.static(complement):
                wallVisc=discrete(i,positions,velocity,query.densities,query.masses,supports,v[0],v[1],values,normals,distance,
                    adjacency.neighborList,adjacency.neighborOffsets,adjacency.numNeighbors,mass,nu[i],calibration)
            else:
                wallVisc=geometric(i,velocity,query.densities,v[0],v[1],values,normals,distance,supports,mass,referenceDensity,nu[i],calibration)
            f+=wallVisc
        weight=real(1)
        if useTaper:weight=taper[i]
        wallDiv=real(2)*mass*packing(values)*(velocity[i,0]*values.gradient[i,0]+velocity[i,1]*values.gradient[i,1])
        if wp.static(unilateral):
            wallDiv=mass*packing(values)*(velocity[i,0]*coupling[0]+velocity[i,1]*coupling[1])
        rate=k1[i]*query.densities[i]*(wallDiv-d)+k2[i]*diffusion[i]*weight
        if wp.static(implicit_pressure):
            gradient=referenceDensity*magnitude*direction
            curvature=pressure_curvature(vec(positions[i,0],positions[i,1],real(0)),supports[i],edges,pressures[i],gradient)
            diagonal=k1[i]*query.densities[i]*mass*packing(values)*(velocity[i,0]*curvature[0]+velocity[i,1]*curvature[1])
            # Resolve the query-pressure Heaviside jump implicitly. At zero,
            # its graph is [0,1]; choosing H(0)=0 explicitly can leave no root
            # and make a separating wall row chatter across pressure zero.
            invalid=not wp.isfinite(diagonal)
            diagonal=wp.min(diagonal,real(0))
            denominator=real(1)-pressureStep*diagonal
            jump=k1[i]*query.densities[i]*mass*packing(values)*(velocity[i,0]*values.gradient[i,0]+velocity[i,1]*values.gradient[i,1])
            # At zero gravity the continued wall pressure is p_i too, so its
            # active gradient contributes the same Heaviside jump a second time.
            if wp.length_sq(gradient)==real(0):jump*=real(2)
            smooth=rate
            if pressures[i]>real(0):smooth-=jump
            base=pressureBase[i]
            smooth+=diagonal*(base-pressures[i])
            negative=denominator*base+pressureStep*smooth
            positive=negative+pressureStep*jump
            if jump<real(0):
                if negative<real(0):rate=smooth/denominator
                elif positive>real(0):rate=(smooth+jump)/denominator
                else:
                    # Verify a sticking candidate with the analytic susceptibility at ZERO,
                    # not an extrapolation from a possibly fully released stage.
                    # A rejected candidate gets one zero-anchored secant solve;
                    # there is no iterative root search or retained active set.
                    stageSmooth=smooth-diagonal*(base-pressures[i])
                    zeroSmooth=stageSmooth
                    if wp.length_sq(gradient)>real(0) and pressures[i]!=real(0):
                        atZero=positive_coupling(vec(positions[i,0],positions[i,1],real(0)),supports[i],edges,plan,real(0),gradient)
                        zeroSmooth=k1[i]*query.densities[i]*(mass*packing(values)*(velocity[i,0]*atZero[2]+velocity[i,1]*atZero[3])-d)+k2[i]*diffusion[i]*weight
                    zeroNegative=base+pressureStep*zeroSmooth
                    zeroPositive=zeroNegative+pressureStep*jump
                    if zeroNegative<real(0) or zeroPositive>real(0):
                        secant=real(0)
                        if pressures[i]!=real(0):secant=wp.min((stageSmooth-zeroSmooth)/pressures[i],real(0))
                        rate=(zeroSmooth+secant*base)/(real(1)-pressureStep*secant)
                        if zeroPositive>real(0):rate=(zeroSmooth+secant*base+jump)/(real(1)-pressureStep*secant)
                    else:rate=-base/pressureStep
            else:
                # An increasing jump permits two roots. Continue the current
                # phase when consistent; otherwise take the unique other root.
                if (pressures[i]>real(0) and positive>real(0)) or negative>=real(0):
                    rate=(smooth+jump)/denominator
                else:rate=smooth/denominator
            if invalid:rate=real(wp.nan)
        outRate[i]=rate
        total=-p/query.densities[i]+v
        total[0]+=f[0]+bodyForce[i,0]
        total[1]+=f[1]+bodyForce[i,1]
        outAcceleration[i]=total
    return resident


def residentSpatialResidual(view, config, scheme, adjacency, nu, k1, k2, diffusion, bodyForce, taper=None, *, pressure_step=0., pressure_base=None):
    """Complete canonical Eqs. 23/25; two physical outputs, no pair-sum arrays.

    Core's existing state extraction and neighbor ABI supply the same structs
    as launchOperator. Its allocating output launcher is unnecessary here:
    this primal consumer owns and reuses its requested physical results.
    """
    if isinstance(pressure_step,bool) or not isinstance(pressure_step,(int,float)):
        raise TypeError('pressure_step must be a static Python number')
    if not math.isfinite(pressure_step) or pressure_step<0:
        raise ValueError('pressure_step must be finite and nonnegative')
    from ..analyticBoundary.fluxbridgeDevice import resolveFluxBridgeWall,_stream
    from warpSPHCore.autograd.arg_extract import extractStateInfo
    from warpSPHCore.autograd.cache import getCachedWarpArray
    wall=resolveFluxBridgeWall(view,config,scheme,acsph_momentum=True)
    if pressure_step>0 and not wall.unilateral:
        raise ValueError('A pressure source step requires wall-only cavitation')
    from warpSPHCore.type_config import get_torch_precision
    if view.positions.dtype != get_torch_precision():
        raise TypeError('ACSPH fluid kernel requires the selected Core process precision')
    n=view.positions.shape[0]
    if pressure_base is not None and pressure_step==0:
        raise ValueError('pressure_base requires a positive pressure_step')
    if pressure_base is None:pressure_base=view.pressures
    wall._validate_ac_inputs(((pressure_base,(n,)),))
    wall._validate_ac_inputs(((view.velocities,(n,2)),(view.pressures,(n,)),
        (view.densities,(n,)),(view.masses,(n,)),(nu,(n,)),(k1,(n,)),(k2,(n,)),
        (diffusion,(n,)),(bodyForce,(n,2)))+(() if taper is None else ((taper,(n,)),)))
    properties=OperationProperties(kernel=config.kernel,supportMode=SupportScheme.SuperSymmetric,
        operationMode=OperationDirection.AllToAll)
    tensors,build,device,dim=extractStateInfo(view,properties,config.domain,None,None,
        adjacency,None,None,None,None)
    args=build([getCachedWarpArray(t,use_cache=True) if isinstance(t,torch.Tensor) else t.view() for t in tensors])
    g=scheme.gravityConfig
    kernel=_resident_kernel(wall.precision,wall.free_slip,bool(getattr(scheme,'fluxbridgeLatticeNormalization',False)),scheme.pressureForceTerm.value,wall.positive_gradient,wall.unilateral,wall.edge_relax,wall.morris,wall.moment_viscosity,wall.complement_moments,wall.positive_coupling,wall.pressure_curvature,pressure_step>0,"cuda" if wall.device.is_cuda else "cpu")
    from .wp_wall_policy import contact_grid
    grid=ContactGrid();raw=wall.pressure_mask(view);lam=view.pressures
    if wall.edge_relax:
        grid=contact_grid(wall)
        raw=getattr(view,'acWallRawEdge',None);lam=getattr(view,'acWallLambdas',None)
        if raw is None or lam is None:raise ValueError('Edge relaxation requires the actual raw surface flags and lambdas')
        if raw.shape!=(n,) or raw.dtype!=torch.bool or raw.device!=view.positions.device or not raw.is_contiguous():
            raise ValueError('Edge relaxation raw surface must be contiguous bool query rows on the same device')
        wall._validate_ac_inputs(((lam,(n,)),))
    normals,distance=None,None
    if wall.moment_viscosity:
        wall.contact_geometry(view)
        normals,distance=wall.normal,wall.distance
        if wall.complement_moments:
            from warpSPHCore import AdjacencyList
            if not isinstance(adjacency,AdjacencyList) or adjacency.numRows!=n or adjacency.numCols!=n:
                raise ValueError('Morris complement requires the existing square fluid CSR')
    with _stream(view):
        wp.launch(kernel,n,list(args)+[wp.from_torch(view.positions),wp.from_torch(view.velocities),
            castTorchToWarpAsBuiltins(view.velocities),wp.from_torch(view.pressures),wp.from_torch(wall.pressure_mask(view)),wp.from_torch(nu),
            wall.k.real(scheme.fluid.restDensity),wp.from_torch(view.supports),wall.plan,wall.terms,wall.edges,wall.k.real(wall.wm),
            wall.k.vec(g.direction[0],g.direction[1],0.),wall.k.real(g.magnitude if g.active else 0.),
            wp.from_torch(k1),wp.from_torch(k2),wp.from_torch(diffusion),
            wp.from_torch(diffusion if taper is None else taper),taper is not None,wp.from_torch(bodyForce),wall.k.real(pressure_step),wp.from_torch(pressure_base),grid,wp.from_torch(raw),wp.from_torch(lam),
            normals,distance,wall.k.real(wall.calibration),wall.outputs['pressure_rate'],castTorchToWarpAsBuiltins(wall.output_views['ac_momentum'])],device=wall.device)
        wall.evaluator.check_output_device(wall.outputs['pressure_rate'])
        wall.evaluator.check_output_device(wall.outputs['ac_momentum'])
    return wall.output_views['pressure_rate'],wall.output_views['ac_momentum']


def residentArguments(view,config,adjacency):
    """Core's existing typed particle/domain/CSR ABI, without output allocation."""
    from warpSPHCore.autograd.arg_extract import extractStateInfo
    from warpSPHCore.autograd.cache import getCachedWarpArray
    from warpSPHCore.type_config import get_torch_precision
    if view.positions.dtype != get_torch_precision():
        raise TypeError('ACSPH fluid kernel requires the selected Core process precision')
    properties=OperationProperties(kernel=config.kernel,supportMode=SupportScheme.SuperSymmetric,
        operationMode=OperationDirection.AllToAll)
    tensors,build,device,dim=extractStateInfo(view,properties,config.domain,None,None,
        adjacency,None,None,None,None)
    return list(build([getCachedWarpArray(t,use_cache=True) if isinstance(t,torch.Tensor) else t.view() for t in tensors]))
