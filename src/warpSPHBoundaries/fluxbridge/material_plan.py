"""Pure resistance/affine material data and unchanged work-result contract."""
from dataclasses import dataclass
import numpy as np
from .field_plan import PolynomialField

def _pack(fields):
    from ._device_fields import Pack
    plan=Pack(fields)
    return plan.out,plan.offsets


def check_psd(matrices):
    matrices=np.asarray(matrices,dtype=np.float64)
    if matrices.ndim<2 or matrices.shape[-1]!=matrices.shape[-2] or matrices.shape[-1] not in (2,3) or not np.isfinite(matrices).all():
        raise ValueError("finite 2x2 or 3x3 resistance tensors required")
    if not np.allclose(matrices,matrices.swapaxes(-1,-2),atol=1e-12,rtol=1e-12):
        raise ValueError("resistance must be symmetric")
    if np.any(np.linalg.eigvalsh(matrices)<0):
        raise ValueError("resistance must be positive semidefinite")
    return matrices


class MaterialData:
    def __init__(self,geometry,resistance_controls,skeleton_controls,*,resistance_degree=0,velocity_degree=1,precompute=False):
        from .geometry import require_geometry
        require_geometry(geometry)
        discs=getattr(geometry,'is_discs',False)
        if discs and (resistance_degree!=0 or velocity_degree not in (0,1,2,3) or precompute):
            raise NotImplementedError('disc point materials use constant resistance and skeleton controls through degree three')
        if type(precompute) is not bool:raise ValueError('precompute must be boolean metadata')
        if getattr(geometry,'boundary_edges',False) and (resistance_degree!=0 or velocity_degree!=0 or precompute):
            raise NotImplementedError('polygon point materials require one constant resistance and skeleton velocity')
        self.precompute=precompute
        from ._device_material_direct import initialize_controls
        initialize_controls(self,geometry,resistance_controls,skeleton_controls,resistance_degree,velocity_degree)
        if discs:self.provenance['velocity_basis']='physical monomials about each disc centre'
        self._field_export=None
        if precompute and velocity_degree>0:self.provenance['material_execution']='prepared centred-reference D*us; shared query/exterior contractions'

    def prepare_fields_device(self):
        """Explicitly allocate the full polynomial product export.

        Physical material actions do not require this export. Its field layout
        can be large (55*175 scalars/element for affine P3); request it only for
        a consumer that needs all of those separate polynomial quantities.
        No attribute access, compilation or action calls this operation.
        """
        if not self.precompute:raise ValueError('polynomial product export requires precompute=True')
        if self._field_export is None:
            export=object.__new__(type(self));export.precompute=True
            export._initialize_device(self.geometry,self.resistance_controls,self.controls,
                self.provenance['resistance_degree'],self.provenance['velocity_degree'])
            self._field_export=export
            for name in ('field','resistance','skeleton','offsets','affine_offsets','_update_fields'):
                if name in export.__dict__:setattr(self,name,export.__dict__[name])
        return self.field

    def prepare_forcing_device(self):
        """Own only centred-reference D*us coefficients at their actual product degree."""
        if getattr(self.geometry,'is_discs',False):
            raise NotImplementedError('disc material forcing uses original physical controls')
        import warp as wp
        if 'forcing_coefficients' not in self.__dict__:
            from ._device_fields import lattice
            degree=self.provenance['resistance_degree']+self.provenance['velocity_degree']
            self.forcing_coefficients=wp.empty((self.controls.shape[0],len(lattice(degree)),2),
                dtype=self.geometry.elements.dtype,device=self.geometry.device)
        self._refresh_forcing()
        return self.forcing_coefficients

    def _refresh_forcing(self):
        import warp as wp
        from ._device_material_direct import prepare_forcing
        from ._device_geometry import coefficient_guard
        g=self.geometry;rd=self.provenance['resistance_degree'];p=self.provenance['velocity_degree']
        count=self.controls.shape[0]
        if count:
            wp.launch(prepare_forcing(g.precision,rd,p),count,
                inputs=[self.resistance_controls,self.controls,self.forcing_coefficients,self.status],device=g.device)
            wp.launch(coefficient_guard(g.precision),self.forcing_coefficients.shape,
                inputs=[self.forcing_coefficients,self.status],device=g.device)

    def _initialize_device(self,geometry,resistance_controls,skeleton_controls,rd,vd):
        from ._device_fields import basis_schedule,lattice,Controls
        from .device_buffers import require_array
        basis_schedule(rd,'bernstein');basis_schedule(vd,'lagrange')
        d=geometry.dimension
        if geometry.measure!='volume':raise ValueError('bulk resistance requires volume elements')
        for value,degree,tail,name in ((resistance_controls,rd,(d,d),'resistance controls'),(skeleton_controls,vd,(d,),'skeleton controls')):
            require_array(value,(geometry.element_count,len(lattice(degree)))+tail,geometry.elements.dtype,geometry.device,name)
        self.geometry=geometry
        self.resistance=Controls(geometry,resistance_controls,rd,'bernstein',reference=True).out
        self.skeleton=Controls(geometry,skeleton_controls,vd,'lagrange',reference=True).out
        self.resistance._device_plan.psd=True;self.resistance._device_plan.run()
        self.resistance_controls=self.resistance._device_plan.controls
        self.controls=self.skeleton._device_plan.controls
        self.test=self.skeleton._device_plan.basis
        self.provenance=dict(contract=1,model='a=-D(u-us)',resistance_basis='Bernstein',resistance_degree=rd,
                             velocity_degree=vd,geometry=geometry.revision,porosity='not integrated',permeability='not inverted',
                             polynomial_coordinates='homogeneous barycentric products; final Bernstein pack')
        D=self.resistance;Du=D.product(self.skeleton,'matmul');self._Du=Du
        ND=self.test.product(D,'outer');NDu=self.test.product(Du,'outer');energy=self.skeleton.product(Du,'dot')
        self._update_fields=[D,self.skeleton,Du,ND,NDu,energy]
        self._pack_fields([D,Du,ND,NDu,energy])

    def _pack_fields(self,fields):
        self.field,self.offsets=_pack(fields)
        self._update_fields.append(self.field)

    def update_device(self,resistance_controls,skeleton_controls):
        """Same-layout material update, including PSD checks and all products.

        Errors remain device status; check an action explicitly to read status.
        Compiled evaluators own independent material snapshots.
        """
        from ._device_material_direct import update_controls
        update_controls(self,resistance_controls,skeleton_controls)
        if 'forcing_coefficients' in self.__dict__:self._refresh_forcing()
        if self._field_export is not None:
            export=self._field_export
            import warp as wp
            dplan=export.resistance._device_plan;uplan=export.skeleton._device_plan
            wp.copy(dplan.controls,resistance_controls);wp.copy(uplan.controls,skeleton_controls)
            for f in export._update_fields:f._device_plan.run()
        return self


class AffineMaterialData(MaterialData):
    def __init__(self,geometry,resistance_controls,skeleton_controls,*,resistance_degree=0,velocity_degree=1,precompute=False):
        if velocity_degree not in (1,2,3):
            raise ValueError('affine work requires P1–P3 skeleton/test bases reproducing position')
        super().__init__(geometry,resistance_controls,skeleton_controls,resistance_degree=resistance_degree,velocity_degree=velocity_degree,precompute=precompute)
        self.provenance.update(fluid_reconstruction='supplied affine gradient',gradient_transpose='caller supplied; required')

    def _pack_fields(self,fields):
        from ._device_fields import position
        z=position(self.geometry,reference=True);D=self.resistance;Du=self._Du
        self._update_fields.append(z)
        ZD=D.product(z,'outer');ZZD=ZD.product(z,'outer');ZDu=Du.product(z,'outer');NZD=self.test.product(ZD,'outer')
        # Pack each live product directly into the final affine layout. A second
        # full point pack has no consumer after this copy and must not be kept.
        self.field,offsets=_pack([*fields,ZD,ZZD,ZDu,NZD])
        self.offsets=offsets[:6]
        self.affine_offsets=(0,)+offsets[5:]
        self._update_fields.extend([ZD,ZZD,ZDu,NZD,self.field])



@dataclass
class DragResult:
    fluid_force: np.ndarray
    reaction: np.ndarray
    dissipation: float
    resistance: np.ndarray
    skeleton_product: np.ndarray
    gradient_load: np.ndarray | None = None
    affine_forcing: np.ndarray | None = None
    execution: dict | None = None

    def torque_defect(self,particle_positions,skeleton_nodes):
        """Torque bookkeeping for bases reproducing position (P1–P3).

        Integral drag is noncentral. A zero force balance does not imply a zero
        torque balance. Affine results include the gradient work's couple;
        pulling back that load through the supplied gradient transpose transfers
        it to particle forces. No corrective couple is invented.
        """
        q=np.asarray(particle_positions)
        nodes=np.asarray(skeleton_nodes)
        d=self.fluid_force.shape[-1]
        if q.shape!=self.fluid_force.shape or nodes.shape!=self.reaction.shape:
            raise ValueError("positions must match particle forces and nodal reactions")
        def cross(x,f):
            return x[...,0]*f[...,1]-x[...,1]*f[...,0] if d==2 else np.cross(x,f)
        total=np.sum(cross(q,self.fluid_force),axis=0)+np.sum(cross(nodes,self.reaction),axis=(0,1))
        if self.gradient_load is not None:
            M=self.gradient_load
            couple=(M[:,1,0]-M[:,0,1] if d==2 else
                    np.stack([M[:,2,1]-M[:,1,2],M[:,0,2]-M[:,2,0],M[:,1,0]-M[:,0,1]],axis=-1))
            total=total+np.sum(couple,axis=0)
        return total



def pullback_gradient(result,transpose_action,*,out=None,status=None):
    """Assemble base_force+G^T gradient_load from the same supplied device G."""
    if getattr(getattr(result,'material',None),'geometry',None) is None or not result.material.geometry.device_resident:
        raise ValueError('pullback_gradient requires a typed device affine material batch and caller-owned out/status')
    from ._device_pullback import pullback_into
    return pullback_into(result,transpose_action,out,status)
