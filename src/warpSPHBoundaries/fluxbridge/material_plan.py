"""Pure resistance/affine material data and unchanged work-result contract."""
from dataclasses import dataclass
import numpy as np
from .field_plan import PolynomialField

def _pack(fields):
    geometry=fields[0].geometry
    sizes=[int(np.prod(f.shape)) for f in fields]
    offsets=np.r_[0,np.cumsum(sizes)]
    out=[]
    for e in range(len(geometry.elements)):
        p={}
        for i,field in enumerate(fields):
            for a,c in field.coefficients[e].items():
                if a not in p:
                    p[a]=np.zeros(offsets[-1])
                p[a][offsets[i]:offsets[i+1]]=np.ravel(c)
        out.append(p)
    return PolynomialField(geometry,out),offsets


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
    def __init__(self,geometry,resistance_controls,skeleton_controls,*,resistance_degree=0,velocity_degree=1):
        if geometry.measure!="volume":
            raise ValueError("bulk resistance requires volume elements; surface laws have different units")
        controls=check_psd(resistance_controls)
        d=geometry.dimension
        if controls.shape[-2:]!=(d,d):
            raise ValueError("resistance dimension mismatch")
        self.geometry=geometry
        self.resistance=PolynomialField.from_controls(geometry,controls,resistance_degree,"bernstein")
        self.skeleton=PolynomialField.from_controls(geometry,skeleton_controls,velocity_degree,"lagrange")
        if self.skeleton.shape!=(d,):
            raise ValueError("skeleton velocity must have one component per dimension")
        self.controls=np.array(skeleton_controls,dtype=np.float64,copy=True)
        self.test=PolynomialField.basis(geometry,velocity_degree,"lagrange")
        self.provenance=dict(contract=1,model="a=-D(u-us)",resistance_basis="Bernstein",resistance_degree=resistance_degree,
                             velocity_degree=velocity_degree,geometry=geometry.revision,porosity="not integrated",permeability="not inverted")
        D=self.resistance
        Du=D.product(self.skeleton,np.matmul)
        ND=self.test.product(D,lambda n,A:n[:,None,None]*A)
        NDu=self.test.product(Du,lambda n,b:n[:,None]*b)
        energy=self.skeleton.product(Du,np.dot)
        self.field,self.offsets=_pack([D,Du,ND,NDu,energy])


class AffineMaterialData(MaterialData):
    def __init__(self,geometry,resistance_controls,skeleton_controls,*,resistance_degree=0,velocity_degree=1):
        if velocity_degree not in (1,2,3):
            raise ValueError('affine work requires P1–P3 skeleton/test bases reproducing position')
        super().__init__(geometry,resistance_controls,skeleton_controls,resistance_degree=resistance_degree,velocity_degree=velocity_degree)
        d=geometry.dimension
        position=PolynomialField(geometry,[{tuple(int(k==j) for k in range(d)):np.eye(d)[j] for j in range(d)} for _ in geometry.elements])
        D=self.resistance
        Du=D.product(self.skeleton,np.matmul)
        ZD=D.product(position,lambda A,z:A[:,:,None]*z)
        ZZD=ZD.product(position,lambda A,z:A[:,:,:,None]*z)
        ZDu=Du.product(position,lambda b,z:b[:,None]*z)
        NZD=self.test.product(ZD,lambda n,A:n[:,None,None,None]*A)
        self.field,self.affine_offsets=_pack([self.field,ZD,ZZD,ZDu,NZD])
        self.provenance.update(fluid_reconstruction='supplied affine gradient',gradient_transpose='caller supplied; required')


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



def pullback_gradient(result,transpose_action):
    """Chain rule f=base_force+G^T gradient_load for a supplied linear G.

    The supplied G must be the one used to obtain velocity_gradient. Particle
    masses are already included in the generalized loads; do not weight twice.
    """
    if result.gradient_load is None:
        raise ValueError('an affine result with a gradient load is required')
    transferred=np.asarray(transpose_action(result.gradient_load))
    if transferred.shape!=result.fluid_force.shape or not np.isfinite(transferred).all():
        raise ValueError('gradient transpose must return finite particle force arrays')
    return result.fluid_force+transferred
