"""Independent typed triangle conditioning checks, never runtime fallbacks.

Compare expanded and control-only actions on the existing small/thin/rotated
fixtures. Failures remain failures; no expected-failure acceptance or changed
conditioning limit. Geometry and query construction below are test fixtures.
"""
import argparse,json,sys
from pathlib import Path
import numpy as np
import warp as wp
from warpSPHBoundaries.fluxbridge import Geometry,DeviceSearch,ResistanceMaterial,AffineResistanceMaterial
from warpSPHBoundaries.validation.particle_hash import ParticleHashFixture
from fluxbridge_primal import ROOT,provenance
sys.path.insert(0,str(ROOT/'tests/fluxbridge'))
from test_triangle_primals import material_oracle


def main(args):
    rng=np.random.default_rng(22);a=rng.normal(size=(1,10,2,2))
    D=a@a.swapaxes(-1,-2)+np.eye(2)*.2
    controls=rng.normal(size=(1,10,2));u=rng.normal(size=(1,2));L=rng.normal(size=(1,2,2))
    shapes=[('small',np.array([[0.,0.],[.03,0.],[0.,.03]])),
            ('thin',np.array([[0.,0.],[1.,0.],[.2,.03]])),
            ('rotated',np.array([[0.,0.],[2.,0.],[0.,2.]])@np.array([[.8,-.6],[.6,.8]]))]
    rows=[];source=provenance()
    for precision,budget in [('float32',1e-5),('float64',1e-10)]:
        real=getattr(wp,precision);vec=wp.vec3 if real==wp.float32 else wp.vec3d
        dc=D.astype(precision);us=controls.astype(precision);velocity=u.astype(precision)
        dw=wp.array(dc,dtype=real,device=args.device);sw=wp.array(us,dtype=real,device=args.device)
        uw=wp.array(velocity,dtype=real,device=args.device);mw=wp.full(1,.7,dtype=real,device=args.device)
        for family in args.families:
            affine=family=='affine';gradient=(L if affine else L*0).astype(precision)
            lw=wp.array(gradient,dtype=real,device=args.device)
            for label,vertices in shapes:
                selected=vertices.astype(precision);query=selected.mean(0,dtype=np.dtype(precision))
                g=Geometry(wp.array(selected[None],dtype=real,device=args.device),2)
                grid=ParticleHashFixture([query],[1.],precision=precision,device=args.device)
                search=DeviceSearch(g,particle_grid=grid,cell_width=grid.width,support_bound=grid.bound,cell_capacity=128,device=args.device)
                q=wp.array([[query[0],query[1],0]],dtype=vec,device=args.device);h=wp.ones(1,dtype=real,device=args.device)
                mass=float(np.asarray(.7,dtype=precision))
                ref=material_oracle(selected,dc[0],us[0],query,velocity[0],gradient[0],mass,'w2',1024)
                low=material_oracle(selected,dc[0],us[0],query,velocity[0],gradient[0],mass,'w2',720)
                uncertainty=max(float(np.max(abs(a-z)/(1+abs(z)))) for a,z in zip(low,ref))
                for name in args.variants:
                    cls=AffineResistanceMaterial if affine else ResistanceMaterial
                    model=cls(g,dw,sw,resistance_degree=3,velocity_degree=3,precompute=name=='expanded')
                    b=model.compile(precision=precision,device=args.device,search=search).prepare_device(q,h,pair_capacity=1)
                    b.apply_device(uw,mw,lw) if affine else b.apply_device(uw,mw)
                    b.check()
                    values=[b.force.numpy()[0],b.gradient_load.numpy()[0] if affine else ref[1],b.reaction.numpy()[0],b.power.numpy()[0]]
                    errors={key:float(np.max(abs(a-z)/(1+abs(z)))) for key,a,z in zip(('force','gradient_load','reaction','power'),values,ref)}
                    row=dict(precision=precision,family=family,case=label,variant=name,errors=errors,budget=budget,
                        oracle_refinement=uncertainty,passed=max(errors.values())<=budget and uncertainty<=1e-11)
                    rows.append(row);print(row,flush=True)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(dict(source=source,device=args.device,rows=rows),indent=2)+'\n')
    if any(not r['passed'] for r in rows):raise SystemExit('Conditioning cells FAILED; no tolerance or expected-failure exception')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--device',required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--families',nargs='+',choices=['point','affine'],default=['point','affine'])
    p.add_argument('--variants',nargs='+',choices=['expanded','direct'],default=['expanded','direct'])
    main(p.parse_args())
