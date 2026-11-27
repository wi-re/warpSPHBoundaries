"""Physical disc contact and common-world rigid arbitration."""
import numpy as np
import pytest
import warp as wp

from test_disc_frontend import inputs
from test_disc_gradient import AREA, MASS, OBLIQUE_LATTICE, RADIUS, SPACING, SUPPORT
from test_resident_search import DEVICES, TYPES, block
from warpSPHBoundaries.fluxbridge import DeviceSearch, Evaluator, Geometry
from warpSPHBoundaries.validation.particle_hash import ParticleHashFixture


def rigid_outputs(n,real,vec,device):
    d = wp.empty(n,dtype=real,device=device)
    normal,hit,wall = [wp.empty(n,dtype=vec,device=device) for _ in range(3)]
    feature,ids = [wp.empty(n,dtype=int,device=device) for _ in range(2)]
    overlap = wp.empty(n,dtype=bool,device=device)
    status = wp.empty(1,dtype=int,device=device)
    return (d,normal,feature),dict(world_point=hit,wall_velocity=wall,
                                   body_ids=ids,solid_support=overlap,status=status)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_disc_signed_contact_and_changed_geometry(device,precision,budget,monkeypatch):
    center = np.array([.125,-.0625],dtype=precision)
    x = (center+SPACING*np.array([OBLIQUE_LATTICE,[20,0],[10,4],[0,0],[16,0],[35,12]])).astype(precision)
    supports = np.full(len(x),SUPPORT,dtype=precision)
    g,s,_,c,r,q,h = inputs([center,center],[RADIUS,RADIUS],x,supports,precision,device)
    batch = Evaluator(g,(AREA,),precision=precision,device=device,search=s).prepare_device(q,h,pair_capacity=2*len(q))
    d,n = wp.empty_like(h),wp.empty_like(q)
    f = wp.empty(len(x),dtype=int,device=device)
    overlap = wp.empty(len(x),dtype=bool,device=device)

    def check(radius):
        batch.contact_device(d,n,f,solid_support=overlap)
        with monkeypatch.context() as patch:
            block(patch,g.device,True)
            batch.contact_device(d,n,f,solid_support=overlap)
        batch.check()
        delta = x.astype(float)-center.astype(float)
        length = np.linalg.norm(delta,axis=1)
        expected = np.zeros((len(x),3))
        expected[length>0,:2] = delta[length>0]/length[length>0,None]
        expected[length==0,0] = 1.
        physical_distance = length-radius
        np.testing.assert_allclose(d.numpy()/SUPPORT,physical_distance/SUPPORT,rtol=budget,atol=budget)
        np.testing.assert_allclose(n.numpy(),expected,rtol=budget,atol=budget)
        np.testing.assert_array_equal(f.numpy(),0)
        np.testing.assert_array_equal(overlap.numpy(),physical_distance<SUPPORT)
        assert not batch.pairs.capacity and not batch.work.capacity
        assert d.numpy()[-1] > SUPPORT

    check(RADIUS)
    # The far query has no integral adjacency, yet has a physical wall hit.
    assert batch.offsets.numpy()[-2] == batch.offsets.numpy()[-1]
    r.fill_(.1875)
    g.update_device(c,r)
    batch.contact_device(d,n,f,solid_support=overlap)
    assert np.isnan(d.numpy()).all()
    np.testing.assert_array_equal(f.numpy(),-1)
    s.rebuild_device()
    batch.update_device(q,h)
    check(.1875)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_moving_disc_hit_velocity_and_distinct_body_labels(device,precision,budget,monkeypatch):
    real = getattr(wp,precision)
    vec = wp.vec3 if precision=='float32' else wp.vec3d
    dev=wp.get_device(device)
    arr=lambda values,dtype=real: wp.array(values,dtype=dtype,device=dev)
    # Physical frame, with the obstacle offset from its rotation origin.
    center=np.array([.125,-.0625],dtype=precision)
    origin=np.array([1.,-.5],dtype=precision)
    rot=np.array([[.6,-.8],[.8,.6]],dtype=precision)
    local=center+SPACING*np.array([OBLIQUE_LATTICE,[17,0],[11,5],[35,12]])
    x=(origin+local@rot.T).astype(precision)
    h=np.full(len(x),SUPPORT,dtype=precision)
    grid=ParticleHashFixture(x,h,precision=precision,device=device)
    world=arr(x)
    supports=arr(h)
    status=wp.empty(1,dtype=int,device=device)
    circle=Geometry.discs(arr([center]),arr([RADIUS]))
    search=DeviceSearch(circle,particle_grid=grid,cell_width=grid.width,support_bound=grid.bound,
                        cell_capacity=1024,device=device,frame=(arr(origin),arr(rot)))
    q=wp.empty(len(x),dtype=vec,device=device)
    search.local_queries_device(world,out=q,status=status)
    b=Evaluator(circle,(MASS,),precision=precision,device=device,search=search
                ).prepare_device(q,supports,pair_capacity=len(x))
    results,args=rigid_outputs(len(x),real,vec,device)
    linear=arr([.375,-.1875])
    angular=arr([1.5])
    forced=dict(linear_velocity=linear,angular_velocity=angular,body_id=15,world_positions=world,**args)

    def check(label=15):
        d,normal,feature=[r.numpy() for r in results]
        query=q.numpy()[:,:2].astype(float)
        delta=query-center
        norm=np.linalg.norm(delta,axis=1)
        expected=norm-RADIUS
        e=delta/norm[:,None]
        lever=(center+RADIUS*e)@rot.astype(float).T
        u=linear.numpy()+float(angular.numpy()[0])*lever[:,::-1]*[-1.,1.]
        pad=lambda a: np.pad(a,((0,0),(0,1)))
        assert int(args['status'].numpy()[0])==0
        np.testing.assert_allclose(d/SUPPORT,expected/SUPPORT,rtol=budget,atol=budget)
        np.testing.assert_allclose(normal,pad(e@rot.T),rtol=budget,atol=budget)
        np.testing.assert_allclose(args['world_point'].numpy(),pad(origin+lever),rtol=budget,atol=budget)
        np.testing.assert_allclose(args['wall_velocity'].numpy(),pad(u),rtol=budget,atol=budget)
        np.testing.assert_array_equal(feature,0)
        np.testing.assert_array_equal(args['body_ids'].numpy(),label)
        np.testing.assert_array_equal(args['solid_support'].numpy(),expected<SUPPORT)

    b.launch()  # Framed discovery also serves the existing disc integrals.
    b.check()
    assert b.offsets.numpy()[-2] == b.offsets.numpy()[-1]
    b.rigid_contact_device(*results,**forced)
    check()
    with monkeypatch.context() as patch:
        block(patch,dev,True)
        b.rigid_contact_device(*results,**forced)
    check()
    b.rigid_contact_device(*results,**forced,additional_bodies=((b,3,linear,angular),))
    check(3)
    with pytest.raises(ValueError,match='overlap'):
        b.rigid_contact_device(*results,**{**forced,'world_point':results[1]})

    origin += [.125,.25]
    rot[:] = np.eye(2)
    search.update_frame_device(arr(origin),arr(rot))
    b.rigid_contact_device(*results,**forced)
    assert int(args['status'].numpy()[0])!=0
    assert np.isnan(args['world_point'].numpy()).all()
    np.testing.assert_array_equal(args['body_ids'].numpy(),-1)
    x=(origin+local@rot.T).astype(precision)
    grid.update(x,h)
    world.assign(x)
    search.local_queries_device(world,out=q,status=status)
    b.update_device(q,supports)
    angular.fill_(-.75)
    b.rigid_contact_device(*results,**forced)
    b.check()
    check()


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_overlapping_discs_choose_closest_authored_surface(device,precision,budget):
    g,s,_,_,_,q,h=inputs([[0,0],[.375,0]],[.25,.125],[[.3125,0],[.30,0],[.45,0]],
                         [.0625]*3,precision,device)
    b=Evaluator(g,(AREA,),precision=precision,device=device,search=s).prepare_device(q,h,pair_capacity=6)
    d,n,owner=wp.empty_like(h),wp.empty_like(q),wp.empty(3,dtype=int,device=device)
    flag=wp.empty(3,dtype=bool,device=device)
    b.contact_device(d,n,owner,solid_support=flag)
    b.check()
    # The tied +.0625/- .0625 surface picks row zero and its own sign.
    np.testing.assert_array_equal(owner.numpy(),[0,0,1])
    np.testing.assert_array_equal(flag.numpy(),[False,True,True])
    assert d.numpy()[0] == .0625 and d.numpy()[2] < 0.

    g,s,_,_,_,q,h=inputs([[0,0]],[.3125],[[.1875,.25]],[.0625],precision,device)
    on=Evaluator(g,(AREA,),precision=precision,device=device,search=s).prepare_device(q,h,pair_capacity=1)
    distance,normal,feature=wp.empty_like(h),wp.empty_like(q),wp.empty(1,dtype=int,device=device)
    on.contact_device(distance,normal,feature)
    on.check()
    assert distance.numpy()[0]==0.

    g,s,_,_,_,q,h=inputs([[0,0],[.3125,0]],[.25,.125],
                         [[.203125,0],[.28125,0],[.21875,0]],[.015625]*3,precision,device)
    lens=Evaluator(g,(AREA,),precision=precision,device=device,search=s).prepare_device(q,h,pair_capacity=6)
    lens.contact_device(d,n,owner,solid_support=flag)
    lens.check()
    # The first site lies in both discs. Its selected arc at x=.1875 is
    # inside the other disc. The second site is inside disc 1 but chooses
    # the nearer authored arc of disc 0 and gets its positive sign/flag.
    np.testing.assert_array_equal(d.numpy(),[-.015625,.03125,-.03125])
    np.testing.assert_array_equal(owner.numpy(),[1,0,0])
    np.testing.assert_array_equal(flag.numpy(),[True,False,True])



@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_disc_and_polygon_share_rigid_selection(device,precision,budget):
    real = getattr(wp,precision)
    vec = wp.vec3 if precision=='float32' else wp.vec3d
    arr=lambda values: wp.array(values,dtype=real,device=device)
    x=np.array([[-1.75,0.],[0.,0.],[1.25,0.]])
    h=np.array([.375]*len(x))
    grid=ParticleHashFixture(x,h,precision=precision,device=device)
    world,supports=arr(x),arr(h)
    status=wp.empty(1,dtype=int,device=device)
    vertices=np.array([[-.5,-.5],[.5,-.5],[.5,.5],[-.5,.5]])
    polygon=Geometry.polygon(arr(np.stack((vertices,np.roll(vertices,-1,axis=0)),axis=1)))
    circle=Geometry.discs(arr([[0.,0.]]),arr([.5]))

    def body(g,origin,label):
        search=DeviceSearch(g,particle_grid=grid,cell_width=grid.width,support_bound=grid.bound,
                            cell_capacity=1024,device=device,frame=(arr(origin),arr(np.eye(2))))
        q=wp.empty(len(x),dtype=vec,device=device)
        search.local_queries_device(world,out=q,status=status)
        batch=Evaluator(g,(AREA,),precision=precision,device=device,search=search
                        ).prepare_device(q,supports,pair_capacity=len(x)*g.element_count)
        return batch,label,arr([0.,0.]),arr([2.])

    left=body(polygon,[-1.,0.],15)
    right=body(circle,[1.,0.],3)
    out,kwargs=rigid_outputs(len(x),real,vec,device)
    for first,other in ((left,right),(right,left)):
        b,label,velocity,omega=first
        b.rigid_contact_device(*out,**kwargs,linear_velocity=velocity,angular_velocity=omega,
                               body_id=label,additional_bodies=(other,),world_positions=world)
        assert kwargs['status'].numpy()[0]==0
        np.testing.assert_allclose(out[0].numpy(),[.25,.5,-.25],atol=budget,rtol=budget)
        np.testing.assert_allclose(kwargs['world_point'].numpy(),[[-1.5,0.,0.],[.5,0.,0.],[1.5,0.,0.]],
                                   atol=budget,rtol=budget)
        np.testing.assert_array_equal(kwargs['body_ids'].numpy(),[15,3,3])
        np.testing.assert_array_equal(out[2].numpy(),[3,0,0])
        np.testing.assert_array_equal(kwargs['solid_support'].numpy(),[True,False,True])
