@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,tol',[('float64',1e-10),('float32',1e-5)])
def test_ordinary_solid_disks_and_periodic_fibres(device,precision,tol):
    from warpSPHBoundaries.fluxbridge.disks import DiskArrayEvaluator
    centres=[[0.,0.],[.8,0.]];radii=[.2,.15]
    options=dict(precision=precision,device=device,nodes=24)
    device_array=DiskArrayEvaluator(centres,radii,search='device',**options)
    host_array=DiskArrayEvaluator(centres,radii,**options)
    q=np.array([[.25,.1],[.75,.2],[2.25,-1.9],[10,10]])
    np.testing.assert_allclose(device_array.evaluate(q,.3),host_array.evaluate(q,.3,exhaustive=True),atol=tol,rtol=tol)
    q=q[:3]
    value=device_array.evaluate(q,.3,periods=(2,2))
    np.testing.assert_allclose(value,host_array.evaluate(q,.3,periods=(2,2),exhaustive=True),atol=tol,rtol=tol)
    np.testing.assert_allclose(value[0],value[2],atol=tol,rtol=tol)
    assert device_array.device_search.last_metrics['host_csr_readback']
