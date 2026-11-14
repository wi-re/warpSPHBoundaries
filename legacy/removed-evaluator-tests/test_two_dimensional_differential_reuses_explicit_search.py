@pytest.mark.parametrize('device',DEVICES)
def test_two_dimensional_differential_reuses_explicit_search(device,monkeypatch):
    from warpSPHBoundaries.fluxbridge.backends.warp import differential
    from warpSPHBoundaries.fluxbridge import fields
    g=Geometry([[[0,0],[2,0],[0,2]],[[4,0],[6,0],[4,2]]],2)
    field=PolynomialField.constant(g,[[1.,2.],[3.,4.]])
    q=np.array([[.2,.2],[4.2,.2]])
    options=dict(device=device,method='conditioned_boundary',precision='float32')
    reference=differential(field,q,1,hessian=True,**options)
    def forbidden(*args,**kwargs):raise AssertionError('device differential dispatched host adjacency')
    monkeypatch.setattr(fields,'adjacency',forbidden)
    from warpSPHBoundaries.fluxbridge import evaluate
    monkeypatch.setattr(evaluate,'adjacency',forbidden)
    actual=differential(field,q,1,search='device',hessian=True,**options)
    for k in reference:np.testing.assert_array_equal(actual[k],reference[k])
