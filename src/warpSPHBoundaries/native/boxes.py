"""Exact rotated rectangle adapter around native integration providers."""
from ..fluxbridge.box_plan import box_geometry
from ..fluxbridge.contract import baseline
from .general import Evaluator
class BoxEvaluator:
    def __init__(self,centres,half_extents,requests=None,*,angles=0.,kernel='w2',precision='float64',device='cpu',compact=True,method='analytic',nodes=16):
        self.evaluator=Evaluator(box_geometry(centres,half_extents,angles),baseline(2) if requests is None else requests,kernel=kernel,precision=precision,device=device,compact=compact,method=method,nodes=nodes)
    def __getattr__(self,name):return getattr(self.evaluator,name)
