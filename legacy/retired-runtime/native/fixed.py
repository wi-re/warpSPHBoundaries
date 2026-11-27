"""Native fixed-slot surface topology, preserving cell order and winding rules."""
import torch
from ._build import build

class FixedIndex:
    def __init__(self, arrays, scalars, K, background):
        self.arrays=tuple(arrays[k] for k in ('verts','edges','cstart','citems','cind','cempty','bstart','bitems'))
        self.dimensions=[scalars[k] for k in ('nx','ny')]+[K,scalars['nb']]
        self.scalars=[scalars[k] for k in ('clo0','clo1','cell')]+[float(background),scalars['y0'],scalars['dy']]
        self.ready=None
        if self.arrays[0].is_cuda:
            self.ready=torch.cuda.Event(external=True)
            self.ready.record(torch.cuda.current_stream(self.arrays[0].device))
        build('fixed')

    def evaluate(self, positions, supports, valid, slots, indicator):
        # Membership/indicator are discrete selected-branch outputs. The caller
        # retains live positions/supports for the continuous edge evaluation.
        if self.ready is not None:
            stream=torch.cuda.current_stream(positions.device)
            stream.wait_event(self.ready)
            for t in self.arrays:t.record_stream(stream)
        build('fixed').fixed_topology([positions,supports,valid,*self.arrays,slots,indicator],self.dimensions,self.scalars)
