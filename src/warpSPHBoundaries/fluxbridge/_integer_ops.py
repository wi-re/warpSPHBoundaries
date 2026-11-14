"""Bounded device integer operations with caller-owned reusable scratch.

Warp's CUB scan allocates temporary storage on every invocation. These routines
keep that allocation out of moving search/graph replay. CPU uses the same Warp
kernels. No floating arithmetic or host numerical library is involved.
"""
import warp as wp

BLOCK=256


@wp.kernel(enable_backward=False)
def _scan_blocks(source: wp.array(dtype=wp.int64),out: wp.array(dtype=wp.int64),sums: wp.array(dtype=wp.int64)):
    block=wp.tid()
    total=wp.int64(0)
    for i in range(block*BLOCK,wp.min((block+1)*BLOCK,source.shape[0])):
        out[i]=total
        total=total+source[i]
    sums[block]=total


@wp.kernel(enable_backward=False)
def _add_prefix(out: wp.array(dtype=wp.int64),prefix: wp.array(dtype=wp.int64)):
    i=wp.tid()
    out[i]=out[i]+prefix[i//BLOCK]


class Scan64:
    def __init__(self,size,device):
        self.device=device;self.levels=[]
        while True:
            blocks=(size+BLOCK-1)//BLOCK
            self.levels.append((wp.empty(size,dtype=wp.int64,device=device),wp.empty(blocks,dtype=wp.int64,device=device)))
            if blocks<=1:break
            size=blocks
        self.output=self.levels[0][0]
        self.array_bytes=sum(a.capacity for level in self.levels for a in level)

    def run(self,source):
        for out,sums in self.levels:
            wp.launch(_scan_blocks,sums.shape,inputs=[source,out,sums],device=self.device)
            source=sums
        for i in range(len(self.levels)-2,-1,-1):
            out=self.levels[i][0]
            wp.launch(_add_prefix,out.shape,inputs=[out,self.levels[i+1][0]],device=self.device)


@wp.kernel(enable_backward=False)
def _merge(width: int,keys: wp.array(dtype=wp.int64),values: wp.array(dtype=int),
           out_keys: wp.array(dtype=wp.int64),out_values: wp.array(dtype=int)):
    i=wp.tid()
    start=(i//(2*width))*(2*width)
    middle=wp.min(start+width,keys.shape[0])
    end=wp.min(start+2*width,keys.shape[0])
    lo=middle;hi=end;own=i-start
    if i>=middle:
        lo=start;hi=middle;own=i-middle
    first=lo
    key=keys[i]
    while lo<hi:
        mid=lo+(hi-lo)//2
        if keys[mid]<key:lo=mid+1
        else:hi=mid
    position=start+own+(lo-first)
    out_keys[position]=key;out_values[position]=values[i]


class MergePairs:
    """Parallel unique-key merge ranking; bounded logarithmic passes.

    Search keys include the original row index, so ties never occur. This
    provides stable reverse CSR without float atomics or serial per-element
    sorting. Work/cost and the explicit padded-capacity overhead are measured.
    """
    def __init__(self,size,device):
        self.device=device;self.size=size
        self.keys=[wp.empty(size,dtype=wp.int64,device=device) for _ in range(2)]
        self.values=[wp.empty(size,dtype=int,device=device) for _ in range(2)]
        self.steps=(size-1).bit_length() if size else 0
        self.sorted_keys=self.keys[self.steps%2];self.sorted_values=self.values[self.steps%2]
        self.array_bytes=sum(a.capacity for a in self.keys+self.values)

    def run(self):
        for step in range(self.steps):
            src=step%2;dst=1-src
            wp.launch(_merge,self.size,inputs=[1<<step,self.keys[src],self.values[src],self.keys[dst],self.values[dst]],device=self.device)
