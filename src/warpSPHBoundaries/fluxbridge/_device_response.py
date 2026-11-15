"""Selected-type 2D local mobility; caller-owned device inputs and outputs."""
from functools import lru_cache
from types import SimpleNamespace
import warp as wp
from .device_buffers import require_array
from ._device_fields import kernels as field_kernels

wp.set_module_options({'enable_backward':False,'fuse_fp':False})


@lru_cache(None)
def kernels(precision):
    real=getattr(wp,precision);psd2=field_kernels(precision).psd2

    @wp.func_native('return ::fmaf(a,b,c);' if precision=='float32' else 'return ::fma(a,b,c);')
    def multiply_add(a:real,b:real,c:real)->real: ...

    @wp.kernel(module='unique',enable_backward=False)
    def timestep(dt:wp.array(dtype=real),status:wp.array(dtype=int)):
        status[0]=0
        if not wp.isfinite(dt[0]) or dt[0]<real(0.0):status[0]=5

    @wp.kernel(module='unique',enable_backward=False)
    def guard(D:wp.array3d(dtype=real),u:wp.array2d(dtype=real),b:wp.array2d(dtype=real),status:wp.array(dtype=int)):
        i=wp.tid();valid=psd2(D[i,0,0],D[i,0,1],D[i,1,0],D[i,1,1])
        for j in range(2):valid=valid and wp.isfinite(u[i,j]) and wp.isfinite(b[i,j])
        if not valid:wp.atomic_max(status,0,5)

    @wp.kernel(module='unique',enable_backward=False)
    def solve(D:wp.array3d(dtype=real),u:wp.array2d(dtype=real),b:wp.array2d(dtype=real),dt:wp.array(dtype=real),
              out:wp.array2d(dtype=real),mobility:wp.array3d(dtype=real),status:wp.array(dtype=int)):
        i=wp.tid()
        if status[0]==0:
            a=D[i,0,0];c=D[i,1,0];d=D[i,1,1];step=dt[0]
            scale=wp.max(a,d)
            B00=real(1.0);B01=real(0.0);B11=real(1.0)
            T00=step;T01=real(0.0);T11=step
            valid=bool(True)
            if scale>real(0.0) and step>real(0.0):
                pa=a/scale;pc=c/scale;pd=d/scale
                # r=1/(1+dt*scale), t=1-r, without forming an overflowing
                # dt*D or subtracting the identity from a stiff rank-one law.
                r=real(0.0);t=real(0.0)
                if step<=real(1.0)/scale:
                    tau=step*scale;r=real(1.0)/(real(1.0)+tau);t=tau*r
                else:
                    inverse=(real(1.0)/step)/scale
                    r=inverse/(real(1.0)+inverse);t=real(1.0)/(real(1.0)+inverse)
                # A scaled Schur complement retains the small eigenvalue
                # without multiplying a*d or subtracting rounded dt*D terms.
                low=wp.min(a,d);ratio=c/scale
                remainder=multiply_add(-ratio,scale,c)
                schur=wp.max(real(0.0),multiply_add(-ratio,c,low)-(remainder/scale)*c)
                trace=pa+pd
                factor=real(0.0);driven=real(0.0)
                denominator=real(0.0)
                if schur==real(0.0) or step<=real(1.0)/schur:
                    denominator=r+t*trace+t*(step*schur)
                    factor=real(1.0)/denominator;driven=step/denominator
                else:
                    denominator=r/step+(t/step)*trace+t*schur
                    driven=real(1.0)/denominator;factor=driven/step
                B00=factor*(r+t*pd);B01=-factor*t*pc;B11=factor*(r+t*pa)
                step_r=real(0.0)
                if step<=real(1.0)/scale:step_r=step*r
                else:step_r=t/scale
                # Multiplication order preserves representable dt*B even when
                # B itself underflows (e.g. dt=D=1e30 in ordinary FP32).
                T00=driven*(t*pd);T11=driven*(t*pa);T01=-driven*(t*pc)
                if d<=real(1.0):T00=(driven*d)*step_r
                if a<=real(1.0):T11=(driven*a)*step_r
                if wp.abs(c)<=real(1.0):T01=-(driven*c)*step_r
                T00=T00+factor*step_r;T11=T11+factor*step_r
                valid=denominator>real(0.0)
            # Separate u and forcing avoids overflow in u+dt*b before applying
            # a small mobility. PSD convention matches the shared lower triangle.
            y0=B00*u[i,0]+B01*u[i,1]+T00*b[i,0]+T01*b[i,1]
            y1=B01*u[i,0]+B11*u[i,1]+T01*b[i,0]+T11*b[i,1]
            valid=valid and wp.isfinite(B00) and wp.isfinite(B01) and wp.isfinite(B11) and wp.isfinite(y0) and wp.isfinite(y1)
            if not valid:wp.atomic_max(status,0,6)
            out[i,0]=y0;out[i,1]=y1
            mobility[i,0,0]=B00;mobility[i,0,1]=B01;mobility[i,1,0]=B01;mobility[i,1,1]=B11

    @wp.kernel(module='unique',enable_backward=False)
    def gate(out:wp.array2d(dtype=real),mobility:wp.array3d(dtype=real),status:wp.array(dtype=int)):
        i=wp.tid()
        if status[0]!=0:
            for j in range(2):
                out[i,j]=real(wp.nan)
                for k in range(2):mobility[i,j,k]=real(wp.nan)

    return SimpleNamespace(timestep=timestep,guard=guard,solve=solve,gate=gate)


def _span(array):
    size=wp.types.type_size_in_bytes(array.dtype)
    if not array.size:return (0,0)
    return (array.ptr+sum(min(0,(n-1)*s) for n,s in zip(array.shape,array.strides)),
            array.ptr+size+sum(max(0,(n-1)*s) for n,s in zip(array.shape,array.strides)))


def local_response_into(D,u,b,dt,out,status,precision,device):
    if precision not in ('float32','float64'):raise ValueError('ordinary float32/float64 required')
    real=getattr(wp,precision);device=wp.get_device(device)
    if D.ndim!=3 or D.shape[1:]!=(2,2):raise NotImplementedError('device local response currently supports (N,2,2) resistance')
    n=D.shape[0]
    if not isinstance(out,(tuple,list)) or len(out)!=2:raise ValueError('device local response requires out=(velocity_out,mobility_out) and status')
    y,B=out
    require_array(D,(n,2,2),real,device,'resistance',contiguous=False)
    for array,shape,name in ((u,(n,2),'velocity'),(b,(n,2),'forcing'),(dt,(1,),'dt'),
                             (y,(n,2),'velocity output'),(B,(n,2,2),'mobility output')):
        require_array(array,shape,real,device,name,contiguous=name not in ('velocity','forcing'))
    require_array(status,(1,),int,device,'response status')
    # Strided resistance views of packed device integrals are allowed; no
    # extraction/copy is needed. Outputs must not overwrite any input/status.
    inputs=tuple(_span(x) for x in (D,u,b,dt,status));ys,bs=_span(y),_span(B)
    def overlap(a,b):return a[0]<b[1] and b[0]<a[1]
    if (overlap(ys,bs) or any(overlap(o,i) for o in (ys,bs) for i in inputs) or
            any(overlap(inputs[-1],i) for i in inputs[:-1])):
        raise ValueError('local-response outputs must not overlap inputs, status or each other')
    api=kernels(precision)
    wp.launch(api.timestep,1,inputs=[dt,status],device=device)
    if n:
        wp.launch(api.guard,n,inputs=[D,u,b,status],device=device)
        wp.launch(api.solve,n,inputs=[D,u,b,dt,y,B,status],device=device)
        wp.launch(api.gate,n,inputs=[y,B,status],device=device)
    return y,B
