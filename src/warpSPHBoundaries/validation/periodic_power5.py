"""Independent typed-input area controls for periodic polygon powered requests."""
import numpy as np

from .power5 import rule, scalar_oracle


def fixture(layout, shifted_cut=False):
    if layout == 'compact':
        center = np.array([1.75,0.])
        points = np.array([[-.5,-.5],[.5,-.5],[.5,.5],[-.5,.5]])
        rectangles = [(1.25,2.25,-.5,.5)]
        queries = np.array([[1.875,.4375],[-1.9375,.5625],[-1.5625,.625],[-1.6875,.1875],
                            [1.5,.125],[2.,.5],[5.9375,-.4375],[-2.,-.5625],[0.,1.5]])
        directed = np.stack((points,np.roll(points,-1,axis=0)),axis=1)
        return directed, None, rectangles, center, queries
    if layout != 'spanning':
        raise ValueError(layout)
    center = np.zeros(2)
    lower, upper = (-1.75,2.25) if shifted_cut else (-2.,2.)
    outer = np.array([[lower,-1],[upper,-1],[upper,1],[.25,1],[.25,.25],[-.75,.25],
                      [-.75,1],[lower,1]])
    hole = np.array([[.75,-.5],[.75,0],[1.25,0],[1.25,-.5]])
    directed = np.concatenate([np.stack((p,np.roll(p,-1,axis=0)),axis=1) for p in (outer,hole)])
    rectangles = [(-2.,-.75,-1,1),(-.75,.25,-1,.25),(.25,.75,-1,1),
                  (.75,1.25,-1,-.5),(.75,1.25,0,1),(1.25,2.,-1,1)]
    queries = np.array([[-2.125,1.125],[2.,1.],[-1.75,.875],[-1.875,.875],[-.8125,.3125],
                        [-.75,.25],[1.,-.1875],[1.1875,.125],[4.125,1.5],[2.,.75],[-6.,-1.]])
    return directed, [[7,1]], rectangles, center, queries


def unit_profile(kernel, r):
    pi = np.arccos(np.longdouble(-1))
    if kernel == 'cubic':
        return (80/(7*pi))*np.where(r<=.5,.5-3*r*r+3*r**3,(1-r)**3)
    if kernel == 'w2':
        return (7/pi)*(1-r)**4*(1+4*r)
    if kernel == 'w4':
        return (9/pi)*(1-r)**6*(1+r*(6+35*r/3))
    if kernel == 'w6':
        return (78/(7*pi))*(1-r)**8*(1+r*(8+r*(25+32*r)))
    raise ValueError(kernel)


def _first_weight_rectangle(rectangle, alpha, kernel, order):
    """Cancel symmetric strips analytically before the independent area rule."""
    axis = 0 if alpha[0] else 1
    lo,hi = rectangle[0,axis],rectangle[2,axis]
    lower,upper = rectangle[0,1-axis],rectangle[2,1-axis]
    sign = 1
    if hi<=0:
        lo,hi = -hi,-lo
        sign = -1
    elif lo<0:
        negative = -lo
        sign = -1 if negative>hi else 1
        lo,hi = min(negative,hi),max(negative,hi)
    if hi<=lo:
        return 0.
    strip = [[lo,lower],[hi,lower],[hi,upper],[lo,upper]]
    return sign*scalar_oracle(strip,[0.,0.],order,kernel=kernel,alpha=(1,0))


def _unit_images(rectangles,p,h):
    offset = int(np.floor((float(p[0])+2)/4))
    center=p.astype(float)
    for image in range(offset-1,offset+2):
        for a,b,c,d in rectangles:
            lower=(np.array([a+4*image,c])-center)/float(h)
            upper=(np.array([b+4*image,d])-center)/float(h)
            extent=np.clip(0.,lower,upper)
            if extent@extent<1.:
                yield np.stack((lower,upper))


def _unit_complement(boxes):
    # Sweep the disjoint physical rectangle union inside the unit support
    # box and integrate the uncovered intervals directly.
    boxes = [np.clip(box,-1.,1.) for box in boxes]
    cuts=sorted({-1.,1.,*(x for box in boxes for x in box[:,0])})
    for left,right in zip(cuts,cuts[1:]):
        intervals=sorted((lo[1],hi[1]) for lo,hi in boxes if lo[0]<=left and hi[0]>=right)
        bottom=-1.
        for lo,hi in intervals:
            if lo>bottom:
                yield np.array([[left,bottom],[right,lo]])
            bottom=max(bottom,hi)
        if bottom<1.:
            yield np.array([[left,bottom],[right,1.]])


def _signed_weighted_boxes(boxes,request):
    signed = [(np.clip(lo,-1.,1.),np.clip(hi,-1.,1.),1) for lo,hi in boxes]
    for axis in range(2):
        if (request.alpha[axis]+request.derivative.count(axis))%2==0:
            continue
        reflected=[]
        for lower,upper,sign in signed:
            low,high=lower[axis],upper[axis]
            for begin,end,weight in ((max(low,0.),high,sign),(max(-high,0.),-low,-sign)):
                if end>begin:
                    a,b=lower.copy(),upper.copy()
                    a[axis],b[axis]=begin,end
                    reflected.append((a,b,weight))
        signed=reflected
    xs=sorted({x for lo,hi,_ in signed for x in (lo[0],hi[0])})
    for left,right in zip(xs,xs[1:]):
        intervals=[(lo[1],hi[1],sign) for lo,hi,sign in signed if lo[0]<=left and hi[0]>=right]
        ys=sorted({y for lo,hi,_ in intervals for y in (lo,hi)})
        for bottom,top in zip(ys,ys[1:]):
            weight=sum(sign for lo,hi,sign in intervals if lo<=bottom and hi>=top)
            if weight:
                yield left,right,bottom,top,weight


def _tangential_hessian_boxes(boxes,axis,kernel):
    # With the weight on the other axis, integrating the repeated axis
    # first leaves an exact corner difference of W⁵. Preserve weak signals
    # when a nearly complete tangential line cancels in the area rule.
    def value(u,v):
        radius=np.sqrt(np.longdouble(u)**2+np.longdouble(v)**2)
        return 0. if radius>=1. else unit_profile(kernel,radius)**5

    total=np.longdouble(0)
    for lower,upper in boxes:
        lo,hi=lower[axis],upper[axis]
        begin,end=lower[1-axis],upper[1-axis]
        total+=hi*(value(hi,end)-value(hi,begin))-lo*(value(lo,end)-value(lo,begin))
    return total


def periodic_weighted_reference(rectangles,queries,supports,requests,kernel,order,*,outside=False):
    values=np.zeros((len(queries),len(requests)))
    for i,(p,h) in enumerate(zip(queries,supports)):
        inside=list(_unit_images(rectangles,p,h))
        boxes=list(_unit_complement(inside)) if outside else inside
        for j,r in enumerate(requests):
            if (len(r.derivative)==2 and r.derivative[0]==r.derivative[1]
                    and r.alpha[r.derivative[0]]==0):
                value=_tangential_hessian_boxes(inside,r.derivative[0],kernel)
                values[i,j]=-value if outside else value
                continue
            for left,right,bottom,top,sign in _signed_weighted_boxes(boxes,r):
                extent = np.clip(0.,(left,bottom),(right,top))
                if extent@extent>=1.:
                    continue
                corners=[[left,bottom],[right,bottom],[right,top],[left,top]]
                values[i,j]+=sign*scalar_oracle(corners,[0.,0.],order,kernel=kernel,
                                               profile=r.profile,alpha=r.alpha,derivative=r.derivative)
    return values


def periodic_reference(rectangles, queries, supports, requests, kernel, order):
    """Sum disjoint explicit source images in unit-support coordinates."""
    values = np.zeros((len(queries),len(requests)))
    weighted = tuple((j,r) for j,r in enumerate(requests)
                     if r.profile == 'kernel_power5'
                     and ((sum(r.alpha) == 1 and r.derivative) or (r.alpha == (1, 1) and not r.derivative)))
    if weighted:
        columns,derivatives=zip(*weighted)
        values[:,columns]=periodic_weighted_reference(rectangles,queries,supports,derivatives,kernel,order)
    remaining = tuple((j,r) for j,r in enumerate(requests) if (j,r) not in weighted)
    if not remaining:
        return values
    for i,(p,h) in enumerate(zip(queries,supports)):
        offset = int(np.floor((float(p[0])+2)/4))
        for image in range(offset-1,offset+2):
            for a,b,c,d in rectangles:
                x,y = a+4*image,b+4*image
                lower,upper = np.array([x,c]),np.array([y,d])
                extent = np.clip(p,lower,upper)-p
                if extent@extent >= float(h)**2:
                    continue
                polygon = (np.array([[x,c],[y,c],[y,d],[x,d]])-p)/float(h)
                for col,r in remaining:
                    if r.profile=='kernel_power5' and sum(r.alpha)==1:
                        values[i,col] += _first_weight_rectangle(polygon,r.alpha,kernel,order)
                    else:
                        values[i,col] += scalar_oracle(polygon,[0.,0.],order,kernel=kernel,
                                                       profile=r.profile,alpha=r.alpha,derivative=r.derivative)
    return values


def whole_support(requests,kernel):
    nodes,weights = rule(96)
    pi = np.arccos(np.longdouble(-1))
    intervals = (nodes*.5,.5+nodes*.5) if kernel=='cubic' else (nodes,)
    mass = float((2*pi/len(intervals))*sum(weights@(r*unit_profile(kernel,r)**5) for r in intervals))
    return np.array([
        mass if r.profile=='kernel_power5' and (
            (not any(r.alpha) and not r.derivative)
            or (len(r.derivative)==1 and r.alpha[r.derivative[0]]==1))
        else np.pi if r.profile=='support'
        else 1. if r.profile=='kernel' and (
            (not any(r.alpha) and not r.derivative) or
            (len(r.derivative)==1 and r.alpha[r.derivative[0]]==1))
        else 0. for r in requests
    ])
