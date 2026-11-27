"""Independent boundary trace for polygon polynomial fields."""
import numpy as np


def shape_profile(radius, kernel):
    """Published compact radial profiles; both values and radial derivatives."""
    if kernel == 'cubic':
        tail = np.maximum(1-radius, 0)
        w = np.where(radius < .5, 1-6*radius*radius+6*radius**3, 2*tail**3)
        dw = np.where(radius < .5, -12*radius+18*radius*radius, -6*tail**2)
        norm = 40/(7*np.pi)
    else:
        power, polynomial, norm = {'w2': (4, (1, 4), 7/np.pi), 'w4': (6, (1, 6, 35/3), 9/np.pi),
                                   'w6': (8, (1, 8, 25, 32), 78/(7*np.pi))}[kernel]
        tail = np.maximum(1-radius, 0)
        p = np.polynomial.polynomial.polyval(radius, polynomial)
        dp = np.polynomial.polynomial.polyval(radius, np.arange(1, len(polynomial))*polynomial[1:])
        w, dw = tail**power*p, tail**(power-1)*(tail*dp-power*p)
    return norm*w, norm*dw


def boundary_hessian(domain, q, h, coefficients, origin, kernel, order):
    """Integrate the physical boundary trace of the affine Hessian."""
    nodes, weights = np.polynomial.legendre.leggauss(order)
    slopes = np.zeros((2, coefficients.shape[1])) if len(coefficients) == 1 else coefficients[1:]
    result = np.zeros((len(q), 2, 2, coefficients.shape[1]))
    for row, x in enumerate(q):
        for a, b in (domain - x) / h[row]:
            length = np.linalg.norm(b - a)
            tangent = (b - a) / length
            normal = np.array([tangent[1], -tangent[0]])
            foot = -a @ tangent
            height = a @ normal
            breaks = [0, length]
            if 0 < foot < length:
                breaks.append(foot)
            for radius in ((.5, 1.) if kernel == 'cubic' else (1.,)):
                if abs(height) < radius:
                    reach = np.sqrt((radius-height)*(radius+height))
                    breaks.extend(z for z in (foot-reach, foot+reach) if 0 < z < length)
            breaks.sort()
            for lo, hi in zip(breaks, breaks[1:]):
                points = a + ((hi+lo)/2 + (hi-lo)/2*nodes[:, None])*tangent
                r = np.linalg.norm(points, axis=1)
                w, dw = shape_profile(r, kernel)
                field = coefficients[0] + (x - origin + h[row]*points) @ slopes
                gradient = np.divide(dw, r, out=np.zeros_like(r), where=r > 0)[:, None]*points/h[row]
                measure = (hi-lo)/(2*h[row])*weights
                result[row] += np.einsum('i,nj,nc,n->ijc', normal, gradient, field, measure)
                result[row] -= np.einsum('ic,j->ijc', slopes, normal)*np.dot(w, measure)
    return result


def rectangle_monomials(rectangle, query, support, origin, alphas, kernel, order, derivative=()):
    """Independent Cartesian area quadrature split at every circle and knot."""
    nodes, weights = np.polynomial.legendre.leggauss(order)
    lo, hi = (np.asarray(rectangle)-query)/support
    lo, hi = np.maximum(lo, -1), np.minimum(hi, 1)
    out = np.zeros(len(alphas))
    if np.any(lo >= hi):
        return out
    radii = (.5, 1.) if kernel == 'cubic' else (1.,)
    cuts = [lo[0], hi[0]]
    for radius in radii:
        for y in (lo[1], 0., hi[1]):
            if abs(y) < radius:
                reach = np.sqrt((radius-y)*(radius+y))
                cuts.extend(s for s in (-reach, reach) if lo[0] < s < hi[0])
    cuts.extend([0.] if lo[0] < 0 < hi[0] else [])
    cuts = sorted(set(cuts))
    for a,b in zip(cuts,cuts[1:]):
        theta = nodes*np.pi/2
        x = (a+b)/2+(b-a)/2*np.sin(theta)
        wx = weights*np.cos(theta)*(b-a)*np.pi/4
        reach = np.sqrt((1-x)*(1+x))
        bottom, top = np.maximum(-reach,lo[1]), np.minimum(reach,hi[1])
        top = np.maximum(top,bottom)
        breaks = [bottom,np.clip(0.,bottom,top),top]
        if kernel == 'cubic':
            knot = np.sqrt(np.maximum(0.,.25-x*x))
            breaks.extend((np.clip(-knot,bottom,top),np.clip(knot,bottom,top)))
        breaks = np.sort(breaks,axis=0)
        for y0,y1 in zip(breaks[:-1],breaks[1:]):
            y = (y0+y1)[:,None]/2+(y1-y0)[:,None]*nodes/2
            wx_y = wx[:,None]*(y1-y0)[:,None]/2*weights
            shape,_ = shape_profile(np.hypot(x[:,None],y),kernel)
            px = query[0]-origin[0]+support*x[:,None]
            py = query[1]-origin[1]+support*y
            for i,(a,b) in enumerate(alphas):
                out[i] += np.sum(wx_y*shape*px**a*py**b)
    if not derivative:
        return out
    i, j = derivative[0], derivative[-1]
    def lower(alpha, axes):
        degree = list(alpha)
        factor = 1
        for axis in axes:
            factor *= degree[axis]
            degree[axis] -= 1
        return factor*out[alphas.index(tuple(degree))] if factor else 0.
    result = np.array([lower(a,derivative) for a in alphas])
    xmin,ymin = lo
    xmax,ymax = hi
    corners = np.array([[xmin,ymin],[xmax,ymin],[xmax,ymax],[xmin,ymax]])
    for a,b in zip(corners,np.roll(corners,-1,axis=0)):
        span = np.linalg.norm(b-a)
        tangent = (b-a)/span
        normal = np.array([tangent[1],-tangent[0]])
        foot, height = -a@tangent, a@normal
        breaks = [0.,span]
        if 0 < foot < span:
            breaks.append(foot)
        for radius in radii:
            if abs(height) < radius:
                reach = np.sqrt((radius-height)*(radius+height))
                breaks.extend(x for x in (foot-reach,foot+reach) if 0 < x < span)
        breaks.sort()
        for left,right in zip(breaks,breaks[1:]):
            points = a+((right+left)/2+(right-left)/2*nodes[:,None])*tangent
            r = np.linalg.norm(points,axis=1)
            w,dw = shape_profile(r,kernel)
            measure = (right-left)/2*weights/support
            px,py = (query-origin+support*points).T
            for k,(x,y) in enumerate(alphas):
                field = px**x*py**y
                if len(derivative) == 1:
                    result[k] -= normal[i]*np.dot(field*w,measure)
                else:
                    slope = np.divide(dw,r,out=np.zeros_like(r),where=r!=0)*points[:,i]/support
                    grad = x*px**(x-1)*py**y if j == 0 and x else 0.
                    if j == 1 and y:
                        grad = y*px**x*py**(y-1)
                    result[k] += np.dot(normal[j]*field*slope-normal[i]*grad*w,measure)
    return result
