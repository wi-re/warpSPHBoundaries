"""Independent quadrature oracle, outside runtime dependencies.

Transferred from direct-triangle-loads tests/test_direct_constant_operators.py.
It integrates original edge/radial values, not the production antiderivatives.
"""
from functools import lru_cache
import numpy as np

@lru_cache(None)
def boundary_oracle(vertices,q,h,power,order):
    v=np.array(vertices).reshape(3,2);q=np.array(q);v=(v-q)/h
    coefficients,norm={4:((1,4,0,0),7/np.pi),6:((1,6,35/3,0),9/np.pi),8:((1,8,25,32),78/(7*np.pi))}[power]
    orientation=np.sign(np.linalg.det((v[1:]-v[0]).T))
    z,weights=np.polynomial.legendre.leggauss(order);nodes=(z+1)/2;weights=weights/2
    I=0.;g=np.zeros(2);H=np.zeros((2,2));m=np.zeros(2);C=np.zeros((2,2))
    def shape(r):
        p=sum(c*r**j for j,c in enumerate(coefficients))
        derivative=sum(j*c*r**(j-1) for j,c in enumerate(coefficients) if j)
        return np.maximum(1-r,0)**power*p,np.maximum(1-r,0)**(power-1)*((1-r)*derivative-power*p)
    for edge in range(3):
        a=v[edge];b=v[(edge+1)%3];delta=b-a;length=np.linalg.norm(delta);tangent=delta/length
        normal=orientation*np.array([tangent[1],-tangent[0]])
        foot=-a@tangent;distance=abs(a@normal)
        breaks=[0.,length]
        if 0<foot<length:breaks.append(foot)
        if distance<1:
            cut=np.sqrt(1-distance**2)
            breaks.extend(t for t in (foot-cut,foot+cut) if 0<t<length)
        breaks=sorted(breaks)
        for lo,hi in zip(breaks[:-1],breaks[1:]):
            points=a+(lo+(hi-lo)*nodes)[:,None]*tangent
            r=np.linalg.norm(points,axis=-1);measure=(hi-lo)*weights
            limit=np.minimum(1,1/r)
            rr=r[:,None]*limit[:,None]*nodes[None,:]
            W,_=shape(rr)
            inner=np.sum(weights[None,:]*nodes[None,:]*W,axis=-1)*limit**2
            I+=norm*(a@normal)*np.sum(measure*inner)
            W,dW=shape(r)
            g-=norm/h*normal*np.sum(measure*W)
            gradient=np.divide(dW,r,out=np.zeros_like(r),where=r!=0)[:,None]*points
            H+=norm/h**2*np.einsum('i,nj,n->ij',normal,gradient,measure)
            C-=norm*np.einsum('ni,j,n->ij',points,normal,measure*W)
            left=np.minimum(r,1);rr=left[:,None]+(1-left[:,None])*nodes[None,:]
            W,_=shape(rr);tail=np.sum(weights[None,:]*rr*W,axis=-1)*(1-left)
            m-=norm*h*normal*np.sum(measure*tail)
    C+=I*np.eye(2)
    return np.r_[I,g,H[0,0],H[0,1],H[1,1],m,C.ravel(),np.array([.4,-.3])@C,np.trace(H)]


# Previously failing near-support inputs from the isolated source.
FIXED = [(4,
  26,
  0.002002175897359848,
  ((-0.0012019154382869601, -0.0020503797568380833),
   (-0.0012099735904484987, -0.0014159943675622344),
   (-0.0012245636899024248, -0.002129462081938982))),
 (4,
  27,
  0.004703022073954344,
  ((-0.0022228360176086426, -0.00018441166321281344),
   (-0.0013554564211517572, 0.00013811190729029477),
   (-0.002198805334046483, 0.0008215304696932435))),
 (4,
  32,
  0.004229280631989241,
  ((0.003727709874510765, -0.0007947567501105368),
   (0.0027353609912097454, -0.000751031911931932),
   (0.0031698602251708508, -0.0007374024135060608))),
 (6,
  4,
  0.059552788734436035,
  ((-0.10138146579265594, 0.05914491042494774),
   (0.06442202627658844, -0.05964134261012077),
   (-0.002869720570743084, -0.012683377601206303))),
 (6,
  9,
  0.0051545933820307255,
  ((-0.0021484054159373045, 0.008932671509683132),
   (0.002599849132820964, 0.004180558491498232),
   (-0.002047981834039092, 0.003163123270496726))),
 (6,
  53,
  0.0029277873691171408,
  ((-0.0019491991261020303, 0.00042958607082255185),
   (-0.00283234310336411, 0.00016244137077592313),
   (-0.0015344058629125357, 0.0009312496986240149))),
 (8,
  15,
  0.012473800219595432,
  ((0.0026229822542518377, -0.010030453093349934),
   (-0.0038069819565862417, -0.009477718733251095),
   (-0.0032854874152690172, 0.0030756352934986353))),
 (8,
  4,
  0.059552788734436035,
  ((-0.10138146579265594, 0.05914491042494774),
   (0.06442202627658844, -0.05964134261012077),
   (-0.002869720570743084, -0.012683377601206303))),
 (6,
  32,
  0.004229280631989241,
  ((0.003727709874510765, -0.0007947567501105368),
   (0.0027353609912097454, -0.000751031911931932),
   (0.0031698602251708508, -0.0007374024135060608))),
 (8,
  32,
  0.004229280631989241,
  ((0.003727709874510765, -0.0007947567501105368),
   (0.0027353609912097454, -0.000751031911931932),
   (0.0031698602251708508, -0.0007374024135060608))),
 (4,
  48,
  0.005547721870243549,
  ((0.006734531372785568, -0.004606929142028093),
   (-0.004096475429832935, -0.005291594658046961),
   (0.0001896301400847733, -0.0050207176245749)))]
