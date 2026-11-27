"""Outward-error certificate for the retained 20-row analytic band solve.

Validation only. Point inverse/solve results are proposals, validated with
residual and positive-majorant bounds rather than trusted as exact inverses.
"""
from fractions import Fraction as F
from math import sqrt,comb
import argparse
import numpy as np
import json
import hashlib
from pathlib import Path
u=np.finfo(float).eps/2
up=lambda x:np.nextafter(x,np.inf)
down=lambda x:np.nextafter(x,-np.inf)
# Dyadic box endpoints are exact. Directed scalar algebra below uses rational
# comparisons, including correctly enclosing square roots of rational values.
def fup(x):return float(up(float(x)))
def fdown(x):return float(down(float(x)))
def sqrt_bound(x,upper):
 x=F(x);r=sqrt(float(x))
 direction=np.inf if upper else -np.inf
 while (F(r)*F(r)<x if upper else F(r)*F(r)>x):r=float(np.nextafter(r,direction))
 return r
def gamma(n):return fup(F(n)*F(u)/(1-F(n)*F(u)))
def mulup(a,b):return up(a*b)
def plusup(*xs):
 out=xs[0]
 for x in xs[1:]:out=up(out+x)
 return out
def powup(x,n):
 out=1.
 for _ in range(n):out=mulup(out,x)
 return out
def dotup(a,b):return up((a@b)/(1-gamma(a.shape[1])))
# Deliberately certify more than the exact runtime rho>=2 branch; this is not
# a proof of all FP32 roundoff. See the derivation and device accuracy tests.
RHO_MIN=F(127,64)
MAJOR2=((RHO_MIN+1/RHO_MIN)/2)**2

def residual_identity(n):
 """Exact Laurent certificate r**n-p_n(s)=c**n sum alpha_j(c/(r+s))**j."""
 def power(sign,k):return {k-2*j:F(comb(k,j)*sign**j,2**k) for j in range(k+1)}
 result=power(1,n)
 coefficient=F(1)
 for k in range(n//2+1):
  if k:coefficient*=F(n,2)-k+1;coefficient/=k
  for exponent,value in power(-1,n-2*k).items():result[exponent]=result.get(exponent,F(0))-coefficient*value
 result={j:c for j,c in result.items() if c}
 assert all(j<0 and j%2 and c>0 for j,c in result.items()),(n,result)
 assert sum(result.values())==1,(n,result)
 return result
def matrices(n,K=20):
 ma=np.zeros((K,K));mb=ma.copy();ta=np.zeros((K,2));tb=ta.copy()
 for i in range(1,K+1):
  cs={i-2:(F((i-1)*(i-n-2),(2*i-1)*(2*i+1)),0),i-1:(F(2*i-n-2,2*(2*i+1)),1),i:(F(2*i*(i+1)-n-3,(2*i-1)*(2*i+3)),0),i+1:(F(2*i+n+4,2*(2*i+1)),1),i+2:(F((i+2)*(i+n+3),(2*i+1)*(2*i+3)),0)}
  for j,(c,which) in cs.items():
   if 1<=j<=K:(ma if which==0 else mb)[i-1,j-1]=float(c)
   if j>K:(ta if which==0 else tb)[i-1,j-K-1]=float(c)
 return ma,mb,ta,tb

def excluded(box):
 al,ah,bl,bh=map(F,box)
 if bl*bl>4*ah:return True
 if al>1/(2*MAJOR2-1):
  vertex=1/(2*(MAJOR2-1))
  t=min(max(vertex,al),ah)
  maximum=4*MAJOR2*t-4*MAJOR2*(MAJOR2-1)*t*t
  if bl*bl>maximum:return True
 return False

def enclose(box,n,mats):
 al,ah,bl,bh=box;a=(al+ah)/2;b=(bl+bh)/2;da=(ah-al)/2;db=(bh-bl)/2
 ma,mb,ta,tb=mats;I=np.eye(20);M=I+a*ma+b*mb;T=a*ta+b*tb
 R=np.linalg.inv(M);Ra=np.abs(R)
 ua=up(np.abs(ma)/(1-u));ub=up(np.abs(mb)/(1-u));uta=up(np.abs(ta)/(1-u));utb=up(np.abs(tb)/(1-u))
 D=plusup(mulup(da,ua),mulup(db,ub),mulup(gamma(6),plusup(I,mulup(a,ua),mulup(b,ub))))
 product=R@M
 E=plusup(np.abs(I-product),mulup(gamma(20),dotup(Ra,np.abs(M))),mulup(u,plusup(I,np.abs(product))),dotup(Ra,D))
 q=float(np.max(up(E.sum(1)/(1-gamma(20)))))
 if q>=.8:return None
 DT=plusup(mulup(da,uta),mulup(db,utb),mulup(gamma(6),plusup(mulup(a,uta),mulup(b,utb))))
 B=plusup(np.abs(R@T),mulup(gamma(20),dotup(Ra,np.abs(T))),dotup(Ra,DT))
 W=np.abs(np.linalg.solve(I-E,B));EW=dotup(E,W)
 deficit=up(plusup(B,EW)-W)
 delta=up(max(0,float(deficit.max()))/down(1-q));response=plusup(W,np.full(W.shape,delta))
 # The original generic ellipse bound; then sharpen it with a polynomial
 # subtraction wherever the whole ellipse lies in Re(s)>=0.
 def tail(rho,M,k=0):
  inverse=up(1/rho)
  numerator=mulup(4.,mulup(M,np.array([powup(inverse,21),powup(inverse,22)])))
  denominator=np.array([fdown(F(j)**k*(1-F(inverse))*F(sqrt_bound(F(2*j+1),False))) for j in (21,22)])
  return up(numerator/denominator)
 # Lower bound on the nearest root's ellipse parameter over this whole box.
 numerator=fdown(F(sqrt_bound(1+F(al)+F(bl),False))+F(sqrt_bound(max(F(0),1+F(al)-F(bh)),False)))
 denominator=fup(2*F(sqrt_bound(F(ah),True)))
 major=fdown(F(numerator)/F(denominator))
 rho=float(RHO_MIN)
 if major>1:rho=max(rho,fdown(F(major)+F(sqrt_bound(F(major)**2-1,False))))
 Rellipse=fup((F(rho)+1/F(rho))/2)
 high=tail(rho,powup(Rellipse,n))
 # k angular derivatives, with no negative powers of Q for k<=floor(n/2).
 k=n//2
 if k:
  d=[0]+[max(Rellipse,fup(2**(j-1)*(2*F(Rellipse)**2-1))) for j in range(1,k+1)]
  bell=np.zeros((k+1,k+1));bell[0,0]=1
  for ii in range(1,k+1):
   for ell in range(1,ii+1):
    bell[ii,ell]=plusup(*[mulup(float(comb(ii-1,j-1)),mulup(d[j],bell[ii-j,ell-1])) for j in range(1,ii-ell+2)])
  Mk=0.;fall=1.
  for ell in range(1,k+1):
   fall=mulup(fall,n/2-ell+1)
   Mk=plusup(Mk,mulup(fall,mulup(powup(Rellipse,n-2*ell),bell[k,ell])))
  high=np.minimum(high,tail(rho,Mk,k))
 if ah>0 and bl>2*ah:
  radius=fdown(F(bl)/(2*F(ah)))
  rhos=fdown(F(radius)+F(sqrt_bound(F(radius)**2-1,False)))
  c2max=max(F(0),1-F(bl)**2/(4*F(ah)))/(1+F(al)+F(bl))
  Mc=powup(sqrt_bound(c2max,True),n)
  high=np.minimum(high,tail(rhos,Mc))
 errors=dotup(response[:9],high[:,None])
 return float(errors.max()),q

def main():
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('--output',type=Path,help='JSON receipt outside the checkout')
 args=parser.parse_args()
 rows=[]
 for n in [1,3,5,7,9,11]:
  residual_identity(n)
  mats=matrices(n);todo=[(0.,1.,0.,2.)];accepted=discarded=0;worst=0.;maxq=0.
  while todo:
   box=todo.pop()
   if excluded(box):discarded+=1;continue
   answer=enclose(box,n,mats)
   if answer is not None and answer[0]<=2**-26:
    accepted+=1;worst=max(worst,answer[0]);maxq=max(maxq,answer[1]);continue
   al,ah,bl,bh=box
   if max(ah-al,bh-bl)<2**-15:raise RuntimeError((n,box,answer))
   if ah-al>=(bh-bl)/2:
    c=(al+ah)/2;todo.extend([(al,c,bl,bh),(c,ah,bl,bh)])
   else:
    c=(bl+bh)/2;todo.extend([(al,ah,bl,c),(al,ah,c,bh)])
  row=dict(n=n,accepted_boxes=accepted,discarded_boxes=discarded,uniform_normalized_tail_bound=worst,max_majorant_norm=maxq)
  rows.append(row);print(json.dumps(row),flush=True)
 if args.output:
  producer=Path(__file__).resolve().parents[2]/'src/warpSPHBoundaries/fluxbridge/_triangle_interval_collection.py'
  sources={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in (Path(__file__).resolve(),producer)}
  args.output.write_text(json.dumps({'rho_min':str(RHO_MIN),'target':2**-26,'rows':rows,'sources':sources},indent=2)+'\n')
if __name__=='__main__':main()
