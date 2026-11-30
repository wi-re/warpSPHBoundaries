# Whole physical half-arcs of the infinite cylinder. All value references
# use analytic identities or convergent series obtained from the original
# axial weights. No numerical integration.
restart:
read FileTools:-JoinPath([FileTools:-ParentDirectory(__FILE__), "cylinder_reference.mpl"]):
check := proc(label,residual)
    if not evalb(simplify(residual)=0) then error "%1: %2",label,residual end if;
end proc:
Digits:=55:
near := proc(label,actual,reference)
    local err;
    err:=evalf(abs(actual-reference));
    if not type(err,realcons) or not is(err<10^(-29)) then error "%1: error %2",label,err end if;
end proc:
central := n -> binomial(2*n,n)/4^n:
weight := CylinderReference:-InfiniteWeight:

# Euler convolution. Divide the two expansion coefficients, after integrating
# z^m*(1-z)^n, by the defining coefficient of Appell F3.
for orders in [[1/2,1/2],[1/2,1],[-1/2,1]] do
    nu,p:=op(orders);
    for m from 0 to 6 do for n from 0 to 6 do
        lhsCoef:=pochhammer(1/2,m)*pochhammer(nu,m)/m!^2
                 *pochhammer(p,n)/n!*int(z^m*(1-z)^n,z=0..1);
        rhsCoef:=pochhammer(1/2,m)*pochhammer(nu,m)*pochhammer(p,n)
                 *pochhammer(1,n)/(pochhammer(2,m+n)*m!*n!);
        check("Appell beta coefficient",lhsCoef-rhsCoef);
    end do end do;
end do:

# Independent clipped-arc reference. v=(s-u)/(s-a). Expand atanh(sqrt(q*v))
# or (1-q*v)^(j-1/2)*asin(sqrt(q*v)) and the circle Jacobian separately,
# then integrate each term by its exact beta moment. Here x=1/64, q=1/9.
# The axial coefficients are bounded by n+1, the central coefficients by
# one and the beta moment by Pi/2. Both omitted tails are below 1e-33.
aa:=1: bb:=9: ss:=9/8: xx:=(ss-aa)/(bb-aa): qq:=(ss-aa)/ss:
for kind in ["log","angle0","angle1"] do
    j:=`if`(kind="angle1",1,0);
    total:=0;
    for n from 0 to 37 do
        if kind="log" then axialCoef:=1/(2*n+1)
        else axialCoef:=add((-1)^l*binomial(j-1/2,l)*central(n-l)/(2*(n-l)+1),l=0..n)
        end if;
        for m from 0 to 37 do
            betaOverPi:=central(n+1)*central(m)/binomial(n+1+m,m);
            total:=total+axialCoef*qq^n*central(m)*xx^m*betaOverPi;
        end do;
    end do;
    ref:=Pi*sqrt(xx*qq)*total;
    if kind<>"log" then ref:=ss^(j-1/2)*ref end if;
    near("independent clipped-arc moment",weight(kind,2,1,sqrt(ss)),ref);
end do:

# Full circle: expand directly in u/H^2 <= 2/7. The mean of u^n is an
# elementary trigonometric moment. Only the two asymptotic angle constants
# require complete ordinary elliptic integrals. Terms decay geometrically.
aa:=4: bb:=5: ss:=35/2: dd:=(sqrt(bb)+sqrt(aa))/2: rad:=(sqrt(bb)-sqrt(aa))/2:
for n from 0 to 76 do
    circleMoment[n]:=Pi*add(binomial(n,l)*aa^(n-l)*(bb-aa)^l*central(l),l=0..n);
end do:
ref:=Pi*ln(2*sqrt(ss)/dd)-add(central(n)*circleMoment[n]/(2*n*ss^n),n=1..75):
near("continued whole-ring logarithm",weight("log",dd,rad,sqrt(ss)),ref):
for j from 0 to 1 do
    modulus:=sqrt(1-aa/bb);
    if j=0 then base:=2/sqrt(bb)*EllipticK(modulus) else base:=2*sqrt(bb)*EllipticE(modulus) end if;
    ref:=Pi/2*base-add(central(n)*circleMoment[n+j]/((2*n+1)*ss^(n+1/2)),n=0..75);
    near("continued whole-ring angle",weight(cat("angle",j),dd,rad,sqrt(ss)),ref);
end do:

# All three values at the far tangency. Gauss summation in the first
# argument at x=1 independently reduces F3 to a single-variable 3F2.
tangentJ := proc(v,p,A)
    return GAMMA(3/2-v)*hypergeom([p,1,3/2-v],[3/2,2-v],1/(A+1))
           /((A+1)^p*GAMMA(3/2)*GAMMA(2-v));
end proc:
aa:=1: bb:=9: gap:=bb-aa: ratio:=aa/gap:
near("far tangency dilogarithm",weight("log",2,1,3),Pi/2*tangentJ(1/2,1/2,ratio)):
near("far tangency angle zero",weight("angle0",2,1,3),Pi/(2*sqrt(gap))*tangentJ(1/2,1,ratio)):
near("far tangency angle one",weight("angle1",2,1,3),
     Pi/(2*sqrt(gap))*(bb*tangentJ(1/2,1,ratio)-gap*tangentJ(-1/2,1,ratio))):
check("inverse tangent integral variable",simplify(2*alpha/sin(alpha)
     -4*(alpha/2)/tan(alpha/2)*diff(tan(alpha/2),alpha),trig)):
check("Catalan wall tangency",weight("log",1,1,2)-4*Catalan):
near("published Mahler identity across tangency",weight("log",1,1,5/2),6*weight("log",1,1,1/2)):
check("on-side tangency angle",weight("angle1",1,1,2)-2*(Pi-2)):
check("on-side angle inner derivative",diff(Pi-2*EllipticE(t),t)
     -2*(EllipticK(t)-EllipticE(t))/t):
check("on-side angle outer derivative",diff(Pi-2/t*(EllipticE(t)-(1-t^2)*EllipticK(t)),t)
     +2*(EllipticK(t)-EllipticE(t))/t^2):
if weight("angle0",1,1,1)<>infinity then error "singular bare angle seed" end if:
check("coaxial logarithm",weight("log",0,2,3)-Pi*arccosh(3/2)):
check("coaxial angle",weight("angle1",0,2,3)-2*Pi*arccos(2/3)):
check("empty physical arc",weight("angle0",4,1,2)):
check("nearest tangency",weight("log",4,1,3)):

# Fixed-angle shape derivatives. The upper endpoint has zero weight.
logWeight:=ln((H+sqrt(H^2-u))/sqrt(u)):
angleWeight:=arccos(sqrt(u)/H):
check("shift of logarithm",diff(logWeight,u)+H/(2*u*sqrt(H^2-u))):
check("shift of angle one",simplify(2*diff(sqrt(u)*angleWeight,u)
      -angleWeight/sqrt(u)+1/sqrt(H^2-u)) assuming H>0,u>0,u<H^2):
check("third-kind pole leaves analytic remainder",simplify(1/(u*sqrt(b-u))-1/(u*sqrt(b))
      -1/(sqrt(b)*sqrt(b-u)*(sqrt(b)+sqrt(b-u))))):
# Independently use the Appell contiguous derivative to recover complete
# elliptic values, including the third kind, on both sides of the topology change.
appellChange := proc(v,p,x,y,scale,dx,dy,dscale)
    local f,fx,fy;
    f:=AppellF3(1/2,p,v,1,2,evalf(x),evalf(y));
    fx:=v/4*AppellF3(3/2,p,v+1,1,3,evalf(x),evalf(y));
    fy:=p/2*AppellF3(1/2,p+1,v,2,3,evalf(x),evalf(y));
    return Re((dx*f+x*(fx*dx+fy*dy)-p*x*f*dscale/scale)/scale^p);
end proc:
aa:=4: bb:=5: gap:=bb-aa:
for ss in [17/4,35/2] do
    xx:=(ss-aa)/gap; yy:=1-aa/ss; scaleArg:=ss/gap;
    vHit:=min(bb,ss)-aa; wHit:=max(bb,ss)-aa; kHit:=sqrt(vHit/wHit);
    cZero:=2*EllipticK(kHit)/sqrt(wHit);
    cOne:=2*((aa+wHit)*EllipticK(kHit)-wHit*EllipticE(kHit))/sqrt(wHit);
    cPole:=2*EllipticPi(-vHit/aa,kHit)/(aa*sqrt(wHit));
    dHargs:=2*sqrt(ss)/gap,2*aa/ss^(3/2),2*sqrt(ss)/gap;
    near("Appell derivative and complete first kind",
          Pi/2*appellChange(1/2,1/2,xx,yy,scaleArg,dHargs),cZero);
    near("Appell derivative and complete tensor period",Pi*sqrt(ss)/(2*sqrt(gap))
         *(bb*appellChange(1/2,1,xx,yy,scaleArg,dHargs)
           -gap*appellChange(-1/2,1,xx,yy,scaleArg,dHargs)),cOne);
    near("Appell shift and complete third kind",
         -Pi/sqrt(ss)*appellChange(1/2,1/2,xx,yy,scaleArg,-1/gap,-1/ss,0),cPole);
end do:
# In the true C2 gradient, the two odd powers' mean log coefficient survives.
uPhi:=M-N*cos(phi):
check("Wendland2 log in the contact gradient",int(cos(phi)*(15*uPhi^2+5/2*uPhi^3),phi=0..Pi)/Pi
      +15*M*N+5/2*(3*M^2*N/2+3*N^3/8)):
for power in [3,5] do
    axial:=2*CylinderReference:-AxialPrimitive(0,power,u,z);
    logCoef:=coeff(expand(axial),arcsinh(z/sqrt(u)));
    check("odd axial log coefficient",logCoef-`if`(power=3,3*u^2/4,5*u^3/8));
end do:

# Reduce the physical x and y tensor side fluxes to the two weights.
# The spherical term is algebraic; no weight is generated there.
delta:=R^2-d^2: discPoly:=(u-(d-R)^2)*((d+R)^2-u): curve:=expand(u*discPoly):
tensorRows:=[(u+delta)*(u-delta)^2/(4*d^2),(u+delta)*discPoly/(4*d^2),-u*(u+delta)]:
check("trace removes both weights",expand(add(vv,vv in tensorRows))):
for row to 3 do
    pol:=expand(tensorRows[row]);
    for degreeIndex from 3 by -1 to 2 do
        j:=degreeIndex-2; basis:=expand(j*u^(j-1)*curve+u^j*diff(curve,u)/2);
        pol:=expand(pol-coeff(pol,u,degreeIndex)/coeff(basis,u,degreeIndex)*basis);
    end do;
    co[row,0]:=coeff(pol,u,0); co[row,1]:=coeff(pol,u,1);
end do:
check("generic physical angle rank",factor(co[1,0]*co[2,1]-co[1,1]*co[2,0])
      +2*R^2*(d^2-R^2)^3/(5*d^2)):
for row to 3 do check("no singular wall angle term",subs(d=R,co[row,0])) end do:
# End-to-end gradient for unit support and d=R=1/2. First evaluate the
# oriented side trace in Fourier modes using the exact log-cotangent moments.
# Then integrate radial shells of the occupied volume with no side reduction.
kernelTerms:=[[0,1],[2,-10],[3,20],[4,-15],[5,4]]:
axialC2:=expand(add(2*pair[2]*CylinderReference:-AxialPrimitive(0,pair[1],u,z),pair in kernelTerms)):
logPoly:=coeff(axialC2,arcsinh(z/sqrt(u))):
algPoly:=simplify(subs(z=sqrt(1-u),axialC2-logPoly*arcsinh(z/sqrt(u)))/sqrt(1-u)) assuming 0<u,u<1:
algebraicPart:=int(2*(1-2*t^2)*subs(u=t^2,algPoly),t=0..1):
cs:=(w+1/w)/2: fourier:=expand(cs*subs(u=(1-cs)/2,logPoly)):
fromSide:=algebraicPart+coeff(fourier,w,0)*weight("log",1/2,1/2,1)
     +add(4*coeff(fourier,w,m)/m*add((-1)^(j-1)/(2*j-1),j=1..m),m=1..4):
check("C2 wall gradient closed form",fromSide-7295/448+555*Catalan/32):
fromShell:=20*Pi*add((-1)^k*binomial(3,k)/(4+k)
       *hypergeom([-1/2,3/2,(4+k)/2],[2,(6+k)/2],1),k=0..3):
near("C2 wall gradient from spherical volume",21/(2*Pi)*fromSide,21/(2*Pi)*fromShell):
printf("PASS exact infinite-cylinder Appell and physical endpoint reductions\n"):
