# Solid infinite cylinder, unit-support Wendland2 contact gradient.
restart:
read "maple/cylinder_reference.mpl":
Digits := 65:
check := proc(label,residual)
    if not evalb(simplify(residual)=0) then error "%1: %2",label,residual end if;
end proc:

normalization := 21/(2*Pi):
kernel := (1-r)^4*(1+4*r):
check("Wendland2 radial derivative",diff(kernel,r)+20*r*(1-r)^3):
axial := expand(add((-1)^j*binomial(3,j)
                    *CylinderReference:-AxialPrimitive(0,j,u,z),j=0..3)):
check("projected derivative",simplify(subs(z=sqrt(1-u),axial)
      -(2+13*u)*sqrt(1-u)/8+3*u*(u+4)*arcsinh(sqrt(1-u)/sqrt(u))/8)
      assuming 0<u,u<1):

# Factor the projected profile at support tangency before forming its integral.
projected := (15-13*v)/8-3*(1-v)*(5-v)*arctanh(sqrt(v))/(8*sqrt(v)):
check("three vanishing axial coefficients",convert(series(projected,v=0,3),polynom)):
coefficientAt := k -> 6*(k+1)/((2*k+3)*(2*k+5)*(2*k+7)):
check("factored axial coefficients",coefficientAt(k)
      +3/8*(5/(2*k+7)-6/(2*k+5)+1/(2*k+3))):
check("Gauss coefficient ratio",coefficientAt(k+1)/coefficientAt(k)-(k+2)*(k+3/2)/((k+1)*(k+9/2))):
check("leading clipped gradient factor",simplify(coefficientAt(0)*Beta(3/2,9/2)-Pi/640)):

# The finite Laurent numerator for the integration-by-parts gradient.
# The nonconstant conic primitive has zero physical boundary value after
# multiplication by the logarithm, including the on-side limit.
reduced := proc(a,b)
    local t,u,P,Q,S,k,term,logMean;
    u:=a+(b-a)*t;
    P:=t*(1-t)*(2+13*u)/2;
    Q:=expand(-3*t*(1-t)*u*(u+4)/2);
    S:=0;
    for k from 3 by -1 to 0 do
        term:=-coeff(Q,t,k+1)/(k+1);
        S:=S+term*t^k;
        Q:=expand(Q-term*((k+1/2)*t^k-(k+1)*t^(k+1)));
    end do;
    logMean:=Q;
    return [normal((1-u)*P+(b-a)*t*(1-t)*S/(2*u)),logMean,t];
end proc:

# The two endpoint contributions, unscaled. The elliptic periods below
# use Maple's complete ordinary Gauss and Legendre functions.
endpoints := proc(d,R)
    local a,b,U,v,w,m,A,parts,ratio,t,x,P,j,base,algebraic,weighted;
    a:=(d-R)^2; b:=(d+R)^2; U:=min(1,b);
    v:=U-a; w:=max(1,b)-a; m:=v/w; ratio:=v/(b-a);
    parts:=reduced(a,b); t:=parts[3];
    A:=normal(subs(t=ratio*x,parts[1]));
    if m=1 then
        algebraic:=int(normal(A/(1-x))/sqrt(x),x=0..1)/sqrt(w);
    else
        P:=quo(numer(A),denom(A),x);
        algebraic:=add(coeff(P,x,j)*Beta(j+1/2,1/2)
              *hypergeom([1/2,j+1/2],[j+1],evalf(m)),j=0..degree(P,x))/sqrt(w);
        base:=normal((A-P)*(a+v*x));
        if base<>0 then
            if degree(base,x)<>0 or a=0 then error "unexpected pole" end if;
            algebraic:=algebraic+2*base*EllipticPi(-v/a,sqrt(m))/(a*sqrt(w));
        end if;
    end if;
    weighted:=parts[2]*CylinderReference:-InfiniteWeight("log",d,R,1);
    return [evalf(algebraic),evalf(weighted)];
end proc:

# Independent analytic volume oracle. Integrate the transverse polar
# angle of X*K1 directly on occupied transverse circles, giving
# integral cos(gamma) dgamma=sqrt(D)/(d*sqrt(u)). Full circles give
# zero. On the residual interval, integrate the positive exact axial
# power coefficients by Euler beta moments. The series is offline.
volumeOracle := proc(d,R,n)
    local a,b,delta,width,x,q,k,factor,coefficient,term,total,tail;
    a:=(d-R)^2; b:=(d+R)^2; delta:=1-a; width:=b-a;
    total:=0;
    for k from 0 to n-1 do
        coefficient:=6*(k+1)/((2*k+3)*(2*k+5)*(2*k+7));
        if b>=1 then
            x:=delta/width;
            term:=evalf(delta^(k+5)*sqrt(width)*Beta(3/2,k+9/2))
                  *hypergeom([-1/2,3/2],[k+6],evalf(x));
        else
            q:=width/delta;
            term:=evalf(width^2*delta^(k+7/2)*Beta(3/2,3/2))
                  *hypergeom([-k-7/2,3/2],[3],evalf(q));
        end if;
        total:=total+coefficient*term;
    end do;
    # The positive coefficients are bounded by 2/35, and sqrt(D)<=width/2.
    factor:=20*normalization/d;
    tail:=factor*(2/35)*delta^(n+7/2)/(1-delta)*width/2*(min(1,b)-a);
    return [evalf(factor*total),evalf(tail)];
end proc:

for location in [
    ["clipped",5/4,1/2], ["whole",1/16,13/16],
    ["grazing",3/2-1/256,1/2], ["near-axis",1/1024,3/4],
    ["radius-2",2+3/4,2], ["radius-16",16+3/4,16],
    ["radius-128",128+3/4,128], ["radius-512",512+3/4,512]
] do
    caseName,d,R:=op(location);
    terms:=endpoints(d,R);
    scale:=80*d*R^2*normalization;
    G:=scale*add(vv,vv in terms);
    control,tail:=op(volumeOracle(d,R,96));
    if not is(abs(G-control)<tail+10^(-50)) or not is(G>0) then
        error "%1 physical gradient: endpoint %2, volume %3, tail %4",caseName,G,control,tail;
    end if;
    condition:=add(abs(vv),vv in terms)/abs(add(vv,vv in terms));
    printf("%s G=%a split condition=%a scale=%a\n",
           caseName,evalf[10](G),evalf[6](condition),evalf[6](condition*G));
    printf("ROW %s %.48e %.48e %.48e %.48e %.48e %.48e %.48e\n",
           caseName,evalf(d),evalf(R),control,terms[1],terms[2],
           evalf(reduced((d-R)^2,(d+R)^2)[2]),evalf(scale));
end do:

terms:=endpoints(1/2,1/2):
G:=10*normalization*add(vv,vv in terms):
reference:=normalization*(7295/448-555*Catalan/32):
if not is(abs(evalf(G-reference))<10^(-50)) then error "on-side tangency gradient" end if:
printf("PASS infinite-cylinder Wendland2 gradient endpoints and independent volume controls\n"):
