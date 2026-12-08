# Solid fifth-power gradient for the periodic triangle, translated to put
# the flat face at x=0. Lengths are metres. Return inverse metres after
# dividing by W(0,h)^4.
restart:
Digits := 100:
w := (1-r)^6*(1+6*r+35*r^2/3):
shape := expand(w^5):
# Monomial antiderivatives from d(s*r^k)/ds. Independent of the Warp
# Bernstein contraction. Clip each actual edge to the circular support.
line := proc(profile,d,a,b)
    local lo,hi,c,R0,R1,mom,k;
    if abs(d)>=1 then return 0 end if;
    c:=sqrt(1-d^2); lo:=max(a,-c); hi:=min(b,c);
    if hi<=lo then return 0 end if;
    R0:=sqrt(d^2+lo^2); R1:=sqrt(d^2+hi^2);
    mom[0]:=hi-lo;
    if d=0 then mom[1]:=(hi*abs(hi)-lo*abs(lo))/2
    else mom[1]:=(hi*R1-lo*R0+d^2*(arcsinh(hi/abs(d))-arcsinh(lo/abs(d))))/2 end if;
    for k from 2 to 40 do mom[k]:=(hi*R1^k-lo*R0^k+k*d^2*mom[k-2])/(k+1) end do;
    return add(coeff(profile,r,k)*mom[k],k=0..degree(profile,r))
end proc:
h:=1/16:
verts:=[[-1/2,0],[0,-1/8],[0,1/8]]:
for q in [[0,0],[1/32,0],[-1/128,0],[-1/2,1/64],[-31/64,1/128],[1/64,9/64],
          [1/32,11/64],[3/64,11/64],[7/128,0],[61/1024,0],[0,161/1024],[1/8,0]] do
    gx:=0: gy:=0:
    for i to 3 do
        a:=verts[i]: b:=verts[irem(i,3)+1]:
        len:=sqrt((b[1]-a[1])^2+(b[2]-a[2])^2):
        tx:=(b[1]-a[1])/len: ty:=(b[2]-a[2])/len:
        lo:=((a[1]-q[1])*tx+(a[2]-q[2])*ty)/h:
        d:=((a[2]-q[2])*tx-(a[1]-q[1])*ty)/h:
        mass:=line(shape,evalf(d),evalf(lo),evalf(lo+len/h)):
        gx:=gx-ty*mass: gy:=gy+tx*mass:
    end do:
    printf("vector %.17g %.17g %.20g %.20g\n",evalf(q[1]),evalf(q[2]),evalf(9*gx/(Pi*5*h)),evalf(9*gy/(Pi*5*h))):
end do:
if normal(line(shape,0,-1,1)-2*int(shape,r=0..1))<>0 then error "centre-line primitive" end if:
# Delta-SPH experiment: H=4 dx, Core's 2D C4 scale, R=1/4.
# In the middle of the flat face these are the relative wall-shift terms.
qref:=1/(4*(2171239/1000000)):
for d in [0,1/16,1/8,1/4] do
    fifth:=line(shape,evalf(d),-1,1):
    ordinary:=line(expand(w),evalf(d),-1,1):
    printf("distance_dx=%g tensile_over_ordinary=%.10g\n",evalf(4*d),
           evalf(fifth/(20*subs(r=qref,w)^4*ordinary))):
end do:
# Contribution of one 2 dx floor edge directed to the left. The
# reference uses the tank support and signed outward normal (0,1).
dx:=1/64:
c2:=expand(((1-r)^4*(1+4*r))^5):
for q in [[0,0],[dx/2,dx/2],[dx,dx/2],[2*dx,3*dx/2],
          [3*dx,dx/2],[3*dx,3*dx],[0,31*dx/8],[0,4*dx],[5*dx,dx]] do
    mass:=line(c2,evalf(q[2]/h),evalf((-dx-q[1])/h),evalf((dx-q[1])/h)):
    printf("floor %.17g %.17g 0 %.20g\n",evalf(q[1]),evalf(q[2]),evalf(-7*mass/(Pi*5*h))):
    mass:=line(shape,evalf(q[2]/h),evalf((-dx-q[1])/h),evalf((dx-q[1])/h)):
    printf("floor_c4 %.17g %.17g 0 %.20g\n",evalf(q[1]),evalf(q[2]),evalf(-9*mass/(Pi*5*h))):
end do:
printf("PASS powered Wendland C4 triangle references\n"):
quit:
