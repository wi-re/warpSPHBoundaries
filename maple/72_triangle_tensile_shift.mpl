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
# Straddle changes of coordinates on the same physical face with dyadic
# offsets representable in both precisions. Evaluate the exact same line
# primitive throughout, including at the old cutovers.
bracket := proc(t)
    local i;
    i:=floor(evalf(2^20*t));
    return (i-1)/2^20,(i+2)/2^20
end proc:
heights:=[bracket(2*sqrt(32)/33),bracket(64/1025),bracket(32/257),bracket(1/15)]:
for q in [[0,0],[1/32,0],[-1/128,0],[-1/2,1/64],[-31/64,1/128],[1/64,9/64],
          [1/32,11/64],[3/64,11/64],[7/128,0],[61/1024,0],[0,161/1024],[1/8,0],
          seq([h*t,0],t in heights)] do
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
# At x=dx/2 the foot cuts the edge into unequal lengths 3h/8 and h/8.
# Include both orientations of a one-sided interval near the same face.
heights:=[bracket(sqrt(128*(1+32*3)*(32+3))/(8*(32^2-1))),
          bracket(24/1023),bracket(8/1023),
          bracket(sqrt(1024*(1+256*3)*(256+3))/(8*(256^2-1))),
          bracket(3/(8*sqrt(224))),bracket(1/(8*sqrt(224)))]:
# At either end of the floor, s1=s0+1/2 and x1=32*x0 at the transition.
# Using 2*s=x-d^2/x gives the height where the one-sided interval switches
# between a direct Euler trace and the difference of a log and an Euler prefix.
s0:=1/128:
x0:=(1+2*(1-1/32)*s0)/(32-1/32):
one_sided_heights:=[bracket(sqrt(x0*(x0-2*s0)))]:
for q in [[0,0],[dx/2,dx/2],[dx,dx/2],[2*dx,3*dx/2],
          [3*dx,dx/2],[3*dx,3*dx],[0,31*dx/8],[0,4*dx],[5*dx,dx],
          seq([dx/2,h*t],t in heights),
          seq([dx+h*t,0],t in [bracket(1/62)]),
          seq([-dx-h*t,0],t in [bracket(1/62)]),
          seq([dx+h*s0,h*t],t in one_sided_heights),
          seq([-dx-h*s0,h*t],t in one_sided_heights)] do
    mass:=line(c2,evalf(q[2]/h),evalf((-dx-q[1])/h),evalf((dx-q[1])/h)):
    printf("floor %.17g %.17g 0 %.20g\n",evalf(q[1]),evalf(q[2]),evalf(-7*mass/(Pi*5*h))):
    mass:=line(shape,evalf(q[2]/h),evalf((-dx-q[1])/h),evalf((dx-q[1])/h)):
    printf("floor_c4 %.17g %.17g 0 %.20g\n",evalf(q[1]),evalf(q[2]),evalf(-9*mass/(Pi*5*h))):
end do:
printf("PASS powered Wendland C4 triangle references\n"):
quit:
