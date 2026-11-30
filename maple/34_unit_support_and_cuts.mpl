restart:
read FileTools:-JoinPath([FileTools:-ParentDirectory(__FILE__), "cylinder_reference.mpl"]):
check:=proc(label,residual)
    local v;
    if has(residual,{Int,int}) or indets(residual,float)<>{} then error "unevaluated %1",label end if;
    v:=simplify(residual);
    if not evalb(v=0) then error "%1: %2",label,v end if;
end proc:

# Physical monomial h^(-d)*(r/h)^n. Derive profiles by differentiation
# before substitution, independently of a table of restoration exponents.
for d in [2,3] do
 for n from 1 to 8 do
    W:=r^n/h^(d+n):
    inputs:=[W,-diff(W,r)/r,diff(W,r$2),diff(W,r$2)+(d-1)*diff(W,r)/r,
       (diff(W,r$2)-diff(W,r)/r)/r^2,diff(W,r)/r^3,diff(W,r$2)/r^2]:
    ell:=[0,2,2,2,4,4,4]:
    for j to nops(inputs) do for m in [d-1,d] do
        check("dimensional restoration",normal(h^(m+a)*subs(r=h*t,inputs[j])
              -h^(a+m-d-ell[j])*subs({r=t,h=1},inputs[j])) assuming h>0);
    end do end do;
 end do;
end do:
for k from 0 to 5 do for p from -5 to 7 do
    primitive:=CylinderReference:-AxialPrimitive(k,p,u,z):
    check("signed axial endpoints",simplify(diff(primitive,z)-z^k*(u+z^2)^(p/2)) assuming u>0,z::real);
end do end do:
for i from 0 to 5 do for j from 0 to 4 do
    angle:=CylinderReference:-AngularMoment(i,j,v):
    check("angular endpoints",simplify(diff(angle,v)
        -cos(v)^i*(sin(v)^j+(-sin(v))^j),trig));
    check("empty arc",subs(v=0,angle));
end do end do:

# R=3/5. Up to z=4/5 the section is the full cylinder disc, then a
# shrinking ball disc. Horizontal rings independently integrate x^2 z^k r^p.
for k from 0 to 2 do for p in [0,2] do
    slice:=unapply(Pi/2*int(u*(u+z^2)^(p/2),u=0..S),S);
    ref:=int(z^k*slice(9/25),z=-1/5..4/5)+int(z^k*slice(1-z^2),z=4/5..9/10);
    check("coaxial finite cap and side",CylinderReference:-CoaxialMoment([2,0,k],p,
          [0,1],3/5,[-1/5,9/10])-ref);
end do end do:
# Coaxial hemisphere, both knots included separately, singular profile times
# spatial factors. In spherical coordinates int e_z^2 dOmega = 2*Pi/3.
check("split knot and angular tensor",
  add(CylinderReference:-CoaxialMoment([0,0,2],-2,bounds,2,[0,2]),
      bounds in [[0,1/2],[1/2,1]])-2*Pi/9):
check("empty caps",CylinderReference:-CoaxialMoment([0,0,0],0,[0,1],2,[2,3])):
check("odd transverse",CylinderReference:-CoaxialMoment([1,0,0],0,[0,1],2,[-1,1])):
# Offset rim d=R=1/2, H=1, caps [0,c], 0<c<1. The angular width is
# 2*acos(sqrt(u)). Differentiation in c leaves the cap area times c^k;
# the two moving-boundary terms must cancel even for an odd axial moment.
threshold:=1-c^2:
capU:=u*arccos(sqrt(u))+(arcsin(sqrt(u))-sqrt(u*(1-u)))/2:
check("area radial primitive",simplify(diff(capU,u)-arccos(sqrt(u))) assuming u>0,u<1):
# Independent x-slices of the lens meet at x=t^2 with t=sqrt(1-c^2).
# Move the unit sphere section radius t; its exposed arc covers angles
# -acos(t)..acos(t) on the transverse circle. Both areas vanish at t=0.
check("cap area shape derivative",simplify(diff(subs(u=t^2,capU),t)
      -2*t*arccos(t)) assuming t>0,t<1):
check("zero cap area at t=0",subs(u=0,capU)):
for k from 0 to 2 do
    foot:=(c^(k+1)-(1-threshold)^((k+1)/2))/(k+1);
    check("rim moving terms cancel",simplify(foot) assuming c>0);
    # At c=0 the constant-height column has zero length and threshold=1.
    check("initial column",subs(c=0,c^(k+1)));
end do:
# At c=3/5 compare to Cartesian circular-segment primitives at x=16/25.
# A rotation of the rim angle gives asin(7/25)=2*asin(4/5)-Pi/2.
tval:=4/5: cutX:=tval^2:
lensX:=int(2*sqrt(x-x^2),x=0..cutX)+int(2*sqrt(tval^2-x^2),x=cutX..tval):
areaDiff:=simplify(lensX-subs(u=cutX,capU)):
areaDiff:=subs(arcsin(7/25)=2*arcsin(4/5)-Pi/2,areaDiff):
check("offset cap Cartesian lens",simplify(areaDiff,trig)):

# Fixed-height endpoint basis. These cover signed caps on both sides
# of the query, the new branch pole and rationalization of the logarithm.
for height in [2/3,-3/7] do
    check("fixed cap log seed",simplify(diff(arcsinh(height/sqrt(u)),u)
          +height/(2*u*sqrt(u+height^2))) assuming u>0);
    check("fixed cap angle seed",simplify(diff(arctan(height/sqrt(u)),u)
          +height/(2*sqrt(u)*(u+height^2))) assuming u>0);
end do:
Q:=(u-a)*(b-u)*(u+c^2):
for n from 1 to 5 do
    numerator:=normal(diff(Q,u)/2/(u+c^2)^n-n*Q/(u+c^2)^(n+1));
    check("branch pole elimination",limit(numerator*(u+c^2)^n,u=-c^2)
          -(1/2-n)*subs(u=-c^2,diff(Q,u)));
end do:
change:=(a+b*t^2)/(1+t^2):
check("rational rim measure",normal(diff(change,t)^2/((change-a)*(b-change))-4/(1+t^2)^2)):
# Independent volume versus both signed cap fluxes for the axial gradient.
# The support contains this offset finite cylinder, so the full circles
# carry W=(1-r^2)^2 and the side has zero axial normal.
R:=1/3: d:=1/5: cl:=-1/4: cu:=1/2:
radial2:=d^2+2*d*s*cos(v)+s^2:
capTrace:=unapply(int(int(expand((1-radial2-Z^2)^2*s),v=0..2*Pi),s=0..R),Z):
bulkG:=int(4*z*(Pi*R^2*(1-z^2)-Pi*R^2*(d^2+R^2/2)),z=cl..cu):
check("both signed cap forces",bulkG-capTrace(cl)+capTrace(cu)):
if not is(bulkG>0) then error "missing axial cap load" end if:

# A finite one-ended rim gives a nonzero axial moment. Compare axial
# columns and side traces to independent horizontal sections.
capHeight:=3/5: switchU:=1-capHeight^2:
columnZ:=(capHeight^2*subs(u=switchU,capU)+int((1-u)*arccos(sqrt(u)),u=switchU..1))/2:
horizontalArea:=Pi/4+(1/2-z^2)*arcsin(z)-z*sqrt(1-z^2)/2:
rimDiff:=simplify(columnZ-int(z*horizontalArea,z=0..capHeight)):
check("offset finite cylinder axial moment",subs(arccos(4/5)=arcsin(3/5),
      arcsin(4/5)=Pi/2-arcsin(3/5),rimDiff)):
for k from 0 to 1 do
    switchPhi:=2*arccos(capHeight);
    sideColumns:=(switchPhi*capHeight^(k+1)+int(cos(phi/2)^(k+1),phi=switchPhi..Pi))/(k+1);
    sideSlices:=2*int(z^k*arccos(z),z=0..capHeight);
    check("offset side surface and cap clipping",simplify(sideColumns-sideSlices,trig));
end do:
# Strict approach intervals and the formerly implicit negative-strain case.
for test in [[2,0,[0,1]],[-2,0,[]],[0,0,[]],[1,2,[0,1/2]],
             [-1,-2,[1/2,1]],[-2,1,[]],[2,-1,[0,1]],[1,1,[0,1]]] do
 if CylinderReference:-ApproachInterval(0,1,test[1],test[2])<>test[3] then error "ray gate %1",test end if;
end do:
# Compact 3D Wendland C2. A z-directed relative translation and isotropic
# strain give z-r^2>0, a diameter-one ball. Compare projected axial force
# by radial rays (r<mu) and horizontal annuli (z<r<sqrt(z)).
W:=21/(2*Pi)*(1-r)^4*(1+4*r):
kp:=normal(diff(W,r)/r^3):
# Assemble the five physical profiles on the capped slab 0<z<1/2.
# The reference integrates horizontal annuli with r dr rather than
# the meridian shell primitive used by CoaxialMoment.
for row in [[0,W],[1,-diff(W,r)/r],[0,diff(W,r$2)],
            [2,kp],[2,diff(W,r$2)/r^2]] do
    k,radialKernel:=op(row);
    radialPrimitive:=int(expand(r*radialKernel),r);
    slices:=2*Pi*int(z^k*(subs(r=1,radialPrimitive)-subs(r=z,radialPrimitive)),z=0..1/2);
    poly:=expand(radialKernel);
    byShell:=0;
    for p from ldegree(poly,r) to degree(poly,r) do
        coef:=coeff(poly,r,p);
        if coef<>0 then
            byShell:=byShell+coef*CylinderReference:-CoaxialMoment([0,0,k],p,[0,1],2,[0,1/2]);
        end if;
    end do;
    check("assembled five capped C2 profiles",byShell-slices);
    if not is(slices<>0) then error "missing capped C2 signal" end if;
end do:
rayForce:=2*Pi*int(int(expand(r^2*(r*mu)*(r*mu-r^2)*kp),r=0..mu),mu=0..1):
slicePrimitive:=int(expand(r*z*(z-r^2)*kp),r):
sliceIntegrand:=simplify(subs(r=sqrt(z),slicePrimitive)-subs(r=z,slicePrimitive)) assuming z>0:
sliceForce:=2*Pi*int(sliceIntegrand,z=0..1):
check("affine approach integrated C2 force",rayForce-sliceForce):
check("unit strain reference value",rayForce+35/36):
if not is(rayForce<0) then error "missing approach force signal" end if:
# A real cap at z=1/4 now cuts that straining-wall domain. The active
# ray endpoint switches from mu to 1/(4*mu) at mu=1/2.
rayPrimitive:=int(expand(r^2*(r*mu)*(r*mu-r^2)*kp),r):
rayPrimitive:=rayPrimitive-subs(r=0,rayPrimitive):
capForce:=2*Pi*(int(subs(r=mu,rayPrimitive),mu=0..1/2)
               +int(subs(r=1/(4*mu),rayPrimitive),mu=1/2..1)):
check("affine force clipped by a physical cap",capForce-2*Pi*int(sliceIntegrand,z=0..1/4)):
if not is(rayForce<capForce) or not is(capForce<0) then error "inactive cap in force check" end if:
# A rigid angular velocity contributes zero to the gate and contracted force.
spin:=[ay*z-az*y,az*x-ax*z,ax*y-ay*x]:
check("rigid spin",expand(x*spin[1]+y*spin[2]+z*spin[3])):
# Meridian stereographic directions and solid angle for the oblique cut.
e:=[2*v*(1-t^2),4*v*t,(1-v^2)*(1+t^2)] /~ ((1+v^2)*(1+t^2)):
check("unit direction",normal(add(e[i]^2,i=1..3)-1)):
check("meridian area",normal(-diff(e[3],v)*2/(1+t^2)-8*v/((1+v^2)^2*(1+t^2)))):
# Off-axis side hit in a meridian and a non-axis-aligned pressure plane.
# The radial substitution must reproduce both defining surfaces.
horizontal:=(1-t^2)/(1+t^2):
sideDistance:=ds*horizontal+sqrt(rs^2-ds^2*(1-horizontal^2)):
rayEnd:=sideDistance*(1+v^2)/(2*v):
check("meridian cylinder endpoint",normal((rayEnd*e[1]-ds)^2+(rayEnd*e[2])^2-rs^2)):
rayEnd:=-p0/(2*e[1]-3*e[2]+e[3]):
check("meridian oblique plane endpoint",normal(p0+rayEnd*(2*e[1]-3*e[2]+e[3]))):
printf("PASS unit support, cap moments and one-sided contractions\n"):
