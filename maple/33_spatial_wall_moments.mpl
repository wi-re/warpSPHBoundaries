# Exact 3D reductions, no numeric integration. Run with
# bash maple/verify_scripts.sh 22_mesh3d 23_radial_terms_3d 33_spatial_wall_moments
restart:
check := proc(label, residual)
    local v;
    if has(residual, Int) or indets(residual,float)<>{} then error "unevaluated check: %1",label end if;
    v := simplify(residual);
    if not evalb(v=0) then error "%1: %2",label,v end if;
end proc:

# In-plane angular modes and the radial mean, including the logarithm.
for orders in [[3,1],[1,3],[1,0]] do
    i,j := op(orders);
    angularTerm := (x+I*y)^i*(x-I*y)^j;
    check("planar angular flux",(-y*diff(angularTerm,x)+x*diff(angularTerm,y))/(I*(i-j))-angularTerm);
end do:
for p in [-3,-2,-1,0,1,2,5] do for k from 0 to 3 do
    kernel := expand((r^2-A^2)^k*r^(p+1));
    meanPrimitive := int(kernel,r);
    check("face mean flux",diff(meanPrimitive,r)-kernel);
end do end do:
check("exceptional log edge",diff(ln(t^2+A^2+w^2),t)/2-t/(t^2+A^2+w^2)):
# Differentiate the dilogarithmic primitive in the real branch B<t<A.
# Rewriting its log constant with positive lengths avoids complex log cuts.
primitive := ln(A-B)*ln(t-B)-polylog(2,(t-B)/(A-B)):
derivative := simplify(diff(primitive,t)):
check("dilogarithm primitive",simplify(derivative-ln(A-t)/(t-B),ln) assuming B<t,t<A):
# Projected tensor z^2/r^2 on the tetrahedron with z=1 base triangle
# (0,0),(L,0),(0,L). Compare derivatives in L of its single log-edge
# formula and the Cartesian base integral after scaling x,y by z.
edgeLog := ln(1+L^2*(1+t^2)/2)/(6*(1+t^2)):
xx := L*(1+t)/2:
edgeSlice := (L/2)/(3*(1+xx^2+(L-xx)^2)):
check("tensor tetrahedron derivative",diff(edgeLog,L)-edgeSlice):
check("tensor tetrahedron initial value",subs(L=0,edgeLog)):
# x^2=L^2/(2+L^2). Differentiate the definite shape moment's
# integrand and evaluate its elementary t-primitive at both endpoints.
shapeIntegrand := ln((1+x^2*t^2)/(1-x^2))/(6*(1+t^2)):
shapePrimitive := arctan(x*t)/(3*(1-x^2)):
check("shape derivative",diff(shapeIntegrand,x)-diff(shapePrimitive,t)):
check("definite shape derivative",subs(t=1,shapePrimitive)-subs(t=-1,shapePrimitive)
      -2*arctan(x)/(3*(1-x^2))):
check("elementary obstruction residue",residue(2/(3*(1-x^2))-k/(1+x^2),x=1)+1/3):
rr := sqrt(x^2+y^2+z^2):
for n in [1,2,3,5] do
    check("mixed Hessian",diff(rr^n,x,y)-n*(n-2)*x*y*rr^(n-4));
    check("3D Laplacian",diff(rr^n,x$2)+diff(rr^n,y$2)+diff(rr^n,z$2)-n*(n+1)*rr^(n-2));
end do:

# Assemble polynomial volume flux from triangles, or a fan on any planar face.
# A local Cartesian origin is the query. jac is the outward vector area
# density in affine triangle coordinates, so no normalized normals enter.
dot3 := (v,w) -> v[1]*w[1]+v[2]*w[2]+v[3]*w[3]:
cross3 := (v,w) -> [v[2]*w[3]-v[3]*w[2],v[3]*w[1]-v[1]*w[3],v[1]*w[2]-v[2]*w[1]]:
faceFlux := proc(vertices,f,m,p)
    local a,b,c,i,jac,yy,t,v,total;
    a := vertices[1]; total := 0;
    for i from 2 to nops(vertices)-1 do
        b := vertices[i] -~ a; c := vertices[i+1] -~ a;
        jac := cross3(b,c); yy := a +~ (t *~ b) +~ (v *~ c);
        total := total+dot3(a,jac)/(m+p+3)*int(int(expand(
                    subs(x=yy[1],y=yy[2],z=yy[3],f)),v=0..1-t),t=0..1);
    end do;
    return total;
end proc:
tetFlux := proc(vertices,f,m,p)
    local a,b,c,d,orient,face;
    a,b,c,d := op(vertices);
    orient := signum(dot3(b -~ a,cross3(c -~ a,d -~ a)));
    return orient*add(faceFlux(face,f,m,p),face in [[a,c,b],[a,b,d],[a,d,c],[b,c,d]]);
end proc:
shift := [1/4,-1/3,2/5]:
box := map(v -> v +~ shift,[[0,0,0],[1,0,0],[1,1,0],[0,1,0],
                            [0,0,1],[1,0,1],[1,1,1],[0,1,1]]):
faces := [[1,4,3,2],[5,6,7,8],[1,2,6,5],[2,3,7,6],[3,4,8,7],[4,1,5,8]]:
# Six tets share the body diagonal 1--7.
ring := [2,3,4,8,5,6,2]:
for row in [[0,0,0,0],[1,1,0,2],[1,0,2,4]] do
    i,j,k,p := op(row); m := i+j+k; f := x^i*y^j*z^k*(x^2+y^2+z^2)^(p/2);
    boundary := add(faceFlux(map(v -> box[v],idx),f,m,p),idx in faces);
    cells := add(tetFlux([box[1],box[ring[l]],box[ring[l+1]],box[7]],f,m,p),l=1..6);
    direct := int(int(int(f,x=shift[1]..shift[1]+1),y=shift[2]..shift[2]+1),z=shift[3]..shift[3]+1);
    check("hexahedral skin against Cartesian volume",boundary-direct);
    check("tetrahedra against oriented skin",cells-boundary);
end do:
# Integrate the signed solid-angle density on one cube face from the centre.
rectangleOmega := arctan(x*y/(a*sqrt(a^2+x^2+y^2))):
check("signed face solid-angle density",diff(rectangleOmega,x,y)
      -a/(a^2+x^2+y^2)^(3/2)):
corner := unapply(subs(a=1,rectangleOmega),x,y):
faceOmega := corner(1,1)-corner(-1,1)-corner(1,-1)+corner(-1,-1):
check("outward cube winding",6*faceOmega/(4*Pi)-1):
check("open cube generalized winding",5*faceOmega/(4*Pi)-5/6):
# Tet x,y,z>=0, x+y+z<=2h: unit-direction support is a full octant,
# because its opposite face is at 2h/sqrt(3)>h. G_x from angular volume
# versus the exposed quadrant of the planar x=0 face.
W := 21/(2*Pi*h^3)*(1-r/h)^4*(1+4*r/h):
check("octant C2 occupancy",Pi/2*int(r^2*W,r=0..h)-1/8):
check("octant C2 gradient",-Pi/4*int(r^2*diff(W,r),r=0..h)-Pi/2*int(r*W,r=0..h)):
check("3D linear cone mass",4*Pi*int(r^2*3*(1-r/h)/(Pi*h^3),r=0..h)-1):

# Active affine pressure p0-X on the unit simplex, 0<p0<1. Use W=r^2/2
# on this entire interior patch, so the query kernel gradient along X is -X.
# The area of the moving triangular face X=p0 is (1-p0)^2/2.
forceP := int(-(p0-x)*x*(1-x)^2/2,x=0..p0):
check("positive pressure active moment",diff(forceP,p0)+int(x*(1-x)^2/2,x=0..p0)):
check("moving plane surface measure",diff(forceP,p0$2)+p0*(1-p0)^2/2):
# A genuinely two-angle approach boundary, parametrized rationally. Its
# vector area has radial projection r_*^3 times the sphere area density.
es := [2*v/(1+v^2+w^2),2*w/(1+v^2+w^2),(1-v^2-w^2)/(1+v^2+w^2)]:
cut := (es[1]+es[3])/(es[1]^2+2*es[2]^2+3*es[3]^2):
yy := cut *~ es:
check("affine approach quadric",yy[1]+yy[3]-yy[1]^2-2*yy[2]^2-3*yy[3]^2):
check("radial quadric surface density",normal(dot3(yy,cross3(map(diff,yy,v),map(diff,yy,w)))
      -cut^3*4/(1+v^2+w^2)^2)):

# Cylinder axial powers. The derivative identity holds for positive and
# negative orders and the independent seeds fix the constants at Z=0.
for n from -13 to 13 do
    check("axial recurrence",diff(Z*(u+Z^2)^(n/2),Z)
          -(n+1)*(u+Z^2)^(n/2)+n*u*(u+Z^2)^((n-2)/2));
end do:
check("axial log seed",simplify(diff(arcsinh(Z/sqrt(u)),Z)-1/sqrt(u+Z^2)) assuming u>0,Z>0):
check("axial angle seed",diff(arctan(Z/sqrt(u))/sqrt(u),Z)-1/(u+Z^2)):
check("negative odd axial power",diff(Z/(u*sqrt(u+Z^2)),Z)-(u+Z^2)^(-3/2)):
for k from 0 to 4 do
    check("axial polynomial weight",add(binomial(k,j)*(-u)^(k-j)*(u+Z^2)^j,j=0..k)-Z^(2*k));
end do:
# Write acosh(H/sqrt(u)) as a real logarithm and atan as acos for H>sqrt(u).
LH := ln((H+sqrt(H^2-u))/sqrt(u)): TH := arccos(sqrt(u)/H):
check("log reduction",diff(LH,u)+H/(2*u*sqrt(H^2-u))):
check("log knot derivative",diff(LH,H)-1/sqrt(H^2-u)):
check("angle reduction",simplify(diff(TH,u)+1/(2*sqrt(u)*sqrt(H^2-u))) assuming H>0,u>0,u<H^2):
check("angle knot derivative",simplify(diff(TH,H)-sqrt(u)/(H*sqrt(H^2-u))) assuming H>0,u>0,u<H^2):
check("projected linear radial power",simplify(diff(Z*sqrt(u+Z^2)+u*arcsinh(Z/sqrt(u)),Z)
      -2*sqrt(u+Z^2)) assuming u>0,Z>0):
check("cylinder log coefficient",int(cos(v)*(d^2+R^2-2*d*R*cos(v)),v=0..Pi)/Pi+d*R):
# The conic and elliptic differentials used for both integrations by parts.
DD := (u-a)*(b-u):
for j from 0 to 4 do
    check("log weight polynomial reduction",diff(u^j*sqrt(DD),u)*sqrt(DD)
          -j*u^(j-1)*DD-u^j*diff(DD,u)/2);
end do:
curvePoly := expand(DD*(H^2-u)):
for n from -5 to 5 do
    check("three ordinary cylinder seeds",expand(n*u^(n-1)*curvePoly+u^n*diff(curvePoly,u)/2)
          -add(coeff(curvePoly,u,i)*(n+i/2)*u^(n+i-1),i=0..3));
end do:
# Coaxial cylinder of radius 3 inside a support ball of radius 5.
# Transverse disc with axial endpoints vs horizontal sections of the ball.
for k from 0 to 1 do
    axial := 4*Pi/(2*k+1)*int(s*(25-s^2)^(k+1/2),s=0..3);
    horizontal := 2*Pi*(int(9*z^(2*k),z=0..4)+int(z^(2*k)*(25-z^2),z=4..5));
    check("coaxial volume and axial second moment",axial-horizontal);
end do:
# Off-axis unit sphere and cylinder d=R=1/2. Compare direct transverse
# columns with the homogeneous divergence flux on sphere and physical side.
columns := 2*int(2/3*(1-sin(v)^3),v=0..Pi/2):
solidAngle := 4*int(1-sin(v),v=0..Pi/2):
side := int((1-cos(v))*cos(v/2)/2,v=-Pi..Pi):
check("off-axis volume from two boundaries",(solidAngle+side)/3-columns):
check("off-axis volume exact value",columns-(2*Pi/3-8/9)):
# Independent horizontal-slice endpoint formula used by the Warp comparison.
read "maple/cylinder_volume_reference.mpl":
check("horizontal slices at the Viviani intersection",CylinderVolume(1/2,1/2)-columns):
check("horizontal slices at the coaxial intersection",CylinderVolume(3/5,0)-4*Pi*(1-(4/5)^3)/3):
check("horizontal slices at exterior tangency",CylinderVolume(3/10,13/10)):
check("horizontal slices at interior tangency",CylinderVolume(13/10,3/10)-4*Pi/3):
# Generic d=2,R=1,H=2 lateral surface area: transform the axial thickness
# with t=sqrt(8/3)*sin(phi/2) and differentiate its elliptic antiderivative.
modulus := sqrt(3/8):
F := EllipticF(t,modulus): EE := EllipticE(t,modulus):
lateral := 8*sqrt(3)*modulus*(F-(F-EE)/modulus^2):
jacobian := 8*sqrt(3)*modulus*sqrt(1-t^2)/sqrt(1-modulus^2*t^2):
check("nondegenerate lateral patch",simplify(diff(lateral,t)-jacobian) assuming t>0,t<1):
check("lateral patch initial value",subs(t=0,lateral)):
printf("PASS planar solids and uncapped cylinder moment reductions\n"):
