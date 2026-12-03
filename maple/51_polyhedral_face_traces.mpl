restart:
read "maple/polyhedral_reference.mpl":
check := proc(label,actual,expected)
    local residual,precision;
    if has(actual,{Int,int}) or indets(actual,float)<>{} then error "inexact or unevaluated %1",label end if;
    for precision in [55,95] do
        residual := evalf[precision](actual-expected);
        if not type(residual,realcons) or not evalb(abs(residual)<10^(-precision+10)) then
            error "%1: actual %2 expected %3",label,evalf(actual),evalf(expected)
        end if;
    end do;
end proc:
C3 := table(["Wendland2"=21/(2*Pi),"Wendland4"=495/(32*Pi),"Wendland6"=1365/(64*Pi),
    "CubicSpline"=16/Pi,"QuarticSpline"=15625/(512*Pi),"QuinticSpline"=2187/(40*Pi),"B7"=5764801/(61440*Pi)]):
big := [[-5,-4,0],[5,-4,0],[0,5,0]]:
octant := [[0,0,0],[4,0,0],[0,4,0],[0,0,4]]:
for profileName in kernelNames do
    spec := profiles[profileName];
    for height in {0,1/4,op(spec[2])} do
        traces := PolyhedralReference:-FaceTraces(big,[0,0,height],1,profileName);
        lo := 0; disk := 0; weight := 0;
        for hi in spec[2] do
            w := C3[profileName]*spec[3](q,(lo+hi)/2);
            if height<hi then disk := disk+2*Pi*int(q*w,q=max(height,lo)..hi) end if;
            if lo<=height and height<hi then weight := subs(q=height,w) end if;
            lo := hi;
        end do;
        check("whole disk W",traces[1],disk);
        check("whole disk K1",traces[2],2*Pi*weight);
        if height=0 then
            oct := PolyhedralReference:-TetMoments(octant,[0,0,0],1,profileName);
            for j to 3 do check("octant G",oct[1][j],disk/4) end do;
            check("octant L",oct[2],0);
            lo := 0; radial := 0;
            for hi in spec[2] do
                radial := radial+int(C3[profileName]*r^3*spec[3](r,(lo+hi)/2),r=lo..hi);
                lo := hi;
            end do;
            for j to 3 do check("octant first value moment",oct[3][j],Pi*radial/4) end do;
        end if;
    end do;
    printf("PASS disk, knots and tetrahedron octant: %s\n",profileName);
end do:

# Independent Cartesian simplex integration. The entire oblique tetrahedron
# lies in B7's central polynomial, so both profiles and their derivatives
# are polynomials in x,y,z. Use nonunit support and a translated query.
vertices := [[1,2,3],[5,4,2],[2,6,4],[4,1,8]]:
query := [1/2,3/2,5/2]: h := 64:
coords := [x,y,z]: y2 := add(coords[i]^2,i=1..3):
W := C3["B7"]/h^3*(3364/16807-660/343*y2/h^2+60/7*y2^2/h^4-20*y2^3/h^6):
K1 := -2*C3["B7"]/h^5*(-660/343+120/7*y2/h^2-60*y2^2/h^4):
e := [seq(vertices[j]-~vertices[1],j=2..4)]:
uv := [u,v,t]: base := vertices[1]-~query:
mapvars := proc(n)
    local i,j;
    return {seq(coords[i]=base[i]+add(uv[j]*e[j][i],j=1..n),i=1..3)};
end proc:
cartesianIntegral := proc(f,n)
    local p;
    p := expand(subs(mapvars(n),f));
    if n=2 then return int(int(p,v=0..1-u),u=0..1) end if;
    return int(int(int(p,t=0..1-u-v),v=0..1-u),u=0..1);
end proc:
jacA := LinearAlgebra:-Norm(LinearAlgebra:-CrossProduct(Vector(e[1]),Vector(e[2])),2):
jacV := abs(LinearAlgebra:-Determinant(Matrix(e))):
face := PolyhedralReference:-FaceTraces(vertices[1..3],query,h,"B7"):
check("oblique face W",face[1],jacA*cartesianIntegral(W,2)):
check("oblique face K1",face[2],jacA*cartesianIntegral(K1,2)):
for cell in [vertices,[vertices[2],vertices[1],vertices[3],vertices[4]]] do
    tet := PolyhedralReference:-TetMoments(cell,query,h,"B7");
    for j to 3 do check("oblique tet gradient",tet[1][j],-jacV*cartesianIntegral(diff(W,coords[j]),3)) end do;
    for j to 3 do check("oblique tet first moment",tet[3][j],jacV*cartesianIntegral(coords[j]*W,3)) end do;
    check("oblique tet Laplacian",tet[2],jacV*cartesianIntegral(add(diff(W,coords[j]$2),j=1..3),3));
end do:
# Radius intersects the two legs of the right triangle. At an edge or
# vertex, its occupied face is exactly a half disk or a quarter disk.
for entry in [[[0,0,0],1/4],[[2,0,0],1/2]] do
    traces := PolyhedralReference:-FaceTraces(octant[1..3],entry[1],1,"Wendland2");
    check("edge/vertex W",traces[1],entry[2]*3/2);
    check("edge/vertex K1",traces[2],entry[2]*21);
end do:
printf("PASS oblique Cartesian face and volume, orientation, coplanar limits\n"):

# Independent polar cap in the coplanar face x >= b. At radius r its angle
# is 2*arccos(b/r). Integration by parts leaves ordinary line monomials
# after t=sqrt(r^2-b^2), without any face flux or tetrahedron assembly.
capEndpoint := proc(A,r,b,q)
    local k,t;
    t := sqrt(r^2-b^2);
    return 2*subs(q=r,A)*arccos(b/r)-2*b*add(coeff(A,q,k)
        *EdgePrimitives:-Monomial(0,k-2,t,b),k=0..degree(A,q));
end proc:
b := 1/8:
for profileName in kernelNames do
    spec := profiles[profileName]; lo := 0; capResult := [0,0];
    for hi in spec[2] do
        w := expand(C3[profileName]*spec[3](q,(lo+hi)/2));
        for k to 2 do
            if k=1 then A := int(q*w,q) else A := -w end if;
            if b<hi then capResult[k] := capResult[k]+capEndpoint(A,hi,b,q)-capEndpoint(A,max(b,lo),b,q) end if;
        end do;
        lo := hi;
    end do;
    traces := PolyhedralReference:-FaceTraces([[b,-4,0],[4,0,0],[b,4,0]],[0,0,0],1,profileName);
    for k to 2 do check("partial disk through the knot circles",traces[k],capResult[k]) end do;
end do:
printf("PASS partial face cap against independent angular slices for seven kernels\n"):

# Two radial sides through the projected query have zero flux. The opposite
# edge therefore equals the sector triangle integral in Cartesian coordinates.
# The triangle fits in B7's first knot and both traces are polynomials.
beginEdge := -1/32: endEdge := 1/32: wEdge := 1/64: aEdge := 1/32:
triArea := proc(poly)
    int(int(poly,t=(v/wEdge)*beginEdge..(v/wEdge)*endEdge),v=0..wEdge);
end proc:
s2 := t^2+v^2+aEdge^2:
shape7 := C3["B7"]*(3364/16807-660/343*s+60/7*s^2-20*s^3):
for side in [-1,1] do
    traceEdge := PolyhedralReference:-EdgeTraces([-beginEdge,side*wEdge,aEdge],endEdge-beginEdge,"B7");
    check("isolated signed edge W",traceEdge[1],side*triArea(subs(s=s2,shape7)));
    check("isolated signed edge K1",traceEdge[2],side*triArea(subs(s=s2,-2*diff(shape7,s))));
end do:
printf("PASS signed canonical edge against Cartesian sector triangle\n"):

# How much of the measured grazing error could the final contraction cause?
# For a unit-radius layer B[k] = int w*(A^k-u^k)/(t^2+w^2) dt,
# where u=max(1-r,0), A=1-a. Hence |B[k]| <= A^k*angle for both signs.
# This is conditional on correctly rounded B[k] being supplied. Gamma[24]
# covers basis rounding, coefficient division, products/sums and Core C3.
height := 7/8: offset := 31/128: xProbe := 3/8:
A := 1-height: angle := arctan(xProbe/offset)+arctan((1-xProbe)/offset):
poly := expand(subs(q=1-u,(1-q)^8*(1+8*q+25*q^2+32*q^3))):
# d/du of the value primitive is (1-u)*W(1-u).
valuePoly := int((1-u)*poly,u):
gamma24 := 24*2^(-24)/(1-24*2^(-24)):
for edgePolynomial in [valuePoly,poly] do
    bound := gamma24*C3["Wendland6"]*angle*
        add(abs(coeff(edgePolynomial,u,k))*A^k,k=0..degree(edgePolynomial,u));
    printf("Conditional FP32 contraction bound at grazing edge %.8e\n",evalf(bound));
end do:

# Single opposite edge of the tetrahedral cone, plus the singular compact
# flux correction. W is polynomial on this sub-knot tetrahedron.
beginEdge := -1/64: endEdge := 1/32:
inv := PolyhedralReference:-EdgeInventory([-beginEdge,wEdge,-aEdge],endEdge-beginEdge,"B7"):
line7 := subs(s=t^2+wEdge^2+aEdge^2,shape7):
check("line W",inv[3],int(line7,t=beginEdge..endEdge)):
check("tangent line W",inv[4],int(t*line7,t=beginEdge..endEdge)):
spec := profiles["B7"]: Jcenter := 0: low := 0:
for high in spec[2] do
    Jcenter := Jcenter-int(C3["B7"]*r*spec[3](r,(low+high)/2),r=low..high);
    low := high;
end do:
Jpoly := Jcenter+int(shape7,s)/2:
check("line J",inv[5],int(subs(s=t^2+wEdge^2+aEdge^2,Jpoly),t=beginEdge..endEdge)):
check("face J",inv[6],triArea(subs(s=s2,Jpoly))):
vol := int(triArea(expand(aEdge*scaleVar^2*subs(s=scaleVar^2*s2,shape7))),scaleVar=0..1):
# Independent solid angle of a triangle with first vertex (0,0,aEdge),
# using the determinant / sum of scalar products formula.
v0 := Vector([0,0,aEdge]): v1 := Vector([beginEdge,-wEdge,aEdge]): v2 := Vector([endEdge,-wEdge,aEdge]):
prod3 := (v,b)->v[1]*b[1]+v[2]*b[2]+v[3]*b[3]: len := v->sqrt(prod3(v,v)):
angleDenominator := len(v0)*len(v1)*len(v2)+prod3(v0,v1)*len(v2)+prod3(v1,v2)*len(v0)+prod3(v2,v0)*len(v1):
omega := 2*arctan(aEdge*wEdge*(endEdge-beginEdge)/angleDenominator):
check("compact occupancy plus solid angle",inv[7]+omega/(4*Pi),vol):
printf("PASS five additional edge moments against Cartesian B7 polynomial integrals\n"):

# Four equal edges of a large square cap. The reference uses spherical
# shells cut by a plane, including every intervening kernel knot.
capHeight := 1/8:
for profileName in kernelNames do
    spec := profiles[profileName]; low := 0; capMass := 0; lineMass := 0; lineJ := 0;
    for high in spec[2] do
        prof := C3[profileName]*spec[3](r,(low+high)/2);
        if high>capHeight then
            capMass := capMass+2*Pi*int(r*(r-capHeight)*prof,r=max(low,capHeight)..high);
        end if;
        lineMass := lineMass+2*int(prof,r=low..high);
        lineJ := lineJ-2*int(r^2*prof,r=low..high);
        low := high;
    end do;
    capEdge := PolyhedralReference:-EdgeInventory([2,2,capHeight],4,profileName);
    axialEdge := PolyhedralReference:-EdgeInventory([2,0,0],4,profileName);
    check("support-clipped occupancy",4*capEdge[7],capMass);
    check("collinear W",axialEdge[3],lineMass);
    check("collinear odd moment",axialEdge[4],0);
    check("collinear J",axialEdge[5],lineJ);
end do:
printf("PASS clipped cap occupancy and axial line moments for every simulation kernel\n"):

# All ordinary matrix components on an octant, using angular integrals
# and independent radial powers. The face through the query checks the
# regular occupancy limit without a mesh containment predicate.
for profileName in kernelNames do
    spec := profiles[profileName]; lo := 0;
    rw := [0,0,0]; rk := 0; rl := [0,0,0];
    for hi in spec[2] do
        w := expand(C3[profileName]*spec[3](r,(lo+hi)/2));
        lap := diff(w,r$2)+2*diff(w,r)/r;
        for j from 0 to 2 do
            rw[j+1] := rw[j+1]+int(r^(j+1)*w,r=lo..hi);
            rl[j+1] := rl[j+1]+int(expand(r^(j+2)*lap),r=lo..hi);
        end do;
        rk := rk-int(r^3*diff(w,r),r=lo..hi);
        lo := hi;
    end do;
    S2 := (j,k)->`if`(j=k,Pi/6,1/3);
    expected := [Pi*rw[2]/2,(Pi*rw[1]/2)$3,(Pi*rw[3]/4)$3,
                 seq(seq(rk*S2(j,k),k=1..3),j=1..3),
                 Pi*rl[1]/2,(Pi*rl[2]/4)$3,seq(seq(rl[3]*S2(j,k),k=j..3),j=1..3),Pi*rl[3]/2];
    measured := PolyhedralReference:-TetMatrix(octant,[0,0,0],1,profileName);
    for j to nops(expected) do check("ordinary octant matrix",measured[j],expected[j]) end do;
end do:
printf("PASS ordinary octant matrix for seven kernels\n"):

# Nonunit support and oblique placement in the central B7 polynomial,
# checked directly in Cartesian simplex coordinates.
lap := add(diff(W,coords[j]$2),j=1..3):
direct := f->jacV*cartesianIntegral(f,3):
expected := [direct(W),seq(direct(coords[j]*K1),j=1..3),seq(direct(coords[j]*W),j=1..3),
             seq(seq(direct(coords[j]*coords[k]*K1),k=1..3),j=1..3),direct(lap),
             seq(direct(coords[j]*lap),j=1..3),
             seq(seq(direct(coords[j]*coords[k]*lap),k=j..3),j=1..3),direct(y2*lap)]:
skin := [[2,3,4],[1,4,3],[1,2,4],[1,3,2]]:
centroid := [seq(add(vertices[j][k],j=1..4)/4,k=1..3)]:
single := PolyhedralReference:-TetMatrix(vertices,query,h,"B7"):
boundary := PolyhedralReference:-SolidMatrix(vertices,skin,query,h,"B7"):
subdivided := [0$27]:
for triangle in skin do
    cell := [seq(vertices[j],j in triangle),centroid];
    subdivided := subdivided +~ PolyhedralReference:-TetMatrix(cell,query,h,"B7");
end do:
for j to nops(expected) do
    check("oblique ordinary tet matrix",single[j],expected[j]);
    check("oblique ordinary closed mesh matrix",boundary[j],expected[j]);
    check("oblique ordinary partition matrix",subdivided[j],expected[j]);
end do:
printf("PASS oblique ordinary matrix on one tet, a four-tet partition and its exterior mesh\n"):

# The three axis faces intersect support. The sloping fourth face lies
# beyond it, so no exterior tail from that face or from the axis faces
# can enter the compact sum. Compare to the whole-face regular formula.
localAxisFaces := [[1,3,2],[1,2,4],[1,4,3]]:
fractionCorrection := [1,0$6,1,0,0,0,1,0,0,0,1,0$4,2,0,0,2,0,2,6]:
for profileName in kernelNames do
    for control in [[[1/8,1/8,1/8],1],[[-1/8,1/8,1/8],0],[[0,0,0],1/8]] do
        queryNear := control[1];
        compactSum := control[2] *~ fractionCorrection;
        regularSum := PolyhedralReference:-TetMatrix(octant,queryNear,1,profileName);
        for triangle in localAxisFaces do
            compactSum := compactSum +~ PolyhedralReference:-FaceMatrix(
                [seq(octant[j],j in triangle)],queryNear,1,profileName);
        end do;
        for j to 27 do check("compact axis faces plus local occupied fraction",compactSum[j],regularSum[j]) end do;
    end do;
end do:
printf("PASS compact support-only faces and local occupied fractions for seven kernels\n"):

# Exact interval-scaled line and angular deficit identities. The
# logarithms can be split before dividing by width because both vanish
# at x=0 and their derivatives agree with 2*arctanh(x).
split := ln(1+x)+ln(1+x/(1-x)):
check("split inverse-radius logarithm derivative",simplify(diff(split-2*arctanh(x),x)),0):
check("split inverse-radius logarithm origin",subs(x=0,split),0):
Hsplit := ((ln(1+x)/x-1)+((ln(1+x/(1-x))/(x/(1-x)))-1+x)/(1-x))/2:
check("normalized split logarithm",simplify(Hsplit-(split/(2*x)-1)),0):

# The stereographic line parameter makes the solid-angle difference
# proportional to the same interval width as the inverse-radius seed.
rr := u->c*(1+u^2)/(1-u^2):
tt := u->2*c*u/(1-u^2):
check("stereographic endpoint difference",
      normal(v-u-(tt(v)-tt(u))*(1-u*v)/(rr(u)+rr(v))),0):
gammaFactor := (1-p)/(1+eta^2*p):
angleDeficit := ((1+eta^2)*p+(1-p)*(1-M))/(1+eta^2*p):
check("angular mean deficit",normal(angleDeficit-(1-gammaFactor*M)),0):

radialSum := 2*c+dr:
inverseSeed := 2*width*(1+H)/radialSum:
solidSeed := 2*w*width*gammaFactor*M/((c+a)*radialSum):
check("normalized line deficit seed",
      normal((R*width-c^2*inverseSeed)/width-
             (R-c+c*(dr-2*c*H)/radialSum)),0):
check("normalized angular deficit seed",
      normal(((c+a)*(w*inverseSeed-a*solidSeed)-w*width)/width-
             2*w*((c+a)*H-dr/2+a*angleDeficit)/radialSum),0):

lineDeficit := R*T-c^2*U:
check("coupled line deficit recurrence",
      expand((R*Tnext-c^2*(R*U-T))-(R*(Tnext+lineDeficit)-(R^2-c^2)*T)),0):
weightedDeficit := (c+a)*Q-w*T:
check("coupled angular deficit recurrence",
      expand(((c+a)*((R+a)*Q-w*T)-w*Tnext)
             -((R+a)*weightedDeficit+w*((R-c)*T-Tnext))),0):
for j from 0 to 15 do
    check("chord endpoint divided difference",
          expand((t1*u1^j-t0*u0^j)-(t1-t0)*u0^j-t1*(u1^j-u0^j)),0);
end do:
printf("PASS exact scaled line and angular deficit identities\n"):
