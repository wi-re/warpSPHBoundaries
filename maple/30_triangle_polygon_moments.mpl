# Straight-sided 2D inventory. Run from the repository root with
# bash maple/verify_scripts.sh 30_triangle_polygon_moments
restart:
read "maple/27_continuity_wall.mpl":

check := proc(label, residual)
    local value;
    value := simplify(residual);
    if not evalb(value = 0) then error "%1: residual %2", label, value end if;
end proc:

# Radial powers of one physical piece, with angular factors in the monomial.
# Verify the continuous flux coefficient against direct radial integration on
# every simulation knot. Check both ends via the independently integrated total.
for nameK in kernelNames do
    knots := [0,op(profiles[nameK][2])];
    for entry in [seq(seq([k,i],i=0..9),k=0..4)] do
        kind := entry[1];
        fieldDegree := entry[2];
        m := fieldDegree + `if`(kind>=3,2,0);
        accumulated := 0;
        direct := 0;
        for i from 2 to nops(knots) do
            lo,hi := knots[i-1],knots[i];
            w := pieces[nameK,i-1];
            target := [w,-diff(w,q)/q,diff(w,q$2),diff(w,q)/q^3,diff(w,q$2)/q^2][kind+1];
            primitive := 0;
            for n from 0 to degree(w,q) do
                coefficientK := [1,-n,n*(n-1),n,n*(n-1)][kind+1]*coeff(w,q,n);
                if coefficientK = 0 then next end if;
                power := m+2+n-[0,2,2,4,4][kind+1];
                if power <= 0 then error "unexpected radial log or pole" end if;
                primitive := primitive + coefficientK*q^power/power;
            end do;
            pieceB := accumulated + primitive - subs(q=lo,primitive);
            check("knot matching",subs(q=lo,pieceB)-direct);
            check("radial profile",diff(pieceB,q)-q^(m+1)*target);
            accumulated := subs(q=hi,pieceB);
            direct := direct + int(expand(q^(m+1)*target),q=lo..hi);
        end do;
        check("saturated radial primitive",accumulated-direct);
    end do;
end do:

# Independent radial integrations of Wendland C2 on [0,s]. Reuse is checked
# here including the lower endpoint, which supplies the W(0) term at m=0.
wc2 := (1-q)^4*(1+4*q):
bk := (m,k) -> int(expand(q^(m+1)*k),q=0..s):
ws := subs(q=s,wc2):
ks := -diff(wc2,q)/q: rs := diff(wc2,q$2):
for m from 0 to 9 do
    if m=0 then fromW := subs(q=0,wc2)-ws;
    elif m=1 then fromW := int(wc2,q=0..s)-s*ws;
    else fromW := m*bk(m-2,wc2)-s^m*ws;
    end if;
    check("K1 primitive from W",bk(m,ks)-fromW);
    check("second derivative primitive",bk(m,rs)-s^(m+1)*diff(ws,s)-(m+1)*bk(m,ks));
    check("projected radial reuse",bk(m+2,diff(wc2,q)/q^3)+bk(m,ks));
    check("angular second derivative reuse",bk(m+2,rs/q^2)-bk(m,rs));
    check("direct Laplacian primitive",bk(m,rs-ks)-s^(m+1)*diff(ws,s)-m*bk(m,ks));
end do:

# Exact endpoint algebra. d is the absolute line height in these checks.
rad := sqrt(d^2+u^2):
# Check signed normal flux with an arbitrary radial primitive, including the
# constant-of-integration term inherited from a previous knot.
for powersXY in [[0,0],[2,1],[1,3]] do
    a,b := op(powersXY); m := a+b;
    rr := sqrt(X^2+Y^2); P := X^a*Y^b;
    base := P*(Bfun(rr)-M)/rr^(m+2);
    check("radial divergence",diff(X*base,X)+diff(Y*base,Y)-P*D(Bfun)(rr)/rr^(m+1));
end do:
for ell from -13 to 11 do
    check("line recurrence",diff(u*rad^ell,u)
          -(ell+1)*rad^ell+ell*d^2*rad^(ell-2));
end do:
check("asinh seed",simplify(diff(arcsinh(u/d),u)-1/rad) assuming d>0,u::real):
check("angle seed",diff(arctan(u/d)/d,u)-1/rad^2):
check("odd logarithmic seed",diff(ln(rad),u)-u/rad^2):
# The closed-contour viscosity path keeps the signed powers of height in
# the line seeds. Differentiate the endpoint primitives directly.
check("viscosity normal angular seed",
      diff((arctan(u/d)+d*u/rad^2)/2,u)-d^3/rad^4):
check("viscosity mixed angular seed",diff(-d^2/(2*rad^2),u)-d^2*u/rad^4):
check("viscosity first normal seed",diff(d*u/rad,u)-d^3/rad^3):
for j from 0 to 11 do
    primitive := if j=2 then d^2*ln(rad) else d^2*rad^(j-2)/(j-2) end if:
    check("viscosity mixed endpoint",diff(primitive,u)-d^2*u*rad^(j-4));
end do:
for m from 1 to 11 do
    check("shifted line moment",diff(u*(R-rad)^m,u)
          -(m+1)*(R-rad)^m+m*R*(R-rad)^(m-1)-m*d^2*(R-rad)^(m-1)/rad);
end do:
# Definite log factors and their height scaling. The factors of the
# logarithmic argument are verified algebraically before taking logs.
check("split definite logarithm",
      normal((1+width/radialSum)*(1+width/(radialSum-width))
             -(radialSum+width)/(radialSum-width))):
check("harmonic height factor",normal(d^2/(d^2/xa+d^2/xb)-xa*xb/(xa+xb))):
check("combined line recurrence",expand(
      R*Tnext-d^2*(R*Uprev-Tprev)
      -(R*(Tnext+R*Tprev-d^2*Uprev)-(R^2-d^2)*Tprev))):

# Exact 2D reference on a nonsymmetric triangle using its affine coordinates.
areaRef := proc(f,V)
    local a,b,c,z,v,xx,yy,jac;
    a,b,c := op(V);
    xx := a[1]+z*(b[1]-a[1])+v*(c[1]-a[1]);
    yy := a[2]+z*(b[2]-a[2])+v*(c[2]-a[2]);
    jac := (b[1]-a[1])*(c[2]-a[2])-(c[1]-a[1])*(b[2]-a[2]);
    return jac*int(int(expand(subs(X=xx,Y=yy,f)),v=0..1-z),z=0..1);
end proc:

# Flux along an oriented polygon, n dl = (dy,-dx) dz.
edgeFlux := proc(fx,fy,V)
    local i,a,b,dx,dy,z,val,total;
    total := 0;
    for i to nops(V) do
        a := V[i]; b := V[irem(i,nops(V))+1];
        dx,dy := b[1]-a[1],b[2]-a[2];
        val := subs(X=a[1]+z*dx,Y=a[2]+z*dy,fx*dy-fy*dx);
        total := total+int(expand(val),z=0..1);
    end do;
    return total;
end proc:

# Use a hand-specified smooth polynomial probe to allow independent Cartesian
# integration for all five profiles, including the two angular weights.
tri := [[1/8,-1/8],[3/8,0],[1/4,1/4]]:
quad := [op(tri),[-1/8,1/8]]:
sq := X^2+Y^2:
wall := (1-sq^2)^2:
for probe in [[(1-z^2)^2,0,0], [8*z*(1-z^2),0,0], [-24*z+56*z^3,0,0],
                [-8+8*z^2,1,1], [-24+56*z^2,2,0]] do
    poly,ax,ay := op(probe);
    for weights in [[0,0],[1,0],[1,2],[2,1]] do
        a,b := weights[1]+ax,weights[2]+ay;
        m := a+b;
        P := X^a*Y^b;
        f := P*subs(z=sq,poly);
        flux := P*add(coeff(expand(poly),z,j)*sq^j/(m+2+2*j),j=0..degree(poly,z));
        check("triangle monomial",edgeFlux(X*flux,Y*flux,tri)-areaRef(f,tri));
        check("polygon monomial",edgeFlux(X*flux,Y*flux,quad)-areaRef(f,tri)
                                  -areaRef(f,[quad[1],quad[3],quad[4]]));
    end do;
end do:
for P in [1,X,X*Y,Y^2] do
    check("weighted query gradient",areaRef(-P*diff(wall,X),tri)
          -areaRef(diff(P,X)*wall,tri)+edgeFlux(P*wall,0,tri));
    check("weighted Green Laplacian",areaRef(P*(diff(wall,X$2)+diff(wall,Y$2)),tri)
          -edgeFlux(P*diff(wall,X)-wall*diff(P,X),P*diff(wall,Y)-wall*diff(P,Y),tri)
          -areaRef(wall*(diff(P,X$2)+diff(P,Y$2)),tri));
end do:
for axes in [[X,X],[X,Y],[Y,Y]] do
    j,k := op(axes);
    projected := j*k*(-8+8*sq^2);
    angularRR := j*k*(-24+56*sq^2);
    k1 := 8*sq*(1-sq^2);
    check("split Hessian",diff(diff(wall,j),k)-angularRR+projected
          +`if`(j=k,k1,0));
end do:

# Anisotropic corner correction with every physical in-support edge radial.
# The square [0,2]^2 contains exactly a quadrant of the unit support.
check("corner xy",int(int(X*Y,Y=0..sqrt(1-X^2)),X=0..1)
      -int(q^3,q=0..1)*int(cos(theta)*sin(theta),theta=0..Pi/2)):
# On the cap X >= a the query is exterior and there is one in-support edge.
aa := 1/sqrt(2):
check("support cap area",int(2*sqrt(1-X^2),X=aa..1)
      -int(-aa/2*(1-1/(aa^2+u^2)),u=-aa..aa)):
# Two truncated polynomial layers on a cap that crosses an interior knot.
# Compare compact edge flux with Cartesian slices of the original 2D density.
# The signed normal height is -1/2 on its vertical edge.
height := 1/2:
for radius in [1/sqrt(2),1] do
    chord := sqrt(radius^2-height^2);
    for m in [0,2] do
        radialB := z^(m+2)/(m+2)-2*z^(m+4)/((m+4)*radius^2)
                   +z^(m+6)/((m+6)*radius^4);
        edgeR := sqrt(height^2+u^2);
        fromEdge := int(normal(-height^(m+1)*(subs(z=edgeR,radialB)
                         -subs(z=radius,radialB))/edgeR^(m+2)),u=-chord..chord);
        fromSlices := int(int(X^m*(1-(X^2+Y^2)/radius^2)^2,
                              Y=-sqrt(radius^2-X^2)..sqrt(radius^2-X^2)),X=height..radius);
        check("compact weighted layer across cap",fromEdge-fromSlices);
    end do;
end do:
# A moving pressure chord in a rectangle inside support. Directly differentiate
# the positive-pressure integral twice. The normal gradient magnitude is 2.
g := X*8*sq*(1-sq^2):
force := int(int((p0+2*X)*g,Y=-1/8..1/4),X=-p0/2..1/4):
check("active pressure",diff(force,p0)-int(int(g,Y=-1/8..1/4),X=-p0/2..1/4)):
check("pressure chord",diff(force,p0$2)-int(subs(X=-p0/2,g),Y=-1/8..1/4)/2):

# Affine approach gate X-2X^2-8Y^2>0. Its boundary is an ellipse with
# centre (1/4,0) and semiaxes 1/4,1/8. K=W_r/r^3=-4 for W=(1-r^4)
# on this interior patch. Compare a query-centred ray with an affine disk map.
ex := (1-t^2)/(1+t^2): ey := 2*t/(1+t^2):
cut := ex/(2*ex^2+8*ey^2):
ray := int(normal(-ex^2*cut^4*2/(1+t^2)),t=-1..1):
ellipse := int(int(-4*((1+q*cos(theta))/4)^2*q/32,q=0..1),theta=0..2*Pi):
check("affine approach ellipse",ray-ellipse):

# Surface moments on a slanted segment, with an offset torque centre. Direct
# integration in arc length checks the extra power in the lever and field product.
tangent := [3/5,4/5]: lever := [-2,3]: span := 5/3:
traction := [1+2*u,3-u^2]: testN := 1-u/span: fluxN := 1/3+2*u:
lineJ := k -> span^(k+1)/(k+1):
polynomialMoment := proc(poly,extra)
    local k;
    return add(coeff(poly,u,k)*lineJ(k+extra),k=0..degree(poly,u));
end proc:
crossZ := (a,b) -> a[1]*b[2]-a[2]*b[1]:
loadF := map(v -> polynomialMoment(v,0),traction):
loadU := map(v -> polynomialMoment(v,1),traction):
check("torque lever",crossZ(lever,loadF)+crossZ(tangent,loadU)
      -int(crossZ(lever +~ (u *~ tangent),traction),u=0..span)):
check("membrane flux",add(add(coeff(testN,u,i)*coeff(fluxN,u,k)*lineJ(i+k),k=0..1),i=0..1)
      -int(testN*fluxN,u=0..span)):
wc := 3*(1-r/h)/(Pi*h^2):
check("normalized cone",2*Pi*int(r*wc,r=0..h)-1):
check("half disk cone gradient",-2*int(r*diff(wc,r),r=0..h)-2*int(wc,r=0..h)):
# Physical sign and normalization, directly from the original polar integrals.
wC := 7*(1-r/h)^4*(1+4*r/h)/(Pi*h^2):
check("half disk occupancy",Pi*int(r*wC,r=0..h)-1/2):
check("half disk gradient",-2*int(r*diff(wC,r),r=0..h)-14/(3*Pi*h)):
check("half disk K1",-Pi*int(diff(wC,r),r=0..h)-7/h^2):
check("half disk Laplacian",Pi*int(expand(r*diff(wC,r$2)+diff(wC,r)),r=0..h)):
for axes in [[cos(theta)^2,Pi/4],[sin(theta)*cos(theta),1/2],[sin(theta)^2,Pi/4]] do
    quarter := int(diff(wC,r),r=0..h)*int(axes[1],theta=0..Pi/2);
    check("quarter disk projected viscosity",quarter+7*axes[2]/(Pi*h^2));
end do:
check("quarter disk scalar Morris",-Pi/2*int(diff(wC,r),r=0..h)-7/(2*h^2)):
# A shared vertex and the adjacent open side can have distances that
# compare incorrectly after rounding, even when their signed heights disagree.
A := Vector([1/64,-5/4]): B := Vector([-65/64,95/64]): C := Vector([-79/64,5/8]):
Q := Vector([-247/128,56259/32768]):
dot2 := (a,b) -> a[1]*b[1]+a[2]*b[2]:
cross2 := (a,b) -> a[1]*b[2]-a[2]*b[1]:
tAB := dot2(Q-A,B-A)/dot2(B-A,B-A):
tBC := dot2(Q-B,C-B)/dot2(C-B,C-B):
foot := B+tBC*(C-B):
gapSq := dot2(Q-B,Q-B)-dot2(Q-foot,Q-foot):
if not (tAB>1 and tBC>0 and tBC<1 and gapSq>0 and dot2(Q-foot,Q-foot)<1) then
    error "expected a nearer open side incident to the clamped vertex";
end if:
if not (cross2(B-A,Q-A)>0 and cross2(C-B,Q-B)<0) then
    error "expected opposite oriented half planes";
end if:
# Angular primitive against direct Cartesian direction products on an
# oriented sweep. A reflex sweep uses the same endpoint terms.
for bounds in [[Pi/7, 3*Pi/5], [Pi/7, 8*Pi/5], [Pi/4, 5*Pi/4], [3*Pi/2, 11*Pi/4]] do
    lo,hi := op(bounds);
    ca,sa := cos(lo),sin(lo);
    cb,sb := cos(hi),sin(hi);
    check("local occupied xx",int(cos(theta)^2,theta=lo..hi)-(hi-lo+cb*sb-ca*sa)/2);
    check("local occupied yy",int(sin(theta)^2,theta=lo..hi)-(hi-lo-cb*sb+ca*sa)/2);
    check("local occupied xy",int(sin(theta)*cos(theta),theta=lo..hi)-(sb^2-sa^2)/2);
    check("local occupied first x",int(cos(theta),theta=lo..hi)-(sb-sa));
    check("local occupied first y",int(sin(theta),theta=lo..hi)-(ca-cb));
end do:

# Compact degree-three primitive and the direct clipped-interval chart.
projectedChartChecks := proc()
    local a,d,j,m,p,R,r,z,power,tail,radius,tangent,limit,qplus,qminus,factors;
    for j from 3 to 11 do
        power := (R-r)^j;
        tail := r*power+(R-r)*power/(j+1);
        check("compact projected cubic derivative",diff(tail,r)-r*diff(power,r));
        check("compact projected cubic vanishes at knot",subs(r=R,tail));
    end do;
    qplus,qminus := 1+z^2,1-z^2;
    radius,tangent := a*qplus/qminus,2*a*z/qminus;
    limit := sqrt((R-a)/(R+a));
    check("projected half-angle radius",normal(radius^2-a^2-tangent^2));
    check("projected half-angle rim deficit",normal(R-radius-(R+a)*(limit+z)*(limit-z)/qminus));
    for d in [-a,a] do
        for m from 2 to 3 do for p from 0 to m do
            factors := d/radius^2*(tangent/radius)^p*(d/radius)^(m-p)*diff(tangent,z);
            check("projected half-angle angular measure",normal(factors
                  -2*(d/a)^(m-p+1)*(2*z)^p*qminus^(m-p)/qplus^(m+1)));
        end do end do;
    end do;
end proc:
projectedChartChecks():

# Exact h-scaled geometry of the existing C4 tank rim probe. Keep the
# oblique edge's algebraic height and clipped endpoint exact until evaluation.
projectedRimTerms := proc(a,b,prefix:=0)
    local delta,length,tangent,normal,d,chord,lo,hi,s,r,w,x,i,j;
    delta := b -~ a;
    length := sqrt(add(x^2,x in delta));
    tangent := delta /~ length;
    normal := [tangent[2],-tangent[1]];
    d := dot2(a,normal);
    chord := sqrt(1-d^2);
    lo,hi := max(-chord,dot2(a,tangent)),min(chord,dot2(b,tangent));
    if prefix=1 then
        if is(lo>=0) then lo:=0 else hi:=0 end if;
    elif prefix=2 then
        if is(lo>=0) then hi,lo:=lo,0 else lo,hi:=hi,0 end if;
    end if;
    w := expand(profiles["Wendland4"][3](r,1/2));
    x := expand((s*tangent[1]+d*normal[1])^2);
    return evalf([seq(seq(-9*d/Pi*coeff(w,r,j)*coeff(x,s,i)
        *(EdgePrimitives:-Monomial(i,j-4,hi,abs(d))-EdgePrimitives:-Monomial(i,j-4,lo,abs(d))),
        j=0..degree(w,r)),i=0..2)]);
end proc:
previousDigits := Digits:
Digits := 75:
rimTriangle := [[-265/1024,-7/8],[-265/1024,-17/8],[265/1024,-7/8]]:
rimTotal := 0:
for i to 3 do
    a,b := rimTriangle[i],rimTriangle[irem(i,3)+1];
    terms := projectedRimTerms(a,b);
    edgeMoment := add(v,v in terms);
    rimTotal := rimTotal+edgeMoment;
    printf("projected C4 rim edge %d xx moment %.8e expansion condition %.8e\n",
           i,edgeMoment,add(abs(v),v in terms)/abs(edgeMoment));
    if i<3 then
        farPrefix := add(v,v in projectedRimTerms(a,b,1));
        nearPrefix := add(v,v in projectedRimTerms(a,b,2));
        if abs(farPrefix-nearPrefix-edgeMoment)>10^(-60) then error "projected foot prefixes" end if;
        printf("projected C4 rim edge %d xx prefix condition %.8e\n",
               i,(abs(farPrefix)+abs(nearPrefix))/abs(edgeMoment));
    end if;
end do:
rimReference := evalf(-MomentReference:-Moment(["triangle",rimTriangle],[0,0],1,"Wendland4","Wr/r^3",[2,0])):
if abs(rimReference-rimTotal)>10^(-60) then error "projected C4 rim moment differs from regular flux" end if:
Digits := previousDigits:

# Store the univariate Bernstein coefficients as ordinary power coefficients
# in the same variable so this exact transform can be applied on each axis.
bernsteinSlots := proc(polynomial, variable, degree0)
    local i,k;
    return expand(add(variable^i*add(binomial(i,k)/binomial(degree0,k)
                      *coeff(polynomial,variable,k),k=0..i),i=0..degree0));
end proc:

projectedPearsonCheck := proc()
    local A,m,ell,x,z,H,D,Q,qLower,zetaPrime,u,y,g,b,dm,dl,dy,minimum,i,j,k;
    H := ell*(1-m)/2;
    z := m+H*x;
    check("projected Pearson coefficient",normal(
          (-4*H*z^3+(1-z^4)*H*(2*A*z/(1-z^2)-8*z/(1+z^2)))/(1-m^4)
           -H*(2*(A-4)*z+2*(A+2)*z^3)/(1-m^4)));
    # D times Q after cancelling 1-m. The comparison uses max degree A=12.
    D := (1+m)*(1+m^2);
    Q := D-ell*x*(z^3+z^2*m+z*m^2+m^3)/2;
    qLower := Q-D/100;
    zetaPrime := ell^2*(1-m)*(16+84*z^2)/4;
    u := (1-x^2)*(1-(563*x^2+1776*x^4)/25000)*(1-x^4/40);
    g := -4*qLower^2*diff(u,x$2)
        +(2*qLower*(diff(Q,x$2)-zetaPrime)-diff(Q,x)^2)*u;
    g := expand(subs(x=2*y-1,g));
    dm,dl,dy := degree(g,m),degree(g,ell),degree(g,y);
    b := bernsteinSlots(bernsteinSlots(bernsteinSlots(g,m,dm),ell,dl),y,dy);
    minimum := min(seq(seq(seq(coeff(coeff(coeff(b,m,i),ell,j),y,k),
                               k=0..dy),j=0..dl),i=0..dm));
    if minimum<=0 then error "projected Pearson coercivity failed %1",minimum end if;
    printf("projected Pearson positivity certificate, minimum Bernstein coefficient %a\n",minimum);
end proc:
projectedPearsonCheck():

projectedStreamedCheck := proc()
    local v,A,j,degree0,residues,ell,rho,tailBound,largest;
    ell,rho := 1/2,4/49;
    largest := 0;
    for A in [4,5,6,7,9,12] do
        residues := add(2^(j-A-4)*binomial(A+3-j,A-j)/(1-v)^j,j=1..A)
                    +add(2^(j-A-4)*binomial(A+3-j,4-j)/(1+v)^j,j=1..4);
        check("projected denominator residues",normal(residues-1/((1-v)^A*(1+v)^4)));
        degree0 := 2*A+6;
        # At ell=1/2 the coefficient-mass bound uses sqrt(5)<2237/1000.
        tailBound := 16*ell^2*(1+ell)^A/(1-ell^2)*rho^(degree0+16)
                     *(2*(2+2237/1000))^degree0;
        largest := max(largest,tailBound);
    end do;
    if largest>=604/10^21 then error "projected streamed tail bound %1",largest end if;
    printf("projected streamed normalized terminal bound %.9e\n",evalf(largest));
end proc:
projectedStreamedCheck():
printf("PASS triangle and polygon moment identities\n"):
