# Exact two-dimensional wall moment oracle. See docs/validation.md.
read FileTools:-JoinPath([FileTools:-ParentDirectory(__FILE__), "kernel_profiles.mpl"]):

read FileTools:-JoinPath([FileTools:-ParentDirectory(__FILE__), "edge_primitives.mpl"]):

MomentReference := module()
option package;
export Moment, Gradient, Laplacian, HessianComponent, EdgeGradient, EdgeTrace, EdgeLaplacian,
       EdgeFirstMoments, OccupancyFlux,
       radialLayers, ballTrace, circlePower, r;
local edgeTerm, sinePower, discTerm, pointOK, checkInput;
pointOK := p -> type(p,[rational,rational]):
checkInput := proc(query,h,kernel)
    if not pointOK(query) or not type(h,positive) or not type(h,rational) then
        error "expected exact rational query coordinates and positive rational support"
    end if;
    if not member(kernel, kernelNames) then error "unknown kernel %1",kernel end if;
end proc:

# In each interval return either the line profile W or the continuous
# divergence primitive B_m(r)/r^(m+2). Its exterior tail carries full occupancy.
radialLayers := proc(h,kernel,profile,m,lineMeasure)
    local spec,lo,hi,knot,w,f,primitive,carry,layers,v;
    spec := profiles[kernel]; lo := 0; carry := 0; layers := [];
    for knot in spec[2] do
        hi := h*knot;
        w := expand(spec[1]/h^2*spec[3](r/h,(lo+hi)/(2*h)));
        if profile="W" then f := w
        elif profile="K1" then f := -diff(w,r)/r
        elif profile="Wrr" then f := diff(w,r$2)
        elif profile="Wr/r^3" then f := diff(w,r)/r^3
        elif profile="Wrr/r^2" then f := diff(w,r$2)/r^2
        elif profile="unit" then f := 1
        elif profile="coneK1" then f := 3/(Pi*h^3*r)
        else error "unknown radial profile %1",profile end if;
        if lineMeasure then v := w
        else
            primitive := int(expand(r^(m+1)*f),r);
            v := expand((carry+primitive-subs(r=lo,primitive))/r^(m+2));
            carry := subs(r=hi,r^(m+2)*v);
        end if;
        layers := [op(layers),[lo,hi,v]];
        lo := hi;
    end do;
    if not lineMeasure then layers := [op(layers),[lo,infinity,carry/r^(m+2)]] end if;
    return layers;
end proc:

ballTrace := proc(bound,u0,u1,d,poly,u,radial)
    local cap,lo,hi,j,n,total,term;
    if is(bound<=d) or radial=0 or poly=0 then return 0 end if;
    lo := u0; hi := u1;
    if bound<>infinity then
        cap := sqrt(bound^2-d^2); lo := max(lo,-cap); hi := min(hi,cap);
    end if;
    if is(hi<=lo) then return 0 end if;
    total := 0;
    for j from 0 to degree(poly,u) do
        for n from ldegree(radial,r) to degree(radial,r) do
            term := coeff(poly,u,j)*coeff(radial,r,n);
            if term<>0 then
                total := total+term*(EdgePrimitives:-Monomial(j,n,hi,d)-EdgePrimitives:-Monomial(j,n,lo,d));
            end if;
        end do;
    end do;
    return total;
end proc:
edgeTerm := proc(a,b,alpha,layers,lineMeasure)
    local delta,len,t,normal,height,u0,u1,u,poly,L,total,v,j;
    delta := b -~ a; len := sqrt(add(v^2,v in delta));
    if len=0 then return `if`(lineMeasure,[0,0],0) end if;
    t := delta /~ len; normal := [t[2],-t[1]];
    height := a[1]*normal[1]+a[2]*normal[2];
    if not lineMeasure and is(height=0) then return 0 end if;
    u0 := a[1]*t[1]+a[2]*t[2]; u1 := u0+len;
    poly := expand(mul((height*normal[j]+u*t[j])^alpha[j],j=1..2));
    total := 0;
    for L in layers do
        total := total+ballTrace(L[2],u0,u1,abs(height),poly,u,L[3])
                      -ballTrace(L[1],u0,u1,abs(height),poly,u,L[3]);
    end do;
    if lineMeasure then return (-total) *~ normal end if;
    return height*total;
end proc:

# The compact directed-edge share is subtracted from the occupied-angle fraction.
OccupancyFlux := proc(d,lo,hi,kernel)
    local layers, layer, tail, total, s;
    if is(d=0) or is(abs(d)>=1) or is(lo>=hi) then return 0 end if;
    layers := radialLayers(1,kernel,"W",0,false);
    total := 0;
    for layer in layers[1..-2] do
        tail := expand(1/(2*Pi*r^2)-layer[3]);
        total := total + ballTrace(layer[2],lo,hi,abs(d),1,s,tail)
                       - ballTrace(layer[1],lo,hi,abs(d),1,s,tail);
    end do;
    return d*total;
end proc:

# Definite integral of sin(v)^p, used at the exact on-contour limit.
sinePower := proc(p,v)
    if p=0 then return v
    elif p=1 then return -cos(v)
    elif p=-1 then return ln(tan(v/2))
    elif p=-2 then return -cot(v)
    elif p>1 then return ((p-1)*sinePower(p-2,v)-sin(v)^(p-1)*cos(v))/p
    else return ((p+2)*sinePower(p+2,v)+sin(v)^(p+1)*cos(v))/(p+1) end if;
end proc:
# Integral of r^n d(phi) on a monotone half-circle, r^2=A-B*cos(phi).
circlePower := proc(n,lo,hi,a,b)
    option remember;
    local phi,A,B,s,modulus,endpoint,jump,rim;
    if is(a=0) then
        return 2*b^(n/2)*(sinePower(n,arcsin(hi/sqrt(b)))-sinePower(n,arcsin(lo/sqrt(b))));
    end if;
    A := expand((a+b)/2); B := expand((b-a)/2);
    # Preserve the exact turning points before evalf takes any square roots
    # or inverse cosines. Their expanded arguments can round past the real axis.
    phi := v -> piecewise(is(v^2=a),0,is(v^2=b),Pi,arccos((A-v^2)/B));
    if n=0 then return phi(hi)-phi(lo) end if;
    if n=-2 then
        endpoint := v -> `if`(is(v^2=b),Pi/2,
                         `if`(is(v^2=a),0,arctan(sqrt(b*(v^2-a)/(a*(b-v^2))))));
        return 2*(endpoint(hi)-endpoint(lo))/sqrt(a*b);
    end if;
    if n=-1 or n=1 then
        modulus := sqrt(1-a/b);
        s := v -> piecewise(is(v^2=a),1,is(v^2=b),0,sqrt((b-v^2)/(b-a)));
        if n=-1 then return 2*(EllipticF(s(lo),modulus)-EllipticF(s(hi),modulus))/sqrt(b)
        else return 2*sqrt(b)*(EllipticE(s(lo),modulus)-EllipticE(s(hi),modulus)) end if;
    end if;
    # B*sin(phi) = sqrt((r^2-a)*(b-r^2)).
    rim := v -> `if`(is(v^2=a) or is(v^2=b),0,sqrt((v^2-a)*(b-v^2)));
    jump := k -> hi^k*rim(hi)-lo^k*rim(lo);
    if n>1 then
        # At n=2 the lower coefficient is zero.
        if n=2 then return A*circlePower(0,lo,hi,a,b)-jump(0) end if;
        return (2*(n-1)*A*circlePower(n-2,lo,hi,a,b)
             -(n-2)*a*b*circlePower(n-4,lo,hi,a,b)-2*jump(n-2))/n;
    end if;
    return (2*(n+3)*A*circlePower(n+2,lo,hi,a,b)
           -(n+4)*circlePower(n+4,lo,hi,a,b)-2*jump(n+2))/((n+2)*a*b);
end proc:
discTerm := proc(centre,R,alpha,layers)
    local d,a,b,axis,radicand,x,y,w,j,poly,flux,L,lo,hi,total,n,m;
    d := sqrt(centre[1]^2+centre[2]^2); m := add(alpha[j],j=1..2);
    if is(d=0) then
        if irem(alpha[1],2)=1 or irem(alpha[2],2)=1 then return 0 end if;
        for L in layers do
            if is(R<=L[2]) then
                return 2*Beta((alpha[1]+1)/2,(alpha[2]+1)/2)
                       *subs(r=R,r^(m+2)*L[3]);
            end if;
        end do;
    end if;
    a := (d-R)^2; b := (d+R)^2; axis := centre /~ d;
    x := (r^2+d^2-R^2)/(2*d);
    radicand := (r^2-a)*(b-r^2)/(4*d^2);
    # Average the two reflected arcs before integrating, in world coordinates.
    poly := expand((axis[1]*x-axis[2]*w)^alpha[1]*(axis[2]*x+axis[1]*w)^alpha[2]);
    y := add(coeff(poly,w,2*j)*radicand^j,j=0..iquo(m,2));
    total := 0;
    for L in layers do
        lo := max(sqrt(a),L[1]); hi := min(sqrt(b),L[2]);
        if is(hi<=lo) then next end if;
        flux := expand((r^2+R^2-d^2)*y*L[3]);
        if flux=0 then next end if;
        for n from ldegree(flux,r) to degree(flux,r) do
            if coeff(flux,r,n)<>0 then
                total := total+coeff(flux,r,n)*circlePower(n,lo,hi,a,b);
            end if;
        end do;
    end do;
    return total;
end proc:

Moment := proc(geom::list,query,h,kernel,profile::string,alpha::list(nonnegint))
    local m,layers,loops,loop,V,orient,i,total,R,d2;
    checkInput(query,h,kernel);
    if nops(alpha)<>2 then error "expected two spatial exponents" end if;
    m := alpha[1]+alpha[2];
    if profile in {"Wr/r^3","Wrr/r^2"} and m<2 then error "include both tensor coordinate factors" end if;
    layers := radialLayers(h,kernel,profile,m,false);
    if geom[1]="disc" then
        R := geom[3];
        if not pointOK(geom[2]) or not type(R,rational) or R<=0 then error "invalid disc" end if;
        V := geom[2] -~ query; d2 := V[1]^2+V[2]^2;
        if d2>=(h+R)^2 then return 0 end if;
        if R>=h and d2<=(R-h)^2 then return discTerm([0,0],h,alpha,layers) end if;
        return discTerm(V,R,alpha,layers);
    elif geom[1]="triangle" then
        V := geom[2];
        if nops(V)<>3 or not andmap(pointOK,V) then error "expected three rational vertices" end if;
        orient := signum((V[2][1]-V[1][1])*(V[3][2]-V[1][2])-(V[2][2]-V[1][2])*(V[3][1]-V[1][1]));
        if orient=0 then return 0 end if;
        loops := [V];
    elif geom[1]="polygon" then loops := geom[2]; orient := 1;
    else error "expected disc, triangle or polygon" end if;
    total := 0;
    for loop in loops do
        if nops(loop)<3 or not andmap(pointOK,loop) then error "expected oriented loops of rational vertices" end if;
        V := map(p -> p -~ query,loop);
        for i to nops(V) do
            total := total+edgeTerm(V[i],V[irem(i,nops(V))+1],alpha,layers,false);
        end do;
    end do;
    return orient*total;
end proc:
Gradient := proc(geom,query,h,kernel,alpha::list(nonnegint) := [0,0])
    return [Moment(geom,query,h,kernel,"K1",alpha +~ [1,0]),
            Moment(geom,query,h,kernel,"K1",alpha +~ [0,1])];
end proc:
Laplacian := proc(geom,query,h,kernel,alpha::list(nonnegint) := [0,0])
    return Moment(geom,query,h,kernel,"Wrr",alpha)-Moment(geom,query,h,kernel,"K1",alpha);
end proc:
HessianComponent := proc(geom,query,h,kernel,j::posint,k::posint,alpha::list(nonnegint) := [0,0])
    local powers,component;
    if max(j,k)>2 then error "axes are 1 or 2" end if;
    powers := alpha; powers[j] := powers[j]+1; powers[k] := powers[k]+1;
    component := Moment(geom,query,h,kernel,"Wrr/r^2",powers)
                -Moment(geom,query,h,kernel,"Wr/r^3",powers);
    if j=k then component := component-Moment(geom,query,h,kernel,"K1",alpha) end if;
    return component;
end proc:
# One directed edge's share of the constant Laplacian, solid on the left:
# the edge terms of the W_rr and K1 area moments. Their exterior tails both
# carry W(0)/r^2 and cancel, so the share is that edge's own flux.
EdgeLaplacian := proc(a,b,query,h,kernel)
    checkInput(query,h,kernel);
    if not pointOK(a) or not pointOK(b) then error "expected rational directed edge endpoints" end if;
    return edgeTerm(a -~ query,b -~ query,[0,0],radialLayers(h,kernel,"Wrr",0,false),false)
          -edgeTerm(a -~ query,b -~ query,[0,0],radialLayers(h,kernel,"K1",0,false),false);
end proc:
# First moment shares. For mass, J(r) = -int(r W(r), r=r..h) is the
# scalar potential. For L_j integrate y_j times the normal derivative
# directly in the edge chart, and subtract n_j times the kernel trace.
EdgeFirstMoments := proc(a,b,query,h,kernel)
    local edge,len,t,n,y,d,lo,hi,layers,layer,j,i,u,w,value,primitive,potential,
          carry,mass,lap,trace,normalDerivative,span;
    checkInput(query,h,kernel);
    edge := b -~ a;
    len := sqrt(add(value^2,value in edge));
    if len=0 then return [[0,0],[0,0]] end if;
    t := edge /~ len;
    n := [t[2],-t[1]];
    y := a -~ query;
    lo := add(y[j]*t[j],j=1..2);
    hi := lo+len;
    d := add(y[j]*n[j],j=1..2);
    layers := radialLayers(h,kernel,"W",0,true);
    span := (knots,p,radial) -> ballTrace(knots[2],lo,hi,abs(d),p,u,radial)
                               -ballTrace(knots[1],lo,hi,abs(d),p,u,radial);
    carry := 0;
    mass := 0;
    lap := [0,0];
    for i from nops(layers) by -1 to 1 do
        layer := layers[i];
        w := layer[3];
        primitive := int(expand(r*w),r);
        potential := expand(primitive-subs(r=layer[2],primitive)+carry);
        carry := subs(r=layer[1],potential);
        mass := mass+span(layer,1,potential);
        trace := span(layer,1,w);
        normalDerivative := normal(expand(d*diff(w,r)/r));
        for j to 2 do
            lap[j] := lap[j]+span(layer,d*n[j]+u*t[j],normalDerivative)-n[j]*trace;
        end do;
    end do;
    return [mass *~ n,lap];
end proc:
# -n int_(ab) y^alpha W dl for a directed edge, y = s - query and n its
# right-hand (outward) normal. alpha = [0,0] is EdgeGradient.
EdgeTrace := proc(a,b,query,h,kernel,alpha::list(nonnegint))
    checkInput(query,h,kernel);
    if not pointOK(a) or not pointOK(b) then error "expected rational directed edge endpoints" end if;
    return edgeTerm(a -~ query,b -~ query,alpha,radialLayers(h,kernel,"W",0,true),true);
end proc:
EdgeGradient := proc(a,b,query,h,kernel)
    checkInput(query,h,kernel);
    if not pointOK(a) or not pointOK(b) then error "expected rational directed edge endpoints" end if;
    return edgeTerm(a -~ query,b -~ query,[0,0],radialLayers(h,kernel,"W",0,true),true);
end proc:
end module:
