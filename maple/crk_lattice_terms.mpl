# Exact B7 lattice comparison helper. Run from the boundary checkout.
read FileTools:-JoinPath([FileTools:-ParentDirectory(__FILE__), "crk_interval_terms.mpl"]):
B := proc(j,u)
    local k;
    # Pin B1(0)=-1/2 independently of Maple's scalar convention.
    add(binomial(j,k)*(`if`(k=1,-1/2,bernoulli(k)))*u^(j-k),k=0..j);
end proc:

# Each panel is (lo,hi] in signed q=(x-source)/H. The reversed source
# interval is [a,b), so this counts a site on a exactly once.
phase := (u,anchor,eta) -> 1+floor((u-anchor)/eta)-(u-anchor)/eta:
phaseWeights := proc(u,anchor,eta)
    local j, theta;
    theta := phase(u,anchor,eta);
    [seq(eta^j*B(j,theta)/j!,j=1..9)];
end proc:

# Candidate algebra uses the truncated layers. The oracle uses the
# independently stored piecewise profile and direct world integrations.
latticeDefect := proc(a,b,x,H,delta,alpha)
    local lo,hi,cuts,interior,k,i,j,s,cl,cr,eta,anchor,q,profile,
          polynomial,p,answer,raw,sign,m,d,left,right;
    lo,hi := max(-1,(x-b)/H),min(1,(x-a)/H);
    answer := Array(1..7,fill=0);
    if lo>=hi then return [0$7] end if;
    eta,anchor := delta/H,(x-a-alpha*delta)/H;
    interior := select(s -> lo<s and s<hi,[0,op(radialKnots),seq(-j,j in radialKnots)]);
    cuts := sort([lo,op(interior),hi]);
    for i from 1 to nops(cuts)-1 do
        cl,cr := cuts[i],cuts[i+1];
        s := (cl+cr)/2;
        sign := signum(s);
        profile := expand(add(`if`(abs(s)<radialKnots[j],
                         layers[j]*(radialKnots[j]-sign*q)^6,0),j=1..4));
        m := [seq(expand(q^k*profile),k=0..2)];
        d := map(f -> diff(f,q),m);
        polynomial := [op(m),op(d),-sign*d[1]];
        left,right := phaseWeights(cl,anchor,eta),phaseWeights(cr,anchor,eta);
        for k from 1 to nops(polynomial) do
            p := polynomial[k];
            for j from 1 while p<>0 do
                answer[k] := answer[k]+right[j]*subs(q=cr,p)-left[j]*subs(q=cl,p);
                p := diff(p,q);
            end do;
        end do;
    end do;
    raw := [seq(answer[k],k=1..7)];
    [seq(C1*H^(k-1)*raw[k],k=1..3),
     seq(C1*H^(k-5)*raw[k],k=4..6), C1/H*raw[7]];
end proc:

# Exact point sums with unit weight per donor on an exterior wall half-line.
# d is the gas-side clearance and orientation is +1 for a wall on the right.
# The first donor defaults to delta/2 into the solid. Multiply by delta separately
# when the caller needs the lattice analogue of geometric length measure.
latticeHalfTerms := proc(d,H,delta,orientation,first := delta/2)
    local continuum,defect,terms;
    if d<0 or first<0 or H<=0 or delta<=0 or not member(orientation,[-1,1]) then
        error "expected exterior clearance, positive support/spacing and unit orientation";
    end if;
    if d+first>=H then return [[0,0,0],[0,0,0],0] end if;
    continuum := intervalTerms(0,infinity,-d-first,H);
    defect := latticeDefect(0,infinity,-d-first,H,delta,0);
    terms := ([op(continuum[1]),op(continuum[2]),continuum[3]]+defect)/delta;
    [[terms[1],orientation*terms[2],terms[3]],
     [orientation*terms[4],terms[5],orientation*terms[6]],terms[7]];
end proc:
