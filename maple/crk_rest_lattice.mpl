# Shared nominal closedBox lattice and exact B7 fit for Maple 79 and 82.
read FileTools:-JoinPath([FileTools:-ParentDirectory(__FILE__), "kernel_profiles.mpl"]):
b7 := profiles["B7"][3]:
N := 200-2*16:
X := j -> j+1/2:

# Return the value and query derivative of each local linear least-squares
# basis function. Work with donor locations relative to the fixed evaluation
# centre z, so the evaluation vector for a displacement t is (1,t).
fit := proc(z)
    local J,j,t,h,d,w,m0,m1,m2,detM,phi,trace,slope;
    J := select(j -> abs(z-X(j)) < 4, [seq(j,j=0..N-1)]);
    for j in J do
        d[j] := X(j)-z;
        h := abs(d[j])/4;
        # The centre polynomial is even. The common B7 normalization cancels.
        w[j] := b7(h-signum(d[j])*t/4,h);
        if h=0 then w[j] := b7(t/4,0) end if;
    end do;
    m0 := add(w[j],j in J);
    m1 := add(d[j]*w[j],j in J);
    m2 := add(d[j]^2*w[j],j in J);
    detM := m0*m2-m1^2;
    if eval(detM,t=0)<=0 then error "singular fit" end if;
    for j in J do
        phi := w[j]*(m2-m1*d[j]+t*(m0*d[j]-m1))/detM;
        trace[j] := eval(phi,t=0);
        slope[j] := eval(diff(phi,t),t=0);
    end do;
    if add(trace[j],j in J)<>1 or add(d[j]*trace[j],j in J)<>0 or
       add(slope[j],j in J)<>0 or add(d[j]*slope[j],j in J)<>1 then
        error "reproduction failure at %1", z
    end if;
    return [eval(trace),eval(slope)];
end proc:
