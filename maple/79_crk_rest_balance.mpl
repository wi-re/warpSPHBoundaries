# Exact constant-pressure consistency test on the nominal closedBox lattice.
# x is measured in spacings from the left gas face. V = dx = m/rho.
restart:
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

checkRest := proc()
    local i,j,alpha,G,J,bulk,face,R,s,cut,beta,K,rightForce;
    alpha := fit(0)[1];
    # Rows i >= 6 and i < N-6 have a symmetric stencil and all their
    # neighbours have one too. Check the first such row and its neighbours.
    for i from 0 to 9 do G[i] := fit(X(i))[2] end do;
    printf("gas row,bulk force,wall force,residual (per unit pressure and area)\n");
    s := 0;
    for i from 0 to 6 do
        J := [seq(j,j=max(0,i-3)..i+3)];
        bulk := -add(G[i][j]-G[j][i],j in J);
        face := 0;
        if i<4 then face := alpha[i] end if;
        R[i] := bulk+face;
        s := s+R[i];
        printf("%d,%.10f,%.10f,%.10f\n",i,bulk,face,R[i]);
    end do;
    # Independent pressure scale from the linearly exact interior cut.
    cut := 2*add(j*G[6][6+j],j=1..3);
    if cut<>1 or s<>0 or R[6]<>0 then error "incorrect section balance" end if;
    if R[0]=0 or R[4]=0 then error "lost the boundary or exterior residual" end if;
    beta := fit(N)[1];
    for i from N-10 to N-1 do K[i] := fit(X(i))[2] end do;
    for i from N-7 to N-1 do
        rightForce := -add(K[i][j]-K[j][i],j=i-3..min(N-1,i+3));
        if i>=N-4 then rightForce := rightForce-beta[i] end if;
        if rightForce <> -R[N-1-i] then error "reflection mismatch" end if;
    end do;
    printf("PASS exact section balance with nonzero row residuals\n");
end proc:
checkRest():
