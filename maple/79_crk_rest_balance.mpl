# Exact constant-pressure consistency test on the nominal closedBox lattice.
# x is measured in spacings from the left gas face. V = dx = m/rho.
restart:
read FileTools:-JoinPath([FileTools:-ParentDirectory(__FILE__), "crk_rest_lattice.mpl"]):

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
