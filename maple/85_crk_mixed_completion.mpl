# Frozen nominal closedBox. Run from the curvatureBoundaries root.
restart:
read FileTools:-JoinPath([FileTools:-ParentDirectory(__FILE__), "crk_volume_lattice.mpl"]):

# In spacing units use d=s-z. Integrate the missing geometric measure
# using exact B7 polynomial pieces, then differentiate at fixed sources.
solidTerms := proc(z)
    local side, q, lo, hi, k, left, right, a, b, v, moments, gradients;
    moments := [0,0,0];
    left, right := -16, gasCount+16;
    for side in [[left,0],[gasCount,right]] do
        for k from 0 to 2 do
            for v in [[-1,side[1],min(side[2],z)],[1,max(side[1],z),side[2]]] do
                if v[2] >= v[3] then next end if;
                a,b := sort([v[1]*(v[2]-z)/4,v[1]*(v[3]-z)/4])[];
                lo := 0;
                for hi in profiles["B7"][2] do
                    if max(a,lo) < min(b,hi) then
                        moments[k+1] := moments[k+1] + normalization*(4*v[1])^k*
                            int(q^k*b7(q,(lo+hi)/2),q=max(a,lo)..min(b,hi));
                    end if;
                    lo := hi;
                end do;
            end do;
        end do;
    end do;
    gradients := [seq(
        (left-z)^k*kernel(left-z)-(-z)^k*kernel(-z)
        +(gasCount-z)^k*kernel(gasCount-z)-(right-z)^k*kernel(right-z)
        +`if`(k=0,0,k*moments[k]), k=0..2)];
    [moments,gradients];
end proc:

completedFit := z -> fit(z,gasVolume,0,gasCount-1,solidTerms(z)):

# Independent left-solid moment at each active gas row from truncated powers
# and the complete 1D B7 moments at the left endpoint (reflection).
leftSolidLayer := proc(z,k,power)
    local j, r;
    normalization*(-4)^k*add((-1)^j*binomial(7,j)*
        add((-1)^r*binomial(k,r)*(1-2*j/7)^(k-r)*
            max(0,1-2*j/7-z/4)^(power+1+r)/(power+1+r),r=0..k),j=0..3);
end proc:

for i from 0 to 4 do
    solidCheck := solidTerms(Z(i)):
    assertEqual([i,"exact B7 pieces versus truncated powers"],solidCheck[1],
        [seq(leftSolidLayer(Z(i),k,6),k=0..2)]):
    assertEqual([i,"fixed-basis derivatives versus differentiated layers"],solidCheck[2],
        [seq(-3/2*leftSolidLayer(Z(i),k,5),k=0..2)]):
    assertEqual([i,"wall reflection"],solidTerms(gasCount-Z(i)),
        [[seq((-1)^k*solidCheck[1][k+1],k=0..2)],
         [seq((-1)^(k+1)*solidCheck[2][k+1],k=0..2)]]):
end do:

report := proc(label,R)
    local peak, outside, bounds, i, lo, hi;
    lo,hi := 0,gasCount/2-1;
    peak := max(seq(abs(R[i]),i=lo..hi));
    outside := max(seq(abs(R[i]),i=4..hi));
    bounds := select(i -> evalb(R[i] <> 0),[seq(i,i=lo..hi)]);
    printf("%s | max=%.12g | max outside=%.12g | last left row=%a | left sum=%.12g\n",
        label,evalf[22](peak),evalf[22](outside),
        `if`(nops(bounds)=0,"none",max(op(bounds))),evalf[22](add(R[i],i=lo..hi)));
    printf("left rows 0..9: %a\n",[seq(evalf[12](R[i]),i=0..9)]);
end proc:

compare := proc()
    local i,j,N,mid,lo,hi,cut,mode,label,fitGas,fitMixed,fitSample,
          gasDensity,mixedDensity,sampledDensity,V,L,T,fh,P,G,F,R,A,
          ext,U,pressureAtFace,reference,constant,deltaG,wallLoad,
          pairChange,netLeft,edge,weakError,leftTrace,rightTrace;
    N, mid := gasCount,gasCount/2;
    for i from -3 to N+2 do
        fitSample[i] := fit(Z(i),i -> fullVolume,-16,N+15);
        sampledDensity[i] := density(i,fitSample[i][1],i -> fullVolume,-16,N+15);
        assertEqual([i,"sampled legacy density"],sampledDensity[i],fullSum);
    end do;
    for i from 0 to N-1 do
        fitGas[i] := fit(Z(i),gasVolume,0,N-1);
        fitMixed[i] := completedFit(Z(i));
        gasDensity[i] := density(i,fitGas[i][1],gasVolume,0,N-1);
        mixedDensity[i] := density(i,fitMixed[i][1],gasVolume,0,N-1);
        if i >= 4 and i < N-4 then
            assertEqual([i,"density untouched outside solid support"],mixedDensity[i],gasDensity[i]);
            assertEqual([i,"no wall moments outside solid support"],fitMixed[i][3..4],[[0,0],[0,0]]);
            for j from i-3 to i+3 do
                assertEqual([i,j,"gas gradients untouched outside solid support"],
                    fitMixed[i][2][j],fitGas[i][2][j]);
            end do;
        end if;
    end do;
    printf("max gas density biases, gas-only and mixed: %.12g, %.12g\n",
        evalf[22](max(seq(abs(gasDensity[i]-1),i=0..mid-1))),
        evalf[22](max(seq(abs(mixedDensity[i]-1),i=0..mid-1))));
    printf("legacy density ratios at left, gas-only and mixed: %a\n",
        [seq([evalf[12](gasDensity[i]),evalf[12](mixedDensity[i])],i=0..5)]);

    L := fit(0,gasVolume,0,N-1)[1];
    T := fit(N,gasVolume,0,N-1)[1];
    assertEqual("left endpoint unit distribution",add(L[i],i=0..3),1);
    assertEqual("right endpoint unit distribution",add(T[i],i=N-4..N-1),1);
    ext := i -> `if`(i<4,L[i],`if`(i>=N-4,-T[i],0));
    printf("gas-only endpoint weights used by both endpoint comparisons: %a\n",[seq(evalf[12](L[i]),i=0..3)]);
    U := completedFit(0)[1];
    printf("gas subset of mixed endpoint trace, mass and first moment: %.12g, %.12g\n",
        evalf[22](add(U[i],i=0..3)),evalf[22](add(U[i]*Z(i),i=0..3)));

    # A changed reciprocal gradient reaches gas rows outside the solid clip.
    pairChange := [];
    for i from 4 to 8 do
        for j from i-3 to i+3 do
            deltaG := fitMixed[j][2][i]-fitGas[j][2][i];
            if deltaG <> 0 then
                pairChange := [op(pairChange),[i,j,evalf[12](deltaG)]];
            end if;
        end do;
    end do;
    assertEqual("mixed coefficient change propagates beyond endpoint",evalb(nops(pairChange)>0),true);
    assertEqual("maximum reach of mixed change at fixed pressure",
        max(seq(edge[1],edge in pairChange)),6);
    printf("changed reciprocal gradients [gas row, source row, delta G_ji]: %a\n",pairChange);

    for label in ["gas-only","mixed","sampled"] do
        if label = "sampled" then
            V,fh,lo,hi := i -> fullVolume,eval(fitSample),-3,N+2;
        else
            V,lo,hi := gasVolume,0,N-1;
            fh := `if`(label="gas-only",eval(fitGas),eval(fitMixed));
        end if;
        G := (i,j) -> (V(i)*fh[i][2][j]-V(j)*fh[j][2][i])/2;
        for mode in ["constant","legacy EOS","frozen gas-only EOS","slope"] do
            if mode="frozen gas-only EOS" and label<>"mixed" then next end if;
            for i from lo to hi do
                if mode = "constant" then
                    P[i] := 1;
                elif mode = "slope" then
                    P[i] := Z(i);
                elif mode = "frozen gas-only EOS" or label = "gas-only" then
                    P[i] := gasDensity[i];
                elif label = "mixed" then
                    P[i] := mixedDensity[i];
                else
                    P[i] := sampledDensity[i];
                end if;
            end do;
            F := (i,j) -> -(P[i]+P[j])*G(i,j);
            cut := proc(k)
                local a,b;
                add(add(F(a,b),b=k..a+3),a=k-3..k-1);
            end proc;
            for i from 0 to N-1 do
                A[i] := add(F(i,j),j=max(lo,i-3)..min(hi,i+3));
                if label <> "sampled" then
                    pressureAtFace := `if`(mode="slope" and i>=N-4,N,
                                          `if`(mode="slope",0,1));
                    A[i] := A[i]+ext(i)*pressureAtFace;
                end if;
                if mode="constant" then constant[i] := A[i] end if;
                R[i] := A[i]+`if`(mode="slope",1,0);
            end do;
            if mode <> "slope" then
                for i from 0 to mid-1 do
                    assertEqual([label,mode,i,"constant datum reflection"],A[N-1-i],-A[i]);
                end do;
            else
                for i from 0 to mid-1 do
                    assertEqual([label,mode,i,"slope and intercept reflection"],A[N-1-i],
                        A[i]-N*constant[i]);
                end do;
            end if;
            if label <> "sampled" then
                assertEqual([label,mode,"unreachable left cut"],
                    add(A[i],i=4..mid-1),cut(mid)-cut(4));
                if mode <> "slope" then
                    reference := `if`(mode="constant",1-fullVolume,0);
                    assertEqual([label,mode,"one physical wall load"],add(A[i],i=0..mid-1),reference);
                end if;
            else
                reference := `if`(mode="slope",1-fullVolume,0);
                for i from 0 to N-1 do
                    assertEqual([label,mode,i,"uniform sampled stencil"],R[i],reference);
                end do;
            end if;
            if label="mixed" and mode="constant" then
                # Conditional continuum pair extension with prescribed unit
                # pressure and the same mixed fit evaluated at solid queries.
                # The reciprocal constant term is the corrected endpoint
                # value; the exterior endpoint has no gas support.
                for i from 0 to mid-1 do
                    wallLoad[i] := -V(i)*fitMixed[i][4][1]+`if`(i<4,U[i],0);
                    R[i] := A[i]-ext(i)+wallLoad[i];
                end do;
                netLeft := add(wallLoad[i],i=0..mid-1);
                printf("continuum pair unit-pressure left load: %.12g (direct %.12g, reciprocal %.12g)\n",
                    evalf[22](netLeft),evalf[22](-add(V(i)*fitMixed[i][4][1],i=0..3)),
                    evalf[22](add(U[i],i=0..3)));
                assertEqual("continuum pair left-section force",add(R[i],i=0..mid-1),netLeft-fullVolume);
                report("mixed / constant / conditional continuum pair",R);
                for i from 0 to mid-1 do
                    R[i] := A[i];
                end do;
            end if;
            if label="sampled" then
                printf("sampled left donor load under %s: %.12g\n",mode,
                    evalf[22](add(add(F(i,j),j=max(lo,i-3)..-1),i=0..2)));
            end if;
            report(cat(label," / ",mode),R);
            if label <> "sampled" and mode <> "constant" then
                leftTrace := add(L[i]*P[i],i=0..3);
                rightTrace := add(T[i]*P[i],i=N-4..N-1);
                if mode="slope" then
                    assertEqual([label,"affine endpoint trace"],[leftTrace,rightTrace],[0,N]);
                end if;
                for i from 0 to N-1 do
                    weakError[i] := R[i]+ext(i)*(P[i]-`if`(i<4,leftTrace,rightTrace))/2;
                end do;
                assertEqual([label,mode,"weak redistribution leaves left load fixed"],
                    add(weakError[i],i=0..mid-1),add(R[i],i=0..mid-1));
                assertEqual([label,mode,"weak redistribution leaves right load fixed"],
                    add(weakError[i],i=mid..N-1),add(R[i],i=mid..N-1));
                report(cat(label," / ",mode," / weak replacement"),weakError);
            end if;
        end do;
    end do;
end proc:

compare():
printf("PASS mixed B7 solid moments, frozen CRK gas pairs, and nominal closedBox pressure comparison\n"):
