# Nominal closedBox gas lattice, B7 apparent volumes and the differentiated RK fit.
read FileTools:-JoinPath([FileTools:-ParentDirectory(__FILE__), "kernel_profiles.mpl"]):

b7 := profiles["B7"][3]:
normalization := 823543/92160:
gasCount := 200-2*16:
Z := i -> i+1/2:

assertEqual := proc(label, actual, expected)
    if actual <> expected then error "failed %1, obtained %2, expected %3", label, actual, expected end if;
end proc:

kernel := proc(d)
    local q;
    q := abs(d)/4;
    if q >= 1 then return 0 end if;
    normalization/4*b7(q,q);
end proc:

radialTail := proc(lower)
    local q, span, lo, hi, integral;
    integral := 0;
    for span in [[0,1/7],[1/7,3/7],[3/7,5/7],[5/7,1]] do
        lo, hi := max(lower,span[1]), span[2];
        if lo < hi then integral := integral + int(b7(q,(lo+hi)/2),q=lo..hi) end if;
    end do;
    normalization*integral;
end proc:

gasSum := proc(i)
    local j;
    add(kernel(i-j), j=max(0,i-3)..min(gasCount-1,i+3));
end proc:
fullSum := add(kernel(j),j=-3..3):
fullVolume := 1/fullSum:
gasVolume := i -> 1/gasSum(i):
occupiedVolume := i -> (1-radialTail(Z(i)/4)-radialTail((gasCount-Z(i))/4))/gasSum(i):

# Evaluate the least-squares moment equation and its differentiated equation
# at z. Both use the same fixed donor coordinates d_j=x_j-z. The right-hand
# side for a displaced query z+t is (1,t), so its derivative is (0,1).
fit := proc(z, V, first, last, wall := [[0,0,0],[0,0,0]])
    local J, j, k, d, qj, q, p, w, dw, M, dM, moment, slopeMoment, coefficients, derivatives, phi, G, value, slope;
    J := select(j -> abs(Z(j)-z)<4,[seq(j,j=first..last)]);
    for j in J do
        d[j] := Z(j)-z;
        qj := abs(d[j])/4;
        p := V(j)*normalization/4*b7(q,qj);
        w[j] := subs(q=qj,p);
        dw[j] := -signum(d[j])/4*subs(q=qj,diff(p,q));
    end do;
    moment := [seq(add(w[j]*d[j]^k,j in J)+wall[1][k+1],k=0..2)];
    slopeMoment := [seq(add(dw[j]*d[j]^k,j in J)+wall[2][k+1],k=0..2)];
    M := Matrix([[moment[1],moment[2]],[moment[2],moment[3]]]);
    dM := Matrix([[slopeMoment[1],slopeMoment[2]],[slopeMoment[2],slopeMoment[3]]]);
    if LinearAlgebra:-Determinant(M) <= 0 then error "singular affine fit at %1",z end if;
    coefficients := LinearAlgebra:-LinearSolve(M,Vector([1,0]));
    derivatives := LinearAlgebra:-LinearSolve(M,Vector([0,1])-dM.coefficients);
    for j in J do
        phi[j] := w[j]*(coefficients[1]+d[j]*coefficients[2]);
        G[j] := dw[j]*(coefficients[1]+d[j]*coefficients[2])+w[j]*(derivatives[1]+d[j]*derivatives[2]);
    end do;
    # Include both the raw solid moments and their fixed-basis derivatives.
    value := [seq(coefficients[1]*wall[1][k]+coefficients[2]*wall[1][k+1],k=1..2)];
    slope := [seq(coefficients[1]*wall[2][k]+coefficients[2]*wall[2][k+1]
                 +derivatives[1]*wall[1][k]+derivatives[2]*wall[1][k+1],k=1..2)];
    assertEqual([z,"value and gradient reproduction"],
        [add(phi[j],j in J)+value[1],add(phi[j]*d[j],j in J)+value[2],
         add(G[j],j in J)+slope[1],add(G[j]*d[j],j in J)+slope[2]], [1,0,0,1]);
    [eval(phi),eval(G),value,slope];
end proc:

# Legacy equal-mass gas density relative to rho0.
density := proc(i, phi, V, first, last, wallMass := 0, wallVolume := 0)
    local j, denom;
    denom := wallVolume+add(phi[j]*V(j),j=max(first,i-3)..min(last,i+3));
    if denom <= 0 then error "nonpositive legacy density denominator at %1",i end if;
    (wallMass+add(phi[j],j=max(first,i-3)..min(last,i+3)))/denom;
end proc:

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
