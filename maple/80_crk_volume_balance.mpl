# Exact frozen-support identities on the nominal registered closedBox lattice.
# Lengths are in spacings, volumes in cell lengths, density in rho0 and
# forces in p0 times the cross section. Pressure in the force check is p0.
restart:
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
fit := proc(z, V, first, last)
    local J, j, k, d, qj, q, p, w, dw, M, dM, moment, slopeMoment, coefficients, derivatives, phi, G;
    J := select(j -> abs(Z(j)-z)<4,[seq(j,j=first..last)]);
    for j in J do
        d[j] := Z(j)-z;
        qj := abs(d[j])/4;
        p := V(j)*normalization/4*b7(q,qj);
        w[j] := subs(q=qj,p);
        dw[j] := -signum(d[j])/4*subs(q=qj,diff(p,q));
    end do;
    moment := [seq(add(w[j]*d[j]^k,j in J),k=0..2)];
    slopeMoment := [seq(add(dw[j]*d[j]^k,j in J),k=0..2)];
    M := Matrix([[moment[1],moment[2]],[moment[2],moment[3]]]);
    dM := Matrix([[slopeMoment[1],slopeMoment[2]],[slopeMoment[2],slopeMoment[3]]]);
    if LinearAlgebra:-Determinant(M) <= 0 then error "singular affine fit at %1",z end if;
    coefficients := LinearAlgebra:-LinearSolve(M,Vector([1,0]));
    derivatives := LinearAlgebra:-LinearSolve(M,Vector([0,1])-dM.coefficients);
    for j in J do
        phi[j] := w[j]*(coefficients[1]+d[j]*coefficients[2]);
        G[j] := dw[j]*(coefficients[1]+d[j]*coefficients[2])+w[j]*(derivatives[1]+d[j]*derivatives[2]);
    end do;
    assertEqual([z,"value and gradient reproduction"],
        [add(phi[j],j in J),add(phi[j]*d[j],j in J),add(G[j],j in J),add(G[j]*d[j],j in J)], [1,0,0,1]);
    [eval(phi),eval(G)];
end proc:

density := proc(i, phi, V, first, last)
    local j, denom;
    denom := add(phi[j]*V(j),j=max(first,i-3)..min(last,i+3));
    if denom <= 0 then error "nonpositive legacy density denominator at %1",i end if;
    add(phi[j],j=max(first,i-3)..min(last,i+3))/denom;
end proc:

gasPressure := proc(label, V, expectedInteriorVolume, lastAffected)
    local i, j, fits, F, trace, R, rho, bulk, face, total, cut, maxR, maxDensityBias;
    trace := fit(0,V,0,gasCount-1)[1];
    assertEqual([label,"left endpoint load"],add(trace[i],i=0..3),1);
    for i from 0 to 13 do fits[i] := fit(Z(i),V,0,gasCount-1) end do;
    F := (i,j) -> -(V(i)*fits[i][2][j]-V(j)*fits[j][2][i]);
    total := 0;
    maxR, maxDensityBias := 0, 0;
    for i from 0 to 10 do
        rho := density(i,fits[i][1],V,0,gasCount-1);
        bulk := add(F(i,j),j=max(0,i-3)..i+3);
        face := `if`(i<4,trace[i],0);
        R[i] := bulk+face;
        total := total+R[i];
        maxR := max(maxR,abs(R[i]));
        maxDensityBias := max(maxDensityBias,abs(rho-1));
        printf("%s,%d,%.12g,%.12g,%.12g,%.12g,%.12g\n",label,i,
               evalf[22](V(i)),evalf[22](rho),evalf[22](bulk),evalf[22](face),evalf[22](R[i]));
    end do;
    # Gather the pressure force carried across the cut after row 10 from its
    # k-pair multiplicity at offset k. Uniform interior reproduction gives v.
    cut := add(j*F(10,10+j),j=1..3);
    assertEqual([label,"section force"],cut,-expectedInteriorVolume);
    assertEqual([label,"section residual"],total,1-expectedInteriorVolume);
    assertEqual([label,"last affected row"],evalb(R[lastAffected]<>0),true);
    for i from lastAffected+1 to 10 do assertEqual([label,i,"outside residual"],R[i],0) end do;
    printf("%s section=%.12g max_row_residual=%.12g max_density_bias=%.12g\n",label,
           evalf[22](total),evalf[22](maxR),evalf[22](maxDensityBias));
    [maxR,maxDensityBias];
end proc:

sampledPressure := proc()
    local i, j, fits, F, rho, gas, leftWall, wallSum, volume;
    volume := i -> fullVolume;
    # Every donor of every fit used here lies well inside the full sampled
    # lattice [-16,183]. A sample at the outer reservoir edge is never used.
    for i from -3 to 13 do fits[i] := fit(Z(i),volume,-16,gasCount+15) end do;
    F := (i,j) -> -fullVolume*(fits[i][2][j]-fits[j][2][i]);
    wallSum := 0;
    for i from 0 to 10 do
        rho := density(i,fits[i][1],volume,-16,gasCount+15);
        gas := add(F(i,j),j=max(0,i-3)..i+3);
        leftWall := add(F(i,j),j=i-3..-1);
        assertEqual([i,"sampled rest force"],gas+leftWall,0);
        assertEqual([i,"sampled density"],rho,fullSum);
        wallSum := wallSum+leftWall;
        printf("sampled,%d,%.12g,%.12g,%.12g,%.12g,0\n",i,
               evalf[22](fullVolume),evalf[22](rho),evalf[22](gas),evalf[22](leftWall));
    end do;
    assertEqual("sampled section load",wallSum,fullVolume);
    printf("sampled force from left wall=%.12g\n",evalf[22](wallSum));
end proc:

printf("full sum=%a full volume=%a\n",fullSum,fullVolume):
assertEqual("B7 half occupancy",radialTail(0),1/2):
assertEqual("full lattice B7 sum",fullSum,1-1/2^21):
printf("volume choice,left gas row,V/dx,rho/rho0,bulk force,wall force,residual\n"):
geometric := gasPressure("geometric", i -> 1, 1, 5):
matched := gasPressure("matched", i -> fullVolume, fullVolume, 5):
gasOnly := gasPressure("gas-only", gasVolume, fullVolume, 8):
occupancy := gasPressure("occupancy", occupiedVolume, fullVolume, 9):
sampledPressure():
assertEqual("geometric density",geometric[2],0):
assertEqual("matched density",matched[2],abs(fullSum-1)):
printf("PASS exact closedBox volume, density and pressure-load identities\n"):
