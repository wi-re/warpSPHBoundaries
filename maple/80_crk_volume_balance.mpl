# Exact frozen-support identities on the nominal registered closedBox lattice.
# Lengths are in spacings, volumes in cell lengths, density in rho0 and
# forces in p0 times the cross section. Pressure in the force check is p0.
restart:
read FileTools:-JoinPath([FileTools:-ParentDirectory(__FILE__), "crk_volume_lattice.mpl"]):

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
