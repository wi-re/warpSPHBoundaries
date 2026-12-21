# Exact constant-pressure correction on the nominal closedBox lattice.
# Reuse the frozen B7 volume choices and differentiated fit from Maple 80.
# Lengths and forces are in Delta x and p0 * cross section, respectively.
restart:
read FileTools:-JoinPath([FileTools:-ParentDirectory(__FILE__), "crk_volume_lattice.mpl"]):


checkLocalRest := proc(label, V, interiorVolume)
    local i, j, cut, trace, fits, kernelSum, edge, force, beta, mode,
          residual, total, transfer, restored, farTotal,
          base, negative, cycle, direct, weak, affineForce, maxDirect, maxWeak;

    trace := fit(0,V,0,gasCount-1)[1];
    for i from 0 to 13 do
        fits[i] := fit(Z(i),V,0,gasCount-1)[2];
    end do;
    edge := (i,j) -> (V(i)*fits[i][j]-V(j)*fits[j][i])/2;
    force := i -> -2*add(edge(i,j),j=max(0,i-3)..i+3);
    assertEqual([label,"interior section load"],
        2*add(j*edge(10,10+j),j=1..3),interiorVolume);
    kernelSum := add(kernel(Z(i)),i=0..3);

    for mode in ["signed RK","nonnegative kernel"] do
        for i from 0 to 10 do
            if i >= 4 then
                beta[i] := 0;
            elif mode = "signed RK" then
                beta[i] := trace[i];
            else
                beta[i] := kernel(Z(i))/kernelSum;
            end if;
            residual[i] := force(i)+beta[i];
        end do;
        assertEqual([label,mode,"physical wall load"],add(beta[i],i=0..10),1);
        total := add(residual[i],i=0..10);
        assertEqual([label,mode,"section incompatibility"],total,1-interiorVolume);
        if interiorVolume <> 1 then
            next;
        end if;

        transfer[-1] := 0;
        for i from 0 to 10 do
            transfer[i] := add(residual[j],j=0..i)/2;
            assertEqual([mode,i,"corrected row force"],
                residual[i]-2*(transfer[i]-transfer[i-1]),0);
        end do;
        if residual[5] = 0 or transfer[4] = 0
           or ormap(i -> transfer[i] <> 0,[5,6,7,8,9,10]) then
            error "incorrect correction extent";
        end if;

        # Linear pressure p = Z, with prescribed left pressure zero.
        # Measure the direct split for each set of weights. The weak split
        # here presupposes a matching affine trace, hence signed weights.
        maxDirect := 0;
        maxWeak := 0;
        for i from 0 to 10 do
            affineForce := -add(edge(i,j)*(Z(i)+Z(j)),j=max(0,i-3)..i+3)
                           -transfer[i]*(Z(i)+Z(i+1))+transfer[i-1]*(Z(i)+Z(i-1));
            direct := affineForce + 1;
            maxDirect := max(maxDirect,abs(direct));
            if mode = "signed RK" then
                weak := direct+beta[i]*Z(i)/2;
                maxWeak := max(maxWeak,abs(weak));
                assertEqual([mode,i,"weak moment"],weak,
                    1-add(edge(i,j)*Z(j),j=max(0,i-3)..i+3)
                      -transfer[i]*Z(i+1)+transfer[i-1]*Z(i-1));
            end if;
            if i >= 6 then assertEqual([mode,i,"unmodified affine row"],direct,0) end if;
        end do;
        printf("%s max direct affine error: %a\n",mode,evalf[12](maxDirect));
        if mode = "signed RK" then
            printf("%s max weak affine error: %a\n",mode,evalf[12](maxWeak));
        end if;
        # Check each coefficient by the independent cross-section sum.
        for cut from 1 to 11 do
            farTotal := add(add(edge(i,j),j=max(cut,i+2)..i+3),
                            i=max(0,cut-3)..cut-1);
            restored := edge(cut-1,cut)+transfer[cut-1];
            assertEqual([mode,cut,"section load"],
                2*(farTotal+restored),add(beta[i],i=0..cut-1));
            if restored <= 0 then
                error "nearest pair reversal";
            end if;
        end do;
        # Non-nearest edges are untouched. Scan the end and the uniform band.
        negative := [];
        for i from 0 to 10 do
            for j from i+2 to i+3 do
                base := edge(i,j);
                if base < 0 then
                    negative := [op(negative),[i,j]];
                end if;
            end do;
        end do;
        assertEqual([mode,"original attractive end pairs"],negative,[[0,3]]);
        # Existence check only. A cycle 0->3->1->0 reverses that sign
        # and has zero row sums independently of the pressure correction.
        cycle := -2*edge(0,3);
        printf("%s original K03: %a\n",mode,evalf[12](edge(0,3)));
        if edge(0,3)+cycle <= 0 or edge(0,1)+transfer[0]-cycle <= 0
            or edge(1,3)-cycle <= 0 then
            error "repulsive end stencil not attained";
        end if;
        printf("%s nearest edge corrections: %a\n",mode,
               [seq(evalf[10](transfer[i]),i=0..4)]);
    end do;
    printf("%s unit-traction section residual: %a\n",label,1-interiorVolume);
end proc:

checkLocalRest("geometric",i -> 1,1):
checkLocalRest("matched",i -> fullVolume,fullVolume):
checkLocalRest("gas-only",gasVolume,fullVolume):
checkLocalRest("occupancy",occupiedVolume,fullVolume):

# Exact fixed-mass identity with separate bulk, correction, and wall impulses.
mid0 := old0+(bulk+correction+wall0)/(2*mass0):
mid1 := old1+(-bulk-correction+wall1)/(2*mass1):
kick0 := (bulk+correction+wall0)/mass0:
kick1 := (-bulk-correction+wall1)/mass1:
kinetic := (mass0*((old0+kick0)^2-old0^2)+mass1*((old1+kick1)^2-old1^2))/2:
thermal := (mid1-mid0)*(bulk+correction)+prescribedWork-mid0*wall0-mid1*wall1:
assertEqual("compatible work including pair correction",normal(kinetic+thermal-prescribedWork),0):
printf("PASS exact local rest balance, pair and section signs, and accepted work identity\n"):
