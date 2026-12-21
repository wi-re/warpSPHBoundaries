# Frozen nominal closedBox, in the units of Maple 80. Compare force
# distributions analytically. None is applied to a trajectory.
restart:
read FileTools:-JoinPath([FileTools:-ParentDirectory(__FILE__), "crk_volume_lattice.mpl"]):

# For the four directly accessible rows let f denote the pressure force
# before applying the physical unit endpoint load. Return exact minima of
# the largest residual for unrestricted, nonnegative and signed affine
# weights. The remaining rows impose their own independent lower bound.
limits := proc(f)
    local i,j,k,m0,m1,ss,tfree,tpos,taff,lo,hi,q,best,b,r;
    m0 := 1+add(f[i],i=0..3);
    m1 := add(Z(i)*f[i],i=0..3);
    tfree := abs(m0)/4;

    # Positivity requires max(0,-t-f_i) <= beta_i <= t-f_i.
    ss := sort([seq(f[i],i=0..3)]);
    tpos := max(tfree,ss[4],seq((-1-add(ss[i],i=1..k))/k,k=1..4));
    lo := add(max(0,-tpos-f[i]),i=0..3);
    hi := add(tpos-f[i],i=0..3);
    if lo>1 or hi<1 or tpos<ss[4] then error "positive bound unattainable" end if;

    # For affine weights, sum of residuals = m0, first moment = m1.
    # Support planes of the image of the 4-cube under (1,Z).
    taff := 0;
    best := 0;
    for j from 0 to 3 do
        q := abs(m1-Z(j)*m0)/add(abs(Z(i)-Z(j)),i=0..3);
        if q>taff then taff,best := q,j end if;
    end do;
    b := signum(m1-Z(best)*m0);
    for i from 0 to 3 do r[i] := b*taff*signum(i-best) end do;
    r[best] := m0-add(r[i],i=0..3);
    assertEqual("attained affine bound",max(seq(abs(r[i]),i=0..3)),taff);
    assertEqual("unit wall resultant",add(r[i]-f[i],i=0..3),1);
    assertEqual("affine endpoint moment",add(Z(i)*(r[i]-f[i]),i=0..3),0);
    [tfree,tpos,taff];
end proc:

# The same unit number density and unit mass as the nominal sampled
# layers. Integrate the uniform solid contributions to the gather, fit
# and legacy density, with unit donor volume in spacing units.
solidCount := i -> radialTail(Z(i)/4)+radialTail((gasCount-Z(i))/4):
completeVolume := i -> 1/(gasSum(i)+solidCount(i)):

checkCase := proc(label,V,completeFit,completeDensity)
    local i,j,last,h,interior,wall,shape,g,pressure,f,F,origin,alpha,theta,m,
          w,net,q,pure,pos,bound,tail,meanP,signedP,clip,rem,centroid,split,
          constantDemand,constantDeficit,constantPeak,eosPeak,slopePeak,bulkSlope;
    last := gasCount-1;
    interior := gasCount/2-1;
    for i from 0 to interior+3 do
        if completeFit then
            wall := solidTerms(Z(i));
            assertEqual([i,"gather completion"],wall[1][1],solidCount(i));
            shape := fit(Z(i),V,0,last,wall);
        else
            shape := fit(Z(i),V,0,last);
        end if;
        g[i] := shape[2];
        h[i] := shape[4][1];
        clip := `if`(completeDensity,shape[3][1],0);
        pressure[i] := density(i,shape[1],V,0,last,clip,clip);
    end do;
    alpha := fit(0,V,0,last)[1];
    m := add(V(j)*kernel(Z(j)),j=0..3);
    for i from 0 to 3 do theta[i] := V(i)*kernel(Z(i))/m end do;
    meanP := add(theta[i]*pressure[i],i=0..3);
    signedP := add(alpha[i]*pressure[i],i=0..3);
    F := (i,j) -> -(pressure[i]+pressure[j])*(V(i)*g[i][j]-V(j)*g[j][i])/2;
    for i from 0 to interior do
        f[i] := add(F(i,j),j=max(0,i-3)..i+3);
    end do;
    assertEqual([label,"untouched interior carries physical load"],add(f[i],i=0..interior),-1);
    tail := max(seq(abs(f[i]),i=4..interior));
    bound := limits(eval(f));
    pure := max(seq(abs(f[i]+alpha[i]),i=0..3),tail);
    pos := max(seq(abs(f[i]+theta[i]),i=0..3),tail);
    centroid := -add(Z(i)*f[i],i=0..interior);
    printf("%s | max density bias %.12g | signed and mean recovered pressures %.12g, %.12g\n",
           label,evalf[22](max(seq(abs(pressure[i]-1),i=0..interior))),evalf[22](signedP),evalf[22](meanP));
    printf("gas pair force before endpoint, rows 0..9 %a\n",[seq(evalf[10](f[i]),i=0..9)]);
    printf("physical load, signed and positive raw splits: %.12g, %.12g | outside %.12g\n",
           evalf[22](pure),evalf[22](pos),evalf[22](tail));
    printf("sharp lower bounds including outside: free, positive, affine = %a\n",
           [seq(evalf[12](max(q,tail)),q in bound)]);
    printf("unrestricted rest-cancelling weights on all rows: centroid %.12g, absolute sum %.12g\n",
           evalf[22](centroid),evalf[22](add(abs(f[i]),i=0..interior)));
    # Cross-test a projection determined from the *constant* operator,
    # without using the actual pressures to choose the static weights.
    for i from 0 to interior do
        constantDemand[i] := add(V(i)*g[i][j]-V(j)*g[j][i],j=max(0,i-3)..i+3);
        bulkSlope[i] := -add((Z(i)+Z(j))*(V(i)*g[i][j]-V(j)*g[j][i])/2,
                             j=max(0,i-3)..i+3);
    end do;
    constantDeficit := 1-add(constantDemand[i],i=0..3);
    for i from 0 to interior do
        split[i] := `if`(i<4,constantDemand[i]+constantDeficit/4,0);
    end do;
    assertEqual("projected constant resultant",add(split[i],i=0..3),1);
    constantPeak := max(seq(abs(split[i]-constantDemand[i]),i=0..interior));
    eosPeak := max(seq(abs(f[i]+split[i]),i=0..interior));
    slopePeak := max(seq(abs(1+bulkSlope[i]),i=0..interior));
    printf("projected uniform operator shares %a | constant %.12g, EOS %.12g, slope %.12g, EOS with mean pressure %.12g\n",
        [seq(evalf[10](split[i]),i=0..3)],evalf[22](constantPeak),evalf[22](eosPeak),
        evalf[22](slopePeak),evalf[22](max(seq(abs(f[i]+meanP*split[i]),i=0..interior))));
    assertEqual("endpoint load error with mean pressure",
        add(f[i]+meanP*split[i],i=0..interior),meanP-1);
    if completeFit then
        # Prescribed solid pressure one. In the reciprocal integral the
        # constant coefficient makes the fundamental theorem applicable.
        origin := fit(0,V,0,last,solidTerms(0))[1];
        for i from 0 to 3 do w[i] := (1+pressure[i])*(origin[i]-V(i)*h[i])/2 end do;
        net := add(w[i],i=0..3);
        if net<=0 then error "nonpositive mixed resultant" end if;
        rem := max(tail,seq(abs(f[i]+w[i]/net),i=0..3));
        assertEqual("normalized pair traction",add(w[i]/net,i=0..3),1);
        printf("continuum pairs with solid pressure one: load %.12g, normalized peak %.12g, normalized weights %a\n",
               evalf[22](net),evalf[22](rem),[seq(evalf[10](w[i]/net),i=0..3)]);
    end if;
end proc:

checkCase("gas only",gasVolume,false,false):
checkCase("solid fit only",gasVolume,true,false):
checkCase("solid gather and fit",completeVolume,true,false):
checkCase("solid gather, fit and legacy density",completeVolume,true,true):
printf("PASS exact pressure lift bounds, half-box loads and homogeneous solid completion\n"):
