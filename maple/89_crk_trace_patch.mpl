# Exact endpoint contractions on measured Warp gas forces and volumes.
restart:
read FileTools:-JoinPath([FileTools:-ParentDirectory(__FILE__), "crk_volume_lattice.mpl"]):
Digits := 40:
read FileTools:-JoinPath([FileTools:-ParentDirectory(__FILE__), "crk_reflection_input.mpl"]):

checkProjection := proc(t,n,face,rows,cut,mode)
    local S,i,j,k,d,w,q,x,H,V,u,fx,shift,beta,linear,firstProj,m0,m1,m2,
          determinant,qsum,qoffset,positive,minWeight,maxWeight,
          negatives,meanSpeed,projSpeed,affineSpeed,uMin,uMax,
          positiveSum,negativeSum,share,approach,l1,peak,kernelPeak,
          ranked,tau,opt,best,optimalSpeed;
    S := [seq(i,i=1..nops(rows))];
    if nops(S)<2 then error "missing face donors at %1 normal %2",t,n end if;
    for i in S do
        x[i],H[i],u[i],V[i],fx[i] := rows[i][];
        d[i] := face-n*x[i];
        w[i] := V[i]*W(d[i],H[i]);
        if w[i]<=0 then error "nonpositive endpoint kernel weight" end if;
        # fx is pressure force divided by p0 A. The applied endpoint
        # impulse points along -n, so the cancellation demand is n*fx.
        q[i] := n*fx[i];
    end do;

    qsum := add(q[i],i in S);
    qoffset := add(d[i]*q[i],i in S);
    # As in Maple 88, the correction is equal force per incident row.
    # It does not solve the mass-weighted acceleration minimax problem
    # when the gas masses differ.
    shift := (1-qsum)/nops(S);
    for i in S do beta[i] := q[i]+shift end do;
    assertEqual([t,n,"unit projected wall resultant"],add(beta[i],i in S),1);
    firstProj := add(beta[i]*d[i],i in S);
    assertEqual([t,n,"projected first moment"],firstProj,
        qoffset+(1-qsum)*add(d[i],i in S)/nops(S));
    for i in S do
        assertEqual([t,n,i,"equal normal residual after projection"],
            fx[i]-n*beta[i],-n*shift);
    end do;

    m0 := add(w[i],i in S);
    m1 := add(w[i]*d[i],i in S);
    m2 := add(w[i]*d[i]^2,i in S);
    determinant := m0*m2-m1^2;
    if determinant<=0 then error "singular signed trace" end if;
    for i in S do
        positive[i] := w[i]/m0;
        linear[i] := w[i]*(m2-m1*d[i])/determinant;
    end do;
    assertEqual([t,n,"kernel mean unit sum and first moment"],
        [add(positive[i],i in S),add(d[i]*positive[i],i in S)],[1,m1/m0]);
    assertEqual([t,n,"signed endpoint partition and affine moment"],
        [add(linear[i],i in S),add(d[i]*linear[i],i in S)],[1,0]);

    minWeight := min(seq(beta[i],i in S));
    maxWeight := max(seq(beta[i],i in S));
    negatives := nops(select(i -> beta[i]<0,S));
    projSpeed := n*add(beta[i]*u[i],i in S);
    meanSpeed := n*add(positive[i]*u[i],i in S);
    affineSpeed := n*add(linear[i]*u[i],i in S);
    uMin := min(seq(n*u[i],i in S));
    uMax := max(seq(n*u[i],i in S));
    if meanSpeed<uMin or meanSpeed>uMax then error "kernel mean left the convex hull" end if;

    # A nonnegative unit distribution attaining the minimum L1 residual.
    positiveSum := add(max(q[i],0),i in S);
    negativeSum := add(max(-q[i],0),i in S);
    if positiveSum=0 then error "no positive demand on this face" end if;
    for i in S do share[i] := max(q[i],0)/positiveSum end do;
    assertEqual([t,n,"nonnegative resultant"],add(share[i],i in S),1);
    l1 := add(abs(q[i]-share[i]),i in S);
    assertEqual([t,n,"sharp L1 bound"],l1,negativeSum+abs(1-positiveSum));
    approach := n*add(share[i]*u[i],i in S);
    if approach<uMin or approach>uMax then error "approach outside donor range" end if;
    peak := max(seq(abs(q[i]-share[i]),i in S));
    kernelPeak := max(seq(abs(q[i]-positive[i]),i in S));
    # Euclidean projection onto the probability simplex. Check both
    # sharp bounds independently, including the largest negative demand.
    ranked := sort([seq(q[i],i in S)],`>`);
    tau := max(seq((add(ranked[j],j=1..k)-1)/k,k in S));
    for i in S do opt[i] := max(q[i]-tau,0) end do;
    assertEqual([t,n,"simplex resultant"],add(opt[i],i in S),1);
    assertEqual([t,n,"simplex L1"],add(abs(q[i]-opt[i]),i in S),l1);
    best := max(seq(abs(q[i]-opt[i]),i in S));
    assertEqual([t,n,"simplex peak"],best,max(abs(shift),-min(op(ranked)),tau));
    optimalSpeed := n*add(opt[i]*u[i],i in S);
    if optimalSpeed<uMin or optimalSpeed>uMax then error "simplex speed outside range" end if;
    printf("%.10f,%d,%s,%d,%d",evalf(t),n,mode,nops(S),negatives);
    for i in [minWeight,maxWeight,qsum,shift,firstProj,m1/m0,projSpeed,meanSpeed,
              signum(projSpeed),signum(meanSpeed),affineSpeed,uMin,uMax,
              positiveSum,approach,l1,peak,kernelPeak,max(seq(share[j],j in S)),
              best,optimalSpeed,max(seq(opt[j],j in S)),qsum-n*cut,ranked[1]-best,
              `if`(ranked[1]-best=1,1,0)] do
        printf(",%.18g",evalf(i));
    end do;
    printf("\n");
end proc:

printf("time,normal,preparation,donors,negative_weights,min_weight,max_weight,demand_sum,projection_shift,projected_first_moment,kernel_first_moment,projected_approach,kernel_approach,projected_sign,kernel_sign,affine_approach,min_approach,max_approach,positive_sum,positive_approach,positive_L1,positive_peak,kernel_peak,largest_share,simplex_peak,simplex_approach,simplex_max,cut_difference,largest_demand_lower_bound,forced_single\n"):
if irem(nops(frames),4)<>0 then error "missing face or preparation" end if:
lastTime := -1:
for k from 1 by 4 to nops(frames) do
    t := decode(frames[k][1]):
    if t<=lastTime then error "invalid frame time" end if:
    for j from 0 to 3 do
        frame := frames[k+j]:
        n := 2*irem(j,2)-1:
        mode := `if`(j<2,"sampled-donor","gas-only"):
        assertEqual("face identity",[decode(frame[1]),frame[2],frame[3]],[t,n,mode]):
        rows := map(row -> map(decode,row),frame[5]):
        checkProjection(t,n,face,rows,decode(frame[4]),mode):
    end do:
    lastTime := t:
end do:
printf("PASS exact endpoint distributions on %d measured Warp force records\n",nops(frames)):
