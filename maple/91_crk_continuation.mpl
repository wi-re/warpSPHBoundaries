# Run from the boundary repository root. Reuse Maple 77's analytic interval
# tools and the lattice used in 85/88. This file adds no particle operators.
restart:
read FileTools:-JoinPath([FileTools:-ParentDirectory(__FILE__), "crk_interval_terms.mpl"]):
read FileTools:-JoinPath([FileTools:-ParentDirectory(__FILE__), "crk_volume_lattice.mpl"]):

# The result uses Core's displacement r=x-y. Datum x is a physical gas
# query. Hq is its live support. Hs is one frozen solid source support.
# nHq and nHq^2 undo the physical support scaling in the Owen statistics.
continuationTerms := proc(a,b,x,Hq,Hs,n)
    local gather,scatter,k,kernelGrad;
    gather := intervalTerms(a,b,x,Hq);
    scatter := intervalTerms(a,b,x,Hs);
    if Hq <> Hs then
        check("gather geometry at live query support",gather[1..3],directIntegrals(a,b,x,Hq));
        check("scatter geometry at frozen face support",scatter[1..3],directIntegrals(a,b,x,Hs));
    end if;
    kernelGrad := [seq(scatter[2][k+1]-`if`(k=0,0,k*scatter[1][k]),k=0..2)];
    if x <= a or x >= b then
        check("one-sided monotone B7 norm",gather[3],abs(gather[2][1]));
    end if;
    [n*gather[1][1],scatter[1],scatter[2],kernelGrad,n*Hq*gather[1][1],n*Hq^2*gather[3]];
end proc:

# The inherited exact particle-side calculation is only used at fixed H.
# Check all nonzero wall contributions and the first no-wall gas row.
checkClosedBox := proc()
    local i,k,z,vl,vr,wall,old,occ,V,shape,reference,M,D,J,solidShape,
          solidShapeGrad,peak,bias,nFace,traceV,traceShape,tracePeak;
    V := i -> 1/(gasSum(i)+radialTail(Z(i)/4)+radialTail((gasCount-Z(i))/4));
    # Equal incoming H and mass give H_s=4 and unit donor mass.
    # The face count samples half-offsets, unlike the fluid-centred count.
    nFace := 2*add(kernel(Z(i)),i=0..3);
    traceV := i -> 1/(gasSum(i)+nFace*(radialTail(Z(i)/4)+radialTail((gasCount-Z(i))/4)));
    peak,tracePeak := 0,0;
    for i from 0 to gasCount/2-1 do
        z := Z(i);
        vl,vr := continuationTerms(-16,0,z,4,4,1),continuationTerms(gasCount,gasCount+16,z,4,4,1);
        occ := vl[1]+vr[1];
        M,D,J := seq(zip(`+`,vl[k],vr[k]),k=2..4);
        old := solidTerms(z);
        check([i,"closedBox inverse gather count addend"],occ,radialTail(z/4)+radialTail((gasCount-z)/4));
        check([i,"closedBox scatter moments in the opposite displacement basis"],
              M,[seq((-1)^k*old[1][k+1],k=0..2)]);
        check([i,"closedBox fixed-basis derivatives"],J,[seq((-1)^k*old[2][k+1],k=0..2)]);
        wall := [[seq((-1)^k*M[k+1],k=0..2)],[seq((-1)^k*J[k+1],k=0..2)]];
        shape := fit(z,V,0,gasCount-1,wall);
        reference := fit(z,V,0,gasCount-1,old);
        solidShape,solidShapeGrad := shape[3][1],shape[4][1];
        check([i,"closedBox corrected solid density shape"],solidShape,reference[3][1]);
        check([i,"closedBox corrected solid velocity gradient shape"],solidShapeGrad,reference[4][1]);
        bias := abs(density(i,shape[1],V,0,gasCount-1,solidShape,solidShape)-1);
        peak := max(peak,bias);
        traceShape := fit(z,traceV,0,gasCount-1,wall);
        tracePeak := max(tracePeak,abs(density(i,traceShape[1],traceV,0,gasCount-1,
                                             traceShape[3][1],traceShape[3][1]/nFace)-1));
        if i=0 then
            printf("closedBox first row occupancy, fixed-source gradient: %.12g, %.12g\n",
                   evalf[22](occ),evalf[22](D[1]));
        end if;
    end do;
    printf("closedBox peak completed legacy density bias at prescribed geometric count: %.12g\n",evalf[22](peak));
    printf("closedBox count from the face estimator (spacing units): %.12g\n",evalf[22](nFace));
    printf("closedBox peak completed legacy density bias at face-estimated count: %.12g\n",evalf[22](tracePeak));
end proc:

# Exercise both orderings of the two radii and both normals. The gas
# centre is 3.5 spacings from the wall, still within the longer support.
for side in [-1,1] do
    for radii in [[3,4],[4,3]] do
        trial := continuationTerms(min(0,16*side),max(0,16*side),-side*7/2,
                                   radii[1],radii[2],1):
        check("gather reach",evalb(trial[1]>0),evalb(radii[1]>7/2)):
        check("scatter reach",evalb(trial[2][1]>0),evalb(radii[2]>7/2)):
    end do:
end do:
checkClosedBox():
printf("PASS CRK solid gather, differentiated scatter and legacy density reduction on nominal closedBox\n"):
