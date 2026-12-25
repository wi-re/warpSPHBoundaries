# Can even reflection of the pair stress close the two flat wall stencils?
# Use the actual completed fit without changing the particle evolution.
restart:
here := FileTools:-ParentDirectory(__FILE__):
read FileTools:-JoinPath([here,"crk_planar_pairs.mpl"]):
reflectVector := (r,n) -> r -~ ((2*dot2(r,n)) *~ n):

comparePlane := proc(i,e)
    local edge,n,t,d,a,b,j,r,r2,g,gr,z,h,images,x,V,
          completed,first,fit,fitFirst,affine,wt,real,mirror,
          force,k,l,err0,err1,B,M,F,count,scale;
    a := data[i]; x := a[2..3]; V := a[6];
    edge := e[2] -~ e[1];
    n := [edge[2],-edge[1]] /~ sqrt(dot2(edge,edge));
    t := [-n[2],n[1]];
    d := dot2(n,x -~ e[1]);
    B,M,F,count,scale := rowMoments(i);
    completed := B; first := copy(M); affine := copy(M);
    fit := [0,0]; fitFirst := Matrix(2,2);
    images := 0; force := F;
    for j in ids do
        b := data[j]; h := b[4];
        real := x -~ b[2..3];
        if dot2(real,real)>=max(a[4],h)^2 then next end if;
        z := dot2(n,b[2..3] -~ e[1]);
        if min(z,d)<=0 then error "expected exterior gas" end if;
        for mirror in [false,true] do
            r := real;
            if mirror then r := real +~ ((2*z) *~ n) end if;
            r2 := dot2(r,r);
            if r2>=max(a[4],h)^2 then next end if;
            g := corrected(a,r,r2,h);
            # Independently check the differentiated outgoing partition.
            fit := fit +~ (b[6] *~ g);
            for k to 2 do for l to 2 do
                fitFirst[k,l] := fitFirst[k,l]-b[6]*g[k]*r[l];
            end do end do;
            if not mirror then next end if;
            images := images+1;
            # x_j - x_bar_i = -R r. Rotate the donor gradient back.
            gr := reflectVector(corrected(b,reflectVector((-1)*~r,n),r2,a[4]),n);
            wt := (V*b[6]/2) *~ (g -~ gr);
            completed := completed +~ (2 *~ wt);
            force := force -~ ((a[7]+b[7]) *~ wt);
            for k to 2 do for l to 2 do
                # Even continuation uses the real donor pressure. A
                # continued affine field evaluates at the image position.
                first[k,l] := first[k,l]-wt[k]*real[l];
                affine[k,l] := affine[k,l]-wt[k]*r[l];
            end do end do;
        end do;
    end do;
    err0 := a[4]*max(map(abs,fit)[]);
    err1 := max(seq(seq(abs(fitFirst[k,l]-`if`(k=l,1,0)),l=1..2),k=1..2));
    if max(err0,err1)>4*(count+images+1)*eps then
        error "completed outgoing reproduction failed for %1",i;
    end if;
    [images,err0,err1,dot2(B,n)/dx,dot2(completed,n)/dx,
     project(t,first,t)/V-1,project(n,first,n)/V-1,project(n,affine,n)/V-1,
     dot2(force,n)/dx];
end proc:
printf("probe,images,outgoing_constant,outgoing_linear,Bn_dx,completed_Bn_dx,tangent_error,even_normal_error,affine_normal_error,actual_even_force_n_dx\n"):
tested := 0:
for probe in probes do
    probeName,i := probe[1],probe[2];
    if StringTools:-IsPrefix("bottom-",probeName) then face := edges[3]
    elif StringTools:-IsPrefix("top-",probeName) then face := edges[1]
    else next end if;
    values := comparePlane(i,face);
    printf("%s,%d",probeName,values[1]);
    for numberOut in values[2..] do printf(",%.12g",evalf(numberOut)) end do;
    printf("\n");
    tested := tested+1;
end do:
if tested<>32 then error "expected two sixteen-row columns" end if:
printf("PASS outgoing fit identities on both columns. Inspect conservative residuals separately.\n"):
