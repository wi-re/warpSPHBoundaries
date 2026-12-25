# Constant pressure about the registered disc centre. Sum actual gas
# forces and compare their moment to the missing outgoing image moments.
restart:
here := FileTools:-ParentDirectory(__FILE__):
read FileTools:-JoinPath([here,"crk_planar_pairs.mpl"]):
bandInput := JSON:-ParseFile(getenv("CRK_BAND")):
if bandInput[1..6]<>JSON:-ParseFile(getenv("CRK_ROWS"))[1..6] then
    error "disc capture header mismatch"
end if:
ids := map(row -> row[1],bandInput[7]):
if nops(convert(ids,set))<>nops(ids) then error "duplicate band row" end if:
for entry in bandInput[7] do
    i := entry[1]; a := [i,op(map(decode,entry[2..]))];
    if assigned(data[i]) and data[i]<>a then error "stage mismatch" end if;
    data[i] := a; X[i] := a[2..3] -~ [cx,cy]; rad2[i] := dot2(X[i],X[i]);
    if rad2[i]<=R^2 then error "penetrating donor" end if;
end do:
# The registered full-stage maximum support lies in this band.
hmax := max(seq(data[j][4],j in ids)):
cuts := [9,10,12]:
if 3*hmax<=max(cuts[])*dx or hmax>=R then error "insufficient annulus" end if:
for s in cuts do
    nr[s] := 0; vol[s] := 0; inertia[s] := 0; F[s] := [0,0];
    A[s] := Matrix(2,2); torque[s] := 0; absolute[s] := 0;
    crossing[s] := 0; outgoing[s] := 0;
    centralTorque[s] := 0; centralCut[s] := 0;
end do:
images := select(j -> rad2[j]<(R+data[j][4])^2,ids):
for j in images do
    jac[j] := evalf(2*R/sqrt(rad2[j])-1);
    Y[j] := jac[j] *~ X[j];
end do:
imoment := 0; imagnitude := 0; hits := 0; worst := 0:
siteWitness := select(pr -> pr[1]="disc-61-93",probes)[1][2]:
peakReal := 0: peakParallel := 0: sumReal := 0: sumParallel := 0:
for i in ids do
    if rad2[i]>(R+max(cuts[])*dx)^2 then next end if;
    a := data[i]; B := [0,0]; parallelB := [0,0]; M := Matrix(2,2);
    raw := 0; imgSum := 0; fit := Matrix(2,2); pairs := 0;
    for j in ids do
        if abs(X[i][1]-X[j][1])>=hmax or abs(X[i][2]-X[j][2])>=hmax then next end if;
        b := data[j]; r := X[i] -~ X[j]; r2 := dot2(r,r);
        if r2>=max(a[4],b[4])^2 then next end if;
        pairs := pairs+1;
        g := corrected(a,r,r2,b[4]); gt := corrected(b,(-1)*~r,r2,a[4]);
        pairVolume := a[6]*b[6];
        K := (pairVolume/2) *~ (g -~ gt);
        B := B +~ (2 *~ K);
        # Resolve the measured pressure coefficient along the real bond.
        # No force or pressure is fed back into the solver.
        axial := [0,0];
        if i<>j then axial := (2*dot2(K,r)/r2) *~ r end if;
        parallelB := parallelB +~ axial;
        raw := raw+pairVolume*cross2(r,g);
        for k to 2 do for l to 2 do
            M[k,l] := M[k,l]-K[k]*r[l];
            fit[k,l] := fit[k,l]-b[6]*g[k]*r[l];
        end do end do;
        for s in cuts do
            if rad2[i]<=(R+s*dx)^2 and rad2[j]>(R+s*dx)^2 then
                centralCut[s] := centralCut[s]-cross2(X[i],axial);
                crossing[s] := crossing[s]+pairVolume*(cross2(X[i],gt)-cross2(X[j],g));
            end if;
        end do;
    end do;
    if rad2[i]<(R+hmax)^2 then
        for j in images do
            b := data[j]; r := X[i] -~ Y[j]; r2 := dot2(r,r);
            if r2>=b[4]^2 then next end if;
            hits := hits+1; pairs := pairs+1;
            g := corrected(a,r,r2,b[4]);
            pairTorque := a[6]*b[6]*jac[j]*cross2(r,g);
            imgSum := imgSum+pairTorque; imagnitude := imagnitude+abs(pairTorque);
            for k to 2 do for l to 2 do
                fit[k,l] := fit[k,l]-jac[j]*b[6]*g[k]*r[l];
            end do end do;
        end do;
    end if;
    err := max(seq(seq(abs(fit[k,l]-`if`(k=l,1,0)),l=1..2),k=1..2));
    if err>4*pairs*eps then error "incomplete outgoing moment at %1",i end if;
    worst := max(worst,err); imoment := imoment+imgSum;
    realT := abs(cross2(X[i],B))/evalf(sqrt(rad2[i]));
    parallelT := abs(cross2(X[i],parallelB))/evalf(sqrt(rad2[i]));
    peakReal := max(peakReal,realT); peakParallel := max(peakParallel,parallelT);
    sumReal := sumReal+realT; sumParallel := sumParallel+parallelT;
    if i=siteWitness then
        printf("first_contact_signed_Bt_dx=%.12g parallel_Bt_dx=%.12g\n",
               evalf(cross2(X[i],B)/sqrt(rad2[i])/dx),
               evalf(cross2(X[i],parallelB)/sqrt(rad2[i])/dx));
    end if;
    for s in cuts do
        if rad2[i]>(R+s*dx)^2 then next end if;
        nr[s] := nr[s]+1; vol[s] := vol[s]+a[6];
        inertia[s] := inertia[s]+evalf(a[5]/a[17]);
        F[s] := F[s] -~ B;
        torque[s] := torque[s]-cross2(X[i],B);
        centralTorque[s] := centralTorque[s]-cross2(X[i],parallelB);
        absolute[s] := absolute[s]+abs(cross2(X[i],B));
        outgoing[s] := outgoing[s]+raw;
        for k to 2 do for l to 2 do
            A[s][k,l] := A[s][k,l]+M[k,l]+B[k]*X[i][l];
        end do end do;
    end do;
end do:
if hits=0 or imagnitude=0 then error "missing disc images" end if:
printf("images=%d worst_first_moment=%.12g image_torque_dx2=%.12g image_abs_dx2=%.12g\n",
       hits,worst,imoment/dx^2,imagnitude/dx^2):
printf("peak_abs_Bt_dx=%.12g parallel_peak_dx=%.12g sum_abs_Bt_dx=%.12g parallel_sum_dx=%.12g\n",
       peakReal/dx,peakParallel/dx,sumReal/dx,sumParallel/dx):
printf("gap_dx,gas_rows,Fx_dx,Fy_dx,gas_torque_dx2,abs_row_torque_dx2,cut_dx2,fit_residual_dx2,affine_xx_dx2,xy_dx2,yx_dx2,yy_dx2,xx_mass_dx2,parallel_torque_dx2\n"):
for s in cuts do
    if abs(centralTorque[s]-centralCut[s])>10^(-25)*dx^2 then
        error "bond-parallel torque differs from its crossing sum"
    end if;
    if abs(torque[s]+outgoing[s]-crossing[s])>10^(-25)*dx^2 then
        error "gas and directed cut moments disagree"
    end if;
    printf("%d,%d",s,nr[s]);
    for out in [F[s][1]/dx,F[s][2]/dx,torque[s]/dx^2,absolute[s]/dx^2,
                crossing[s]/dx^2,(outgoing[s]+imoment)/dx^2,
                (A[s][1,1]-vol[s]-Pi*R^2)/dx^2,A[s][1,2]/dx^2,A[s][2,1]/dx^2,
                (A[s][2,2]-vol[s]-Pi*R^2)/dx^2,(A[s][1,1]-inertia[s]-Pi*R^2)/dx^2,centralTorque[s]/dx^2] do
        printf(",%.12g",evalf(out));
    end do;
    printf("\n");
end do:
printf("PASS disc fit and directed torque identities. Inspect net gas moment and affine errors separately.\n"):
