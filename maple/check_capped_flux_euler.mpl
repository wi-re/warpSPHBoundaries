# Mixed geometry, all seven profiles, and independent signed controls.
restart:
Digits:=90:
read "maple/capped_flux_euler_export.mpl":
read "maple/capped_bulk_reference.mpl":
read "maple/capped_cut_volume_reference.mpl":

read "maple/capped_flux_euler_inventory.mpl":
controls:=CappedFluxEulerInventory:-Base:

# Reconstruct individual charts at a point distinct from the phase and
# log anchors. Validate all five kinds of variable log when present.
checkAtoms := proc(answer)
    local seen,row,atom,rootData,kind,lo,hi,panel,tval,productValue,expected,actual,
          logged,mid,Uval,jac,z,H,it,uvar,template,fraction,rowAtoms,tt;

    uvar:=CappedFluxReference:-Coordinate();
    seen:={};
    for row in answer[2] do
        rowAtoms:=CappedFluxEulerExport:-Atoms(row);
        for atom in rowAtoms do
            it:=atom[2];
            if member(it,seen) then next end if;
            kind,lo,hi:=op(atom[2..4]);
            # A chart can have several additive atoms. Sum active atoms
            # from this original row at two represented interior points.
            if kind="u" then template:=x->[x,1]
            elif kind="fixed-atan" or kind="radial-log" then
                z:=row[5][2];
                template:=unapply([tt^2-`if`(kind="radial-log",z^2,0),2*tt],tt);
            elif kind="fixed-asinh" then
                z:=row[5][2];
                template:=unapply([(tt^2-z^2)^2/(4*tt^2),diff((tt^2-z^2)^2/(4*tt^2),tt)],tt);
            else
                z:=row[5][2]; H:=sqrt(normal(expand(z^2+uvar)));
                template:=unapply([H^2*(1-tt^2)^2/(1+tt^2)^2,
                        -diff(H^2*(1-tt^2)^2/(1+tt^2)^2,tt)],tt);
            end if;
            for fraction in [3/11,5/13] do
                tval:=lo+(hi-lo)*fraction;
                Uval,jac:=op(template(tval));
                expected:=evalf(jac*subs(uvar=Uval,row[3]));
                if row[4]<>1 then expected:=expected*evalf(ln(subs(uvar=Uval,row[4]))) end if;
                actual:=0;
                for panel in rowAtoms do
                    if not (is(panel[3]<tval) and is(tval<panel[4])) then next end if;
                    productValue:=panel[5]*mul(abs(evalf(tval-rootData[1]))^rootData[2],rootData in panel[8]);
                    if panel[6] then
                        mid:=(panel[3]+panel[4])/2;
                        logged:=panel[7]+add(rootData[2]*ln(evalf((tval-rootData[1])/(mid-rootData[1]))),
                                            rootData in panel[9]);
                        productValue:=productValue*logged;
                    end if;
                    actual:=actual+productValue;
                end do;
                if abs(actual-expected)>10^(-65)*max(1,abs(expected)) then
                    error "Euler factor reconstruction %1: %2",kind,actual-expected;
                end if;
            end do;
            seen:=seen union {it};
        end do;
    end do;
    return seen;
end proc:

realValue := proc(value)
    local result;
    result:=evalf(value);
    if not is(abs(Im(result))<10^(-55)) then error "nonreal independent reference %1",result end if;
    return Re(result);
end proc:

d:=3/4: R:=1/2: caps:=[0,1/2]:
# Separate optional expansion so the original examples and controls
# do not need to be re-evaluated or regenerated.
envValue:=[getenv("CAPPED_EULER_EXPORT")]:
exportMode:=`if`(nops(envValue)=1,envValue[1],"base"):
if not member(exportMode,{"base","extra","all","repair"}) then exportMode:="base" end if:
envValue:=[getenv("CAPPED_EULER_KERNEL")]:
selectedKernel:=`if`(nops(envValue)=1,envValue[1],"all"):
if member(selectedKernel,kernelNames) then selectedKernels:=[selectedKernel]
else selectedKernels:=kernelNames end if:
additional:=CappedFluxEulerInventory:-Extra():
if nops(additional)<>50 then error "unexpected independent component count %1",nops(additional) end if:

count:=0: checkedCharts:={}:
for kernelName in selectedKernels do
    if exportMode="extra" then requests:=additional
    elif member(exportMode,{"all","repair"}) then requests:=[op(controls),op(additional)]
    else requests:=controls end if;
    if exportMode<>"base" and kernelName="Wendland2" then
        requests:=[op(requests),["cone-z","cone-gradient",[0,0,1]]];
    end if;
    for entry in requests do
        requested,family,alpha:=op(entry[1..3]);
        if family="H" then
            answer:=CappedFluxReference:-Hessian(d,R,caps,kernelName,alpha,entry[4],true);
        else
            answer:=CappedFluxReference:-DetailedFlux(d,R,caps,alpha,CappedFluxReference:-Kernel(kernelName,family));
        end if;
        if exportMode="repair" and not CappedFluxEulerExport:-NeedsLogRepair(answer) then next end if;
        if exportMode="repair" and member(kernelName,{"Wendland2","CubicSpline"})
            and member(requested,{"projected-003","projected-021"}) then
            if not member("radial-log",checkAtoms(answer)) then
                error "missing odd-axial projected radial logarithm";
            end if;
        end if;
        if member(exportMode,{"base","all"}) and kernelName="Wendland2"
            and member(requested,{"volume","occupancy","projected-zzzz"}) then
            checkedCharts:=checkedCharts union checkAtoms(answer);
        end if;
        CappedFluxEulerExport:-PrintRequest("mixed",kernelName,requested,answer);
        count:=count+1;
    end do;
    if member(exportMode,{"extra","all"}) then CappedFluxEulerInventory:-PrintHessian(kernelName) end if;
    if member(exportMode,{"base","all"}) then
        printf("REF mixed %s volume %.65e\n",kernelName,realValue(volume(R,d,op(caps))));
        printf("REF mixed %s gradient-z %.65e\n",kernelName,realValue(capTrace(kernelName,R,d,caps[1])-capTrace(kernelName,R,d,caps[2])));
        printf("REF mixed %s laplacian-z %.65e\n",kernelName,realValue(cappedFirstAxial("laplacian",kernelName,R,d,op(caps))));
        printf("REF mixed %s affine-xz %.65e\n",kernelName,realValue(cappedMixedXZ(kernelName,R,d,op(caps))));
        printf("REF mixed %s mass-z %.65e\n",kernelName,realValue(cappedFirstAxial("mass",kernelName,R,d,op(caps))));
    end if;
end do:
if member(exportMode,{"base","all"}) and member("Wendland2",selectedKernels)
    and checkedCharts<>{"u","fixed-asinh","sphere-asinh","fixed-atan","sphere-atan","radial-log"} then
    error "missing Euler chart validation %1",checkedCharts;
end if:
printf("PASS capped bulk Euler export, %d requested profile/term pairs\n",count):
