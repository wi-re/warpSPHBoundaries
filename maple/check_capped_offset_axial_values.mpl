# Reassemble independently evaluated mixed-geometry moments without
# regenerating the bulk Euler periods.
restart: Digits:=45:
read "maple/capped_axial_restrictions_reference.mpl":
read "maple/capped_flux_euler_inventory.mpl":

loadRows := proc(path,bulk)
    local source,line,fields,values;
    source:=FileTools:-Text:-ReadFile(path); values:=table();
    for line in StringTools:-Split(source,"\n") do
        fields:=StringTools:-Split(line,",");
        if nops(fields)<4 or fields[1]<>"mixed" then next end if;
        if bulk and nops(fields)<>5 then error "bad bulk reference row %1",line end if;
        values[fields[2],fields[3]]:=parse(fields[4]);
    end do;
    return values;
end proc:

bulkValues:=loadRows("results/capped-flux-euler/bulk-values.csv",true):
sideValues:=loadRows("results/capped-cylinder-euler/side-values.csv",false):
labels:=table():
source:=FileTools:-Text:-ReadFile("results/capped-flux-euler/moment-manifest.log"):
for line in StringTools:-Split(source,"\n") do
    fields:=StringTools:-Split(line," ");
    if nops(fields)=6 and fields[1]="MOMENT" then
        labels[fields[3],parse(fields[4]),parse(fields[5]),parse(fields[6])]:=fields[2];
    end if;
end do:
if nops([indices(labels)])<>66 then error "incomplete bulk component manifest" end if:

moment := proc(kernelName,family,alpha)
    local term;
    if irem(alpha[2],2)=1 then return 0 end if;
    term:=labels[family,op(alpha)];
    if not type(term,string) or not assigned(bulkValues[kernelName,term]) then
        error "missing evaluated bulk moment %1 %2 %3",kernelName,family,alpha;
    end if;
    return bulkValues[kernelName,term];
end proc:
resolver := proc(d,R,band,alpha,profile)
    if d<>3/4 or R<>1/2 then error "cached reference used with a different cylinder" end if;
    if band=[0,1/2] then return [moment(chosenKernel,chosenFamily,alpha),[]]
    elif band=[-1/2,0] then return [(-1)^alpha[3]*moment(chosenKernel,chosenFamily,alpha),[]]
    else error "cached reference used on a different cap interval %1",band;
    end if;
end proc:
values := proc(result)
    local part;
    if ormap(part->part[2]<>[],result) then error "unevaluated residual in a cached control" end if;
    return [seq(part[1],part in result)];
end proc:
checkValues := proc(label,actual,expected)
    local i;
    for i from 1 to 3 do
        if not is(abs(evalf(actual[i]-expected[i]))<1e-29) then
            error "%1 component %2: %3 versus %4",label,i,actual[i],expected[i];
        end if;
    end do;
end proc:
emit := proc(kernelName,caseName,v)
    local kind,lo,hi,constant,linear,beta,label,k,axes;
    kind,lo,hi,constant,linear,beta:=op(caseInputs[caseName]);
    if kind="pressure" then
        label:=sprintf("R=%a, d=%a, caps=%a, p0=%a, g_z=%a, test=%a, bands=%a",
                       R,d,[lo,hi],constant,linear,beta,caseBands(caseName));
    else
        label:=sprintf("R=%a, d=%a, caps=%a, b_z=%a, S_zz=%a, test=%a, bands=%a",
                       R,d,[lo,hi],constant,linear,beta,caseBands(caseName));
    end if;
    printf("VECTOR %s %s %.30e %.30e %.30e\n",kernelName,caseName,op(evalf(v)));
    axes:=["x","y","z"];
    for k from 1 to 3 do
        printf("CSV \"%s\",%s,%s-%s,%.30e\n",label,kernelName,kind,axes[k],evalf(v[k]));
    end do;
end proc:

R:=1/2: d:=3/4:
caseOrder:=["slope_pressure","mixed_pressure","pressure_y_test","mixed_approach",
            "reflected_approach","two_approach_halves","approach_y_test"]:
caseInputs:=table([
    "slope_pressure"=["pressure",-1/4,1/2,0,1,[0,0,0]],
    "mixed_pressure"=["pressure",0,5/8,3/8,-3/4,[0,0,0]],
    "pressure_y_test"=["pressure",0,1/2,1,0,[0,1,0]],
    "mixed_approach"=["approach",-1/4,3/4,1,2,[0,0,0]],
    "reflected_approach"=["approach",-3/4,1/4,-1,2,[0,0,0]],
    "two_approach_halves"=["approach",-1/2,1/2,0,-1,[0,0,0]],
    "approach_y_test"=["approach",-1/4,3/4,1,2,[0,1,0]]
]):
runCase := proc(caseName,profile)
    local kind,lo,hi,constant,linear,beta;
    kind,lo,hi,constant,linear,beta:=op(caseInputs[caseName]);
    if kind="pressure" then
        return values(restrictedAxialPressure(R,d,lo,hi,constant,linear,profile,beta,resolver));
    end if;
    return values(restrictedAxialApproach(R,d,lo,hi,constant,linear,profile,beta,resolver));
end proc:
caseBands := proc(caseName)
    local kind,lo,hi,constant,linear,z;
    kind,lo,hi,constant,linear:=op(caseInputs[caseName][1..5]);
    if kind="pressure" then return positiveAxialCells(constant+linear*z,z,lo,hi) end if;
    return positiveAxialCells(z*(constant-linear*z),z,lo,hi);
end proc:
printCase := proc(caseName)
    local kind,lo,hi,constant,linear,beta;
    kind,lo,hi,constant,linear,beta:=op(caseInputs[caseName]);
    printf("CASE %s %s %a %a %a %a %d %d %d %a\n",caseName,kind,lo,hi,constant,linear,op(beta),caseBands(caseName));
end proc:
for caseName in caseOrder do printCase(caseName) end do:
printf("GEOMETRY %a %a\n",R,d):
printf("CSV geometry,kernel,term,reference\n"):
for chosenKernel in kernelNames do
    chosenFamily:="K1";
    KP:=CappedFluxReference:-Kernel(chosenKernel,chosenFamily);
    capLow:=capTrace(chosenKernel,R,d,0);
    capHigh:=capTrace(chosenKernel,R,d,1/2);
    gZ:=capLow-capHigh;
    gX:=sideValues[chosenKernel,"gradient-x"];
    cXZ:=cappedMixedXZ(chosenKernel,R,d,0,1/2);
    cZZ:=bulkValues[chosenKernel,"occupancy"]-capHigh/2;

    slopeOnly:=runCase("slope_pressure",KP);
    checkValues("axial slope-only pressure",slopeOnly,[cXZ,0,cZZ]);
    pressureTilt:=runCase("mixed_pressure",KP);
    checkValues("pressure tilt and axial component",pressureTilt,[3/8*gX-3/4*cXZ,0,3/8*gZ-3/4*cZZ]);
    if not (is(pressureTilt[1]>0) and is(pressureTilt[3]>0)) then
        error "positive pressure has a nonpositive physical component";
    end if;
    pressureY:=runCase("pressure_y_test",KP);
    checkValues("pressure test Y",pressureY,[0,moment(chosenKernel,"K1",[0,2,0]),0]);
    if not is(pressureY[2]>0) then error "lost the Y test contribution" end if;

    chosenFamily:="A";
    AP:=CappedFluxReference:-Kernel(chosenKernel,chosenFamily);
    aXZ:=moment(chosenKernel,"A",[1,0,1]); aXZZ:=moment(chosenKernel,"A",[1,0,2]);
    # The projected trace is -K1; its axial first test is -Gz.
    aZZ:=-bulkValues[chosenKernel,"morris"]-moment(chosenKernel,"A",[2,0,0])-moment(chosenKernel,"A",[0,2,0]);
    aZZZ:=-gZ-moment(chosenKernel,"A",[2,0,1])-moment(chosenKernel,"A",[0,2,1]);
    approachTilt:=runCase("mixed_approach",AP);
    checkValues("projected axial strain",approachTilt,[aXZ-2*aXZZ,0,aZZ-2*aZZZ]);
    if not (is(approachTilt[1]<0) and is(approachTilt[3]<0)) then
        error "projected approach has an unexpected physical sign";
    end if;
    approachReflect:=runCase("reflected_approach",AP);
    checkValues("reflected projected axial strain",approachReflect,[approachTilt[1],0,-approachTilt[3]]);
    approachBoth:=runCase("two_approach_halves",AP);
    checkValues("two signed approach halves",approachBoth,[2*aXZZ,0,0]);
    approachY:=runCase("approach_y_test",AP);
    checkValues("approach test Y",approachY,
                [0,moment(chosenKernel,"A",[0,2,1])-2*moment(chosenKernel,"A",[0,2,2]),0]);
    if not is(approachY[2]<0) then error "lost the projected Y test contribution" end if;

    emit(chosenKernel,"slope_pressure",slopeOnly);
    emit(chosenKernel,"mixed_pressure",pressureTilt);
    emit(chosenKernel,"pressure_y_test",pressureY);
    emit(chosenKernel,"mixed_approach",approachTilt);
    emit(chosenKernel,"reflected_approach",approachReflect);
    emit(chosenKernel,"two_approach_halves",approachBoth);
    emit(chosenKernel,"approach_y_test",approachY);
end do:
printf("PASS all seven mixed offset axial vector assemblies\n"):
