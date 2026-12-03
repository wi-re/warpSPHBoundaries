# Exact signed gate cells and independent spherical-band volume moments.
read "maple/capped_bulk_reference.mpl":
read "maple/cylinder_reference.mpl":

positiveAxialCells := proc(poly, z::name, lower, upper)
    local lo,hi,roots,x,events,j,retained;
    lo:=max(-1,lower); hi:=min(1,upper);
    if hi<=lo then return [] end if;
    if degree(poly,z)=0 or poly=0 then
        if is(poly>0) then return [[lo,hi]] else return [] end if;
    end if;
    roots:=[solve(poly=0,z)]; events:={lo,hi};
    for x in roots do
        if is(lo<x) and is(x<hi) then events:=events union {x} end if;
    end do;
    events:=sort(convert(events,list),(a,b)->is(a<b));
    retained:=[];
    for j from 1 to nops(events)-1 do
        if is(subs(z=(events[j]+events[j+1])/2,poly)>0) then
            retained:=[op(retained),events[j..j+1]];
        end if;
    end do;
    return retained;
end proc:

restrictedAxisMoment := proc(kernelName,R,caps,axial,projected)
    option remember;
    local pieces,norm,part,n,result,w,weight,p;
    pieces,norm:=slices(kernelName);
    result:=0;
    for part in pieces do
        w:=part[3];
        for n from 1 to nops(w)-1 do
            weight:=n*w[n+1];
            if weight=0 then next end if;
            if projected then p:=n-4 else p:=n-2; weight:=-weight end if;
            result:=result+weight*CylinderReference:-CoaxialMoment([0,0,axial],p,part[1..2],R,caps);
        end do;
    end do;
    return evalf(norm*result);
end proc:

restrictedAxisPressure := proc(kernelName,R,lower,upper,pressure,slope)
    local z,caps,value;
    value:=0;
    for caps in positiveAxialCells(pressure+slope*z,z,lower,upper) do
        if pressure<>0 then value:=value+pressure*restrictedAxisMoment(kernelName,R,caps,1,false) end if;
        if slope<>0 then value:=value+slope*restrictedAxisMoment(kernelName,R,caps,2,false) end if;
    end do;
    return evalf(value);
end proc:

restrictedAxisApproach := proc(kernelName,R,lower,upper,relative,strain)
    local z,caps,value;
    value:=0;
    for caps in positiveAxialCells(z*(relative-strain*z),z,lower,upper) do
        if relative<>0 then value:=value+relative*restrictedAxisMoment(kernelName,R,caps,2,true) end if;
        if strain<>0 then value:=value-strain*restrictedAxisMoment(kernelName,R,caps,3,true) end if;
    end do;
    return evalf(value);
end proc:

restrictedPressureParts := proc(kernelName,R,d,lower,upper,pressure,slope)
    local z,cells,l,h,x,axial;
    cells:=positiveAxialCells(pressure+slope*z,z,lower,upper);
    if nops(cells)=0 then return [0,0] end if;
    l,h:=op(cells[1]);
    x:=0; axial:=0;
    if slope<>0 then x:=slope*cappedMixedXZ(kernelName,R,d,l,h) end if;
    if pressure<>0 then
        axial:=pressure*(capTrace(kernelName,R,d,abs(l))-capTrace(kernelName,R,d,abs(h)));
    end if;
    return evalf([x,axial]);
end proc:
