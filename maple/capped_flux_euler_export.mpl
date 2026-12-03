# Offline exact-to-Euler export of explicit capped-cylinder flux rows.
read FileTools:-JoinPath([FileTools:-ParentDirectory(__FILE__),"capped_flux_reference.mpl"]):

CappedFluxEulerExport := module()
option package;
export Atoms, PrintRequest, NeedsLogRepair;
local t, u, rootEqual, rootList, factorsOf, interior, chart, expandAtoms,
      phase, midpointLog, logWeights, marker, printScalar, printComplex;
u:=CappedFluxReference:-Coordinate();

rootEqual := proc(x,y)
    if evalb(x=y) then return true end if;
    return evalb(evala(Normal(x-y))=0);
end proc;

rootList := proc(polynomial)
    option remember;
    local roots;
    roots:=[solve(polynomial=0,t,explicit)];
    if nops(roots)<>degree(polynomial,t) then error "unresolved factor roots %1",polynomial end if;
    return map(root->simplify(root,radical),roots);
end proc;

factorsOf := proc(rationalSquare)
    option remember;
    local reduced,rows,entry,multiplier,part,root,fac,f;
    reduced:=normal(rationalSquare);
    rows:=[];
    for entry in [[numer(reduced),1],[denom(reduced),-1]] do
        part,multiplier:=op(entry);
        fac:=factors(part)[2];
        for f in fac do
            if degree(f[1],t)=0 then next end if;
            for root in rootList(f[1]) do
                rows:=[op(rows),[root,multiplier*f[2]/2]];
            end do;
        end do;
    end do;
    return rows;
end proc;

interior := proc(rows,lo,hi)
    local result,root,row;
    result:=[lo,hi];
    for row in rows do
        root:=row[1];
        if not rootEqual(evalc(Im(root)),0) or rootEqual(root,lo) or rootEqual(root,hi) then next end if;
        if is(root>lo) and is(root<hi) then result:=[op(result),root] end if;
    end do;
    return sort(convert(convert(result,set),list),(a,b)->is(a<b));
end proc;

# Endpoint metadata avoids matching equivalent radical trees in a row.
# Result is [chart, u(t), du/dt with oriented sign, left, right, log roots].
chart := proc(row)
    local bounds,lo,hi,arg,kind,z,H,sigma,map,left,right,rootRows;
    bounds:=row[2]; lo,hi:=op(bounds); arg:=row[4];
    if not has(arg,u) then return ["u",t,1,lo,hi,[]] end if;
    kind,z:=op(row[5]);
    if has(z,u) then
        H:=sqrt(normal(expand(z^2+u)));
        sigma:=signum(subs(u=(lo+hi)/2,z));
        map:=H^2*(1-t^2)^2/(1+t^2)^2;
        left:=sqrt((H^2-hi))/(H+sqrt(hi));
        right:=sqrt((H^2-lo))/(H+sqrt(lo));
        if kind="asinh" then rootRows:=[[-sigma,1],[sigma,-1]];
        elif kind="atan" then rootRows:=[[I*sigma,2],[-I*sigma,-2]];
        else error "unexpected variable spherical radial logarithm";
        end if;
        return [cat("sphere-",kind),map,-diff(map,t),left,right,rootRows];
    end if;
    if kind="asinh" then
        map:=(t^2-z^2)^2/(4*t^2);
        left:=sqrt(lo+z^2)+sqrt(lo); right:=sqrt(hi+z^2)+sqrt(hi);
        return ["fixed-asinh",map,diff(map,t),left,right,[[-z,1],[z,-1]]];
    elif kind="atan" then
        return ["fixed-atan",t^2,2*t,sqrt(lo),sqrt(hi),[[-I*z,1],[I*z,-1]]];
    elif kind="radial" then
        return ["radial-log",t^2-z^2,2*t,sqrt(lo+z^2),sqrt(hi+z^2),[[0,1]]];
    end if;
    error "unknown logarithmic chart %1",kind;
end proc;

expandAtoms := proc(coefficient,map,jacobian,preserveJacobian)
    local expanded,part,pieces,rat,square,rows;
    # Expand the additive factors before combining distinct radicals.
    if preserveJacobian then
        expanded:=expand(coefficient);
    else
        expanded:=expand(subs(u=map,coefficient)*jacobian);
    end if;
    if type(expanded,`+`) then pieces:=[op(expanded)] else pieces:=[expanded] end if;
    rows:=[];
    for part in pieces do
        if preserveJacobian then part:=subs(u=map,part)*jacobian end if;
        if part=0 then next end if;
        square:=normal(simplify(part^2,symbolic));
        if square=0 then next end if;
        if not type(numer(square),polynom(anything,t))
            or not type(denom(square),polynom(anything,t)) then
            error "nonrational squared atom %1",part;
        end if;
        rows:=[op(rows),[part,factorsOf(square)]];
    end do;
    return rows;
end proc;

phase := proc(part,roots,mid)
    local denom,row,value;
    # Taking the absolute factors keeps the coefficient's real or
    # imaginary phase explicit. Each open panel has constant phase.
    value:=evalf(subs(t=mid,part));
    denom:=mul(abs(evalf(mid-row[1]))^row[2],row in roots);
    return evalf(value/denom);
end proc;

midpointLog := proc(argument,map,mid)
    local value;
    if argument=1 then return 0 end if;
    value:=subs(u=subs(t=mid,map),argument);
    return evalf(ln(value));
end proc;

# Maple can choose ln(t²)/2 instead of ln(t) while normalizing
# the underlying axial primitive. Keep the coefficient and the literal
# argument in sync, checking their actual logarithmic derivative.
logWeights := proc(kind,argument,map,roots,left,right)
    option remember;
    local literal,derivative,standard,multiplier,row;
    if kind<>"radial-log" or roots=[] then return roots end if;
    literal:=simplify(subs(u=map,argument)) assuming t>left,t<right;
    derivative:=normal(simplify(diff(literal,t)/literal,symbolic));
    standard:=normal(add(row[2]/(t-row[1]),row in roots));
    if derivative=standard then return roots end if;
    multiplier:=evala(Normal(derivative/standard));
    if not type(multiplier,integer) then
        error "Euler chart logarithmic derivative does not match its algebraic roots %1: literal %2, derivative %3 versus %4",argument,literal,derivative,standard;
    end if;
    if multiplier=0 then return [] end if;
    return [seq([row[1],multiplier*row[2]],row in roots)];
end proc;

NeedsLogRepair := proc(result)
    local row,parameters;
    for row in result[2] do
        if not has(row[4],u) then next end if;
        parameters:=chart(row);
        if logWeights(parameters[1],row[4],parameters[2],parameters[6],parameters[4],parameters[5])<>parameters[6] then return true end if;
    end do;
    return false;
end proc;

Atoms := proc(row)
    local kind,map,jac,left,right,logs,part,powers,pieces,interval,lo,hi,mid,
          j,logValue,phaseValue,result,arg;
    kind,map,jac,left,right,logs:=op(chart(row)); arg:=row[4];
    logs:=logWeights(kind,arg,map,logs,left,right);
    if not is(left<right) then error "invalid Euler chart bounds %1",row end if;
    result:=[];
    # At u=0 the fixed-asinh Jacobian cancels the near conic root.
    # Keep the zero with each radial monomial through the substitution.
    for pieces in expandAtoms(row[3],map,jac,evalb(kind="fixed-asinh" and row[2][1]=0)) do
        part,powers:=op(pieces);
        interval:=interior(powers,left,right);
        for j to nops(interval)-1 do
            lo,hi:=op(interval[j..j+1]); mid:=(lo+hi)/2;
            phaseValue:=phase(part,powers,mid);
            logValue:=midpointLog(arg,map,mid);
            if arg<>1 and logs=[] and logValue=0 then next end if;
            result:=[op(result),[row[1],kind,lo,hi,phaseValue,evalb(arg<>1),logValue,powers,logs]];
        end do;
    end do;
    return result;
end proc;

marker := proc(root,lo,hi)
    if rootEqual(root,lo) then return "L" end if;
    if rootEqual(root,hi) then return "R" end if;
    return "-";
end proc;
printScalar := proc(x)
    if is(x=0) then printf(" 0")
    elif type(x,rational) then printf(" %a",x)
    else printf(" %.72e",evalf(x)) end if;
end proc;
printComplex := proc(z)
    printScalar(Re(z));
    printScalar(Im(z));
end proc;
PrintRequest := proc(caseName,kernelName,term,detailedResult)
    local row,atom,boundary,kind,lo,hi,C,hasLog,logValue,powers,logs,root,weight,pair;
    printf("REQUEST %s %s %s %.72e\n",caseName,kernelName,term,evalf(detailedResult[1]));
    for row in detailedResult[2] do
        for atom in Atoms(row) do
            boundary,kind,lo,hi,C,hasLog,logValue,powers,logs:=op(atom);
            printf("EULER %s %s %s %s %s",caseName,kernelName,term,boundary,kind);
            printScalar(lo);
            printScalar(hi);
            printComplex(C);
            printf(" %d",`if`(hasLog,1,0));
            printComplex(logValue);
            printf(" |");
            for pair in powers do
                root,weight:=op(pair);
                printComplex(root);
                printf(" %a %s",weight,marker(root,lo,hi));
            end do;
            printf(" |");
            for pair in logs do
                root,weight:=op(pair);
                printComplex(root);
                printf(" %d %s",weight,marker(root,lo,hi));
            end do;
            printf("\n");
        end do;
    end do;
end proc;
end module:
