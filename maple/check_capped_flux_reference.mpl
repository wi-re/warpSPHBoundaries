restart:
read "maple/capped_flux_reference.mpl":
Digits:=75:
U:=CappedFluxReference:-Coordinate():

check := proc(label,residual)
    if abs(evalf(residual))>1e-55 then error "%1: %2",label,evalf(residual) end if;
end proc:
ordered := x -> sort(convert(convert(x,set),list),(a,b)->is(a<b)):
strictInside := (x,a,b) -> is(a<x) and is(x<b):
checkRows := proc(answer)
    local row,atoms,edge;
    if indets(answer,float)<>{} then error "inexact constructor output" end if;
    for row in answer[2] do
        if not member(row[1],{"side","lower","upper"}) or not is(row[2][1]<row[2][2]) then
            error "invalid boundary cell %1",row;
        end if;
        atoms:=indets(row[3..4],specfunc(anything,ln))
               union indets(row[3..4],specfunc(anything,arcsinh))
               union indets(row[3..4],specfunc(anything,arctan))
               union indets(row[3..4],specfunc(anything,arccos))
               union indets(row[3..4],specfunc(anything,arcsin))
               union indets(row[3..4],specfunc(anything,arctanh));
        if atoms<>{} then error "non-algebraic row factors %1",row end if;
    end do;
end proc:
fluxPoint := proc(answer,boundary,uval)
    local row,total,weight;
    total:=0;
    for row in answer[2] do
        if row[1]<>boundary or not strictInside(uval,op(row[2])) then next end if;
        weight:=subs(U=uval,row[3]);
        if row[4]<>1 then weight:=weight*ln(subs(U=uval,row[4])) end if;
        total:=total+evalf(weight);
    end do;
    return total;
end proc:

# Independent radial prefix by exact monomial integration. It returns
# J powers on a single slice, chosen from a direct radial interval query.
profilePrimitive := proc(profile,m,rval)
    local entry,pair,term,lo,hi,accum,F,w;
    accum:=0;
    for entry in profile do
        lo,hi,pair:=op(entry);
        w:=add(term[2]*wvar^(m+2+term[1]),term in pair);
        F:=int(w,wvar);
        if is(rval<hi) then
            return expand((accum+F-subs(wvar=lo,F))/wvar^(m+3));
        end if;
        accum:=accum+subs(wvar=hi,F)-subs(wvar=lo,F);
    end do;
    return expand(accum/wvar^(m+3));
end proc:
profilePowers := proc(F)
    local out,p,c,lowest,shifted,shift;
    lowest:=ldegree(F,wvar); shift:=max(0,-lowest);
    shifted:=expand(F*wvar^shift);
    out:=[];
    for p from lowest to degree(F,wvar) do
        c:=coeff(shifted,wvar,p+shift);
        if c<>0 then out:=[op(out),[p,c]] end if;
    end do;
    return out;
end proc:
sideDirect := proc(profile,alpha,d,R,caps,uval)
    local i,j,k,m,events,entry,e,z,coords,phi,weight,value,p,c,cell,z0,z1,mid,F,pair;
    i,j,k:=op(alpha); m:=i+j+k;
    phi:=arccos((d^2+R^2-uval)/(2*d*R));
    coords:=[d-R*cos(phi),R*sin(phi)];
    weight:=2*coords[1]^i*coords[2]^j*(R-d*cos(phi))/(2*d*sin(phi));
    value:=0; events:=caps;
    for entry in profile do
        if is(uval>=entry[2]^2) then next end if;
        e:=sqrt(entry[2]^2-uval);
        for z in [-e,e] do
            if strictInside(z,op(caps)) then events:=[op(events),z] end if;
        end do;
    end do;
    events:=ordered(events);
    for cell to nops(events)-1 do
        z0,z1:=op(events[cell..cell+1]); mid:=(z0+z1)/2;
        F:=profilePrimitive(profile,m,sqrt(uval+mid^2));
        if F=0 then next end if;
        for pair in profilePowers(F) do
            p,c:=op(pair);
            value:=value+c*(CylinderReference:-AxialPrimitive(k,p,uval,z1)
                            -CylinderReference:-AxialPrimitive(k,p,uval,z0));
        end do;
    end do;
    return weight*value;
end proc:
capDirect := proc(profile,alpha,d,R,c,sign,uval)
    local i,j,k,m,rval,F,theta,mean,angular,H,events,entry,lo,hi,middle,
          integrand,prefix,cell,left,right,deriv;
    if c=0 then return 0 end if;
    i,j,k:=op(alpha); m:=i+j+k;
    rval:=sqrt(uval+c^2);
    theta:=arccos((U+d^2-R^2)/(2*d*sqrt(U)));
    deriv:=subs(U=uval,diff(theta,U));
    mean:=CylinderReference:-AngularMoment(i,j,Pi)/Pi;
    angular:=CylinderReference:-AngularMoment(i,j,subs(U=uval,theta))-mean*subs(U=uval,theta);
    F:=subs(wvar=rval,profilePrimitive(profile,m,rval));
    H:=0;
    if mean<>0 then
        events:=[abs(c),rval];
        for entry in profile do
            if strictInside(entry[2],abs(c),rval) then events:=[op(events),entry[2]] end if;
        end do;
        events:=ordered(events);
        for cell to nops(events)-1 do
            left,right:=op(events[cell..cell+1]); middle:=(left+right)/2;
            integrand:=expand(2*wvar*(wvar^2-c^2)^((i+j)/2)*profilePrimitive(profile,m,middle));
            prefix:=int(integrand,wvar);
            H:=H+subs(wvar=right,prefix)-subs(wvar=left,prefix);
        end do;
    end if;
    return sign*c^(k+1)/2*(uval^((i+j)/2)*F*angular-mean*H*deriv);
end proc:

# Whole-cell polynomial control. Its exact side+cap rows become beta
# moments after multiplication by the physical conic root.
d:=1/4: R:=1/8: caps:=[-1/4,3/8]:
a:=(d-R)^2: b:=(d+R)^2:
P:=CappedFluxReference:-Polynomial([1],[1+2*rr^2+3*rr^4],rr):
for alpha in [[0,0,0],[1,0,0],[0,0,1],[2,0,0],[1,0,1],[0,2,1],[2,0,2]] do
    answer:=CappedFluxReference:-ReduceFlux(d,R,caps,alpha,P);
    checkRows(answer);
    totalValue:=answer[1];
    for row in answer[2] do
        if row[2]<>[a,b] or row[4]<>1 then error "unexpected polynomial control cell" end if;
        weighted:=expand(simplify(row[3]*sqrt((U-a)*(b-U)),symbolic));
        poly:=expand(subs(U=a+(b-a)*t,weighted));
        if not type(poly,polynom(anything,t)) then error "expected algebraic beta polynomial" end if;
        totalValue:=totalValue+add(coeff(poly,t,p)*Beta(p+1/2,1/2),p=0..degree(poly,t));
    end do;
    i,j,k:=op(alpha);
    dist:=expand((d+rho*cos(phi))^2+(rho*sin(phi))^2+z^2);
    sample:=expand((d+rho*cos(phi))^i*(rho*sin(phi))^j*z^k*(1+2*dist+3*dist^2));
    volume:=int(int(int(rho*sample,phi=0..2*Pi),rho=0..R),z=caps[1]..caps[2]);
    if simplify(totalValue-volume)<>0 then
        error "exact translated polynomial volume %1: %2",alpha,simplify(totalValue-volume);
    end if;
end do:

# Derive every physical coefficient directly from the radial profile
# derivative, independent of the constructor's power/multiplier table.
checkKernelPieces := proc(kernelName)
    local spec,lo,hi,total,s,W,J1,J2,actual,entry,term,kind,expected,k,item;
    spec:=profiles[kernelName];
    lo:=0; total:=0;
    for hi in spec[2] do
        total:=total+int(s^2*spec[3](s,(lo+hi)/2),s=lo..hi);
        lo:=hi;
    end do;
    lo:=0;
    for k to nops(spec[2]) do
        hi:=spec[2][k];
        W:=expand(spec[3](s,(lo+hi)/2)/(4*Pi*total));
        J1:=-diff(W,s)/s; J2:=diff(W,s$2);
        for item in [["W",W],["K1",J1],["Wrr",J2],["L",J2-2*J1],
                     ["A",-J1/s^2],["D",J2/s^2],["HAngular",(J2+J1)/s^2]] do
            kind,expected:=op(item);
            entry:=CappedFluxReference:-Kernel(kernelName,kind)[k];
            actual:=add(term[2]*s^term[1],term in entry[3]);
            if normal(actual-expected)<>0 then error "radial profile coefficient %1 %2",kernelName,kind end if;
        end do;
        lo:=hi;
    end do;
end proc:

families:=[["W",[0,0,1]],["W",[1,0,0]],["K1",[2,0,0]],["Wrr",[0,0,0]],["L",[0,0,2]],
          ["A",[0,0,2]],["D",[2,0,0]],["HAngular",[0,0,2]],["cone-gradient",[0,0,1]],
          ["cone",[0,0,0]],["volume",[2,0,0]]]:
# These represented transverse radii lie strictly between events of the
# relevant geometry for the seven kernel knot tables.
tests:=[
    [3/8,5/8,[-9/8,3/8],25/97],
    [1/2,1/2,[0,7/8],19/101],
    [3/4,1/3,[-2,5/4],67/101]
]:
probeCount:=0:
for kernelName in kernelNames do
    checkKernelPieces(kernelName);
    for spec in families do
        family,alpha:=op(spec);
        P:=CappedFluxReference:-Kernel(kernelName,family);
        for coords in tests do
            d,R,caps,uval:=op(coords);
            answer:=CappedFluxReference:-ReduceFlux(d,R,caps,alpha,P);
            checkRows(answer);
            check("signed side differential",fluxPoint(answer,"side",uval)-sideDirect(P,alpha,d,R,caps,uval));
            if caps[1]<>0 then
                check("lower cap mean differential",fluxPoint(answer,"lower",uval)-capDirect(P,alpha,d,R,caps[1],-1,uval));
            end if;
            check("upper cap mean differential",fluxPoint(answer,"upper",uval)-capDirect(P,alpha,d,R,caps[2],1,uval));
            probeCount:=probeCount+1;
        end do;
    end do;
    HJ:=CappedFluxReference:-Kernel(kernelName,"HAngular");
    KJ:=CappedFluxReference:-Kernel(kernelName,"K1");
    d,R,caps,uval:=op(tests[1]);
    answer:=CappedFluxReference:-Hessian(d,R,caps,kernelName,[0,0,1],[3,3]);
    checkRows(answer);
    check("off-axis weighted Hessian side",fluxPoint(answer,"side",uval)
          -sideDirect(HJ,[0,0,3],d,R,caps,uval)+sideDirect(KJ,[0,0,1],d,R,caps,uval));
    check("off-axis weighted Hessian upper cap",fluxPoint(answer,"upper",uval)
          -capDirect(HJ,[0,0,3],d,R,caps[2],1,uval)+capDirect(KJ,[0,0,1],d,R,caps[2],1,uval));
    # Independent normalization, symmetry and Hessian integration by parts.
    for test in [[[2,0,0],[1,1],2],[[0,0,2],[1,1],0],[[1,0,1],[1,3],1],[[1,1,0],[1,2],1]] do
        beta,axes,target:=op(test);
        answer:=CappedFluxReference:-Hessian(1/2,2,[-2,2],kernelName,beta,axes);
        if answer[2]<>[] then error "expected full-ball elementary Hessian" end if;
        if simplify(answer[1]-target)<>0 then
            error "exact full-ball weighted Hessian %1 %2",kernelName,test;
        end if;
    end do;
    answer:=CappedFluxReference:-Reduce(1/2,2,[-2,2],[0,0,0],CappedFluxReference:-Kernel(kernelName,"W"));
    if answer<>[1,[]] then error "expected exactly normalized full-ball occupancy %1",kernelName end if;
end do:

# Non-smooth trial profile exercises the formal p=-3 origin power with
# the required Cartesian factors. The cap through the query has no rows.
P:=CappedFluxReference:-Polynomial([1],[rr],rr,"A"):
answer:=CappedFluxReference:-ReduceFlux(1/2,1/2,[0,3/4],[0,0,2],P):
checkRows(answer):
if ormap(row->row[1]="lower",answer[2]) then error "zero cap flux was retained" end if:
check("projected inverse-cube side at origin geometry",fluxPoint(answer,"side",7/31)
      -sideDirect(P,[0,0,2],1/2,1/2,[0,3/4],7/31)):
check("projected inverse-cube nonzero cap",fluxPoint(answer,"upper",7/31)
      -capDirect(P,[0,0,2],1/2,1/2,3/4,1,7/31)):
originTrace:=0:
for row in answer[2] do
    if row[1]="side" and row[2][1]=0 then
        originTrace:=originTrace+row[3]*`if`(row[4]=1,1,ln(row[4]));
    end if;
end do:
if simplify(limit(originTrace,U=0,right))<>0 then error "nonzero on-side origin limit" end if:
if CappedFluxReference:-Reduce(2,1/2,[0,1],[0,0,2],P)<>[0,[]]
    or CappedFluxReference:-Reduce(1/2,1/2,[-1,1],[0,1,1],P)<>[0,[]] then
    error "expected exact empty and reflection results";
end if:
P:=CappedFluxReference:-Kernel("Wendland2","volume"):
answer:=CappedFluxReference:-Reduce(0,1/4,[-1/4,1/2],[0,0,0],P):
check("coaxial elementary volume",answer[1]-3*Pi/64):
if answer[2]<>[] then error "expected exact coaxial result" end if:
printf("PASS explicit capped-cylinder reduction, %d physical profile/geometry witnesses\n",probeCount):
