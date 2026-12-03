# Axial bulk moments, evaluated from exact global radial pieces and Legendre cap periods.
read "maple/cap_trace_reference.mpl":

cappedFirstAxial := proc(which::string,kernelName,R,d,lower,upper,component::string:="z")
    local parts,norm3,count,it,r,coefs,j,profile,profiles,constant,
          knots,tail,upperP,lowerP,previousUpper,previousLower,result,maxDegree;
    if not member(which,{"mass","laplacian","radial-second"}) then error "unknown bulk moment" end if;
    if upper<=lower or abs(lower)=abs(upper) or R=0 then return 0 end if;
    parts,norm3 := slices(kernelName);
    count:=nops(parts); constant:=0; profiles:=table(); knots:=table();
    for it from count by -1 to 1 do
        coefs:=parts[it][3];
        profile:=add(coefs[j]*r^(j-1),j=1..nops(coefs));
        knots[it]:=parts[it][2];
        if which="mass" then
            tail:=int(r*profile,r);
            profiles[it]:=expand(constant+subs(r=knots[it],tail)-tail);
            constant:=subs(r=parts[it][1],profiles[it]);
        elif which="laplacian" then
            profiles[it]:=expand(-r*diff(profile,r)-profile);
        else
            profiles[it]:=expand(-r*diff(profile,r)+profile);
        end if;
    end do;
    maxDegree:=max(seq(degree(profiles[it],r),it=1..count));
    previousLower:=[0$(maxDegree+1)]; previousUpper:=previousLower; result:=0;
    for it to count do
        if component="z" then
            lowerP:=capPowers(R,d,abs(lower),knots[it],maxDegree);
            upperP:=capPowers(R,d,abs(upper),knots[it],maxDegree);
        elif component="xz" then
            lowerP:=weightedCapPowers(R,d,abs(lower),knots[it],maxDegree);
            upperP:=weightedCapPowers(R,d,abs(upper),knots[it],maxDegree);
        else error "unknown axial projection"
        end if;
        result:=result+add(coeff(profiles[it],r,j)*(lowerP[j+1]-previousLower[j+1]
                          -upperP[j+1]+previousUpper[j+1]),j=0..maxDegree);
        previousLower:=lowerP; previousUpper:=upperP;
    end do;
    return evalf(norm3*result);
end proc:

# Independent transverse polar-angle integral on a cap: the X weight
# integrates to sqrt((u-a)*(b-u))/(2*d) after the radial Jacobian.
weightedCapPowers := proc(R,d,c,k,pmax::nonnegint,pmin::integer:=0)
    option remember;
    local a,b,U,B,width,x,N,j,weight,y;
    a:=(R-d)^2; b:=(R+d)^2; U:=min(k^2-c^2,b);
    if R=0 or d=0 or U<=a then return [0$(pmax-pmin+1)] end if;
    B:=b-a; width:=U-a; N:=a+c^2; x:=width/B;
    weight:=width^(3/2)*sqrt(B)/(2*d);
    if N=0 then
        return [seq(evalf(weight*width^(j/2)*Beta((j+3)/2,1)
                    *hypergeom([-1/2,(j+3)/2],[(j+5)/2],evalf(x))),j=pmin..pmax)];
    end if;
    y:=-width/N;
    if x=1 then
        return [seq(evalf(weight*N^(j/2)*Beta(3/2,3/2)
                    *hypergeom([3/2,-j/2],[3],evalf(y))),j=pmin..pmax)];
    end if;
    return [seq(evalf(weight*N^(j/2)*Beta(3/2,1)
                *Re(AppellF1(3/2,-1/2,-j/2,5/2,evalf(x),evalf(y)))),j=pmin..pmax)];
end proc:

cappedMixedXZ := proc(kernelName,R,d,lower,upper)
    local parts,norm3,part,L,U,Lprev,Uprev,j,total,maxDegree;
    if upper<=lower or abs(lower)=abs(upper) or R=0 or d=0 then return 0 end if;
    parts,norm3:=slices(kernelName);
    maxDegree:=max(seq(nops(part[3]),part in parts))-1;
    Lprev:=[0$(maxDegree+1)]; Uprev:=Lprev; total:=0;
    for part in parts do
        L:=weightedCapPowers(R,d,abs(lower),part[2],maxDegree);
        U:=weightedCapPowers(R,d,abs(upper),part[2],maxDegree);
        total:=total+add(part[3][j]*(L[j]-Lprev[j]-U[j]+Uprev[j]),j=1..nops(part[3]));
        Lprev:=L; Uprev:=U;
    end do;
    return evalf(norm3*total);
end proc:
