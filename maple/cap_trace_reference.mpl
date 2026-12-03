# Cap moments by radial bands. Legendre periods measured from the far rim.
read "maple/kernel_profiles.mpl":
capPowers:=proc(R,d,c,k,pmax::nonnegint:=11,pmin::integer:=0)
    option remember;
    local A,B,N,F,S,Q,s,v,m,n,t,theta,J,H,j,root,pole,q2;
    A:=abs(R-d); B:=R+d; S:=4*R*d;
    N:=sqrt(A^2+c^2); F:=sqrt(B^2+c^2);
    if R=0 or c>=k or (d>=R and k^2<=A^2+c^2) then return [0$(pmax-pmin+1)] end if;
    if d=0 or (d<R and k^2<=A^2+c^2) then
        Q:=`if`(k^2<B^2+c^2,k,F);
        return [seq(evalf(2*Pi*(Q^(j+2)-c^(j+2))/(j+2)),j=pmin..pmax)];
    end if;
    Q:=`if`(k^2<B^2+c^2,k,F); q2:=(Q^2-N^2)/S;
    s:=sqrt(q2); v:=sqrt(1-q2); t:=evalf(arcsin(s));
    theta:=0;
    if k^2<B^2+c^2 then theta:=evalf(arctan(S*s*v,k^2-c^2-(R-d)*B)) end if;
    J[0]:=t; m:=sqrt(S)/F;
    if N=0 then
        J[-1]:=0; J[1]:=evalf(F*(1-v));
    else
        J[-1]:=evalf((EllipticK(m)-EllipticF(v,m))/F);
        J[1]:=evalf(F*(EllipticE(m)-EllipticE(v,m)));
    end if;
    root:=evalf(S*s*v);
    for j from 2 to pmax+2 do
        J[j]:=evalf(((j-1)*(N^2+F^2)*J[j-2]
                    -piecewise(j=2,0,(j-2)*N^2*F^2*J[j-4])-Q^(j-2)*root)/j);
    end do;
    H[0]:=0; H[1]:=0;
    if A<>0 then
        H[1]:=J[-1];
        if c<>0 then
            n:=S/B^2;
            pole:=evalf((EllipticPi(n,m)-EllipticPi(v,n,m))/(B^2*F));
            H[1]:=J[-1]+c^2*pole-c*evalf(arctan(B*s,A*v)/(A*B));
        end if;
    end if;
    for j from 2 to pmax+2 do H[j]:=J[j-2]+c^2*H[j-2] end do;
    return [seq(evalf(2*(theta*(k^j-c^j)+J[j]-c^j*t+(R-d)*B*H[j])/j),j=pmin+2..pmax+2)];
end proc:
slices:=proc(kernelName)
    option remember;
    local lo,hi,r,w,parts,total,j;
    lo:=0; parts:=[]; total:=0;
    for hi in profiles[kernelName][2] do
        w:=expand(profiles[kernelName][3](r,(lo+hi)/2));
        parts:=[op(parts),[lo,hi,[seq(coeff(w,r,j),j=0..degree(w,r))]]];
        total:=total+int(r^2*w,r=lo..hi); lo:=hi;
    end do;
    return parts,evalf(1/(4*Pi*total));
end proc:
capTrace:=proc(kernelName,R,d,c)
    option remember;
    local parts,norm3,part,previous,current,total,j;
    parts,norm3:=slices(kernelName);
    previous:=[0$12]; total:=0;
    for part in parts do
        current:=capPowers(R,d,c,part[2]);
        total:=total+add(part[3][j]*(current[j]-previous[j]),j=1..nops(part[3]));
        previous:=current;
    end do;
    return norm3*total;
end proc:
