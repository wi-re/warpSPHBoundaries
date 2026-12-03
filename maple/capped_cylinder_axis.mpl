# Independent spherical-shell integrals of W and z*(-W'/r), unit support.
restart:
read "maple/kernel_profiles.mpl":
read "maple/cylinder_reference.mpl":
Digits:=48:
capProfile := proc(kernelName)
    option remember;
    local lo,hi,r,w,parts,total,n;
    lo:=0; parts:=[]; total:=0;
    for hi in profiles[kernelName][2] do
        w:=expand(profiles[kernelName][3](r,(lo+hi)/2));
        parts:=[op(parts),[lo,hi,[seq(coeff(w,r,n),n=0..degree(w,r))]]];
        total:=total+int(r^2*w,r=lo..hi);
        lo:=hi;
    end do;
    return parts,evalf(1/(4*Pi*total));
end proc:

# Primitive of r^n sqrt(r²-R²) from R to s, by parts.
rim := proc(n,R,s)
    option remember;
    local v;
    if s<=R then return 0 end if;
    v:=sqrt((s-R)*(s+R));
    if n=0 then return (s*v-R^2*arcsinh(v/R))/2 end if;
    if n=1 then return v^3/3 end if;
    return (s^(n-1)*v^3+(n-1)*R^2*rim(n-2,R,s))/(n+2);
end proc:

power := (n,a,b) -> (b^(n+1)-a^(n+1))/(n+1):
halfSolid := proc(kernelName,A,height)
    option remember;
    local c,R,t,parts,normalization,lo,hi,l,u,q,p,coef,n,top1,top2,mass,gz;
    if A=0 or height=0 then return [0,0] end if;
    R:=evalf(A); c:=evalf(min(1,height)); t:=min(1,sqrt(R^2+c^2));
    parts,normalization:=capProfile(kernelName); mass:=0; gz:=0;
    for p in parts do
        lo:=evalf(p[1]); hi:=min(t,evalf(p[2]));
        if hi<=lo then next end if;
        l:=max(lo,min(c,hi)); u:=max(lo,min(R,hi));
        for n from 0 to nops(p[3])-1 do
            coef:=p[3][n+1];
            if coef=0 then next end if;
            # At each spherical radius the allowed z interval is [sqrt((r²-R²)_+),min(r,c)].
            top1:=power(n+2,lo,l)+c*power(n+1,l,hi);
            mass:=mass+coef*(top1-rim(n+1,R,hi)+rim(n+1,R,u));
            if n>0 then
                top2:=power(n+1,lo,l)+c^2*power(n-1,l,hi);
                gz:=gz-n*coef*(top2-power(n+1,u,hi)+R^2*power(n-1,u,hi));
            end if;
        end do;
    end do;
    return evalf([2*Pi*normalization*mass,Pi*normalization*gz]);
end proc:
solid := proc(kernelName,R,lo,hi)
    local left,right;
    left:=halfSolid(kernelName,R,abs(lo)); right:=halfSolid(kernelName,R,abs(hi));
    return [signum(hi)*right[1]-signum(lo)*left[1],right[2]-left[2]];
end proc:

# Independent symbolic controls integrate each monomial over angular bands.
for geom in [[3/4,-1/4,1/2],[1/4,1/8,1/4],[5/4,-2,2]] do
    R,c0,c1:=op(geom);
    pieces,norm3:=capProfile("Wendland2");
    w:=expand(profiles["Wendland2"][3](r,1/2));
    exactMass:=0; exactG:=0;
    for n from 0 to degree(w,r) do
        a:=coeff(w,r,n);
        if a<>0 then
            exactMass:=exactMass+a*CylinderReference:-CoaxialMoment([0,0,0],n,[0,1],R,[c0,c1]);
            if n>0 then
                exactG:=exactG-n*a*CylinderReference:-CoaxialMoment([0,0,1],n-2,[0,1],R,[c0,c1]);
            end if;
        end if;
    end do;
    test:=solid("Wendland2",R,c0,c1);
    if max(abs(test[1]-evalf(norm3*exactMass)),abs(test[2]-evalf(norm3*exactG)))>1e-38 then
        error "shell reference at %1",geom;
    end if;
end do:
for kernelName in kernelNames do
    for geom in [["long",3/4,-2,2],["short",1/4,-1/64,1/32],
                 ["half-ball",2,0,2],["far-cap",3/8,-2,-1/8],
                 ["tangent",3/4,1,2],["thin-radius",1/4096,-1/8,3/4],
                 ["full",2,-2,2]] do
        caseLabel,R,c0,c1:=op(geom);
        g:=solid(kernelName,R,c0,c1);
        printf("CONTROL %s %s %.15g %.15g %.15g %.22e %.22e\n",
            kernelName,caseLabel,evalf(R),evalf(c0),evalf(c1),g[1],g[2]);
    end do;
    for i from 0 to 40 do
        for j from -104 to 104 do
            g:=solid(kernelName,i/32,-5/8-j/64,5/8-j/64);
            printf("FIELD %s %d %d %.22e %.22e\n",kernelName,i,j,g[1],g[2]);
        end do;
    end do;
end do:
printf("PASS capped cylinder axis reference\n"):
