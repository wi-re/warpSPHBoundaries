# Spherical shell references for coaxial moments. Geometry is exact on input.
restart:
read "maple/kernel_profiles.mpl":
read "maple/cylinder_reference.mpl":
Digits:=85:

ipower := (n,a,b) -> `if`(a=b,0,`if`(n=-1,ln(b/a),(b^(n+1)-a^(n+1))/(n+1))):
rim := proc(n,R,r)
    option remember;
    local v;
    if r<=R then return 0 end if;
    v:=sqrt((r-R)*(r+R));
    if n=-2 then return arcsinh(v/R)-v/r end if;
    if n=-1 then return v-R*arctan(v/R) end if;
    if n=0 then return (r*v-R^2*arcsinh(v/R))/2 end if;
    if n=1 then return v^3/3 end if;
    return (r^(n-1)*v^3+(n-1)*R^2*rim(n-2,R,r))/(n+2);
end proc:
side := proc(n,m,R,a,b)
    local j,k;
    if b<=a then return 0 end if;
    k:=iquo(m,2);
    if irem(m,2)=0 then
        return add(binomial(k,j)*(-R^2)^(k-j)*ipower(n+2*j,a,b),j=0..k);
    end if;
    return add(binomial(k,j)*(-R^2)^(k-j)*(rim(n+2*j,R,b)-rim(n+2*j,R,a)),j=0..k);
end proc:
half := proc(l,k,p,R,r0,r1,c0,c1)
    local a,b,H,S,total,j,m,n,bottom;
    if c1<=c0 then return 0 end if;
    a:=max(r0,c0);
    b:=min(r1,sqrt(R^2+c1^2));
    if b<=a then return 0 end if;
    H:=max(a,min(c1,b)); S:=max(a,min(b,sqrt(R^2+c0^2)));
    total:=0;
    for j from 0 to l do
        m:=k+2*j+1;
        n:=p+2*(l-j)+1;
        bottom:=0;
        if c0<>0 then bottom:=c0^m*ipower(n,a,S) end if;
        total:=total+(-1)^j*binomial(l,j)/m*(
               ipower(n+m,a,H)+c1^m*ipower(n,H,b)-bottom-side(n,m,R,S,b));
    end do;
    return total;
end proc:
moment := proc(indices,p,knots,geom)
    option remember;
    local i,j,k,R,c0,c1,a,b,l,weight;
    i,j,k:=op(indices); R,c0,c1:=op(geom); a,b:=op(knots);
    if irem(i,2)=1 or irem(j,2)=1 then return 0 end if;
    l:=(i+j)/2;
    weight:=2*Pi*factorial(i)*factorial(j)/(4^l*factorial(i/2)*factorial(j/2)*factorial(l));
    R,c0,c1,a,b:=evalf(R),evalf(c0),evalf(c1),evalf(a),evalf(b);
    return weight*(half(l,k,p,R,a,b,max(0,c0),max(0,c1))
                   +(-1)^k*half(l,k,p,R,a,b,max(0,-c1),max(0,-c0)));
end proc:

# Verify the shell recurrence against the independent exact angular-band
# routine before using it on the full kernel inventory.
for coords in [[3/4,-1/4,1/2],[3/8,-3/4,-1/8],[2,0,2]] do
    for sample in [[[0,0,0],0],[[0,0,1],-1],[[2,0,0],-2],
                   [[0,0,2],3],[[2,2,0],2],[[2,0,1],-1]] do
        multiIndex,p:=op(sample);
        got:=moment(multiIndex,p,[0,1],coords);
        exact:=CylinderReference:-CoaxialMoment(multiIndex,p,[0,1],coords[1],coords[2..3]);
        if abs(got-evalf(exact))>1e-75 then
            error "spherical shell reduction at %1 %2: %3",coords,sample,got-exact;
        end if;
    end do;
end do:

requested:=[
    ["value",0,[0,0,0]],["value-z",0,[0,0,1]],["value-xx",0,[2,0,0]],["value-zz",0,[0,0,2]],
    ["k1",1,[0,0,0]],["gradient-z",1,[0,0,1]],["affine-xx",1,[2,0,0]],["affine-zz",1,[0,0,2]],
    ["wrr",2,[0,0,0]],["wrr-z",2,[0,0,1]],["wrr-zz",2,[0,0,2]],
    ["projected-xx",3,[2,0,0]],["projected-zz",3,[0,0,2]],["projected-xxz",3,[2,0,1]],
    ["angular-xx",4,[2,0,0]],["angular-zz",4,[0,0,2]],
    ["laplacian",5,[0,0,0]],["laplacian-z",5,[0,0,1]],["laplacian-xx",5,[2,0,0]],
    ["laplacian-zz",5,[0,0,2]],["laplacian-zzzz",5,[0,0,4]],
    ["volume",6,[0,0,0]],["cone",7,[0,0,0]],["cone-z",8,[0,0,1]],
    ["hessian-xx",9,[2,0,0]],["hessian-zz",9,[0,0,2]],
    ["wrr-xx",2,[2,0,0]],["projected-zzz",3,[0,0,3]],["projected-xxxx",3,[4,0,0]],
    ["projected-xxzz",3,[2,0,2]],["projected-zzzz",3,[0,0,4]],["angular-xxz",4,[2,0,1]],
    ["angular-zzz",4,[0,0,3]],["angular-xxxx",4,[4,0,0]],["angular-xxzz",4,[2,0,2]],
    ["angular-zzzz",4,[0,0,4]],
    ["hessian-xx-z",10,[0,0,1],[1,1]],["hessian-zz-z",10,[0,0,1],[3,3]],
    ["hessian-xx-xx",10,[2,0,0],[1,1]],["hessian-xx-zz",10,[0,0,2],[1,1]],
    ["hessian-zz-xx",10,[2,0,0],[3,3]],["hessian-zz-zz",10,[0,0,2],[3,3]],
    ["hessian-xz-x",10,[1,0,0],[1,3]],["hessian-xz-xz",10,[1,0,1],[1,3]],
    ["hessian-xy-xy",10,[1,1,0],[1,2]]
]:
cases:=[
    ["long",3/4,-2,2],["short",1/4,-1/64,1/32],["half-ball",2,0,2],
    ["negative-cap",3/8,-2,-1/8],["positive-cap",3/8,1/8,2],
    ["tangent",3/4,1,2],["thin-radius",1/4096,-1/8,3/4],
    ["full",2,-2,2],["wide-cap",7/8,5/8,7/8],
    ["thin-cap",5/8,1/2,1/2+1/4096],["narrow-support",1/4,31/32,2],
    ["transverse-knot",1/2+1/8192,-19/64,-13/64],["mixed",3/4,-1/4,1/2]
]:
coefficient := proc(f,n)
    if f=0 then return 1
    elif f=1 then return -n
    elif f=2 or f=4 then return n*(n-1)
    elif f=3 then return n
    else return n*(n+1)
    end if;
end proc:
evaluate := proc(kernelName,entry,coords)
    local lo,hi,r,w,n,weight,result,norm,f,index,power,axes,angularIndex,j;
    f:=entry[2]; index:=entry[3];
    if f=6 then return moment(index,0,[0,1],coords) end if;
    if f=7 then return 3/Pi*(moment(index,0,[0,1],coords)-moment(index,1,[0,1],coords)) end if;
    if f=8 then return 3/Pi*moment(index,-1,[0,1],coords) end if;
    if f=9 then
        return -evaluate(kernelName,["",1,[0,0,0]],coords)
              +evaluate(kernelName,["",4,index],coords)-evaluate(kernelName,["",3,index],coords);
    end if;
    if f=10 then
        axes:=entry[4];
        angularIndex:=[seq(index[j]+piecewise(j=axes[1],1,0)+piecewise(j=axes[2],1,0),j=1..3)];
        result:=evaluate(kernelName,["",4,angularIndex],coords)-evaluate(kernelName,["",3,angularIndex],coords);
        if axes[1]=axes[2] then result:=result-evaluate(kernelName,["",1,index],coords) end if;
        return result;
    end if;
    lo:=0; result:=0; norm:=0;
    for hi in profiles[kernelName][2] do
        w:=expand(profiles[kernelName][3](r,(lo+hi)/2));
        norm:=norm+int(r^2*w,r=lo..hi);
        for n from 0 to degree(w,r) do
            weight:=coefficient(f,n)*coeff(w,r,n);
            if weight=0 then next end if;
            if f=0 then power:=n
            elif f=3 or f=4 then power:=n-4
            else power:=n-2
            end if;
            result:=result+weight*moment(index,power,[lo,hi],coords);
        end do;
        lo:=hi;
    end do;
    return result/(4*Pi*norm);
end proc:
# Integrate the test by parts twice on a complete support ball.
for kernelName in kernelNames do
    for control in [["hessian-xx-xx",2],["hessian-xx-zz",0],["hessian-zz-xx",0],
                    ["hessian-zz-zz",2],["hessian-xz-xz",1],["hessian-xy-xy",1]] do
        entry:=select(e->e[1]=control[1],requested)[1];
        result:=evaluate(kernelName,entry,[2,-2,2]);
        if abs(result-control[2])>1e-75 then
            error "weighted Hessian full-ball identity %1 %2",kernelName,control;
        end if;
    end do;
    for caseEntry in cases do
        coords:=caseEntry[2..4];
        for entry in requested do
            result:=evaluate(kernelName,entry,coords);
            printf("ROW %s %s %s %.17g %.17g %.17g %.38e\n",kernelName,caseEntry[1],
                   entry[1],op(evalf(coords)),evalf(result));
        end do;
    end do;
end do:
printf("PASS capped coaxial cylinder moment inventory\n"):
