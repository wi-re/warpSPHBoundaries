# Independent spherical-shell reference for the odd sector degrees.
restart:
read "maple/kernel_profiles.mpl":
read "maple/cylinder_reference.mpl":
Digits:=80:
power := proc(p,a,b)
    if a=b then return 0 end if;
    if p=-1 then return ln(b/a) end if;
    return (b^(p+1)-a^(p+1))/(p+1);
end proc:
rootPower := proc(p,d,r)
    option remember;
    local v;
    v:=sqrt(max(0,(r-d)*(r+d)));
    if d=0 then return r^(p+2)/(p+2) end if;
    if p=-2 then return arcsinh(v/d)-v/r end if;
    if p=-1 then return v-d*arctan(v/d) end if;
    if p=0 then return (r*v-d^2*arcsinh(v/d))/2 end if;
    if p=1 then return v^3/3 end if;
    return (r^(p-1)*v^3+(p-1)*d^2*rootPower(p-2,d,r))/(p+2);
end proc:
sectorRimPower := proc(p,m,d,a,b)
    local j,l;
    if a=b then return 0 end if;
    if d=0 then return power(p+m,a,b) end if;
    l:=iquo(m-1,2);
    return add(binomial(l,j)*(-d^2)^(l-j)*(rootPower(p+2*j,d,b)-rootPower(p+2*j,d,a)),j=0..l);
end proc:
anglePrimitive := proc(p,d,r,isSide)
    option remember;
    local z,angle,sgn,inner;
    z:=sqrt(max(0,(r-d)*(r+d)));
    if isSide then angle:=arctan(z,d); sgn:=1
    else angle:=arctan(d,z); sgn:=-1 end if;
    inner:=evalf(CylinderReference:-AxialPrimitive(0,p-1,d^2,z));
    return (r^(p+1)*angle-sgn*d*inner)/(p+1);
end proc:
angularEnd := proc(D,k,p,d,a,b,kind)
    local A,B,E,q,side;
    if b<=a then return 0 end if;
    if kind="pole" then
        if irem(k,2)=1 then return 0 end if;
        return evalf(Beta((k+1)/2,(D+2)/2)/2)*power(p,a,b);
    end if;
    side:=evalb(kind="side");
    if irem(k,2)=1 then
        q:=D+2;
        if side then
            A:=d^q*power(p-q,a,b);
            if k=3 then B:=d^(q+2)*power(p-q-2,a,b) end if;
        else
            A:=sectorRimPower(p-q,q,d,a,b);
            if k=3 then B:=sectorRimPower(p-q-2,q+2,d,a,b) end if;
        end if;
        if k=1 then return -A/q end if;
        return -A/q+B/(q+2);
    end if;
    if d=0 then return 0 end if;
    E:=anglePrimitive(p,d,b,side)-anglePrimitive(p,d,a,side);
    A:=d*sectorRimPower(p-2,1,d,a,b);
    if D=1 and k=0 then return (E+A)/2 end if;
    B:=d^3*sectorRimPower(p-4,1,d,a,b);
    if D=3 then
        if side then return (3*E+3*A+2*B)/8 end if;
        return (3*E+5*A-2*B)/8;
    end if;
    if side then return (E+A-2*B)/8 end if;
    return (E-A+2*B)/8;
end proc:
half := proc(D,k,p,R,c0,c1,lo,hi)
    local a,b,top,bottom,m;
    if c1<=c0 then return 0 end if;
    a:=max(lo,c0); b:=min(hi,sqrt(R^2+c1^2));
    if b<=a then return 0 end if;
    top:=max(a,min(b,c1)); bottom:=max(a,min(b,sqrt(R^2+c0^2)));
    m:=D+k+p+2;
    return angularEnd(D,k,m,0,a,top,"pole")+angularEnd(D,k,m,c1,top,b,"cap")
          -angularEnd(D,k,m,c0,a,bottom,"cap")-angularEnd(D,k,m,R,bottom,b,"side");
end proc:
sectorRadial := proc(D,k,p,R,c0,c1,lo,hi)
    option remember;
    local r0,r1,a,b,radius;
    radius,r0,r1,a,b:=op(evalf([R,c0,c1,lo,hi]));
    return half(D,k,p,radius,max(0,r0),max(0,r1),a,b)
           +(-1)^k*half(D,k,p,radius,max(0,-r1),max(0,-r0),a,b);
end proc:

# Independently integrate a complete cylindrical product and a half-ball.
for dk in [[1,0],[1,1],[1,2],[1,3],[3,0],[3,1]] do
    degT,k:=op(dk);
    for p in [0,2] do
        productValue:=int(int(rho^(degT+1)*z^k*(rho^2+z^2)^(p/2),rho=0..1/4),
                     z=-1/8..3/8);
        ball:=evalf(Beta((k+1)/2,(degT+2)/2)/(2*(degT+k+p+3)));
        if abs(sectorRadial(degT,k,p,1/4,-1/8,3/8,0,1)-productValue)>1e-70
           or abs(sectorRadial(degT,k,p,2,0,2,0,1)-ball)>1e-70 then
            error "odd shell check %1 %2",dk,p;
        end if;
    end do;
end do:

coefficient := proc(f,n)
    if f=0 then return 1
    elif f=1 then return -n
    elif f=2 or f=4 then return n*(n-1)
    elif f=3 then return n
    else return n*(n+1)
    end if;
end proc:
SectorValue := proc(kernelName,entry,coords)
    local f,i,j,k,D,lo,hi,r,w,n,weight,result,norm,p;
    f,i,j,k:=op(entry[2..5]); D:=i+j;
    if f=6 then
        if irem(D,2)=0 then
            return evalf(CylinderReference:-CoaxialMoment([D,0,k],0,[0,1],coords[1],coords[2..3])
                 *4^(D/2)*factorial(D/2)^2/(2*Pi*factorial(D)));
        end if;
        return sectorRadial(D,k,0,op(coords),0,1);
    end if;
    if f=7 then return 3/Pi*(sectorRadial(D,k,0,op(coords),0,1)-sectorRadial(D,k,1,op(coords),0,1)) end if;
    if f=8 then return 3/Pi*sectorRadial(D,k,-1,op(coords),0,1) end if;
    result:=0; norm:=0; lo:=0;
    for hi in profiles[kernelName][2] do
        w:=expand(profiles[kernelName][3](r,(lo+hi)/2));
        norm:=norm+int(r^2*w,r=lo..hi);
        for n from 0 to degree(w,r) do
            weight:=coefficient(f,n)*coeff(w,r,n);
            if weight=0 then next end if;
            if f=0 then p:=n
            elif f=3 or f=4 then p:=n-4
            else p:=n-2 end if;
            result:=result+weight*sectorRadial(D,k,p,op(coords),lo,hi);
        end do;
        lo:=hi;
    end do;
    return result/(4*Pi*norm);
end proc:
requested:=[
  ["value-x",0,1,0,0],["value-y",0,0,1,0],["value-yzzz",0,0,1,3],
  ["value-xxy",0,2,1,0],["gradient-x",1,1,0,0],["morris-x",1,1,0,1],
  ["wrr-x",2,1,0,0],["projected-xz",3,1,0,1],["projected-yyx",3,1,2,0],
  ["projected-xzzz",3,1,0,3],["angular-xzz",4,1,0,2],["laplacian-yzz",5,0,1,2],
  ["laplacian-xxxz",5,3,0,1],["volume-x",6,1,0,0],["cone-x",7,1,0,0],
  ["cone-gradient-y",8,0,1,0],["volume",6,0,0,0],
  ["volume-xy",6,1,1,0],["volume-xxxx",6,4,0,0]
]:
locations:=[
  ["half-ball",2,0,2,1,1,0],["symmetric",3/4,-1/2,1/2,1,0,1],
  ["mixed",3/4,-1/4,1/2,0,-3/8,9/8],["positive",3/8,1/8,7/8,0,-1/4,3/4],
  ["negative",3/8,-7/8,-1/8,0,-1/4,3/4],["transverse-knot",1/2,-1/2,1/4,0,-5/8,7/8],
  ["thin-radius",1/4096,-1/8,3/4,0,-1/4,3/4],["narrow-support",1/4,31/32,2,0,-1/4,3/4],
  ["tangent",3/4,1,2,1,0,-1],["small-sector",3/4,-1/4,1/2,0,1/32,1/32+1/4096],
  ["diagonal",5/8,-3/8,1/2,1,1,-2],["zero-approach",5/8,-3/8,1/2,1,0,0]
]:
for kernelName in kernelNames do
    for loc in locations do
        caseName,R,L,H,gate,u,v:=op(loc);
        if gate=1 then
            if u=0 and v=0 then first,last:=0,0
            else theta:=arctan(v,u); first:=theta-Pi/2; last:=theta+Pi/2 end if;
        else
            first,last:=u,v;
        end if;
        for entry in requested do
            i,j:=op(entry[3..4]);
            azimuth:=int(cos(phi)^i*sin(phi)^j,phi=first..last);
            result:=SectorValue(kernelName,entry,[R,L,H])*evalf(azimuth);
            printf("ROW %s %s %s %.17g %.17g %.17g %d %.17g %.17g %.35e\n",
                   kernelName,caseName,entry[1],op(evalf([R,L,H])),gate,op(evalf([u,v])),evalf(result));
        end do;
    end do;
end do:
printf("PASS capped coaxial odd sector moments\n"):
