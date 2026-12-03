# Exact-input controls for cap-clipped support volume, axial cones and moving planes.
restart: Digits:=72:
read "maple/cap_trace_reference.mpl":
read "maple/polyhedral_reference.mpl":
read "maple/capped_cut_volume_reference.mpl":
conePrefix:=proc(R,d,z,m)
    local k,C;
    if z=0 then return 0 end if;
    k:=z*sqrt(1-m^2)/m; C:=capPowers(R,d,0,evalf(k),1);
    return z*(C[1]-C[2]/k);
end proc:
cone:=proc(R,d,l,h,m)
    local lo,hi,V;
    if m<0 then return volume(R,d,l,h)-procname(R,d,-h,-l,-m) end if;
    if m=0 then return slab(R,d,l,h) elif m=1 then return 0 end if;
    lo:=min(max(0,l),m); hi:=min(max(0,h),m);
    return conePrefix(R,d,hi,m)-conePrefix(R,d,lo,m)+slab(R,d,max(l,m),h);
end proc:
assertEqual:=proc(a,b)
    if not is(abs(evalf(a-b))<10^(-45)) then error "failed identity %1 %2",a,b end if;
end proc:
assertEqual(volume(1/2,1/2,-2,2),2*Pi/3-8/9):
assertEqual(volume(1/4,1/8,-1/4,1/2),3*Pi/64):
assertEqual(cone(2,1/4,-2,2,3/5),4*Pi/15):
realValue:=proc(v)
    local n;
    n:=evalf(v);
    if not is(abs(Im(n))<10^(-55)) then error "nonreal reference %1",n end if;
    return Re(n);
end proc:
# Dyadic grid. Independent low and high endcaps, both signs, and double roots.
for R in [3/4] do for i from 0 to 32 do for j from -20 to 20 do
    d:=i/16; l:=-5/8-j/16; h:=5/8-j/16;
    printf("FIELD %d %d %.24e %.24e\n",i,j,realValue(volume(R,d,l,h)),realValue(cone(R,d,l,h,1/2)));
end do end do end do:
for row in [[2,0,-2,2,-1],[3/4,0,-1/4,3/4,0],[1/2,1/2,-2,2,1/2],
 [5/8,3/8,-1/4,1/4,-3/4],[1/128,1/8,-1/2,1/2,1/2],[128,128-1/4,-1/8,3/4,7/8],
 [128,128+1/4,-1/8,3/4,3/4],[3/4,1/1024,-1/4,1/2,1/2],[3/4,3/4+1/1024,0,1,1/2],
 [1,1,0,1,1],[1,1,0,1,-1/2],[1/4,1/2,-1/4,1/4,1/1024]] do
    printf("VOLUME"); for v in row do printf(" %.18g",evalf(v)) end do;
    printf(" %.24e %.24e\n",realValue(volume(op(1..4,row))),realValue(cone(op(row))));
end do:
# Rational meridional rectangles. Two triangular faces give the normal scalar,
# and the independent truncated-power line primitive gives both tangent moments.
for kernelName in kernelNames do
 for row in [[5/8,0,1/4,-1/8,3/4,3/8],[3/4,1/8,-1/4,-5/8,-1/8,1/8],
    [1/2,0,1/2,-1/4,1/4,0],[1/2,-1/8,1/4,-1,1,-1/8],[1/4,1/2,1,-1/4,3/4,1/2]] do
    R,cn,ct,l,h,p:=op(row); t:=sqrt(R^2-(p-cn)^2); x:=ct-t; y:=ct+t;
    A:=[p,x,l]; B:=[p,y,l]; C:=[p,y,h]; D4:=[p,x,h];
    N:=p*(PolyhedralReference:-FaceTraces([A,B,C],[0,0,0],1,kernelName)[2]+
          PolyhedralReference:-FaceTraces([A,C,D4],[0,0,0],1,kernelName)[2]);
    edgeLine:=(a,b,w)->PolyhedralReference:-EdgeInventory([-a,w,-p],b-a,kernelName)[3];
    X:=edgeLine(l,h,x)-edgeLine(l,h,y); Z:=edgeLine(x,y,l)-edgeLine(x,y,h);
    printf("PLANE %s",kernelName); for v in row do printf(" %.18g",evalf(v)) end do;
    printf(" %.24e %.24e %.24e\n",evalf(N),evalf(X),evalf(Z));
 end do;
end do:
printf("PASS capped solid geometry cuts\n"):
