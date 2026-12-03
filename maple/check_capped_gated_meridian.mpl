restart:
read "maple/capped_gated_meridian.mpl":
read "maple/cylinder_reference.mpl":
check:=proc(a,b)
    if not is(abs(evalf[50](a-b))<10^(-42)) then error "meridian identity %1 and %2",a,b end if;
end proc:
area:=proc(cells) local row; return add(int(row[3],v=row[1]..row[2]),row in cells) end proc:
R:=3/4: l:=-1/4: h:=1/2:
# Rotational symmetry converts one meridian into a full independently integrated solid.
T:=0:
for he in [-1,1] do
    T:=T+area(CappedMeridian:-Cells(v,[0,0,2],2,[0,1],R,0,[l,h],[3/5,4/5],he,[],[],[]));
end do:
check(2*Pi*T,CylinderReference:-CoaxialMoment([0,0,2],2,[0,1],R,[l,h])):
# Combined non-axis-aligned pressure and anisotropic strain. Along the +x
# meridian both reduce to x bounds: 1/4<x<1/2, z>0. The large cylinder
# contains the support; the direct x,z measure on that half-plane is x dx dz.
g:=[-1/4,[1,1,0]]: motion:=[[1,1/3,0],Matrix([[2,1/3,0],[1/3,1,0],[0,0,0]])]:
cells:=CappedMeridian:-Cells(v,[0,0,0],0,[0,1],2,1/4,[0,1],[1,0],1,g,motion,[]):
check(area(cells),int(x*sqrt(1-x^2),x=1/4..1/2)):
# A sector around +x on a ray with different transverse azimuth, in each hemisphere.
for he in [-1,1] do
    cells:=CappedMeridian:-Cells(v,[0,0,0],0,[0,1],2,1/4,[-2,2],[3/5,4/5],he,[],[],[[1,0,0],3/10]):
    check(area(cells),sqrt(3)/6);
end do:
# A genuinely oblique strain row with cross derivatives. Each rational
# interval is checked before and after symbolic antiderivation.
cells:=CappedMeridian:-Cells(v,[1,0,1],-2,[1/8,1],3/4,1/8,[-1/8,3/4],[3/5,4/5],1,
        [-1/32,[1/3,-1/4,1/2]],[[1/2,1/4,1/3],Matrix([[1,0,1/8],[0,2,0],[1/8,0,3]])],[]):
if nops(cells)=0 then error "expected positive gated measure" end if:
for row in cells do
    if not type(row[3],ratpoly(anything,v)) then error "meridian was not rational" end if;
    prim:=int(row[3],v);
    if has(prim,Int) then error "unevaluated rational primitive" end if;
    residual:=diff(prim,v)-row[3];
    check(eval(residual,v=(row[1]+row[2])/2),0);
end do:
# Isotropic unit strain and axial b=1/2 select a ball of radius 1/4,
# centred at z=1/4, entirely inside the actual support and solid.
for test in [[[0,0,0],Pi/48],[[0,0,1],Pi/192],[[2,0,0],Pi/3840]] do
    check(CappedMeridian:-Axisymmetric(test[1],0,[0,1],2,[-2,2],[],[1/2,1,1],[]),test[2]);
end do:
# A nonisotropic ellipsoid b*z>St*s²+Sz*z² intersects the pressure plane
# z=1/4. Direct horizontal ellipses give an independent exact first moment.
exact:=int(z*Pi*(z/2-z^2)/2,z=1/4..1/2):
check(CappedMeridian:-Axisymmetric([0,0,1],0,[0,1],2,[-2,2],[-1/4,1],[1/2,2,1],[]),exact):
printf("PASS cap/side meridian with pressure, oblique sector and anisotropic affine strain\n"):
