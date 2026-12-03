restart:
read "maple/capped_oblique_plane.mpl":
check:=proc(x,y) if not is(simplify(x-y)=0) then error "identity differs: %1",simplify(x-y) end if end proc:
# An ordinary tilted section entirely within support. Compare the contour
# with an independent constant K1=2 Cartesian area and first moment.
p:=[[1,r->1-r^2]]:
for bounds in [[-1,1],[-1/16,1/16],[1/4,3/8]] do
    l,h:=op(bounds); R:=1/8; height:=1/8; nt:=3/5; nz:=4/5; cx:=1/8; cy:=-1/16;
    o:=(cx-height*nt)/nz; a:=R/nz;
    u0:=max(-1,((height*nz-h)/nt-o)/a); u1:=min(1,((height*nz-l)/nt-o)/a);
    expected:=[0,0,0];
    if is(u0<u1) then
        area:=a*R*(arcsin(u1)+u1*sqrt(1-u1^2)-arcsin(u0)-u0*sqrt(1-u0^2));
        first:=o*area+2*a^2*R*((1-u0^2)^(3/2)-(1-u1^2)^(3/2))/3;
        expected:=[2*height*area,2*first,2*cy*area];
    end if;
    for j from 0 to 2 do
        cells:=CappedPressurePlane:-Contour(t,R,cx,cy,l,h,height,nt,nz,p,j);
        exact:=add(int(row[3],t=row[1]..row[2]),row in cells);
        if not is(abs(evalf[50](exact-expected[j+1]))<10^(-45)) then error "clipped ellipse" end if;
    end do;
end do:
# The disk fully covers the compact support; the solid-boundary flux for
# the normal component outside support retains its saturated radial tail.
for j from 0 to 2 do
    cells:=CappedPressurePlane:-Contour(t,2,0,0,-4,4,1/4,3/5,4/5,p,j);
    exact:=add(int(row[3],t=row[1]..row[2]),row in cells);
    check(exact,[15*Pi/32,0,0][j+1]);
end do:
# An odd radial power on a displaced rim leads to a square-free quartic.
X:=1/8+5/16*(1-t^2)/(1+t^2): Y:=-1/16+t/(2*(1+t^2)):
Q:=normal((1+t^2)^2*(1/16+X^2+Y^2)):
check(degree(Q,t),4): check(gcd(Q,diff(Q,t)),1):
# A knot cutting the rim splits the actual non-polynomial piece.
cells:=CappedPressurePlane:-Contour(t,1/4,1/4,0,-1,1,1/8,3/5,4/5,
    [[1/2,r->(1/2-r)^3+(1-r)^3],[1,r->(1-r)^3]],1):
if nops(cells)<=2 or not has(cells,t) then error "missing rim knot intersections" end if:
printf("PASS clipped oblique pressure plane contours and square-free elliptic differential\n"):
