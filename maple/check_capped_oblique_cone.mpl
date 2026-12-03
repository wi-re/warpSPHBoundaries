restart:
read "maple/capped_oblique_cone.mpl":
Digits:=55:

check := proc(label, actual, expected)
    if not is(abs(evalf(actual-expected))<10^(-48)) then
        error "%1: returned %2, expected %3",label,actual,expected
    end if;
end proc:
evaluate := row -> value(CappedObliqueCone:-Volume(t,op(row))):

# A wholly contained ball isolates the spherical cone area.
check("contained oblique cone",evaluate([2,1/4,[-2,2],[2/3,-2/3,1/3],1/3]),4*Pi/9):
check("contained wide aperture",evaluate([2,1/4,[-2,2],[2/3,-2/3,1/3],-1/3]),8*Pi/9):
check("full aperture",evaluate([2,1/4,[-2,2],[3/5,0,4/5],-1]),4*Pi/3):
check("zero aperture",evaluate([2,1/4,[-2,2],[3/5,0,4/5],1]),0):

# Every ray hits z=1/8 before the sphere and the cylinder contains the
# support. The cap plane cuts an ellipse whose ordinary area gives the
# exact volume of this cone truncated by z=1/8.
c:=1/8: mu:=4/5: tilt:=3/5:
ellipse:=Pi*c^3*mu*(1-mu^2)/(3*(mu^2-tilt^2)^(3/2)):
check("tilted elliptic cap",evaluate([2,1/4,[-1/4,c],[3/5,0,4/5],mu]),ellipse):
check("reflected elliptic cap",evaluate([2,1/4,[-c,1/4],[3/5,0,-4/5],mu]),ellipse):

# For a transverse halfspace, reflect Y. At the first geometry the
# query sits on both the physical rim and the lower cap.
quarterViviani:=[1/2,1/2,[0,1],[0,1,0],0]:
check("rim tangent sector",evaluate(quarterViviani),Pi/6-2/9):
parts:=CappedObliqueCone:-Contour(t,op(quarterViviani)):
apex:=parts[1]+add(int(row[3],t=row[1]..row[2]),row in parts[2]):
check("origin tangent angle",apex,Pi/6):
check("coaxial transverse halfspace",evaluate([1/2,0,[-1,1],[3/5,4/5,0],0]),
      2*Pi/3-Pi*sqrt(3)/4):
check("coincident origin hemisphere",evaluate([1/2,1/2,[-1,1],[1,0,0],0]),
      2*Pi/3-8/9):
check("opposed origin hemisphere",evaluate([1/2,1/2,[-1,1],[-1,0,0],0]),0):

# At the upper cap the axial cone and support circles coincide. The
# inward test must keep the disk once, and omit the complement's disk.
check("coincident support circle",evaluate([2,1/4,[-1/4,1/2],[0,0,1],1/2]),Pi/8):
slab:=Pi*int(1-z^2,z=-1/4..1/2):
check("coincident circle on the back of a wide cone",
      evaluate([2,1/4,[-1/4,1/2],[0,0,-1],-1/2]),slab-Pi/8):

# At t=0 the near negative-X side has no cone intersection. The other
# side has u=1/4 and physical cone roots ±2/3, with r=5/6. Both caps
# are farther away, and the cone roots have the actual positive sheet.
offset:=[3/8,1/8,[-3/4,3/4],[1,0,0],3/5]:
parts:=CappedObliqueCone:-Contour(t,op(offset)):
originSide:=0:
for row in parts[3] do
    if is(row[1]<0) and is(row[2]>0) then originSide:=originSide+subs(t=0,row[3]) end if;
end do:
check("nonzero-aperture side roots and sheet",originSide,-19/30):

printf("PASS exact capped-cylinder cone contours for aperture, orientation, side sheets and apex\n"):
