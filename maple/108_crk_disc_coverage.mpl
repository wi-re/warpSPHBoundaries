# Registered bowShock at setup. Indices start at zero in the inside-box lattice.
# warpSPH's buildWalledBox uses dx on both axes, including the rounded y count.
restart:
Digits := 28:
read FileTools:-JoinPath([FileTools:-ParentDirectory(__FILE__),"crk_trace_terms.mpl"]):
nx := 400:
boxLength := 13/5:
height := 6/5:
dx := boxLength/nx:
ny := round(height/dx):
n_h := 4:
targetNeighbors := Pi*n_h^2:
H := simplify(sqrt(targetNeighbors*dx^2/Pi)):
center := [3/10,0]:
radius := 1/10:
# Wall padding lies outside the selected gas patch. Thermodynamic
# parameters and cylinder velocity do not enter these setup distances.
assertOK := proc(ok::truefalse, explanation::string)
    if not ok then error "%1", explanation end if;
end proc:
assertOK(evalb(ny=185 and H=13/500), "unexpected registered lattice or seed support"):
dot2 := (a,b) -> a[1]*b[1]+a[2]*b[2]:
latticePosition := ij -> [(ij[1]+1/2)*dx,(ij[2]+1/2)*dx-height/2]:
exterior := proc(x,r2)
    return evalb(0 < x[1] and x[1] < boxLength and -height/2 < x[2] and x[2] < height/2 and r2 > radius^2);
end proc:

# For a supplied archive repeat the support checks on binary inputs.
binaryInput := getenv("CRK_DISC"):
if type(binaryInput,string) then
    caseName,precision,discData,coordinates,lists := JSON:-ParseFile(binaryInput)[];
    assertOK(evalb(caseName="bowShock" and nops(coordinates)=2 and nops(lists)=2), "unexpected case or record count");
    center := map(decode,discData[1..2]):
    radius := decode(discData[3]):
    assertOK(evalb(decode(lists[1][1])=1 and lists[1][2]=[0,0] and lists[2][2]=[1,1]), "unexpected Core memberships");
    printf("Registered %s gas positions, radii and Core lists\n",precision);
end if:
# Zero-based query and donor grid indices, respectively.
k := 0:
for witness in [[[31,87],[28,90]],[[58,101],[57,105]]] do
    queryIndex, donorIndex := witness[];
    x := latticePosition(queryIndex): z := latticePosition(donorIndex):
    k := k+1:
    if type(binaryInput,string) then
        row := map(decode,coordinates[k]):
        assertOK(evalb(max(seq(abs(row[j]-[x[],z[]][j]),j=1..4)) < dx/1000), "wrong gas coordinates"):
        x := row[1..2]: z := row[3..4]: H := row[5]:
        assertOK(evalb(H=row[6] and abs(H-4*dx)<dx/1000), "unexpected incoming supports"):
    end if:
    a := [x[1]-center[1],x[2]-center[2]]:
    b := [z[1]-center[1],z[2]-center[2]]:
    A := dot2(a,a): B := dot2(b,b): C := dot2(a,b):
    assertOK(exterior(x,A) and exterior(z,B), "both selected rows must be initialized gas"):
    assertOK(evalb(radius^2 < B and B < (2*radius)^2), "radial image must lie strictly inside the disc"):
    realDistance2 := A+B-2*C:
    # Reflect the donor through its point on the circumference.
    # y-c = (2*radius/sqrt(B)-1)*b.
    T := A+B+4*radius^2+2*C:
    F := 4*radius*(B+C):
    imageDistance2 := T-F/sqrt(B):
    assertOK(evalb(realDistance2 > H^2), "active-radius gas search unexpectedly contains the pair"):
    # Prove the radical comparisons with rational arithmetic and positive sides.
    assertOK(evalb(F>0 and T>H^2 and B*(T-H^2)^2<F^2), "image must be inside the common support"):
    assertOK(evalb(T>(5*H/7)^2 and B*(T-(5*H/7)^2)^2>F^2), "image must be in the outer B7 panel"):
    qImage := sqrt(imageDistance2)/H:
    shape := (1-qImage)^6:
    assertOK(evalb(realDistance2 < 2*H^2), "fresh default Verlet skin should contain this pair"):
    if type(binaryInput,string) then
        assertOK(evalb(realDistance2 < (decode(lists[2][1])*H)^2), "recorded padded radius misses donor"):
    end if:
    printf("query=(%d,%d),donor=(%d,%d),real/H=%.14g,image/H=%.14g,outer_B7_shape=%.14g\n",
           queryIndex[],donorIndex[],evalf(sqrt(realDistance2)/H),evalf(qImage),evalf(shape));
    jacobian := (2*radius-sqrt(B))/sqrt(B):
    printf("image_reference %.18g %.18g %.18g\n",
           evalf(center[1]+jacobian*b[1]),evalf(center[2]+jacobian*b[2]),evalf(jacobian));
end do:

# Fresh padding bound at this common incoming H. If an image contributes,
# donor depth d = r_j-radius is < H since its radial gap to the exterior is d.
# The angular terms in the squared distances are proportional to r_j and
# r_image=radius-d. The real radial difference has absolute value <= the
# image radial difference, so |x-z|^2 <= (r_j/r_image)*|x-y|^2.
# This last identity uses the nominal design ratio, independent of export precision.
radius := 1/10: H := 4*dx:
ratioBound := (radius+H)/(radius-H):
assertOK(evalb(0<H and H<radius and ratioBound=63/37 and ratioBound<2), "fresh registered Verlet bound"):
printf("H=%a, radial angular ratio bound=%a, squared default padding=2\n",H,ratioBound):
printf("PASS initial radial images can miss the active gas graph and fit the fresh default padded graph\n"):
