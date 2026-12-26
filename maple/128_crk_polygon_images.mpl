# Exact images for a square corner and a sodCylinder-shaped triangular wedge.
restart:
Digits := 35:
check := proc(ok, message::string)
    if not evalb(ok) then error "%1", message end if;
end proc:
squaredDistance := (a,b) -> (a[1]-b[1])^2+(a[2]-b[2])^2:

# A convex solid is the intersection of its inner half planes. Its
# distance to the complement is the least distance to those planes.
# With inward distances d[k]>=d[e], orthogonal projection onto the
# nearest face e keeps every other depth nonnegative: the change
# in d[k] has magnitude <=d[e] by Cauchy-Schwarz on the unit normals.
# Thus the foot is on the finite face and its distance is m=min(d[k]).
# The diameter 2*m of the largest contained disk centered at g gives
# a blending radius. The nearest face always contributes m>0 to the
# sum of positive residuals 2*m-dist(g,edge). Dividing by their sum
# gives a continuous partition of unity for interior points. Each
# inverse image is an isometry with determinant -1. The edge trace
# at a point with one incident face has weight one. At exact vertices
# the rule shares the weight equally among the incident faces.
#
# For an interior image g of depth m, the signed distance field is
# 1-Lipschitz, so m<=|q-g|+P if q penetrates by at most P. Each active
# edge lies within 2*m of g, and each donor lies within 4*m of g
# since its normal gap is at most the finite edge distance. For an
# exterior image from a penetrated donor, use m<=P at the donor.
# The finite edge is fixed pointwise by reflection, so its distance
# from that image is unchanged. Thus 3H+2P and 5H+4P bound the edge
# and real-pair reaches, respectively.

squareWorld := a -> [3/4+a[1]/2,-1/4+a[2]/2]:
triangleWorld := a -> [5/4+5*a[1]/32,5*a[2]/32]:
referenceRow := proc(shape, number, edge, weight, image, outward)
    local result;
    printf("IMAGE %s %d %d", shape, number, edge);
    for result in [weight, weight*image[1], weight*image[2],
                   weight*outward[1], weight*outward[2]] do
        printf(" %.30e", evalf(result));
    end do;
    printf("\n");
end proc:
inputRow := proc(shape, query, donor, support)
    local value;
    printf("INPUT %s", shape);
    for value in [op(query),op(donor),support] do
        printf(" %.30e", evalf(value));
    end do;
    printf("\n");
end proc:

# Square tested in unit coordinates, with bottom edge first and left
# edge last. Start with a query in gas across the left face. The image
# lies closer to the bottom face than to either vertical face. All
# four finite distances contribute to normalization at the image.
q := [-1/16,11/16]:
j := [3/8,-11/32]:
g := [3/8,11/32]:
h := 9/16:
check(g[2]<min(g[1],1-g[1],1-g[2]), "bottom face sets the cross-face depth"):
edgeDistance2 := squaredDistance(q,[0,0]):
check(squaredDistance(q,g)<h^2 and h^2<edgeDistance2 and h^2<squaredDistance(q,j),
      "nonzero cross-face image needs extra element and real-pair reach"):
check(edgeDistance2<(3*h)^2 and squaredDistance(q,j)<(5*h)^2,
      "cross-face fixture lies inside the derived reach"):
inputRow("square",squareWorld(q),squareWorld(j),h/2):
referenceRow("square",0,0,11/(11+2+1+10),squareWorld(g),[0,-1]):

# Same flat face from gas, on the wall, and inside the solid. The
# physical image continues through the surface. Ownership is checked
# at the interior point of the normal line in all three cases.
for p in [1/32,0,-1/32] do
    q := [1/2,-1/8]:
    j := [1/2,-p]:
    g := [1/2,p]:
    check(squaredDistance(q,g)<(1/4)^2, "nonzero signed face sample"):
    inputRow("square",squareWorld(q),squareWorld(j),1/8):
    referenceRow("square",2-32*p,0,1,squareWorld(g),[0,-1]):
end do:

# The two exact reflections of the same corner seam point have equal
# weights. A nearby off-seam donor still contributes across the bottom
# line when the left face is closer. Check both perturbation directions.
q := [-1/16,-1/16]:
g := [1/4,1/4]:
check(squaredDistance(q,g)<(1/2)^2, "nonzero seam samples"):
inputRow("square",squareWorld(q),squareWorld([1/4,-1/4]),1/4):
referenceRow("square",4,0,1/2,squareWorld(g),[0,-1]):
inputRow("square",squareWorld(q),squareWorld([-1/4,1/4]),1/4):
referenceRow("square",5,3,1/2,squareWorld(g),[-1,0]):
g := [15/64,1/4]:
check(g[1]<g[2] and squaredDistance(q,g)<(1/2)^2, "off-seam blend within support"):
inputRow("square",squareWorld(q),squareWorld([g[1],-g[2]]),1/4):
referenceRow("square",6,0,14/29,squareWorld(g),[0,-1]):
g := [17/64,1/4]:
inputRow("square",squareWorld(q),squareWorld([g[1],-g[2]]),1/4):
referenceRow("square",7,0,16/31,squareWorld(g),[0,-1]):

# A bottom reflection remains in support after its weight vanishes.
g := [1/16,1/4]:
check(squaredDistance(q,g)<(1/2)^2 and g[2]>2*g[1], "zero-weight edge within support"):
inputRow("square",squareWorld(q),squareWorld([g[1],-g[2]]),1/4):

# At the vertex the two incident faces share one coincident image.
g := [0,0]:
inputRow("square",squareWorld(q),squareWorld(g),1/4):
referenceRow("square",9,0,1/2,squareWorld(g),[0,-1]):
referenceRow("square",9,3,1/2,squareWorld(g),[-1,0]):

# A crossed donor is nearer the left plane, yet still has a bottom
# share. The bottom image is in support even though the query's gap
# exceeds H+P. A gap-only prefilter would discard its contribution.
q := [1/16,-7/64]:
j := [1/16,3/32]:
g := [j[1],-j[2]]:
h := 1/32:
m := min(j[1],j[2],1-j[1],1-j[2]):
check(squaredDistance(q,g)<h^2 and -q[2]>h+m and -q[2]<h+2*m,
      "a crossed donor needs the signed image bound"):
bottomShare := (2*m-j[2])/(2*m-j[2]+2*m-j[1]):
check(bottomShare=1/3 and 2*m<min(1-j[1],1-j[2]),"two contributing segments"):
inputRow("square",squareWorld(q),squareWorld(j),h/2):
referenceRow("square",10,0,bottomShare,squareWorld(g),[0,-1]):

# For the triangle (-1,0),(1,-1),(1,1), the first line is x+2y=-1.
# The two sides of the normal line through (0,-1/2) differ by 1/8
# along x and 1/4 along y. The target is closer to this line than
# to x=1 or x-2y=-1. Length 5/32 approximates the configured 0.15
# radius while making every sampled coordinate an exact binary fraction.
q := [-1/8,-3/4]:
j := [-1/16,-5/8]:
g := [1/16,-3/8]:
check(g[1]+2*g[2]+1=-(j[1]+2*j[2]+1), "opposite signed distances"):
check(g[2]-j[2]=2*(g[1]-j[1]), "normal displacement"):
firstDepth2 := (g[1]+2*g[2]+1)^2/5:
check(4*firstDepth2<min((1-g[1])^2,(g[1]-2*g[2]+1)^2/5),
      "only the first triangle face lies inside the blend radius"):
check(squaredDistance(q,g)<1, "nonzero oblique image"):
inputRow("triangle",triangleWorld(q),triangleWorld(j),5/32):
referenceRow("triangle",0,0,1,triangleWorld(g),[-1/sqrt(5),-2/sqrt(5)]):

# The registered Sod wedge at its configured L=2 and nx=200. The gas at
# each face starts in the uniform right state. Integrate continuum traction
# over the three straight oriented faces in units of pressure times radius.
wedgeRadius := 3/20:
wedgeCentre := [5/4,0]:
wedge := map(v -> [wedgeCentre[1]+wedgeRadius*v[1], wedgeRadius*v[2]],
             [[-1,0],[1,-1],[1,1]]):
edgeTraction := proc(a, b)
    local dx, dy, length, t;
    dx, dy := b[1]-a[1], b[2]-a[2];
    length := sqrt(dx^2+dy^2);
    # The outward normal is (dy,-dx)/length and pressure traction is inward.
    return [int(-dy/length,t=0..length),int(dx/length,t=0..length)] /~ wedgeRadius;
end proc:
wedgeTractions := [seq(edgeTraction(wedge[k],wedge[irem(k,3)+1]),k=1..3)]:
check(wedgeTractions=[[1,2],[-2,0],[1,-2]], "exact unit pressure traction on the registered wedge"):
printf("TRACTION wedge %a\n",wedgeTractions):

# Count the centred lattice cells inside the triangle by exact plane tests.
spacing := 1/100:
wedgeCell := proc(i,j)
    local x,y;
    x,y := (i+1/2)*spacing, -1/2+(j+1/2)*spacing;
    if x < wedge[2,1] and 2*abs(y) < x-wedge[1,1] then return 1 end if;
    return 0;
end proc:
gasRows := 200*100-add(add(wedgeCell(i,j),j=0..99),i=0..199):
check(gasRows=19550,"registered Sod wedge gas count"):
printf("GAS_ROWS wedge %d\n",gasRows):

# Clearance witness on the same 200 by 100 lattice with a rectangular
# obstacle at [1.1,1.4] x [-.49,-.39]. Both singly reflected inverse
# donors are unavailable in the continuous gas. All inequalities are
# strict, so each omission has positive area inside the kernel.
floorY := -1/2:
lowerY := floorY+spacing:
upperY := lowerY+10*spacing:
xq := (124+1/2)*spacing:
yq := floorY+spacing/2:
support := 4*spacing:
insideY := yq+2*spacing:
belowY := yq-2*spacing:
check(floorY<yq and yq<lowerY and insideY-yq<support and yq-belowY<support,
      "both target points are inside the same gas support"):
check(2*(insideY-lowerY)<min(xq-11/10,14/10-xq,upperY-insideY),
      "only the lower obstacle face contributes to this interior point"):
check(2*lowerY-insideY<floorY, "inverse obstacle donor is below the floor"):
check(lowerY<2*floorY-belowY and 2*floorY-belowY<upperY,
      "inverse floor donor is inside the rectangle"):
printf("GAP inverse donors %a %a\n",2*lowerY-insideY,2*floorY-belowY):
