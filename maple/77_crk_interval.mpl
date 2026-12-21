# Exact B7 interval and endpoint integrals for a one-dimensional CRK query.
restart:
read FileTools:-JoinPath([FileTools:-ParentDirectory(__FILE__), "crk_interval_terms.mpl"]):

directTrace := proc(endpoint, outward, x, H)
    local q, w, k;
    q := abs(x-endpoint)/H;
    if q >= 1 then return [0,0,0] end if;
    w := C1/H*bandProfile(q,q);
    [seq(outward*(x-endpoint)^k*w,k=0..2)];
end proc:

checkInterval := proc(label, a, b, x, H)
    local actual;
    actual := intervalTerms(a,b,x,H);
    check([label,"bulk"], actual[1..3], directIntegrals(a,b,x,H));
    check([label,"point trace"], actual[4], [directTrace(a,-1,x,H),directTrace(b,1,x,H)]);
    actual;
end proc:

# Registered woodwardColellaWalls. The sampler fills [-L/2,L/2] with
# nx=1032 cell centres, marks 16 layers per end as walls, and initializes
# support at n_h=4 spacings. The gas occupies [-1/2,1/2].
cellSize := 1/1000:
initialH := 4*cellSize:
extent := 1032*cellSize/2:

checkWallRow := proc(label, row, x, H)
    local result, bounds, halfLine, k;
    if x < 0 then
        bounds, halfLine := [-extent,-1/2], [-infinity,-1/2];
    else
        bounds, halfLine := [1/2,extent], [1/2,infinity];
    end if;
    result := checkInterval([label,row], op(bounds), x, H);
    check([label,row,"half-line"], result, intervalTerms(op(halfLine),x,H));
    printf("%s,%d,%.16g,%.16g,%.16g,%.16g,%.16g,%.16g,%.16g,%.16g,%.16g\n", label, row,
           evalf[22](x), evalf[22](H), seq(evalf[22](result[1][k]),k=1..3),
           seq(evalf[22](result[2][k]),k=1..3), evalf[22](result[3]));
    result;
end proc:

printf("input,row,x,H,M0,M1,M2,dM0dx,dM1dx,dM2dx,OwenNorm\n"):
for row from 16 to 20 do
    leftQuery := -extent+(row+1/2)*cellSize:
    full := checkInterval([row,"full support"], -extent, extent, leftQuery, initialH):
    leftWall := checkWallRow("nominal",row,leftQuery,initialH):
    mirrored := checkWallRow("nominal",1031-row,-leftQuery,initialH):
    gas := checkInterval([row,"gas"], -1/2, 1/2, leftQuery, initialH):
    check("normalization and full-support variance", full[1], [1,0,initialH^2/21]):
    check("zero full-support query derivative", full[2], [0,0,0]):
    check("positive full-support scalar norm", full[3], 2*C1/initialH*radialValue(0)):
    check("bulk complement",
          [seq(leftWall[1][k]+gas[1][k],k=1..3),seq(leftWall[2][k]+gas[2][k],k=1..3),leftWall[3]+gas[3]],
          [op(full[1]),op(full[2]),full[3]]):
    check("reflected moment parity", mirrored[1], [seq((-1)^(k-1)*leftWall[1][k],k=1..3)]):
    check("reflected derivative parity", mirrored[2], [seq((-1)^k*leftWall[2][k],k=1..3)]):
    check("reflected scalar norm", mirrored[3], leftWall[3]):
    check("one-sided scalar norm", leftWall[3], abs(leftWall[2][1])):
    check("exterior occupancy", evalb(leftWall[1][1]>0), evalb(row<20)):
end do:

# Exact contact, tangency, and a finite interval with two active endpoints.
contact := checkInterval("left wall at contact", -extent, -1/2, -1/2, initialH):
check("contact occupancy", contact[1][1], 1/2):
tangent := checkInterval("left wall at support rim", -extent, -1/2, -1/2+initialH, initialH):
check("empty and tangent", tangent, [[0,0,0],[0,0,0],0,[[0,0,0],[0,0,0]]]):
twoEnds := checkInterval("finite wall with two active endpoints", -extent, -1/2, -extent+cellSize, 5*initialH):
check("both traces contribute", evalb(twoEnds[4][1][1]<0 and twoEnds[4][2][1]>0), true):
printf("PASS exact 1D B7 wall intervals, endpoint traces, and nominal registered geometry\n"):
