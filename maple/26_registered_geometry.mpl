# Exact live interactions for tests/test_registered_geometry.py.
# The driver supplies binary-rational inputs from each registered stage.
dot2 := (a,b) -> a[1]*b[1]+a[2]*b[2]:
cross2 := (a,b) -> a[1]*b[2]-a[2]*b[1]:

segmentDistance2 := proc(q,a,b)
    local d,v,t;
    d := b -~ a;
    v := q -~ a;
    # Minimize |v - t*d|^2 for 0 <= t <= 1.
    t := max(0,min(1,dot2(v,d)/dot2(d,d)));
    v := v -~ (t *~ d);
    return dot2(v,v);
end proc:

overlaps := proc(q,h,points,radius)
    local a,b,c,v,edges;
    a := points[1];
    if nops(points) = 1 then
        v := q -~ a;
        return evalb(dot2(v,v) <= (h+radius)^2);
    end if;
    b := points[2];
    if nops(points) = 2 then
        return evalb(segmentDistance2(q,a,b) <= h^2);
    end if;
    c := points[3];
    # The point lies inside iff it is on the same side of every directed edge.
    edges := [cross2(b -~ a,q -~ a), cross2(c -~ b,q -~ b), cross2(a -~ c,q -~ c)];
    return evalb(min(op(edges)) >= 0 or max(op(edges)) <= 0 or
                 min(segmentDistance2(q,a,b),segmentDistance2(q,b,c),
                     segmentDistance2(q,c,a)) <= h^2);
end proc:

checkStage := proc(queries,supports,elements,radii,owners,centres,periods,periodic,rest,angles)
    local i,k,j,sx,sy,q,h,delta,lever,images,point,lower,upper,theta,rotation,placed;
    images := [seq(`if`(periodic[j],[-1,0,1],[0]),j=1..2)];
    for k to nops(elements) do
        theta := angles[owners[k]+1];
        rotation := Matrix([[cos(theta),-sin(theta)],[sin(theta),cos(theta)]]);
        for j to nops(rest[k]) do
            placed := convert(rotation . Vector(rest[k][j]),list) +~ centres[owners[k]+1];
            printf("point,%d,%d,%a,%a\n",k-1,j-1,op(evalf[30](placed)));
        end do;
        lower := [seq(min(seq(point[j],point in elements[k]))-radii[k],j=1..2)];
        upper := [seq(max(seq(point[j],point in elements[k]))+radii[k],j=1..2)];
        for i to nops(queries) do
            h := supports[i];
            for sx in images[1] do for sy in images[2] do
                delta := [sx*periods[1],sy*periods[2]];
                q := queries[i] +~ delta;
                if andmap(j -> lower[j]-h <= q[j] and q[j] <= upper[j]+h,[1,2])
                   and overlaps(q,h,elements[k],radii[k]) then
                    lever := q -~ centres[owners[k]+1];
                    printf("hit,%d,%d,%d,%d,%d,%a,%a\n",i-1,k-1,owners[k],sx,sy,op(lever));
                end if;
            end do end do;
        end do;
    end do;
    printf("stage-complete\n");
end proc:
