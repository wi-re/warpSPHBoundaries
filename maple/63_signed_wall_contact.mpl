# Exact signed surface contacts for the registered obstaclePair circle and box.
# Run from the checkout root. The physical scales are those in obstaclePair.py.
read "maple/26_registered_geometry.mpl":
read "maple/61_pressure_wall.mpl":

discSurface := proc(q,c,R)
    local v, distance, n;
    v := q -~ c;
    distance := sqrt(dot2(v,v));
    # These control queries have a unique nearest surface point.
    if distance = 0 then error "nonunique contact at the disc centre" end if;
    n := (1/distance) *~ v;
    return [c +~ (R *~ n), distance - R, n];
end proc:

boxSurface := proc(q,c,R)
    local v, d, p, u, distance, axis, n;
    v := q -~ c;
    d := map(abs,v) -~ [R,R];
    if max(op(d)) > 0 then
        p := map(x -> max(-R,min(R,x)),v);
        u := v -~ p;
        distance := sqrt(dot2(u,u));
        return [c +~ p, distance, (1/distance) *~ u];
    end if;
    if d[1] = d[2] then error "nonunique face in the box control" end if;
    axis := `if`(d[1] > d[2],1,2);
    n := [0,0];
    n[axis] := signum(v[axis]);
    return [q -~ (d[axis] *~ n), d[axis], n];
end proc:

checkSurface := proc(name,q,actual,p,d,n)
    if actual <> [p,d,n] or q -~ p <> d *~ n or dot2(n,n) <> 1 then
        error "%1: got %2, expected %3",name,actual,[p,d,n];
    end if;
    printf("%s: signed gap = %a, outward normal = %a\n",name,d,n);
end proc:

L := 2: nx := 128: dx := L/nx:
R := L/8: Y := R + 3*L/128:
discCentre := [0,-Y]: boxCentre := [0,Y]:

for d in [dx/8,0,-dx/2] do
    q := [R+d,-Y];
    checkSurface("disc",q,discSurface(q,discCentre,R),[R,-Y],d,[1,0]);
    q := [R+d,Y];
    checkSurface("box",q,boxSurface(q,boxCentre,R),[R,Y],d,[1,0]);
end do:

# The nearer triangle edge is a partition of the solid, not a surface.
q := [R-2*dx,Y+R-3*dx]:
checkSurface("inside tessellated box",q,boxSurface(q,boxCentre,R),[R,q[2]],-2*dx,[1,0]):
a := [-R,Y-R]: b := [R,Y-R]: c := [R,Y+R]:
partition := segmentOffset(q,a,c):
if dot2(partition,partition) >= (2*dx)^2 then error "partition control" end if:
if contactOffset(q,[a,b,c],0) <> [0,0] then error "filled triangle contact control" end if:
if contactOffset([R-dx/2,-Y],[discCentre],R) <> [0,0] then error "filled disc contact control" end if:
printf("PASS signed surface contacts and occupied-set contact controls\n"):
