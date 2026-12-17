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
    if d = [0,0] then return [q,0,(1/sqrt(2)) *~ map(signum,v)] end if;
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
# For a cavity, internal tangency belongs to the live support. The occupied
# exterior extends beyond both the circle and any box enclosing its rim.
if overlaps([R-2*dx,-Y],dx,[discCentre],-R)
    or not overlaps([R-dx,-Y],dx,[discCentre],-R)
    or not inBounds([2*R,-Y],dx,elementBounds([discCentre],-R))
    or not overlaps([2*R,-Y],dx,[discCentre],-R) then
    error "cavity overlap controls";
end if:
if contactOffset([2*R,-Y],[discCentre],-R) <> [0,0]
    or contactOffset([R-dx/2,-Y],[discCentre],-R) <> [dx/2,0]
    or contactOffset(discCentre,[discCentre],-R) <> [R,0] then
    error "cavity occupied-set contact controls";
end if:
printf("PASS signed surface contacts and occupied-set contact controls\n"):

# Query the registered shapes on represented positions and velocities.
# Each entry is [query, velocity, solid centre, radius, body pose,
#                 body velocity, support, disc?].
reportSurfaceImpulses := proc(records,dx)
    local i,row,q,u,c,R,p,v,h,disc,contact,w,d,n,arm,uw,impulse,active;
    for i to nops(records) do
        row := records[i];
        q,u,c,R,p,v,h,disc := op(row);
        contact := `if`(disc,discSurface(q,c,R),boxSurface(q,c,R));
        w,d,n := op(contact);
        arm := w -~ [p[1],p[2]];
        uw := [v[1]-v[3]*arm[2],v[2]+v[3]*arm[1]];
        active := `if`(is(abs(d)<h),1,0);
        impulse := [0,0];
        if active = 1 and is(d < dx/4) then
            impulse := (-(3-4*min(1,max(1/4,1/2+d/dx)))*min(0,dot2(u -~ uw,n))) *~ n;
        end if;
        printf("IMPULSE %d %d %.30e %.30e %.30e %.30e %.30e\n",i-1,active,
               evalf[45](d),evalf[45](n[1]),evalf[45](n[2]),evalf[45](impulse[1]),evalf[45](impulse[2]));
    end do;
end proc:
