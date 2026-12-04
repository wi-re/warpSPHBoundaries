# Exact signed contacts for the represented polygon contours in the SDF sweep.
# Read from the repository root. Query coordinates and contour vertices are
# supplied as binary rationals. Crossings and nearest-feature ties are exact.
read "maple/26_registered_geometry.mpl":
read "maple/61_pressure_wall.mpl":

polygonContact := proc(q, vertices, orientation)
    local i,a,b,edge,offset,d2,best,nearest,side,crossing,normals,normal;
    best := infinity;
    side := 1;
    for i to nops(vertices) do
        a := vertices[i];
        b := vertices[1 + (i mod nops(vertices))];
        edge := b -~ a;
        if edge = [0,0] then next end if;
        if evalb(a[2] > q[2]) <> evalb(b[2] > q[2]) then
            crossing := a[1] + edge[1]*(q[2]-a[2])/edge[2];
            if q[1] < crossing then side := -side end if;
        end if;
        offset := segmentOffset(q,a,b);
        d2 := dot2(offset,offset);
        if d2 < best then
            best := d2;
            nearest := {};
            normals := {};
        end if;
        if d2 = best then
            nearest := nearest union {offset};
            if best = 0 then
                normal := (orientation/sqrt(dot2(edge,edge))) *~ [edge[2],-edge[1]];
                normals := normals union {normal};
            end if;
        end if;
    end do;
    if best = 0 then
        if nops(normals) = 1 then return [0,op(normals),1] end if;
        return [0,[0,0],0];
    end if;
    if nops(nearest) <> 1 then return [side*sqrt(best),[0,0],0] end if;
    return [side*sqrt(best),(-side/sqrt(best)) *~ op(nearest),1];
end proc:

reportPolygonContacts := proc(vertices, queries, velocities, dx)
    local i, orientation, contact, d, n, unique, active, impulse;
    orientation := signum(add(cross2(vertices[i],vertices[1 + (i mod nops(vertices))]),
                              i=1..nops(vertices)));
    if orientation = 0 then error "contour has zero signed area" end if;
    for i to nops(queries) do
        contact := polygonContact(queries[i],vertices,orientation);
        d,n,unique := op(contact);
        active := `if`(is(d < dx/4),1,0);
        impulse := [0,0];
        if unique = 1 and active = 1 then
            impulse := (-(3-4*min(1,max(1/4,1/2+d/dx)))*min(0,dot2(velocities[i],n))) *~ n;
        end if;
        printf("CONTACT %d %.30e %.30e %.30e %d %d %.30e %.30e\n",
               i-1,evalf[45](d),evalf[45](n[1]),evalf[45](n[2]),unique,active,
               evalf[45](impulse[1]),evalf[45](impulse[2]));
    end do;
end proc:

unitBox := [[-1,-1],[1,-1],[1,1],[-1,1]]:
if polygonContact([9/8,0],unitBox,1) <> [1/8,[1,0],1]
    or polygonContact([1,0],unitBox,1) <> [0,[1,0],1]
    or polygonContact([7/8,0],unitBox,1) <> [-1/8,[1,0],1]
    or polygonContact([0,0],unitBox,1) <> [-1,[0,0],0] then
    error "signed square controls";
end if:
