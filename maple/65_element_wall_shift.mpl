# Exact exterior projection of the recorded registered-case shifts.
# Each group holds world elements, radii and body owners in traversal order.
# Read from the checkout root. Inputs are the exact represented binary values.
read "maple/64_polygon_wall_contact.mpl":
Digits := 65:

reportWallShifts := proc(queries,supports,shifts,groups,extent,periodic)
    local images,i,g,points,radii,owners,b,k,sx,sy,q,h,s,o,best,offset,gap,live,into,
          closestQuery,vertices,orientation,boxes;
    images := [seq(`if`(periodic[k],[-1,0,1],[0]),k=1..2)];
    boxes := [seq([seq(elementBounds(groups[g][1][k],groups[g][2][k]),
                        k=1..nops(groups[g][1]))],g=1..nops(groups))];
    for i to nops(queries) do
        h := supports[i];
        s := shifts[i];
        gap := infinity;
        live := 0;
        for g to nops(groups) do
            points,radii,owners := op(groups[g]);
            for b in sort(convert({op(owners)},list)) do
                best := infinity;
                for k to nops(points) do
                    if owners[k] <> b then next end if;
                    for sx in images[1] do for sy in images[2] do
                        q := queries[i] +~ [sx*extent[1],sy*extent[2]];
                        if not inBounds(q,h,boxes[g][k]) or not overlaps(q,h,points[k],radii[k]) then
                            next;
                        end if;
                        offset := contactOffset(q,points[k],radii[k]);
                        if is(dot2(offset,offset) < best) then
                            best := dot2(offset,offset);
                            o := offset;
                            closestQuery := q;
                        end if;
                    end do end do;
                end do;
                if best = infinity then next end if;
                live := live + 1;
                gap := min(gap,sqrt(best));
                if nops(points[1]) = 2 then
                    # The registered polygon probes are closed, ordered loops.
                    vertices := [];
                    for k to nops(points) do
                        if owners[k] = b then vertices := [op(vertices),points[k][1]] end if;
                    end do;
                    orientation := signum(add(cross2(vertices[k],vertices[1 + (k mod nops(vertices))]),
                                              k=1..nops(vertices)));
                    gap := min(gap,polygonContact(closestQuery,vertices,orientation)[1]);
                end if;
                if best = 0 then
                    s := [0,0];
                else
                    into := dot2(s,o);
                    if is(into > 0) then s := s -~ ((into/best) *~ o) end if;
                end if;
            end do;
        end do;
        if gap = infinity then gap := 0 end if;
        printf("SHIFT %d %.30e %.30e %.30e %d\n",i-1,evalf(s[1]),evalf(s[2]),evalf(gap),live);
    end do;
end proc:
