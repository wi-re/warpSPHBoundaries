# Exact element-wall pressure terms for tests/test_pressure_wall.py.
#
# Contact point. For a query x and body b, x^c is the closest point of the
# body's solid, over its elements and the domain's periodic images:
#   segment ab:  a + t (b - a),  t = clamp((x - a).(b - a) / |b - a|^2, 0, 1);
#   triangle:    x inside the filled triangle, else its nearest edge point;
#   circle:      x in the occupied region, else c + |R| (x - c)/|x - c|.
#                For a cavity, the occupied region is its exterior, and the
#                positive x-axis fixes the nonunique contact at its centre.
# The offset x^c - x does not depend on the image.
#
# Pressure. With P_i, grad P_i the step's pressure and renormalized gradient,
# the contact pressure of body b is P^c = P_i + grad P_i . (x^c - x_i), and the
# pair pressure p takes the step's form with P_j -> P^c:
#   conservative P^c - P_i, nonConservative P^c + P_i,
#   Antuono P^c + P_i if P_i >= 0 or i is on the surface, else P^c - P_i,
#   i P_i, j P^c, symmetric (P^c/rho_0^2 + P_i/rho_i^2) rho_i rho_0 (Monaghan's
#   form after the common -(1/rho_i)) with the rest density rho_0 as the wall
#   density.
# Element E of body b adds a_iE = -(1/rho_i) p G_iE to the fluid row and takes
# F_iE = (m_i/rho_i) p G_iE with torque (x_i - c_b) x F_iE, the lever in the
# image where the support overlaps the element. G is kernelGradient of
# 27_continuity_wall.mpl.
#
# A renormalized force applies the query's matrix L_i: a_iE = -(1/rho_i) p L_i G
# and F_iE = (m_i/rho_i) p L_i G. The distributed reaction (m_i/rho_i) p L_i K_1 y
# is not central; its torque about the body centre adds
#   (m_i/rho_i) p sum_ab M_ab (e_a x L_i e_b),
# with M = C, the area moments I_{e_a+e_b}[K_1], for a triangle; the directed
# edge's share of C - lambda I for an edge; and C - lambda I from the area
# moments for a disc (62_affine_trace.mpl). Read after 26_registered_geometry.mpl,
# 27_continuity_wall.mpl and 62_affine_trace.mpl. Inputs are binary-rational;
# values print at 30 digits.

segmentOffset := proc(q,a,b)
    local d,t;
    d := b -~ a;
    t := max(0,min(1,dot2(q -~ a,d)/dot2(d,d)));
    return (a +~ (t *~ d)) -~ q;
end proc:

insideTriangle := proc(q,a,b,c)
    local edges,area;
    area := cross2(b -~ a,c -~ a);
    if area = 0 then return false end if;
    edges := [cross2(b -~ a,q -~ a), cross2(c -~ b,q -~ b), cross2(a -~ c,q -~ c)];
    return evalb(min(op(edges)) >= 0 or max(op(edges)) <= 0);
end proc:

contactOffset := proc(q,points,radius)
    local v,d2,D,R,offsets,best,o;
    if nops(points) = 1 then
        v := points[1] -~ q;
        d2 := dot2(v,v);
        R := abs(radius);
        if (radius >= 0 and d2 <= R^2) or (radius < 0 and d2 >= R^2) then return [0,0] end if;
        if d2 = 0 then return [R,0] end if;
        D := sqrt(d2);
        return ((D - R)/D) *~ v;
    end if;
    if nops(points) = 2 then return segmentOffset(q,op(points)) end if;
    if insideTriangle(q,op(points)) then return [0,0] end if;
    offsets := [segmentOffset(q,points[1],points[2]), segmentOffset(q,points[2],points[3]),
                segmentOffset(q,points[3],points[1])];
    best := offsets[1];
    for o in offsets[2..] do
        if evalf(dot2(o,o)) < evalf(dot2(best,best)) then best := o end if;
    end do;
    return best;
end proc:

pairPressure := proc(form,P,Pc,s,rho,rho0)
    if form = "symmetric" then return (Pc/rho0^2 + P/rho^2)*rho*rho0 end if;
    if form = "conservative" then return Pc - P end if;
    if form = "nonConservative" then return Pc + P end if;
    if form = "Antuono" then
        if evalf(P) >= 0 or s = 1 then return Pc + P end if;
        return Pc - P;
    end if;
    if form = "i" then return P end if;
    if form = "j" then return Pc end if;
    error "no element form of the %1 pressure force", form;
end proc:

# M of the torque correction (row-major): full C for a triangle, C - lambda I otherwise.
torqueMoment := proc(q,h,points,radius,kernel)
    local j,k,e;
    e := [[1,0],[0,1]];
    if nops(points)=3 then
        return [seq(seq(evalf(MomentReference:-Moment(["triangle",points],q,h,kernel,"K1",e[j] +~ e[k])),
                        k=1..2),j=1..2)];
    end if;
    return affineTrace(q,h,points,radius,kernel);
end proc:

# Prints, per stage:
#   contact,i,b,ox,oy       for each body whose solid overlaps query i's support;
#   term,i,k,sx,sy,Gx,Gy    for each live (query, element, image);
#   accel,i,ax,ay           the element-wall acceleration of each query;
# and with full = true, summed over the given queries:
#   element,k,Fx,Fy,tau,nc  each element's reaction, its torque about its body centre
#                           and that torque's non-central part (renormalized force);
#   fluid,b,Fx,Fy,tau       the force sum_i m_i a_ib the fluid takes from body b and
#                           its torque about the body centre.
checkPressure := proc(kernel,form,queries,supports,elements,radii,owners,centres,periods,periodic,
                      densities,masses,pressures,gradients,surface,matrices,rho0,full)
    local i,k,j,b,sx,sy,q,h,images,G,p,F,lever,tau,accel,loads,fluid,contact,best,o,d2,found,shift,L,M,boxes;
    images := [seq(`if`(periodic[j],[-1,0,1],[0]),j=1..2)];
    boxes := [seq(elementBounds(elements[k],radii[k]),k=1..nops(elements))];
    loads := Array(1..nops(elements),1..4,fill=0);
    fluid := Array(1..nops(centres),1..3,fill=0);
    for i to nops(queries) do
        h := supports[i];
        contact := table();
        for b to nops(centres) do
            found := false; best := infinity;
            for k to nops(elements) do
                if owners[k] <> b-1 then next end if;
                for sx in images[1] do for sy in images[2] do
                    q := queries[i] +~ [sx*periods[1],sy*periods[2]];
                    if inBounds(q,h,boxes[k]) and overlaps(q,h,elements[k],radii[k]) then
                        found := true;
                    end if;
                    o := contactOffset(q,elements[k],radii[k]);
                    d2 := evalf(dot2(o,o));
                    if d2 < best then best := d2; contact[b] := o end if;
                end do end do;
            end do;
            if found then
                printf("contact,%d,%d,%.30e,%.30e\n",i-1,b-1,evalf(contact[b][1]),evalf(contact[b][2]));
            end if;
        end do;
        accel := [0,0];
        for k to nops(elements) do
            b := owners[k]+1;
            for sx in images[1] do for sy in images[2] do
                shift := [sx*periods[1],sy*periods[2]];
                q := queries[i] +~ shift;
                if inBounds(q,h,boxes[k]) and overlaps(q,h,elements[k],radii[k]) then
                    G := kernelGradient(q,h,elements[k],radii[k],kernel);
                    printf("term,%d,%d,%d,%d,%.30e,%.30e\n",i-1,k-1,sx,sy,G[1],G[2]);
                    if nops(matrices) > 0 then
                        L := matrices[i];
                        G := [L[1][1]*G[1]+L[1][2]*G[2], L[2][1]*G[1]+L[2][2]*G[2]];
                    end if;
                    p := pairPressure(form,pressures[i],
                                      pressures[i] + dot2(gradients[i],contact[b]),surface[i],
                                      densities[i],rho0);
                    accel := accel -~ (p/densities[i]) *~ G;
                    if full then
                        F := evalf((masses[i]*p/densities[i]) *~ G);
                        lever := q -~ centres[b];
                        tau := evalf(cross2(lever,F));
                        if nops(matrices) > 0 then
                            M := torqueMoment(q,h,elements[k],radii[k],kernel);
                            # sum_ab M_ab (e_a x L e_b) = sum_b M_1b L_2b - M_2b L_1b.
                            M := evalf(masses[i]*p/densities[i]
                                 *(M[1]*L[2][1] + M[2]*L[2][2] - M[3]*L[1][1] - M[4]*L[1][2]));
                            tau := tau + M;
                            loads[k,4] := loads[k,4] + M;
                        end if;
                        loads[k,1] := loads[k,1] + F[1];
                        loads[k,2] := loads[k,2] + F[2];
                        loads[k,3] := loads[k,3] + tau;
                        fluid[b,1] := fluid[b,1] - F[1];
                        fluid[b,2] := fluid[b,2] - F[2];
                        fluid[b,3] := fluid[b,3] - tau;
                    end if;
                end if;
            end do end do;
        end do;
        printf("accel,%d,%.30e,%.30e\n",i-1,evalf(accel[1]),evalf(accel[2]));
    end do;
    if full then
        for k to nops(elements) do
            printf("element,%d,%.30e,%.30e,%.30e,%.30e\n",k-1,loads[k,1],loads[k,2],loads[k,3],loads[k,4]);
        end do;
        for b to nops(centres) do
            printf("fluid,%d,%.30e,%.30e,%.30e\n",b-1,fluid[b,1],fluid[b,2],fluid[b,3]);
        end do;
    end if;
    printf("stage-complete\n");
end proc:
