# Exact continuity wall terms for tests/test_continuity_wall.py.
#
# For a solid T and query x with support h, Core's 2D Wendland kernels are
#   W(r) = C/h^2 P(r/h),  q = r/h <= 1,
#   Wendland2: C = 7/Pi, P(q) = (1-q)^4 (1 + 4 q),
#   Wendland4: C = 9/Pi, P(q) = (1-q)^6 (1 + 6 q + 35/3 q^2).
# W vanishes on |x - y| = h, so by the divergence theorem
#   G = int_T grad_x W(x - y) dy = -sum_edges n_e int_(edge within support) W ds,
# with n_e the outward normal. Along an edge at distance d (units of h),
# Maple derives the antiderivative of P(sqrt(d^2 + s^2)) in s itself below.
# The wall continuity rate is
#   drho_i = -rho_i sum_b (u_b(x_i) - v_i) . G_b,  u_b = v_b + omega_b x (x_i - c_b),
# with the lever taken in the image in which the support overlaps the element.
# The driver supplies binary-rational inputs; values print at 30 digits.
# Read after 26_registered_geometry.mpl, which defines dot2, cross2 and overlaps.
Digits := 40:

profiles := table(["Wendland2" = [7/Pi, q -> (1-q)^4*(1+4*q)],
                    "Wendland4" = [9/Pi, q -> (1-q)^6*(1+6*q+35/3*q^2)]]):
# Antiderivatives along a line at distance d > 0, and on the line (d = 0).
# Integrate before unapply: `assuming` renames the variables it constrains.
antiderivatives := table(): onLines := table():
for kernelName in ["Wendland2", "Wendland4"] do
    P := profiles[kernelName][2];
    lineIntegral := int(expand(P(sqrt(d^2+s^2))), s) assuming d > 0;
    antiderivatives[kernelName] := unapply(lineIntegral, d, s);
    onLines[kernelName] := unapply(int(expand(P(s)), s), s);
end do:

segmentIntegral := proc(q,h,a,b,kernel)
    local L,t,offset,dd,start,chord,s0,s1,antiderivative,onLine;
    antiderivative := antiderivatives[kernel];
    onLine := onLines[kernel];
    L := sqrt(dot2(b -~ a,b -~ a));
    if L = 0 then return 0 end if;
    t := (b -~ a) /~ L;
    offset := (a -~ q) /~ h;
    dd := abs(cross2(t,offset));
    if evalf(dd) >= 1 then return 0 end if;
    chord := sqrt(1 - dd^2);
    start := dot2(offset,t);
    s0 := max(evalf(start),evalf(-chord));
    s1 := min(evalf(start + L/h),evalf(chord));
    if s1 <= s0 then return 0 end if;
    if dd = 0 then
        # On the line, r = |s|: integrate each sign of s separately.
        return `if`(s1 <= 0, onLine(-s0) - onLine(-s1),
                `if`(s0 >= 0, onLine(s1) - onLine(s0), onLine(-s0) + onLine(s1)));
    end if;
    return evalf(antiderivative(dd,s1) - antiderivative(dd,s0));
end proc:

kernelGradient := proc(q,h,points,kernel)
    local a,b,c,orientation,G,edge,p0,p1,n;
    a := points[1]; b := points[2]; c := points[3];
    orientation := signum(cross2(b -~ a,c -~ a));
    G := [0,0];
    for edge in [[a,b],[b,c],[c,a]] do
        p0 := edge[1]; p1 := edge[2];
        n := orientation *~ [p1[2]-p0[2], -(p1[1]-p0[1])] /~ sqrt(dot2(p1 -~ p0,p1 -~ p0));
        G := G -~ (segmentIntegral(q,h,p0,p1,kernel) *~ n);
    end do;
    return evalf((profiles[kernel][1]/h) *~ G);
end proc:

checkContinuity := proc(kernel,queries,supports,elements,owners,centres,periods,periodic,densities,velocities,bodyVelocities)
    local i,k,j,sx,sy,q,h,lever,images,lower,upper,G,w,rate,body;
    images := [seq(`if`(periodic[j],[-1,0,1],[0]),j=1..2)];
    rate := Array(1..nops(queries),fill=0);
    for k to nops(elements) do
        lower := [seq(min(seq(w[j],w in elements[k])),j=1..2)];
        upper := [seq(max(seq(w[j],w in elements[k])),j=1..2)];
        body := owners[k]+1;
        for i to nops(queries) do
            h := supports[i];
            for sx in images[1] do for sy in images[2] do
                q := queries[i] +~ [sx*periods[1],sy*periods[2]];
                if andmap(j -> lower[j]-h <= q[j] and q[j] <= upper[j]+h,[1,2])
                   and overlaps(q,h,elements[k],0) then
                    G := kernelGradient(q,h,elements[k],kernel);
                    lever := q -~ centres[body];
                    w := [bodyVelocities[body][1] - bodyVelocities[body][3]*lever[2],
                          bodyVelocities[body][2] + bodyVelocities[body][3]*lever[1]];
                    rate[i] := rate[i] - densities[i]*dot2(w -~ velocities[i],G);
                    printf("term,%d,%d,%d,%d,%.30e,%.30e\n",i-1,k-1,sx,sy,G[1],G[2]);
                end if;
            end do end do;
        end do;
    end do;
    for i to nops(queries) do
        printf("rate,%d,%.30e\n",i-1,evalf(rate[i]));
    end do;
    printf("stage-complete\n");
end proc:
