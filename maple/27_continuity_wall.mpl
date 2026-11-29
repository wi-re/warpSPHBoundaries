# Exact continuity wall terms for tests/test_continuity_wall.py.
#
# For a solid T and query x with support h, Core's 2D kernels are
#   W(r) = C/h^2 k(r/h),  q = r/h <= 1,
# with each profile k written below exactly as warpSPHCore's kernel code
# writes it: cpow(x, p) = clamp(x, 0, 1)^p, bpow(x, p) = min(x, 0)^p, and
# B7's own centre polynomial below its first knot. The profiles are
# continuous and vanish at q = 1, so by the divergence theorem
#   G = int_T grad_x W(x - y) dy = -sum_edges n_e int_(edge within support) W ds,
# with n_e the outward normal. A directed edge keeps the solid on its left
# and contributes its own term. Each edge is split where r crosses a knot;
# on each piece Maple derives the antiderivative of k(sqrt(d^2 + s^2)) in s.
# The wall continuity rate is
#   drho_i = -rho_i sum_b (u_b(x_i) - v_i) . G_b,  u_b = v_b + omega_b x (x_i - c_b),
# with the lever taken in the image in which the support overlaps the element.
# The driver supplies binary-rational inputs; values print at 30 digits.
# Read after 26_registered_geometry.mpl, which defines dot2, cross2 and overlaps.
Digits := 40:

# Core's clamped powers: cpow(x, p) = clamp(x, 0, 1)^p and
# bpow(x, p) = min(x, 0)^p, with the branch fixed by the value xm of x at
# the midpoint of a knot interval (x <= 1 for every profile term).
cpow := (x,xm,p) -> `if`(xm > 0, x^p, 0):
bpow := (x,xm,p) -> `if`(xm < 0, x^p, 0):
# [normalization C, knots in (0, 1], profile k(q) on the interval with midpoint m].
profiles := table([
    "Wendland2" = [7/Pi, [1], (q,m) -> cpow(1-q,1-m,4)*(1+4*q)],
    "Wendland4" = [9/Pi, [1], (q,m) -> cpow(1-q,1-m,6)*(1+6*q+35/3*q^2)],
    "Wendland6" = [78/(7*Pi), [1], (q,m) -> cpow(1-q,1-m,8)*(1+8*q+25*q^2+32*q^3)],
    "CubicSpline" = [80/(7*Pi), [1/2,1],
                     (q,m) -> cpow(1-q,1-m,3) - 4*cpow(1/2-q,1/2-m,3)],
    "QuarticSpline" = [46875/(2398*Pi), [1/5,3/5,1],
                       (q,m) -> cpow(1-q,1-m,4) - 5*cpow(3/5-q,3/5-m,4) + 10*cpow(1/5-q,1/5-m,4)],
    "QuinticSpline" = [15309/(478*Pi), [1/3,2/3,1],
                       (q,m) -> cpow(1-q,1-m,5) - 6*cpow(2/3-q,2/3-m,5) + 15*cpow(1/3-q,1/3-m,5)],
    "B7" = [5764801/(113149*Pi), [1/7,3/7,5/7,1],
            (q,m) -> `if`(m < 1/7, 3364/16807 - 660/343*q^2 + 60/7*q^4 - 20*q^6,
                          bpow(q-1,m-1,6) - 7*bpow(q-5/7,m-5/7,6) + 21*bpow(q-3/7,m-3/7,6)
                          - 35*bpow(q-1/7,m-1/7,6))]
]):
kernelNames := ["Wendland2","Wendland4","Wendland6","CubicSpline","QuarticSpline",
                "QuinticSpline","B7"]:

# Antiderivatives of each polynomial piece along a line at distance d > 0,
# and on the line (d = 0). Integrate before unapply: `assuming` renames the
# variables it constrains.
antiderivatives := table(): onLines := table(): pieces := table():
for kernelName in kernelNames do
    knots := [0, op(profiles[kernelName][2])];
    for i from 2 to nops(knots) do
        piece := expand(profiles[kernelName][3](q, (knots[i-1] + knots[i])/2));
        pieces[kernelName,i-1] := piece;
        lineIntegral := int(expand(subs(q = sqrt(d^2+s^2), piece)), s) assuming d > 0;
        antiderivatives[kernelName,i-1] := unapply(lineIntegral, d, s);
        onLines[kernelName,i-1] := unapply(int(subs(q = s, piece), s), s);
    end do;
end do:

segmentIntegral := proc(q,h,a,b,kernel)
    local L,t,offset,dd,start,s0,s1,cuts,knots,k,c,total,j,lo,hi,r,piece;
    L := sqrt(dot2(b -~ a,b -~ a));
    if L = 0 then return 0 end if;
    t := (b -~ a) /~ L;
    offset := (a -~ q) /~ h;
    dd := abs(cross2(t,offset));
    if evalf(dd) >= 1 then return 0 end if;
    start := dot2(offset,t);
    s0 := max(evalf(start),evalf(-sqrt(1 - dd^2)));
    s1 := min(evalf(start + L/h),evalf(sqrt(1 - dd^2)));
    if s1 <= s0 then return 0 end if;
    # Split where r crosses a knot, and at the foot point on the line.
    knots := profiles[kernel][2];
    cuts := {s0, s1, `if`(dd = 0, 0, NULL)};
    for k in knots do
        if evalf(k) > evalf(dd) then
            c := evalf(sqrt(k^2 - dd^2));
            cuts := cuts union {c, -c};
        end if;
    end do;
    cuts := sort([op(select(x -> x >= s0 and x <= s1, cuts))]);
    total := 0;
    for j from 2 to nops(cuts) do
        lo := cuts[j-1]; hi := cuts[j];
        if hi <= lo then next end if;
        r := evalf(sqrt(dd^2 + ((lo+hi)/2)^2));
        piece := 1;
        while piece < nops(knots) and r >= knots[piece] do piece := piece + 1 end do;
        if dd = 0 then
            # r = |s|, with the foot point among the cuts.
            if hi <= 0 then
                total := total + onLines[kernel,piece](-lo) - onLines[kernel,piece](-hi);
            else
                total := total + onLines[kernel,piece](hi) - onLines[kernel,piece](lo);
            end if;
        else
            total := total + antiderivatives[kernel,piece](dd,hi)
                           - antiderivatives[kernel,piece](dd,lo);
        end if;
    end do;
    return evalf(total);
end proc:

# Discs: the approved tube-map model. With w = sqrt(b) sin(phi/2),
# b = 4 A rho and a = (A - rho)^2 (lengths in supports), the boundary arc
# integral is the straight-edge integral at distance sqrt(a), r^2 = a + w^2,
# weighted by f(w^2/b), f(z) = (1 - 2z)(1 - z)^(-1/2). The model keeps
# f to order z^5:
#   g = -(C/h) sqrt(rho/A) sum_n f_n b^(-n) int k(sqrt(a + w^2)) w^(2n) dw.
tubeOrder := 5:
tubeWeights := [seq(coeff(series((1-2*z)/sqrt(1-z), z, tubeOrder+2), z, n), n=0..tubeOrder)]:

weightedAntiderivative := proc(kernel,piece,n) option remember;
    local lineIntegral;
    lineIntegral := int(expand(subs(q = sqrt(d^2+s^2), pieces[kernel,piece])*s^(2*n)), s)
                    assuming d > 0;
    return unapply(lineIntegral, d, s);
end proc:

weightedOnLine := proc(kernel,piece,n) option remember;
    return unapply(int(expand(subs(q = s, pieces[kernel,piece])*s^(2*n)), s), s);
end proc:

# 2 int_0^sqrt(1-a) k(sqrt(a + w^2)) w^(2n) dw, split where r crosses a knot.
tubeIntegral := proc(a,kernel,n)
    local knots,cuts,k,j,lo,hi,r,piece,total,dd,F;
    knots := profiles[kernel][2];
    dd := sqrt(a);
    cuts := sort([0, op(map(k -> evalf(sqrt(k^2 - a)), select(k -> evalf(k^2 - a) > 0, knots)))]);
    total := 0;
    for j from 2 to nops(cuts) do
        lo := cuts[j-1]; hi := cuts[j];
        if hi <= lo then next end if;
        r := evalf(sqrt(a + ((lo+hi)/2)^2));
        piece := 1;
        while piece < nops(knots) and r >= knots[piece] do piece := piece + 1 end do;
        if evalf(a) = 0 then
            F := weightedOnLine(kernel,piece,n);
            total := total + F(hi) - F(lo);
        else
            F := weightedAntiderivative(kernel,piece,n);
            total := total + F(dd,hi) - F(dd,lo);
        end if;
    end do;
    return evalf(2*total);
end proc:

tubeGradient := proc(q,h,centre,radius,kernel)
    local delta,D,A,rho,a,b,total,n;
    delta := q -~ centre;
    D := sqrt(dot2(delta,delta));
    if D = 0 then return [0,0] end if;
    A := D/h; rho := radius/h;
    a := (A - rho)^2;
    if evalf(a) >= 1 then return [0,0] end if;
    b := 4*A*rho;
    total := add(tubeWeights[n+1]*b^(-n)*tubeIntegral(a,kernel,n), n=0..tubeOrder);
    return evalf((-profiles[kernel][1]/h*sqrt(rho/A)*total/D) *~ delta);
end proc:

# Diagnostic only: the exact arc integral, by Maple's numerical integration,
# to measure the model's truncation. It is not an acceptance reference.
exactDiscGradient := proc(q,h,centre,radius,kernel)
    local delta,D,A,rho,cs,top,g,integrand;
    delta := q -~ centre;
    D := sqrt(dot2(delta,delta));
    A := evalf(D/h); rho := evalf(radius/h);
    cs := (A^2 + rho^2 - 1)/(2*A*rho);
    if cs >= 1 then return [0,0] end if;
    top := `if`(cs <= -1, evalf(Pi), arccos(cs));
    # Operator form: the profile's branches need a numeric radius.
    integrand := proc(t) local r;
        r := sqrt(A^2 + rho^2 - 2*A*rho*cos(t));
        return profiles[kernel][3](r, r)*cos(t);
    end proc;
    g := -2*profiles[kernel][1]/h*rho*evalf(Int(integrand, 0..top, digits = 25));
    return evalf((g/D) *~ delta);
end proc:

kernelGradient := proc(q,h,points,radius,kernel)
    local a,b,c,orientation,G,edge,edges,p0,p1,n;
    if nops(points) = 1 then
        return tubeGradient(q,h,points[1],radius,kernel);
    end if;
    if nops(points) = 2 then
        # A directed edge with the solid on its left.
        edges := [points]; orientation := 1;
    else
        a := points[1]; b := points[2]; c := points[3];
        edges := [[a,b],[b,c],[c,a]]; orientation := signum(cross2(b -~ a,c -~ a));
    end if;
    G := [0,0];
    for edge in edges do
        p0 := edge[1]; p1 := edge[2];
        # Outward normal: the right normal of a solid on the left.
        n := orientation *~ [p1[2]-p0[2], -(p1[1]-p0[1])] /~ sqrt(dot2(p1 -~ p0,p1 -~ p0));
        G := G -~ (segmentIntegral(q,h,p0,p1,kernel) *~ n);
    end do;
    return evalf((profiles[kernel][1]/h) *~ G);
end proc:

checkContinuity := proc(kernel,queries,supports,elements,radii,owners,centres,periods,periodic,densities,velocities,bodyVelocities)
    local i,k,j,sx,sy,q,h,lever,images,lower,upper,G,w,rate,body;
    images := [seq(`if`(periodic[j],[-1,0,1],[0]),j=1..2)];
    rate := Array(1..nops(queries),fill=0);
    for k to nops(elements) do
        lower := [seq(min(seq(w[j],w in elements[k]))-radii[k],j=1..2)];
        upper := [seq(max(seq(w[j],w in elements[k]))+radii[k],j=1..2)];
        body := owners[k]+1;
        for i to nops(queries) do
            h := supports[i];
            for sx in images[1] do for sy in images[2] do
                q := queries[i] +~ [sx*periods[1],sy*periods[2]];
                if andmap(j -> lower[j]-h <= q[j] and q[j] <= upper[j]+h,[1,2])
                   and overlaps(q,h,elements[k],radii[k]) then
                    G := kernelGradient(q,h,elements[k],radii[k],kernel);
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

# Kernel-gradient terms alone, for every live (query, element) overlap.
checkGradients := proc(kernel,queries,supports,elements,radii,periods,periodic)
    local i,k,j,sx,sy,q,h,images,lower,upper,G,w;
    images := [seq(`if`(periodic[j],[-1,0,1],[0]),j=1..2)];
    for k to nops(elements) do
        lower := [seq(min(seq(w[j],w in elements[k]))-radii[k],j=1..2)];
        upper := [seq(max(seq(w[j],w in elements[k]))+radii[k],j=1..2)];
        for i to nops(queries) do
            h := supports[i];
            for sx in images[1] do for sy in images[2] do
                q := queries[i] +~ [sx*periods[1],sy*periods[2]];
                if andmap(j -> lower[j]-h <= q[j] and q[j] <= upper[j]+h,[1,2])
                   and overlaps(q,h,elements[k],radii[k]) then
                    G := kernelGradient(q,h,elements[k],radii[k],kernel);
                    printf("term,%d,%d,%d,%d,%.30e,%.30e\n",i-1,k-1,sx,sy,G[1],G[2]);
                end if;
            end do end do;
        end do;
    end do;
    printf("stage-complete\n");
end proc:

# Diagnostic: tube model against the exact arc for every live disc overlap.
checkTubeModel := proc(kernel,queries,supports,elements,radii,periods,periodic)
    local i,k,j,sx,sy,q,h,images,G,E;
    images := [seq(`if`(periodic[j],[-1,0,1],[0]),j=1..2)];
    for k to nops(elements) do
        if nops(elements[k]) <> 1 then next end if;
        for i to nops(queries) do
            h := supports[i];
            for sx in images[1] do for sy in images[2] do
                q := queries[i] +~ [sx*periods[1],sy*periods[2]];
                if overlaps(q,h,elements[k],radii[k]) then
                    G := tubeGradient(q,h,elements[k][1],radii[k],kernel);
                    E := exactDiscGradient(q,h,elements[k][1],radii[k],kernel);
                    printf("model,%d,%d,%.20e,%.20e,%.20e,%.20e\n",i-1,k-1,G[1],G[2],E[1],E[2]);
                end if;
            end do end do;
        end do;
    end do;
    printf("stage-complete\n");
end proc:
