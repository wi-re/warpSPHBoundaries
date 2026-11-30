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

read FileTools:-JoinPath([FileTools:-ParentDirectory(__FILE__), "moment_reference.mpl"]):

# Exact kernel pieces used in the tube-model derivation and its bound.
pieces := table():
for kernelName in kernelNames do
    knots := [0, op(profiles[kernelName][2])];
    for i from 2 to nops(knots) do
        pieces[kernelName,i-1] := expand(profiles[kernelName][3](q,(knots[i-1]+knots[i])/2));
    end do;
end do:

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

# Independent exact disc, evaluated only after assembling the elliptic result.
exactDiscGradient := proc(q,h,centre,radius,kernel)
    return evalf(MomentReference:-Gradient(["disc",centre,radius],q,h,kernel));
end proc:

kernelGradient := proc(q,h,points,radius,kernel)
    local a,b,c,orientation;
    if nops(points)=1 then return tubeGradient(q,h,points[1],radius,kernel) end if;
    if nops(points)=2 then return evalf(MomentReference:-EdgeGradient(op(points),q,h,kernel)) end if;
    a,b,c := op(points);
    orientation := signum(cross2(b -~ a,c -~ a));
    return evalf(orientation *~ (MomentReference:-EdgeGradient(a,b,q,h,kernel)
             +~ MomentReference:-EdgeGradient(b,c,q,h,kernel)
             +~ MomentReference:-EdgeGradient(c,a,q,h,kernel)));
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
