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

# Exact kernel pieces between consecutive knots, used by
# 30_triangle_polygon_moments.mpl.
pieces := table():
for kernelName in kernelNames do
    knots := [0, op(profiles[kernelName][2])];
    for i from 2 to nops(knots) do
        pieces[kernelName,i-1] := expand(profiles[kernelName][3](q,(knots[i-1]+knots[i])/2));
    end do;
end do:

# Exact disc gradient from MomentReference's elliptic arc result. A negative
# radius is the exterior of the circle; the gradient integral over the whole
# support vanishes, so the exterior gives the opposite of the disc.
exactDiscGradient := proc(q,h,centre,radius,kernel)
    return evalf(signum(radius) *~ MomentReference:-Gradient(["disc",centre,abs(radius)],q,h,kernel));
end proc:

kernelGradient := proc(q,h,points,radius,kernel)
    local a,b,c,orientation;
    if nops(points)=1 then return exactDiscGradient(q,h,points[1],radius,kernel) end if;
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
