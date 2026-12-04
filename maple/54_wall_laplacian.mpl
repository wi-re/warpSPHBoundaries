# Exact constant kernel Laplacian for tests/test_wall_laplacian.py.
#
# For a solid T and query x with support h,
#   L_0 = int_T Delta_x W(x - y) dy = I_0[W_rr] - I_0[K_1]   (2D, K_1 = -W_r/r),
# with Core's 2D kernels written exactly as warpSPHCore's kernel code writes
# them (kernel_profiles.mpl). MomentReference evaluates the two area moments
# separately from their radial primitives on each knot shell, not from the
# edge flux the Warp evaluator uses. A triangle uses its signed orientation.
# A directed edge (solid on its left) contributes its share of both area
# moments; their exterior tails cancel (MomentReference:-EdgeLaplacian).
# Periodic images and live overlaps follow 27_continuity_wall.mpl. The
# driver supplies binary-rational inputs; values print at 30 digits.
# Read after 26_registered_geometry.mpl, which defines overlaps.
Digits := 40:

read FileTools:-JoinPath([FileTools:-ParentDirectory(__FILE__), "moment_reference.mpl"]):

kernelLaplacian := proc(q,h,points,radius,kernel)
    if nops(points)=1 then
        return evalf(MomentReference:-Laplacian(["disc",points[1],radius],q,h,kernel));
    end if;
    if nops(points)=2 then
        return evalf(MomentReference:-EdgeLaplacian(op(points),q,h,kernel));
    end if;
    if nops(points)=3 then
        return evalf(MomentReference:-Laplacian(["triangle",points],q,h,kernel));
    end if;
    error "expected a disc, directed edge or triangle";
end proc:

# L_0 for every live (query, element) overlap.
checkLaplacian := proc(kernel,queries,supports,elements,radii,periods,periodic)
    local i,k,j,sx,sy,q,h,images,lower,upper,L,w,r;
    images := [seq(`if`(periodic[j],[-1,0,1],[0]),j=1..2)];
    for k to nops(elements) do
        r := radii[k];
        lower := [seq(min(seq(w[j],w in elements[k]))-r,j=1..2)];
        upper := [seq(max(seq(w[j],w in elements[k]))+r,j=1..2)];
        for i to nops(queries) do
            h := supports[i];
            for sx in images[1] do for sy in images[2] do
                q := queries[i] +~ [sx*periods[1],sy*periods[2]];
                if andmap(j -> lower[j]-h <= q[j] and q[j] <= upper[j]+h,[1,2])
                   and overlaps(q,h,elements[k],radii[k]) then
                    L := kernelLaplacian(q,h,elements[k],r,kernel);
                    printf("term,%d,%d,%d,%d,%.30e\n",i-1,k-1,sx,sy,L);
                end if;
            end do end do;
        end do;
    end do;
    printf("stage-complete\n");
end proc:
