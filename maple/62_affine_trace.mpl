# Exact C - lambda I for tests/test_affine_trace.py.
#
# For a solid T and query x with support h, y = s - x and K_1 = -W_r/r,
#   C_jk = int_T y_j y_k K_1 dy,  lambda = int_T W dy.
# Since K_1 y_k = -d_k W and W vanishes on the support boundary,
#   C_jk - delta_jk lambda = -int_(dT within support) y_j W n_k ds.
# A triangle uses the two area moments from MomentReference:-Moment, not the
# boundary form the Warp evaluator uses. A directed edge (solid on its left)
# has only its boundary share -int_(ab) y_j W n_k ds (MomentReference:-EdgeTrace,
# exact line integrals on each knot shell). Periodic images and live overlaps
# follow 27_continuity_wall.mpl. The driver supplies binary-rational inputs;
# values print at 30 digits.
#
# A disc uses the same area moments as a triangle, independently of the arc
# form the Warp evaluator uses. A negative radius is the exterior of the
# circle; C - lambda I over the whole support vanishes since W = 0 on its
# boundary, so the exterior gives the opposite of the disc. A grazing lens
# cancels many digits in the disc's area moments, so discs use 120 digits. Read after 26_registered_geometry.mpl and
# 27_continuity_wall.mpl.
Digits := 40:

read FileTools:-JoinPath([FileTools:-ParentDirectory(__FILE__), "moment_reference.mpl"]):

exactAffineTrace := proc(q,h,points,radius,kernel)
    local j,k,e,lambda,geom,orientation,terms,seeds;
    e := [[1,0],[0,1]];
    if nops(points)=3 then
        geom := ["triangle",points]; orientation := 1;
    else
        geom := ["disc",points[1],abs(radius)]; orientation := signum(radius);
        Digits := 120;
    end if;
    lambda := MomentReference:-Moment(geom,q,h,kernel,"W",[0,0]);
    terms := [seq(seq(orientation*(MomentReference:-Moment(geom,q,h,kernel,"K1",e[j] +~ e[k])
                                  - `if`(j=k,lambda,0)),k=1..2),j=1..2)];
    if nops(points)=1 then
        # Collect repeated elliptic endpoints in the exact area expressions
        # before the final evaluation at the reference working precision.
        seeds := indets(terms,specfunc(anything,{EllipticE,EllipticF}));
        terms := map(term -> collect(term,seeds,distributed),terms);
    end if;
    return evalf(terms);
end proc:

affineTrace := proc(q,h,points,radius,kernel)
    local j,k,e;
    e := [[1,0],[0,1]];
    if nops(points)=2 then
        return [seq(seq(evalf(MomentReference:-EdgeTrace(op(points),q,h,kernel,e[j])[k]),k=1..2),j=1..2)];
    end if;
    return exactAffineTrace(q,h,points,radius,kernel);
end proc:

# C - lambda I (row-major) for every live (query, element) overlap.
checkAffineTrace := proc(kernel,queries,supports,elements,radii,periods,periodic)
    local i,k,j,sx,sy,q,h,images,B,box;
    images := [seq(`if`(periodic[j],[-1,0,1],[0]),j=1..2)];
    for k to nops(elements) do
        box := elementBounds(elements[k],radii[k]);
        for i to nops(queries) do
            h := supports[i];
            for sx in images[1] do for sy in images[2] do
                q := queries[i] +~ [sx*periods[1],sy*periods[2]];
                if inBounds(q,h,box) and overlaps(q,h,elements[k],radii[k]) then
                    B := affineTrace(q,h,elements[k],radii[k],kernel);
                    printf("term,%d,%d,%d,%d,%.30e,%.30e,%.30e,%.30e\n",i-1,k-1,sx,sy,op(B));
                end if;
            end do end do;
        end do;
    end do;
    printf("stage-complete\n");
end proc:
