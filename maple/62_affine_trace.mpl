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
# Discs: the Warp term is the approved tube-map model (discs/terms.py). With
# A = |x - c|/h, rho = R/h, a the unit vector from the centre to the query and
# b perpendicular to it, the arc point s = c + R e(phi) has normal e and
#   C - lambda I = -C rho [(rho J_d - (A - rho) I_c) a a^T + rho I_ss b b^T],
#   I_c = int k cos(phi), J_d = int k (cos(phi)^2 - cos(phi)), I_ss = int k sin(phi)^2.
# With w = sqrt(b) sin(phi/2), b = 4 A rho, z = w^2/b, cos(phi) = 1 - 2z and
# dphi = (2/sqrt(b)) (1 - z)^(-1/2) dw, so each is (2/sqrt(b)) int k f(z) dw.
# The weights f are expanded here from those definitions to order tubeOrder
# (27_continuity_wall.mpl). The exact disc C - lambda I comes from the area
# moments, independently of the arc form. Read after 26_registered_geometry.mpl
# and 27_continuity_wall.mpl.
Digits := 40:

read FileTools:-JoinPath([FileTools:-ParentDirectory(__FILE__), "moment_reference.mpl"]):

tubeSeries := f -> [seq(coeff(series(f, z, tubeOrder+3), z, n), n=0..tubeOrder+1)]:
tubeCos := tubeSeries((1-2*z)/sqrt(1-z)):
tubeDifference := tubeSeries(((1-2*z)^2-(1-2*z))/sqrt(1-z)):
tubeSine := tubeSeries((1-(1-2*z)^2)/sqrt(1-z)):

# The tube model of C - lambda I (row-major), and its truncation bound
# C rho (rho |d_6| + |A - rho| |c_6| + rho |s_6|) z^6/(1 - z) (2/sqrt(b)) int k dw.
tubeAffineTrace := proc(q,h,centre,radius,kernel)
    local delta,D,A,rho,gap,a,b,scale,I,n,axis,normal,Baa,Bbb,C,zmax,bound;
    delta := q -~ centre;
    D := sqrt(dot2(delta,delta));
    A := D/h; rho := radius/h; gap := A - rho; a := gap^2;
    if D = 0 or evalf(a) >= 1 then return [0,0,0,0], 0 end if;
    b := 4*A*rho; scale := 2/sqrt(b);
    I := w -> scale*add(w[n+1]*b^(-n)*tubeIntegral(a,kernel,n), n=0..tubeOrder);
    C := profiles[kernel][1];
    Baa := -C*rho*(rho*I(tubeDifference) - gap*I(tubeCos));
    Bbb := -C*rho^2*I(tubeSine);
    axis := delta /~ D; normal := [-axis[2],axis[1]];
    zmax := (1-a)/b;
    bound := C*rho*(rho*abs(tubeDifference[-1]) + abs(gap)*abs(tubeCos[-1]) + rho*abs(tubeSine[-1]))
             *zmax^(tubeOrder+1)/(1-zmax)*scale*tubeIntegral(a,kernel,0);
    return evalf([seq(seq(Baa*axis[j]*axis[k] + Bbb*normal[j]*normal[k],k=1..2),j=1..2)]), evalf(bound);
end proc:

exactAffineTrace := proc(q,h,points,radius,kernel)
    local j,k,e,lambda,geom;
    e := [[1,0],[0,1]];
    geom := `if`(nops(points)=3,["triangle",points],["disc",points[1],radius]);
    lambda := MomentReference:-Moment(geom,q,h,kernel,"W",[0,0]);
    return [seq(seq(evalf(MomentReference:-Moment(geom,q,h,kernel,"K1",e[j] +~ e[k])
                          - `if`(j=k,lambda,0)),k=1..2),j=1..2)];
end proc:

affineTrace := proc(q,h,points,radius,kernel)
    local j,k,e;
    e := [[1,0],[0,1]];
    if nops(points)=2 then
        return [seq(seq(evalf(MomentReference:-EdgeTrace(op(points),q,h,kernel,e[j])[k]),k=1..2),j=1..2)];
    end if;
    if nops(points)=1 then return tubeAffineTrace(q,h,points[1],radius,kernel)[1] end if;
    return exactAffineTrace(q,h,points,radius,kernel);
end proc:

# C - lambda I (row-major) for every live (query, element) overlap.
checkAffineTrace := proc(kernel,queries,supports,elements,radii,periods,periodic,withDiscs)
    local i,k,j,sx,sy,q,h,images,lower,upper,B,w;
    images := [seq(`if`(periodic[j],[-1,0,1],[0]),j=1..2)];
    for k to nops(elements) do
        if nops(elements[k]) = 1 and not withDiscs then next end if;
        lower := [seq(min(seq(w[j],w in elements[k]))-radii[k],j=1..2)];
        upper := [seq(max(seq(w[j],w in elements[k]))+radii[k],j=1..2)];
        for i to nops(queries) do
            h := supports[i];
            for sx in images[1] do for sy in images[2] do
                q := queries[i] +~ [sx*periods[1],sy*periods[2]];
                if andmap(j -> lower[j]-h <= q[j] and q[j] <= upper[j]+h,[1,2])
                   and overlaps(q,h,elements[k],radii[k]) then
                    B := affineTrace(q,h,elements[k],radii[k],kernel);
                    printf("term,%d,%d,%d,%d,%.30e,%.30e,%.30e,%.30e\n",i-1,k-1,sx,sy,op(B));
                end if;
            end do end do;
        end do;
    end do;
    printf("stage-complete\n");
end proc:

# Diagnostic: the disc tube model against the exact area moments, with the
# model's truncation bound, for every live disc overlap.
checkDiscTruncation := proc(kernel,queries,supports,elements,radii,periods,periodic)
    local i,k,j,sx,sy,q,h,images,model,bound,exact;
    images := [seq(`if`(periodic[j],[-1,0,1],[0]),j=1..2)];
    for k to nops(elements) do
        if nops(elements[k]) <> 1 then next end if;
        for i to nops(queries) do
            h := supports[i];
            for sx in images[1] do for sy in images[2] do
                q := queries[i] +~ [sx*periods[1],sy*periods[2]];
                if overlaps(q,h,elements[k],radii[k]) then
                    model, bound := tubeAffineTrace(q,h,elements[k][1],radii[k],kernel);
                    # A grazing lens cancels many digits in the exact area moments.
                    Digits := 120;
                    exact := exactAffineTrace(q,h,elements[k],radii[k],kernel);
                    Digits := 40;
                    printf("model,%d,%d,%.30e,%.30e,%.30e,%.30e,%.30e,%.30e,%.30e,%.30e,%.30e\n",
                           i-1,k-1,op(model),op(exact),bound);
                end if;
            end do end do;
        end do;
    end do;
    printf("stage-complete\n");
end proc:
