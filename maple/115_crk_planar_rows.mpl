# Freeze the real first-stage CRK fit. Differentiate the B7 shape polynomial,
# then take the constant and affine coefficients of the physical pressure pairs.
restart:
here := FileTools:-ParentDirectory(__FILE__):
read FileTools:-JoinPath([here,"crk_planar_pairs.mpl"]):

# Recompute the physical wall force using independent Maple edge and arc
# primitives. Classify the chart from geometry only. At a corner give the
# projections in the Cartesian basis without a single-normal interpretation.
wallForce := proc(a)
    local x,rel,h,rad,F,G,n,e,normalCount,gap,kind,approach,segment,wt,budget;
    x := a[2..3]; h := a[4]; F := [0,0];
    rel := x -~ [cx,cy]; rad := sqrt(dot2(rel,rel));
    normalCount := 0; n := [1,0]; gap := 0; kind := "interior"; budget := 0;
    if overlaps(x,h,[[cx,cy]],R) then
        n := evalf(rel /~ rad);
        gap := evalf(rad-R);
        kind := "disc"; normalCount := 1;
        G := kernelGradient(x,h,[[cx,cy]],R,"B7");
        approach := U*rel[1]/rad;
        wt := evalf(2*a[5]*(a[7]+mirrorJump(a[17],a[7],approach))/a[17]);
        F := (-wt) *~ G;
        budget := wt*gradientBudget(h,10);
    end if;
    for e in edges do
        if not overlaps(x,h,e,0) then next end if;
        normalCount := normalCount+1;
        segment := e[2] -~ e[1];
        n := [segment[2],-segment[1]] /~ sqrt(dot2(segment,segment));
        gap := dot2(n,x -~ e[1]); kind := "plane";
        G := kernelGradient(x,h,e,0,"B7");
        wt := 2*a[5]*a[7]/a[17];
        F := F -~ (wt *~ G);
        budget := budget+wt*gradientBudget(h,6);
    end do;
    if normalCount>1 then n := [1,0]; gap := 0; kind := "corner" end if;
    F,n,gap,kind,budget;
end proc:

# tests/test_continuity_wall.py::_gradient_tolerance for B7, with
# 16 wall layers and one extra padding cell per side. Also require
# half the significant bits on resolved wall reactions.
extent := (400+2*17)*dx:
gradientBudget := (h,steps) -> evalf(eps*profiles["B7"][1]/h*(6*steps*64+8*extent/h)):
printf("label,chart,neighbors,Bn_dx,Bt_dx,Mnn_V_minus1,Mnt_V,Mtn_V,Mtt_V_minus1,Mtt_rho_m_minus1,normal_trace_defect_V,disc_skew_V,disc_cone_excess_dx,gas_error,wall_error,total_error\n"):
for probe in probes do
    probeName,i := probe[1],probe[2];
    a := data[i]; V := a[6];
    B,M,F,nbr,scale := rowMoments(i);
    Fw,n,gap,kind,wallBudget := wallForce(a);
    t := [-n[2],n[1]];
    bn := dot2(B,n); bt := dot2(B,t);
    mnn := project(n,M,n); mnt := project(n,M,t);
    mtn := project(t,M,n); mtt := project(t,M,t);
    skew := 0; cone := 0;
    if kind="disc" then
        radius := R+gap;
        cosine := (radius^2+R^2-a[4]^2)/(2*radius*R);
        skew := (mnt-mtn-radius*bt)/V;
        cone := (abs(bt)*cosine-bn*sqrt(1-cosine^2))/dx;
    end if;
    observed := map(decode,probe[3..12]);
    visc := observed[9..10];
    eg := max(map(abs,F -~ observed[7..8])[],map(abs,F +~ visc -~ observed[1..2])[]);
    ew := max(map(abs,Fw -~ observed[3..4])[]);
    et := max(map(abs,F +~ Fw +~ visc -~ observed[5..6])[]);
    printf("%s,%s,%d",probeName,kind,nbr);
    for out in [bn/dx,bt/dx,mnn/V-1,mnt/V,mtn/V,mtt/V-1,mtt*a[17]/a[5]-1,
                (mnn-V+gap*bn)/V,skew,cone,eg,ew,et] do
        printf(",%.12g",evalf(out));
    end do;
    printf("\n");
    load := max(map(abs,Fw)[]);
    if eg>4*nbr*eps*scale or ew>wallBudget
       or (load>wallBudget and ew^2>eps*load^2)
       or et>4*nbr*eps*scale+ew+eps*(load+scale) then
        error "pressure-force mismatch at %1",probeName;
    end if;
end do:
printf("PASS registered planar gas and wall forces, inspect frozen polynomial defects separately\n"):
