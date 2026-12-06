# Frozen pressure operators on the periodic tank's first RHS.
# TANK_BALANCE points to one output directory of --pressure-balance.
restart:
read FileTools:-JoinPath([FileTools:-ParentDirectory(__FILE__), "moment_reference.mpl"]):
Digits := 30:
directory := getenv("TANK_BALANCE"):
tank := JSON:-ParseFile(FileTools:-JoinPath([directory,"frozen-column.json"])):
control := JSON:-ParseFile(FileTools:-JoinPath([directory,"pressure-balance.json"])):
rows := tank["rows"]:
dx := convert(tank["dx"],rational):
floorY := convert(tank["floor"],rational):
h := convert(rows[1]["support"],rational):
width := tank["count_x"]*dx:
epsilon := `if`(tank["precision"]="float32",2^(-23),2^(-52)):
gap := i -> convert(rows[i]["y"],rational)-floorY:
# Registered polygon starts at x=-2. Subdivide its 2 dx faces into the
# dx-spaced segments/vertices of Mayrhofer, section 2. The integral over
# the full periodic plane is invariant to this subdivision.
phase := frac((convert(tank["first_x"],rational)+2)/dx):
if phase<>1/2 or h<>4*dx or width<=2*h then error "unexpected tank geometry" end if:
for i to nops(rows) do
    if gap(i)<>(i-1/2)*dx or rows[i]["support"]<>h then error "unexpected tank row" end if;
end do:

kernelSpec := profiles["Wendland2"]:
w := kernelSpec[1]/h^2*kernelSpec[3](r/h,1/2):
k1 := simplify(-diff(w,r)/r):
# Particle sums, not an integration rule for the solid. offX, offY
# measure neighbour minus query. Collapse only horizontally repeated rows.
rowSum := proc(offY,offX,gradient)
    option remember;
    local i,r2,total;
    total := 0;
    for i from -4 to 4 do
        r2 := ((i+offX)*dx)^2+offY^2;
        if r2<h^2 then
            if gradient then total := total + offY*eval(k1,r=sqrt(r2));
            else total := total + eval(w,r=sqrt(r2)) end if;
        end if;
    end do;
    return evalf(total);
end proc:

solid := ["polygon",[[[-2,-2],[2,-2],[2,0],[-2,0]]]]:
for i to 4 do
    query := [0,gap(i)/h];
    fluidFraction[i] := evalf(1-MomentReference:-Moment(solid,query,1,"Wendland2","W",[0,0]));
    inward[i] := evalf(-MomentReference:-EdgeGradient([2,0],[-2,0],query,1,"Wendland2")[2]/h);
end do:

# Mayrhofer (2013), Eqs. 64–74, 83. For a horizontal floor the
# tangential gravity projection vanishes. With a first-order Neumann
# polynomial, p_s is the weighted mean of p_b - rho_s*g_y*gap_b.
# Close rho_s with the registered tank's linear equation of state.
weight := j -> rows[j]["mass"]/rows[j]["density"]*rowSum(gap(j),phase,false):
sumWeight := add(weight(j),j=1..4):
meanP := add(weight(j)*rows[j]["pressure"],j=1..4)/sumWeight:
meanGap := add(weight(j)*gap(j),j=1..4)/sumWeight:
gy := rows[1]["gravity_y"]:
pFloor := (meanP-tank["rho0"]*gy*meanGap)/(1+gy*meanGap/tank["c0"]^2):
rhoFloor := tank["rho0"]+pFloor/tank["c0"]^2:
printf("Mayrhofer reconstructed floor pressure %.10g, integrated traction %.10g\n",pFloor,width*pFloor):

printf("field,gap_dx,gamma,control_fluid,chiron_segment,chiron_pressure_sum_net,chiron_acoustic_net,chiron_limiter_bound,mayrhofer_fluid,mayrhofer_vertex,mayrhofer_segment,mayrhofer_net,sampled_net,current_net\n"):
for field in ["equal_volume_unit_pressure","unit_pressure","hydrostatic"] do
    hydro := evalb(field="hydrostatic");
    equalVolume := evalb(field="equal_volume_unit_pressure");
    gravity := `if`(hydro,gy,0);
    ps := `if`(hydro,pFloor,1);
    rs := `if`(equalVolume,tank["rho0"],rhoFloor);
    # Ferrand (2013), sec. 3.1.2. On a flat wall the vertex has half
    # the initial mass of a fluid cell. The measured fluid masses stay fixed.
    vertexMass := tank["rho0"]*dx^2/2;
    chironLoad := 0; mayrhoferLoad := 0; sampledLoad := 0;
    for i to 4 do
        ri := `if`(equalVolume,tank["rho0"],rows[i]["density"]);
        pi := `if`(hydro,rows[i]["pressure"],1);
        fluidPressureSum := 0; mayrhoferFluid := 0; acoustic := 0; limiterBound := 0; fluidScale := 0;
        for j from max(1,i-3) to i+3 do
            rj := `if`(equalVolume,tank["rho0"],rows[j]["density"]);
            pj := `if`(hydro,rows[j]["pressure"],1);
            mj := `if`(equalVolume,tank["rho0"]*dx^2,rows[j]["mass"]);
            grad := rowSum((j-i)*dx,0,true);
            pairScale := mj*grad/(ri*rj);
            fluidPressureSum := fluidPressureSum - pairScale*(pi+pj);
            fluidScale := fluidScale + abs(pairScale*(pi+pj));
            mayrhoferFluid := mayrhoferFluid - mj*(pi/ri^2+pj/rj^2)*grad/fluidFraction[i];
            # First-order acoustic star in the registered linear EOS. At
            # rest c is constant, so Z=rho*c weights reduce to densities.
            # Eq. 18 prints a minus between the pressure products. Use
            # warpSPH's equal-state-preserving acoustic star (solvers.py).
            starP := (rj*pi+ri*pj)/(ri+rj);
            acoustic := acoustic - pairScale*2*starP/fluidFraction[i];
            # A minmod-reconstructed density lies between its two end
            # states. Linear EOS and the positive impedance weights put
            # p* in that same pressure interval at zero velocity, bounding
            # the departure of 2p* from the pressure sum in either direction.
            limiterBound := limiterBound + abs(pairScale*(pi-pj))/fluidFraction[i];
        end do;
        # Chiron (2019), Eqs. 35,37. At rest the characteristic addition
        # vanishes. Use the published pressure-sum operator on the unchanged
        # tank fluid. The subsequent MUSCL/Riemann solver is a different bulk.
        chironSegment := 2*pi*inward[i]/(ri*fluidFraction[i]);
        chironPressureSumNet := fluidPressureSum/fluidFraction[i]+chironSegment+gravity;
        acousticNet := acoustic+chironSegment+gravity;
        # Mayrhofer's k=1, Eqs. 11,14,37. Include both wall contributions.
        pressureWeight := pi/ri^2+ps/rs^2;
        mayrhoferVertex := -vertexMass*pressureWeight*rowSum(-gap(i),-phase,true)/fluidFraction[i];
        mayrhoferSegment := rs*pressureWeight*inward[i]/fluidFraction[i];
        mayrhoferNet := mayrhoferFluid+mayrhoferVertex+mayrhoferSegment+gravity;
        matches := select(rec -> evalb(rec["field"]=field and rec["gap_dx"]=gap(i)/dx),control);
        if nops(matches)<>1 then error "missing control row" end if;
        ref := matches[1];
        if abs(acousticNet-chironPressureSumNet)>limiterBound+10^(-Digits+4) then error "acoustic star outside pair bounds" end if;
        # Roundoff scales with the resolved contributions even when the
        # two sides cancel. Use the measured support length for wall units.
        if abs(fluidPressureSum-ref["fluid"]["y_mean"])>16*epsilon*fluidScale then error "fluid control mismatch",i end if;
        if not hydro and abs(chironSegment*fluidFraction[i]-ref["element_wall"]["y_mean"])>16*epsilon/(ri*h) then
            error "wall control mismatch",i;
        end if;
        rowMass := tank["count_x"]*rows[i]["mass"];
        chironLoad := chironLoad+rowMass*chironSegment;
        mayrhoferLoad := mayrhoferLoad+rowMass*(mayrhoferVertex+mayrhoferSegment);
        sampledLoad := sampledLoad+rowMass*ref["sampled_wall"]["y_mean"];
        printf("%s,%.1f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f\n",
               field,gap(i)/dx,fluidFraction[i],fluidPressureSum,chironSegment,chironPressureSumNet,acousticNet,limiterBound,mayrhoferFluid,mayrhoferVertex,mayrhoferSegment,mayrhoferNet,
               ref["sampled_net"]["y_mean"],ref["element_net"]["y_mean"]);
    end do;
    printf("%s wall-to-fluid force sums: Chiron %.10g, Mayrhofer %.10g, sampled %.10g\n",
           field,chironLoad,mayrhoferLoad,sampledLoad);
end do:
printf("PASS frozen tank pressure-component cross-checks\n"):
