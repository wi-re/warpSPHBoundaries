# Frozen floor of warpSPH's registered dambreak setup as captured by the
# archived periodic hydrostatic tank driver. Run from curvatureBoundaries.
# TANK_BALANCE points to a directory with frozen-column.json.
restart:
read FileTools:-JoinPath([FileTools:-ParentDirectory(__FILE__), "moment_reference.mpl"]):
Digits := 36:

# JSON numbers preserve round-trip decimal strings. Recover the binary stage
# values exactly so the lattice sum uses the same masses and densities.
binary := proc(value, bits)
    local magnitude, scale, fraction, lower, delta;
    magnitude := abs(convert(value,rational,exact));
    if magnitude=0 then return 0 end if;
    scale := 1;
    while magnitude < scale do scale := scale/2 end do;
    while magnitude >= 2*scale do scale := scale*2 end do;
    scale := scale/2^(bits-1);
    fraction := magnitude/scale;
    lower := floor(fraction);
    delta := fraction-lower;
    if delta>1/2 or (delta=1/2 and type(lower,odd)) then lower := lower+1 end if;
    return signum(value)*scale*lower;
end proc:

tank := JSON:-ParseFile(FileTools:-JoinPath([getenv("TANK_BALANCE"),"frozen-column.json"])):
bits := ifelse(tank["precision"]="float64",53,24):
stages := tank["rows"]:
rows := nops(stages):
dx := binary(tank["dx"],bits): bed := binary(tank["floor"],bits):
h := binary(stages[1]["support"],bits):
width := tank["count_x"]*dx:
rho0 := binary(tank["rho0"],bits):
rho := [seq(binary(stages[j]["density"],bits),j=1..rows)]:
mass := [seq(binary(stages[j]["mass"],bits),j=1..rows)]:
stagePressure := [seq(binary(stages[j]["pressure"],bits),j=1..rows)]:
stageGravity := binary(stages[1]["gravity_y"],bits):
if dx<>1/64 or h<>4*dx or bed<>-127/128 or width<>4 or rows<>64 then
    error "unexpected captured periodic tank dimensions";
end if:
z := [seq((j-1/2)*dx,j=1..rows)]:
for j to rows do
    if binary(stages[j]["y"],bits)<>bed+z[j] or binary(stages[j]["support"],bits)<>h
        or binary(stages[j]["gravity_y"],bits)<>stageGravity or mass[j]<>rho0*dx^2 then
        error "capture is not the expected midpoint lattice with fixed mass, support and gravity";
    end if;
end do:
pressureSlope := rho0*stageGravity:
# Pressure starts at zero at the top particle centre (world y = 0).
floorPressure := bed*pressureSlope:
affinePressure := [seq(floorPressure+pressureSlope*z[j],j=1..rows)]:
c0 := binary(tank["c0"],53):
if max(seq(abs(stagePressure[j]-affinePressure[j]),j=1..rows)) > c0^2*2^(1-bits) then
    error "expected the tank's linear initial pressure";
end if:
band := floor(h/dx+1/2):
if stageGravity>=0 or min(op(stagePressure[1..2*band]))<=0 then
    error "unexpected gravity sign or pressure branch in the floor stencil";
end if:
printf("exact binary stage row checksums (density, pressure, mass, gravity): %a, %a, %a, %a\n",
    add(j*rho[j],j=1..rows),add(j*stagePressure[j],j=1..rows),
    add(j*mass[j],j=1..rows),stageGravity):
solid := ["polygon",[[[-1,-1],[1,-1],[1,0],[-1,0]]]]:
fluid := ["polygon",[[[-1,0],[1,0],[1,1],[-1,1]]]]:
wallG := Vector(band+1):
occupancy := Vector(band+1):
for i to band do
    wallG[i] := MomentReference:-Gradient(solid,[0,z[i]],h,"Wendland2")[2];
    occupancy[i] := MomentReference:-Moment(solid,[0,z[i]],h,"Wendland2","W",[0,0]);
    wallC := MomentReference:-Gradient(solid,[0,z[i]],h,"Wendland2",[0,1])[2];
    if abs(evalf(wallC+z[i]*wallG[i]-occupancy[i]))>10^(-26) then
        error "affine continuation did not reduce to occupancy";
    end if;
    fluidG := MomentReference:-Gradient(fluid,[0,z[i]],h,"Wendland2")[2];
    if abs(evalf(fluidG+wallG[i]))>10^(-26) then error "half-plane gradient balance failed" end if;
end do:

for weights in ["equal-volume","stage-volume"] do
    if weights="equal-volume" then
        vol := [seq(dx^2,j=1..rows)];
        density := [seq(rho0,j=1..rows)];
    else
        vol := [seq(mass[j]/rho[j],j=1..rows)];
        density := rho;
    end if;
    A := Matrix(band+1,rows):
    for i to band+1 do for j from max(1,i-band+1) to min(rows,i+band-1) do
        v := (j-i)*dx;
        for k from -band+1 to band-1 do
            q2 := ((k*dx)^2+v^2)/h^2;
            if q2<1 then
                A[i,j] := A[i,j]+(140/Pi)*vol[j]*v/h^4*(1-sqrt(q2))^3;
            end if;
        end do;
    end do end do:
    fluidGSum := Vector(band+1):
    C := Vector(band+1):
    for i to band+1 do
        fluidGSum[i] := add(A[i,j],j=1..rows);
        C[i] := add(A[i,j]*(z[j]-z[i]),j=1..rows);
    end do:
    # Per unit horizontal width, fluid force = (volume / dx) times kernel stress.
    volumePerWidth := Vector(band+1,i->vol[i]/dx):
    massPerWidth := Vector(band+1,i->volumePerWidth[i]*density[i]):
    demand := Vector(band+1,i->2*volumePerWidth[i]*fluidGSum[i]):
    raw := Vector(band+1,i->-2*volumePerWidth[i]*wallG[i]):
    requiredTotal := add(demand[i],i=1..band):
    rawTotal := add(raw[i],i=1..band):
    # Independent cross-cut expression of the required load, with all internal
    # edges cancelled exactly by antisymmetry of the fixed positive pair law.
    cut := 2*add(add(volumePerWidth[i]*A[i,j],j=band+1..rows),i=1..band);
    if simplify(cut-requiredTotal)<>0 then error "paired internal forces failed to cancel" end if;
    if weights="equal-volume" and simplify(fluidGSum[band])<>0 then error "unresolved fourth-row lattice symmetry" end if;
    if weights="equal-volume" and simplify(fluidGSum[band+1])<>0 then error "unresolved fifth-row lattice symmetry" end if;
    normalized := raw/rawTotal:
    demandShaped := Vector(band+1,i->ifelse(i<=band,demand[i]/requiredTotal,0)):
    minSumAbs := abs(1-requiredTotal):
    minMaxAccel := minSumAbs/add(massPerWidth[i],i=1..band):
    if abs(evalf(add(abs(demandShaped[i]-demand[i]),i=1..band)-minSumAbs)) > 10^(-26) then
        error "demand-proportional weights did not attain the force bound";
    end if;
    printf("\n%s, dx = %.12g m, support = %.12g m, width = %.12g m\n",weights,dx,h,width);
    printf("unit pressure totals per width: required %.15g, raw %.15g, physical 1, raw residual %.15g, physical residual %.15g\n",
        evalf(requiredTotal),evalf(rawTotal),evalf(rawTotal-requiredTotal),evalf(1-requiredTotal));
    if min(seq(evalf(demand[i]+massPerWidth[i]*(1-requiredTotal)
              /add(massPerWidth[j],j=1..band)),i=1..band)) < 0 then
        error "constant-acceleration distribution would need signed force";
    end if;
    printf("minimum summed absolute force per width %.15g, sharp minimum of maximum absolute row acceleration %.15g\n",
        evalf(minSumAbs),evalf(minMaxAccel));
    printf("row,z_m,D_inv_m,G_inv_m,lambda,demand,raw,normalized,demand_proportional,raw_a_m_s2,normalized_a_m_s2,demand_proportional_a_m_s2\n");
    for i to band+1 do
        printf("%d",i);
        for entry in [z[i],fluidGSum[i],wallG[i],occupancy[i],demand[i],raw[i],normalized[i],demandShaped[i],
                (raw[i]-demand[i])/massPerWidth[i],(normalized[i]-demand[i])/massPerWidth[i],
                (demandShaped[i]-demand[i])/massPerWidth[i]] do
            printf(",%.15g",evalf(entry));
        end do;
        printf("\n");
    end do;
    fluidSlope := Vector(band+1,i->2*z[i]*fluidGSum[i]+C[i]):
    contactSlope := Vector(band+1,i->fluidSlope[i]+z[i]*wallG[i]):
    integratedSlope := contactSlope+occupancy:
    # Formal derivative around the positive-pressure branch with p_c fixed.
    # Any force distribution of a fixed wall pressure has zero total slope.
    demandSlope := add(volumePerWidth[i]*(fluidSlope[i]-1),i=1..band):
    contactWallSlope := -add(volumePerWidth[i]*z[i]*wallG[i],i=1..band):
    affineWallSlope := contactWallSlope-add(volumePerWidth[i]*occupancy[i],i=1..band):
    printf("slope coefficient totals per width [m]: required %.15g, contact %.15g, integrated %.15g, physical 0\n",
        evalf(demandSlope),evalf(contactWallSlope),evalf(affineWallSlope));
    printf("hydrostatic p_c %.15g Pa, slope %.15g Pa/m: full width floor force [N/m span] physical %.15g, contact %.15g, integrated %.15g, required for four rows %.15g\n",
        evalf(floorPressure),evalf(pressureSlope),evalf(width*floorPressure),
        evalf(width*(floorPressure*rawTotal+pressureSlope*contactWallSlope)),
        evalf(width*(floorPressure*rawTotal+pressureSlope*affineWallSlope)),
        evalf(width*(floorPressure*requiredTotal+pressureSlope*demandSlope)));
    integratedForce := Vector(band+1,i->-volumePerWidth[i]*(2*floorPressure*wallG[i]
                           +pressureSlope*(z[i]*wallG[i]+occupancy[i]))):
    loadDifference := floorPressure-add(integratedForce[i],i=1..band):
    neededRestForce := width*(floorPressure*requiredTotal+pressureSlope*demandSlope
                          +add(volumePerWidth[i]*pressureSlope-massPerWidth[i]*stageGravity,i=1..band)):
    stripMass := width*add(massPerWidth[i],i=1..band):
    printf("full width force required for zero acceleration in four rows [N/m span] %.15g\n",evalf(neededRestForce));
    printf("physical fixed-load acceleration bound at initialized affine pressure [m/s^2] %.15g\n",
        evalf(abs(width*floorPressure-neededRestForce)/stripMass));
    printf("row,raw_offset_defect_inv_m,contact_slope,integrated_slope,physical_trace_slope,ideal_net_m_s2,contact_net_m_s2,integrated_net_m_s2,normalized_traction_net_m_s2,projected_integrated_net_m_s2\n");
    for i to band+1 do
        printf("%d",i);
        for entry in [2*(fluidGSum[i]+wallG[i]),contactSlope[i],integratedSlope[i],fluidSlope[i],
                stageGravity-pressureSlope/density[i],
                stageGravity-(2*floorPressure*(fluidGSum[i]+wallG[i])+pressureSlope*contactSlope[i])/density[i],
                stageGravity-(2*floorPressure*(fluidGSum[i]+wallG[i])+pressureSlope*integratedSlope[i])/density[i],
                stageGravity-(2*floorPressure*fluidGSum[i]+pressureSlope*fluidSlope[i])/density[i]
                    +floorPressure*normalized[i]/massPerWidth[i],
                stageGravity-(2*floorPressure*(fluidGSum[i]+wallG[i])+pressureSlope*integratedSlope[i])/density[i]
                    +loadDifference*normalized[i]/massPerWidth[i]] do
            printf(",%.15g",evalf(entry));
        end do;
        printf("\n");
    end do;
    # Project the known *unit pressure* response once. Compare three
    # zero-sum slope responses without using the actual force residual.
    stripM := add(massPerWidth[i],i=1..band):
    mu := Vector(band,i->massPerWidth[i]/stripM):
    staticShare := Vector(band,i->demand[i]+mu[i]*(1-requiredTotal)):
    affineDemand := Vector(band,i->volumePerWidth[i]*(fluidSlope[i]-1)):
    rawAffine := Vector(band,i->-volumePerWidth[i]*(z[i]*wallG[i]+occupancy[i])):
    for choice in ["constant","continued","affine demand"] do
        if choice="constant" then
            incremental := Vector(band);
        elif choice="continued" then
            incremental := rawAffine-mu*affineWallSlope;
        else
            incremental := affineDemand-mu*demandSlope;
        end if;
        wallForce := floorPressure*staticShare+pressureSlope*incremental;
        if abs(evalf(add(wallForce[i],i=1..band)-floorPressure))>10^(-26) then
            error "projected force changes physical wall load";
        end if;
        accelerations := [seq(stageGravity-(2*floorPressure*fluidGSum[i]
                     +pressureSlope*fluidSlope[i])/density[i]+wallForce[i]/massPerWidth[i],i=1..band)];
        if choice="affine demand" then
            for i to band do
                if abs(evalf(accelerations[i]-(stageGravity-pressureSlope/density[i])
                              -(floorPressure*(1-requiredTotal)-pressureSlope*demandSlope)/stripM))>10^(-26) then
                    error "wrong common acceleration error";
                end if;
            end do;
        end if;
        printf("projected %s, affine profile, row accelerations %a, min force %.12g Pa\n",
            choice,evalf[12](accelerations),min(seq(evalf(wallForce[i]),i=1..band)));
    end do:
    if weights="stage-volume" then
        # Pressure stage itself rather than idealized affine initial data.
        capturedDemand := Vector(band):
        for i to band do
           capturedDemand[i] := volumePerWidth[i]*add(A[i,j]*(stagePressure[i]+stagePressure[j]),j=1..rows)
                               -massPerWidth[i]*stageGravity;
        end do;
        fluidFirst := -add(A[1,j]*(stagePressure[1]+stagePressure[j]),j=1..rows)/rho[1];
        capturedRestForce := width*add(capturedDemand[i],i=1..band);
        strictStageBound := (width*floorPressure-capturedRestForce)/stripMass;
        if min(seq(evalf(capturedDemand[i]+massPerWidth[i]*strictStageBound),i=1..band))<0 then
           error "captured stage constant-acceleration distribution would need signed force";
        end if;
        printf("captured first row fixed fluid contribution %.15g m/s^2\n",evalf(fluidFirst));
        printf("captured stage required rest load [N/m span] %.15g, sharp fixed-load acceleration bound [m/s^2] %.15g\n",
            evalf(capturedRestForce),evalf(abs(strictStageBound)));
    end if;
end do:
printf("PASS frozen periodic floor identities\n"):

# Can the sharp hydrostatic bound be attained with *positive* normal
# traction sharing, exact torque and conjugate rigid work? Use one actual
# floor segment between adjacent aligned columns in a local periodic chart.
# No wall row beyond the fourth can be used. This tests moment identities,
# not an evolution law for computing the weights.
checkFloorWork := proc()
    local fraction, i, j, share, xp, load, torque, work, s, vy, omega;
    fraction := [seq((capturedDemand[i]+massPerWidth[i]*strictStageBound)/floorPressure,i=1..band)]:
    if simplify(add(fraction[i],i=1..band)-1)<>0 or h^2<=z[band]^2+dx^2 then
        error "partition or endpoint support";
    end if:
    # Local tangent s ranges from zero to dx. The normal velocity of a
    # rigid translation and rotation at horizontal position x is vy+omega*x.
    share := [1-s/dx,s/dx]:
    xp := [0,dx]:
    load := 0: torque := 0: work := 0:
    for i to band do
        if simplify((floorPressure*fraction[i]-capturedDemand[i])/massPerWidth[i]-strictStageBound)<>0 then
            error "unequal residual in strip";
        end if;
        for j to 2 do
            load := load+fraction[i]*share[j];
            torque := torque+fraction[i]*share[j]*xp[j];
            work := work+fraction[i]*share[j]*(vy+omega*xp[j]);
        end do;
    end do:
    if simplify(load-1)<>0 or simplify(torque-s)<>0 or simplify(work-vy-omega*s)<>0 then
        error "rigid normal trace on a floor interval";
    end if:
    printf("hydrostatic load shares on the captured strip: %a\n",evalf[12](fraction)):
    printf("PASS local positive normal trace, floor torque and rigid work on the periodic strip\n"):
end proc:
checkFloorWork():
