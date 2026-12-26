# Re-evaluate each physical reaction at the registered initial stage.
# Fitted areas, incident thermodynamics and supports are inputs. Use
# independent geometry and gradients, comparing each element separately.
restart:
here := FileTools:-ParentDirectory(__FILE__):
read FileTools:-JoinPath([here,"26_registered_geometry.mpl"]):
read FileTools:-JoinPath([here,"27_continuity_wall.mpl"]):
read FileTools:-JoinPath([here,"crk_trace_terms.mpl"]):
nameCase,precision,N,edges,disc,rows,loads,observedPower := JSON:-ParseFile(getenv("CRK_LOADS"))[]:
if nameCase<>"bowShock" or N<>73257 or nops(edges)<>4 or nops(loads)<>5 then
    error "expected registered bowShock initial geometry";
end if:
edges := map(edge -> map(pt -> map(decode,pt),edge),edges):
cx,cy,R,U := map(decode,disc)[]:
if U<>3 or cy<>0 then error "expected Mach-three translation in x" end if:
rows := map(data -> map(decode,data),rows):
loads := map(data -> map(decode,data),loads):
observedPower := decode(observedPower):
boxCentre := (edges[1][1] +~ edges[3][1]) /~ 2:
if precision="float32" then eps := 2^(-23)
elif precision="float64" then eps := 2^(-52)
else error "unknown precision"
end if:
accumulate := proc(points,radius,centre)
    local row,q,H,m,rho,p,V,G,total,count,a,delta,F,incident,densityForce;
    total := [0,0,0];
    densityForce := [0,0];
    count := 0;
    for row in rows do
        q := row[1..2];
        H,m,rho,p,V := row[3..7][];
        if not overlaps(q,H,points,radius) then next end if;
        count := count+1;
        delta := q -~ centre;
        a := 0;
        if radius>0 then a := U*delta[1]/sqrt(dot2(delta,delta)) end if;
        G := kernelGradient(q,H,points,radius,"B7");
        incident := p+mirrorJump(rho,p,a);
        F := evalf(2*V*incident) *~ G;
        total := total +~ [F[],cross2(delta,F)];
        densityForce := densityForce +~ (evalf(2*m*incident/rho) *~ G);
    end do;
    if count=0 or max(map(abs,total)[])<1 then error "unresolved initial wall load" end if;
    return count,total,densityForce;
end proc:
for element in [5,1,2,3,4] do
    if element<5 then
        count,reference,densityForce := accumulate(edges[element],0,boxCentre);
    else
        count,reference,densityForce := accumulate([[cx,cy]],R,[cx,cy]);
    end if;
    residual := evalf(loads[element] -~ reference);
    printf("%s element %d rows %d reference %.15g %.15g %.15g residual %.8g %.8g %.8g\n",
           precision,element,count,evalf(reference)[],residual[]);
    # Atomic sums have a count-dependent roundoff budget as in the
    # existing pressure-load check. A zero component or a cancelling
    # moment needs the resolved physical load and its own lever scale.
    scale := max(abs(reference[1]),abs(reference[2]));
    for j to 2 do
        component := abs(reference[j]);
        if component=0 then component := scale end if;
        if abs(residual[j]) > 4*count*eps*component then
            error "reaction force mismatch on element %1 axis %2",element,j;
        end if;
    end do;
    if element=5 then leverScale := R
    else
        edgeVector := edges[element][2] -~ edges[element][1];
        leverScale := sqrt(dot2(edgeVector,edgeVector))/2;
    end if;
    if abs(residual[3]) > 8*count*eps*leverScale*scale then
        error "reaction torque mismatch on element %1",element;
    end if;
    # The two vertical walls have resolved moments from the asymmetric
    # row placement. Also require half the significant bits on that signal.
    if member(element,{2,4}) and (reference[3]=0 or
        residual[3]^2 > eps*reference[3]^2) then
        error "unresolved side-wall torque on element %1",element;
    end if;
    printf("  change from density-area force %.8g %.8g\n",evalf(reference[1..2] -~ densityForce)[]);
    if element=5 then
        referencePower := evalf(-U*reference[1]);
        powerError := evalf(observedPower-referencePower);
        if referencePower <= 0 or abs(powerError) > 4*count*eps*referencePower then
            error "moving-wall mechanical power mismatch";
        end if;
        printf("  mechanical power reference %.15g residual %.8g\n",referencePower,powerError);
    end if;
    if element=4 then
        printf("PASS registered planar force, torque and mechanical power against independent analytic gradients\n");
    end if;
end do:
