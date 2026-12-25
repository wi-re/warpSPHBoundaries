# Test the necessary physical pressure resultant on the entire registered
# domain. Contrast with a nominal uniform gas collar enclosing only the disc.
read "maple/112_crk_flat_residual.mpl":
read "maple/crk_trace_terms.mpl":
nameCase,precision,kernel,N,edges,disc,gas := JSON:-ParseFile(getenv("CRK_VOLUMES"))[]:
if nameCase<>"bowShock" or kernel<>"B7" or nops(gas)<>N or N<>73257
    or not member(precision,{"float32","float64"}) then error "wrong stage" end if:
edges := map(edge -> map(pt -> map(decode,pt),edge),edges):
cx,cy,R,U := map(decode,disc)[]:
xmin,ymax := edges[1][1][]:
xmax,ymin := edges[3][1][]:
if edges<>[[[xmin,ymax],[xmax,ymax]],[[xmax,ymax],[xmax,ymin]],
           [[xmax,ymin],[xmin,ymin]],[[xmin,ymin],[xmin,ymax]]]
    or U<>3 or cy<>0 or R<=0 then error "wrong box or disc" end if:
area := evalf((xmax-xmin)*(ymax-ymin)-Pi*R^2):
sigma := evalf(V/dx^2):
# Cuts at lattice cell interfaces. All are far from both types of wall.
cuts := [30,32,34]:
for a in [0,op(cuts)] do
    vol[a] := 0; inertial[a] := 0; count[a] := 0; spread[a] := 0;
end do:
for entry in gas do
    x,y,vGas,mGas,rhoGas := map(decode,entry)[];
    if min(vGas,mGas,rhoGas)<=0 or not (xmin<x and x<xmax and ymin<y and y<ymax)
       or (x-cx)^2+(y-cy)^2<=R^2 then error "bad gas row" end if;
    ix := floor((x-xmin)/dx); iy := floor((y-ymin)/dx);
    if assigned(seen[ix,iy]) then error "duplicate lattice site" end if;
    seen[ix,iy] := true;
    distance := max(abs(ix+1/2-46),abs(iy+1/2-92));
    omega := evalf(mGas/rhoGas);
    for a in [0,op(cuts)] do
        if a<>0 and distance>a then next end if;
        vol[a] := vol[a]+vGas;
        inertial[a] := inertial[a]+omega;
        count[a] := count[a]+1;
    end do;
    for a in cuts do
        if abs(distance-a)<4 then
            spread[a] := max(spread[a],abs(vGas/dx^2-sigma));
        end if;
    end do;
end do:
printf("domain,rows,reference_area,sum_V,sum_m_over_rho,defect_V_dx2,defect_mass_dx2,collar_max_V_dx2_error\n"):
for a in [0,op(cuts)] do
    if a=0 then ref := area
    else
        ref := evalf(sigma*(2*a*dx)^2-Pi*R^2);
        if count[a]<>(2*a)^2-(400*185-N) then error "incomplete square" end if;
    end if;
    printf("%d,%d",a,count[a]);
    for out in [ref,vol[a],inertial[a],(ref-vol[a])/dx^2,
                (ref-inertial[a])/dx^2,spread[a]] do
        printf(",%.15g",evalf(out));
    end do;
    printf("\n");
end do:
printf("PASS summed registered gas areas. Inspect force compatibility separately.\n"):
