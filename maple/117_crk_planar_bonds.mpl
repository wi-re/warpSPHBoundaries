# Nearest-real-bond decomposition of the exact flat CRK force deficit.
# The finite strip is used only to check the boundary of a lattice sum.
restart:
read "maple/114_crk_planar_affine.mpl":

normalFraction := proc(r) local j; return add(rowShare[j],j=r+1..3) end proc:
normalFirstMoment := proc(r) local j; return add(normalSlope[j],j=r+1..3) end proc:
for r from 0 to 2 do
    check("normal tail pressure lever",
          normalFirstMoment(r),(r+1)/8*normalFraction(r));
end do:
check("count the normal lever for each missing offset",
      sum((2*rowIndex+1-offsetIndex)/4,rowIndex=bondIndex+1..offsetIndex-1),
      (bondIndex+1)*(offsetIndex-bondIndex-1)/4):
check("first normal tail load",normalFraction(0),1-rowShare[0]):
check("second normal tail load",normalFraction(1),rowShare[2]):
check("zero flux into the fourth row",normalFraction(2),0):

# Use p = 1, x/H and y/H as separate global affine probe pressures.
# x columns occupy x_k=k*dx and all normal bonds stay in one column.
pressure := (x, y, a) -> piecewise(a=0,1,a=1,x/H,y/H):
for a from 0 to 2 do
    check("first normal bond samples the first gas pressure",
          pressure(x,dx/2,a),pressure(x,H*depthAt(0),a));
    check("second normal bond samples a convex pressure mean",
          pressure(x,dx,a),(pressure(x,H*depthAt(0),a)+pressure(x,H*depthAt(1),a))/2);
end do:
wallNormal := (x, a) -> sigma*dx*pressure(x,0,a):
normalBond := proc(x, r, a)
    if r<0 then return wallNormal(x,a) end if;
    if r>=3 then return 0 end if;
    return sigma*dx*normalFraction(r)*pressure(x,(r+1)*dx/2,a);
end proc:
tangentBond := (x, r, a) -> -sigma*H*tangentSlope[r]
    *(pressure(x,H*depthAt(r),a)+pressure(x+dx,H*depthAt(r),a))/2:
lastColumn := 4:
for a from 0 to 2 do
    for r from 0 to 3 do
        for k from 0 to lastColumn do
            for axis from 1 to 2 do
                if axis=1 then
                    bondForce := tangentBond((k-1)*dx,r,a)-tangentBond(k*dx,r,a);
                else
                    bondForce := normalBond(k*dx,r-1,a)-normalBond(k*dx,r,a);
                end if;
                # Maple 114's pairForce bases are centred at the gas column.
                # Global x/H adds the local constant k*dx/H to that basis.
                affineOffset := piecewise(a=1,k*dx/H,0);
                expected := pairForce(r,4,axis,a)-pairForce(r,r,axis,a)
                            +affineOffset*(pairForce(r,4,axis,0)-pairForce(r,r,axis,0));
                check("nearest-bond divergence gives exact missing-pair force",
                      bondForce,expected);
            end do;
        end do;
        firstEnd := tangentBond(-dx,r,a);
        lastEnd := tangentBond(lastColumn*dx,r,a);
        tangentSum := add(tangentBond((k-1)*dx,r,a)-tangentBond(k*dx,r,a),
                          k=0..lastColumn);
        check("strip momentum is the difference of its end fluxes",
              tangentSum,firstEnd-lastEnd);
        if a=1 then
            check("nonzero required strip force from an affine tangential slope",
                  tangentSum,(lastColumn+1)*sigma*dx*tangentSlope[r]);
        end if;
    end do;
end do:

# Check reversible pressure work and the energy flux with an equal
# semidiscrete partition. vL, vR and speedWall are bond-axis components.
pairPower := flux*(vR-vL):
specificHeatL := -pairPower/(2*massL):
specificHeatR := -pairPower/(2*massR):
check("pair energy balance",pairPower+massL*specificHeatL+massR*specificHeatR,0):
check("total energy flux out of the lower endpoint",
      -flux*vL+massL*specificHeatL,-flux*(vL+vR)/2):
check("total energy flux into the upper endpoint",
      flux*vR+massR*specificHeatR,flux*(vL+vR)/2):
check("wall work uses wall speed",
      wallFlux*vL+wallFlux*(speedWall-vL),wallFlux*speedWall):
speedAfter := speedBefore+impulseAny/massL:
check("accepted velocity midpoint gives the finite impulse work",
      massL*(speedAfter^2-speedBefore^2)/2,
      impulseAny*(speedBefore+speedAfter)/2):

printf("normal bond,retained_fraction,pressure_depth/dx,force_scale/dx\n"):
for r from 0 to 1 do
    printf("%d,%.16g,%.16g,%.16g\n",r+1,evalf(normalFraction(r)),
           evalf((r+1)/2),evalf(sigma*normalFraction(r)));
end do:
printf("tangent row,force_scale/dx\n"):
for r from 0 to 3 do
    printf("%d,%.16g\n",r+1,evalf(-4*sigma*tangentSlope[r]));
end do:
printf("PASS nearest-bond CRK deficit, exact pressure levers, strip flux and mechanical work\n"):
