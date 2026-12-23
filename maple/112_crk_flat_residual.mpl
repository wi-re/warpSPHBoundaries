# Nominal aligned bottom-wall rows of the registered 2D bowShock.
# Freeze the gas at rest and H = 4 dx. Exact finite lattice sums and
# an elementary face primitive. No quadrature or solver outputs.
restart:
Digits := 50:

check := proc(label, actual, expected)
    if not evalb(simplify(actual-expected,radical)=0) then
        error "%1: got %2, expected %3", label, actual, expected;
    end if;
end proc:

dx := (13/5)/400: H := 4*dx: rho0 := 7/5: p0 := 1:
m0 := rho0*dx^2:
knot := [1,5/7,3/7,1/7]:
mult := [1,-7,21,-35]:
C2 := 5764801/(113149*Pi):
# 2 Pi C2 times the exact radial moment of the four truncated layers.
check("Core planar B7 normalization",
      2*Pi*C2*add(mult[k]*knot[k]^8/56,k=1..4),1):

b7value := proc(q2, order)
    local band, a, q;
    q := sqrt(q2);
    band := 0;
    for a to 4 do
        if q2 < knot[a]^2 then
            if order = 0 then
                band := band + mult[a]*(knot[a]-q)^6;
            else
                band := band - 6*mult[a]*(knot[a]-q)^5;
            end if;
        end if;
    end do;
    return band;
end proc:
check("centre value",b7value(0,0),3364/16807):
check("rim value",b7value(1,0),0):
check("rim derivative",b7value(1,1),0):

# Dimensionless query-minus-source offsets z=(u,v)/4.
# dy is the raw y derivative with respect to dimensionless z.
# At the centre the kernel is even and its derivative is zero.
wt := table(): dy := table():
for ii from -4 to 4 do
    for jj from -4 to 4 do
        q2 := (ii^2+jj^2)/16;
        wt[ii,jj] := b7value(q2,0);
        if q2 = 0 then
            dy[ii,jj] := 0;
        else
            dy[ii,jj] := (jj/4)*b7value(q2,1)/sqrt(q2);
        end if;
    end do;
end do:
T := add(add(wt[u,v],u=-4..4),v=-4..4):
V := H^2/(C2*T):
# Exact uniform CRK fit, with a fixed source when differentiating.
# Moment parity yields M0=1, M1=0, M2=H^2*S2 times the identity.
check("partition moment",V*C2/H^2*T,1):
check("vanishing first moment",
      add(add(v*wt[u,v],u=-4..4),v=-4..4),0):
check("isotropic second moment",
      add(add((u^2-v^2)*wt[u,v],u=-4..4),v=-4..4),0):
check("vanishing off-diagonal moment",
      add(add(u*v*wt[u,v],u=-4..4),v=-4..4),0):
check("vanishing derivative of M0",
      add(add(dy[u,v],u=-4..4),v=-4..4),0):
S2 := add(add((v/4)^2*wt[u,v],u=-4..4),v=-4..4)/T:
dM1 := 1+add(add((v/4)*dy[u,v],u=-4..4),v=-4..4)/T:
Db := -dM1/S2: # H^2 times the yy coefficient of grad B
K := (u,v) -> dy[u,v]+Db*(v/4)*wt[u,v]:
check("corrected gradient parity",
      add(add(K(u,v),u=-4..4),v=-4..4),0):
check("differentiated linear reproduction",
      add(add((v/4)*K(u,v),u=-4..4),v=-4..4)/T,-1):

# Each truncated profile contributes on |s| < sqrt(k^2-d^2).
# I_m = integral from 0 to s_max of (s^2+d^2)^(m/2) ds.
# The recurrence follows by differentiating s*(s^2+d^2)^(m/2).
r := sqrt(d^2+s^2):
check("I1 primitive",
      diff((s*r+d^2*ln(s+r))/2,s)-r,0):
for mm from 2 to 6 do
    check("radical moment recurrence",
          diff(s*r^mm,s)-(mm+1)*r^mm+mm*d^2*r^(mm-2),0);
end do:
half_layer := proc(a, d)
    local limit, moment, mm, pp;
    if d >= a then
        return 0;
    end if;
    limit := sqrt(a^2-d^2);
    moment[0] := limit;
    moment[1] := (limit*a+d^2*ln((limit+a)/d))/2;
    for mm from 2 to 6 do
        moment[mm] := (limit*a^mm+mm*d^2*moment[mm-2])/(mm+1);
    end do;
    return add(binomial(6,pp)*(-1)^pp*a^(6-pp)*moment[pp],pp=0..6);
end proc:
line := proc(d) local k; 2*add(mult[k]*half_layer(knot[k],d),k=1..4) end proc:

# The completed legacy density is m0/V. With the original uniform u,
# p/rho=p0/rho0 even if the constant lattice density differs from rho0.
rho := m0/V: p := p0*rho/rho0:
check("fixed original specific energy",p/rho,p0/rho0):
prefactor := 2*p0/(rho0*H):
check("physical acceleration prefactor",prefactor,5000/91):

printf("dx=%.16g H=%.16g C2=%.16g lattice_count=%.16g rho=%.16g p=%.16g H^2*gradB_yy=%.16g\n",
       seq(evalf(z),z in [dx,H,C2,dx^2/V,rho,p,Db])):
printf("row,d_over_H,H_times_missing_corrected_sum,H_times_wall_trace,gas_a_y,wall_a_y,residual_a_y,residual_F_y_per_depth\n"):
sumShare := 0:
sumTrace := 0:
for row from 0 to 3 do
    depth := (2*row+1)/8;
    # v >= row+1 belongs to the missing solid half-lattice. In the
    # fourth row its only support-rim point is the v=4, u=0 image.
    missing := add(add(K(u,v),u=-4..4),v=row+1..4)/T;
    wall := C2*line(depth);
    gas_a := prefactor*missing;
    wall_a := prefactor*wall;
    residual := gas_a+wall_a;
    # Force fraction required to cancel this row per unit-pressure
    # wall segment of length dx. The v-th stencil offset occurs in v rows.
    rowShare[row] := -m0*gas_a/(p0*dx);
    sumShare := sumShare + rowShare[row];
    sumTrace := sumTrace + m0*wall_a/(p0*dx);
    if row=3 then
        check("nearest fourth-row image at the rim",depth+dx/(2*H),1);
        check("fourth-row corrected image gradient sum",missing,0);
        check("fourth-row trace uses only the outer layer",line(depth),2*half_layer(1,7/8));
        check("fourth-row residual is only wall acceleration",residual,2*p0*C2*line(7/8)/(rho0*H));
        if not evalb(evalf(residual)>0) then
            error "fourth-row inward acceleration should be positive";
        end if;
        printf("fourth row exact: %a\n",simplify(residual,radical));
    end if;
    printf("%d,%.16g,%.16g,%.16g,%.16g,%.16g,%.16g,%.16g\n",
           row+1,seq(evalf(z),z in [depth,missing,wall,gas_a,wall_a,residual,m0*residual]));
end do:
check("counting missing offsets by multiplicity",
      sumShare,-add(add((v/2)*K(u,v),u=-4..4),v=1..4)/T):
check("required force per column is the nominal pressure times dx",sumShare,1):
check("fourth row needs zero pressure share",rowShare[3],0):
if min(seq(evalf(rowShare[j]),j=0..2))<=0 then error "nonpositive resolved row load" end if:
printf("required row fractions %.14g %.14g %.14g %.14g, trace sum minus one %.14g\n",
       seq(evalf(rowShare[j]),j=0..3),evalf(sumTrace-1)):
printf("PASS nominal aligned planar B7 CRK pressure residual in physical units\n"):
