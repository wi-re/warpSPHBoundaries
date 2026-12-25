# Uniform startup pressure budget, using the registered bowShock witness
# from Maple 111 and the signed mirror trace from Maple 110.
# Force per unit cylinder length. No RHS or stage model.
restart:
Digits := 40:
read FileTools:-JoinPath([FileTools:-ParentDirectory(__FILE__), "crk_interval_terms.mpl"]):

dx := 13/2000: H := 4*dx: R := 1/10:
g := 7/5: rho := 7/5: p0 := 1:
c := sqrt(g*p0/rho): U := 3*c:
mass := rho*dx^2:
# Row (61,93), displacement from the initial disc centre.
x0 := (61+1/2)*dx-3/10:
y0 := (93+1/2)*dx-3/5:
chord := sqrt(R^2-y0^2):
T := 2*(x0-chord)/U:
freeDepth := R-sqrt((x0-U*T)^2+y0^2):
forceNeeded := 2*mass*freeDepth/T^2:
check("witness x",x0,399/4000):
check("witness y",y0,31/4000):
check("contact radicand",chord^2,159039/4000^2):
check("continuous containment force scale",
      is(5227/1000 < forceNeeded) and is(forceNeeded < 5228/1000),true):

# z is the positive cosine magnitude on either half.
k := (g+1)*U/4:
riseFactor := rho*U*(k*z+sqrt(c^2+k^2*z^2)):
shock := p0+z*riseFactor:
fan := p0*(1-(g-1)*U*z/(2*c))^(2*g/(g-1)):
check("advancing pressure rise factor derivative",
      simplify(diff(riseFactor,z)-rho*U*(k+k^2*z/sqrt(c^2+k^2*z^2))),0):
check("rear derivative", simplify(diff(fan,z)+(21/5)*p0*(1-3*z/5)^6),0):
check("rear pressure at tangent",subs(z=0,fan),p0):
check("nonnegative rear pressure",is(subs(z=1,fan)>0),true):
nose := subs(z=1,shock):
globalBound := 2*Pi*R*p0+2*R*(nose-p0):
check("global bound is below four, using Pi < 22/7",
      is(2*(22/7)*R*p0+2*R*(nose-p0)<4),true):

# Integrate scalar pressure, not the longitudinal force from Maple 110.
# t=sin(theta) reduces the front square-root term to a circular sector.
amp := sqrt(c^2+k^2):
primitive := (t*sqrt(amp^2-k^2*t^2)+amp^2/k*arcsin(k*t/amp))/2:
check("front scalar primitive",simplify(diff(primitive,t)-sqrt(amp^2-k^2*t^2)),0):
frontScalar := 2*R*(p0*Pi/2+rho*U*k*Pi/4+rho*U*subs(t=1,primitive)):
C[0] := Pi/2: C[1] := 1:
for j from 2 to 7 do C[j] := (j-1)/j*C[j-2] end do:
rearScalar := 2*R*add(coeff(expand(fan),z,j)*C[j],j=0..7):
check("rear scalar integral",simplify(rearScalar-2*R*int(expand(subs(z=cos(theta),fan)),theta=0..Pi/2)),0):
scalarLoad := frontScalar+rearScalar:
check("ordering of scalar load and bound",
      evalb(0 < evalf(scalarLoad) and evalf(scalarLoad) < evalf(globalBound)),true):

# For any exterior row, the chord length condition is
# distance^2 = (r-R)^2 + 4*r*R*sin(theta/2)^2, with r >= R.
check("circle chord condition",
      simplify(r^2+R^2-2*r*R*cos(theta)-((r-R)^2+4*r*R*sin(theta/2)^2),trig),0):
localBound := 4*R*arcsin(H/(2*R))*nose:
# Bound arcsin by integrating the endpoint chord of its convex derivative.
check("convex arcsin integrand",
      simplify(diff(1/sqrt(1-t^2),t$2)-(1+2*t^2)/(1-t^2)^(5/2)),0):
a := H/(2*R):
check("local bound is below 0.9, using an upper bound on arcsin",
      is(4*R*a*(1+1/sqrt(1-a^2))*nose/2<9/10),true):
initialR := sqrt(x0^2+y0^2):
initialArc := 4*R*arcsin(sqrt((H^2-(initialR-R)^2)/(4*initialR*R))):
printf("mass=%.17g T=%.17g depth=%.17g min_peak_force=%.17g nose_pressure=%.17g\n",
       seq(evalf(reportValue),reportValue in [mass,T,freeDepth,forceNeeded,nose])):
printf("scalar_load=%.17g global_bound=%.17g initial_arc=%.17g local_bound=%.17g\n",
       seq(evalf(reportValue),reportValue in [scalarLoad,globalBound,initialArc,localBound])):
printf("force_deficit_whole_trace=%.17g deficit_global_bound=%.17g deficit_local_bound=%.17g\n",
       seq(evalf(reportValue),reportValue in [forceNeeded-scalarLoad,forceNeeded-globalBound,forceNeeded-localBound])):
printf("PASS registered initial pressure budgets and continuous containment force scale\n"):
