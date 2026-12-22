# Uniform initial gas trace and existing wallRiemannState on the bowShock circle.
# Force and power per unit cylinder length. No particle or timestep model.
restart:
Digits := 36:
read FileTools:-JoinPath([FileTools:-ParentDirectory(__FILE__), "crk_interval_terms.mpl"]):
g := 7/5: rho := 7/5: p0 := 1: R := 1/10:
sound := sqrt(g*p0/rho): U := 3*sound:
# z is the cosine measured from the direction of travel on the advancing half.
speed := U*z:
k := (g+1)*U/4:
shock := p0+rho*speed*(k*z+sqrt(sound^2+k^2*z^2)):
fan := p0*(1-(g-1)*speed/(2*sound))^(2*g/(g-1)):
check("Riemann shock equation",expand(2*(shock-p0)^2-
    (g+1)*rho*speed^2*(shock+(g-1)*p0/(g+1))),0):
check("isentropic invariant",simplify(fan/p0-(1-3*z/5)^7),0):
check("no rear vacuum",evalb(subs(z=1,fan)>0),true):
check("pressure at tangent",subs(z=0,shock-fan),0):
check("signed slope at tangent",simplify(subs(z=0,diff(shock+fan,z))),0):
# Derivative of sin(theta)*cos(theta)*sqrt(1-m*sin(theta)^2).
# Verify the primitive by its derivative before using endpoint elliptic values.
rad := sqrt(1-m*sin(theta)^2):
boundaryTerm := sin(theta)*cos(theta)*rad:
integrand := cos(theta)^2*rad:
residual := 3*m*integrand-((1+m)*rad-(1-m)/rad+m*diff(boundaryTerm,theta)):
check("arc primitive",simplify(expand(residual*rad),trig),0):
check("period endpoints",simplify(subs(theta=0,boundaryTerm)),0):
check("period endpoints",simplify(subs(theta=Pi/2,boundaryTerm)),0):
m := k^2/(sound^2+k^2):
check("positive parameter",m,81/106):
amplitude := sqrt(sound^2+k^2):
check("elliptic factor",simplify(amplitude^2*rad^2-(sound^2+k^2*cos(theta)^2),trig),0):
quarter := ((1+m)*EllipticE(sqrt(m))-(1-m)*EllipticK(sqrt(m)))/(3*m):
# Even about the longitudinal axis. The front normal pushes gas forward.
front := 2*R*(p0+rho*U*k*2/3+rho*U*amplitude*quarter):
rear := -2*R*int(expand(cos(theta)*subs(z=cos(theta),fan)),theta=0..Pi/2):
# Independently reduce the rear polynomial by the cosine moment recurrence.
C[0] := Pi/2: C[1] := 1:
for j from 2 to 8 do C[j] := (j-1)/j*C[j-2] end do:
check("rear integral",simplify(rear+2*R*add(coeff(expand(fan),z,j)*C[j+1],j=0..7)),0):
check("uniform pressure cancels",2*R*p0-2*R*C[1]*p0,0):
# Work and torque with force p*(cos(theta),sin(theta)) at the arc.
check("normal torque",expand(R*cos(theta)*sin(theta)-R*sin(theta)*cos(theta)),0):
check("translation and rotation power",expand((U-omega*R*sin(theta))*cos(theta)
    +omega*R*cos(theta)*sin(theta)-U*cos(theta)),0):
printf("nose=%.15g, tail=%.15g, front_Fx=%.15g, rear_Fx=%.15g, gas_Fx=%.15g, power=%.15g\n",
       seq(evalf(v),v in [subs(z=1,shock),subs(z=1,fan),front,rear,front+rear,U*(front+rear)])):
printf("p at cos(theta)=1, 1/2, 0, -1/2, -1: %.18g %.18g %.18g %.18g %.18g\n",
       seq(evalf(subs(z=v,shock)),v in [1,1/2,0]),seq(evalf(subs(z=v,fan)),v in [1/2,1])):
printf("PASS translating cylinder startup pressure, arc primitive, signed loads and power\n"):
