# Independent sine coefficients and checkpoints for pressure-driven startup
# between stationary no-slip plates. Here b is the full gap and a is the
# streamwise body acceleration.
restart:
Digits := 30:

steady := a*y*(b-y)/(2*nu):
coefficient := int(2*steady*sin(k*Pi*y/b)/b, y=0..b) assuming b>0, k::posint:
expected := 2*a*b^2*(1-(-1)^k)/(nu*Pi^3*k^3):
if not is(simplify(coefficient-expected)=0) assuming b>0, k::posint then
    error "startup sine coefficient mismatch";
end if:
if simplify(a+nu*diff(steady,y$2)) <> 0 then error "steady equation mismatch" end if:
if simplify(int(steady,y=0..b)/b-a*b^2/(12*nu)) <> 0 then error "bulk speed mismatch" end if:

# Chiron et al. §8.2. At t >= 0.5 s omitted modes are below reported precision.
a,b,nu,rho := 4/5,1,1/10,1:
printf("time,centre_velocity,bulk_velocity,wall_shear\n"):
for t in [1/2,1,2,5,10,20] do
    decay := n -> exp(-nu*(n*Pi/b)^2*t):
    centre := subs(y=b/2,steady)-add(subs(k=2*j+1,expected)*sin((2*j+1)*Pi/2)*decay(2*j+1),j=0..31):
    mean := a*b^2/(12*nu)-add(subs(k=2*j+1,expected)*2*decay(2*j+1)/((2*j+1)*Pi),j=0..31):
    shear := rho*a*b/2-rho*nu*add(subs(k=2*j+1,expected)*(2*j+1)*Pi*decay(2*j+1)/b,j=0..31):
    printf("%.1f,%.15f,%.15f,%.15f\n",t,evalf(centre),evalf(mean),evalf(shear));
end do:
printf("PASS planar Poiseuille startup reference\n"):
