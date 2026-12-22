# Registered piston, unit area and initially uniform gas at gamma = 7/5.
restart:
Digits := 35:
read FileTools:-JoinPath([FileTools:-ParentDirectory(__FILE__),"crk_volume_lattice.mpl"]):
# Nondimensionalize density and pressure by the unshocked values.
# Eliminate the shock speed using mass and momentum, then check energy.
g := 7/5:
c := sqrt(g):
speed := (g+1)/4+sqrt(g+((g+1)/4)^2):
push := 1+speed:
compressed := simplify(speed/(speed-1)):
assertEqual("shock enthalpy",simplify(g/(g-1)*(push/compressed-1)
             +((speed-1)^2-speed^2)/2),0):
# Gas velocity -1, left simple wave with u-2*c/(gamma-1) fixed.
fanSound := c-(g-1)/2:
withdraw := (fanSound/c)^7:
fanDensity := (fanSound/c)^5:
assertEqual("fan entropy",simplify(withdraw^5-fanDensity^7),0):
assertEqual("fan characteristic",simplify(-1-2*fanSound/(g-1)+2*c/(g-1)),0):
assertEqual("implicit shock solve",simplify(2*(push-1)^2/(g+1)-push-(g-1)/(g+1)),0):
# First lattice RHS, before any gas moves. The common density factor
# S scales the pressure by S and leaves sound speed unchanged.
assertEqual("B7 count",fullSum,1-2^(-21)):
bulk := j -> fullVolume:
F := fit(Z(0),bulk,-3,3):
rate := -2*fullSum*add(F[2][j],j=-3..-1):
assertEqual("compression sign",evalb(rate>0),true):
for w in [1,-1] do
    states := ifelse(w=1,[push,compressed],[withdraw,fanDensity]);
    p,r := states[];
    printf("speed=%d,pressure=%.15g,rho=%.15g,first_pressure=%.15g,first_drho_dt=%.15g,work_to_0.6=%.15g\n",
           w,seq(evalf(y),y in [p,r,fullSum*p,200*w*rate,3*w*p/5]));
end do:
# J and K are signed impulses on one gas row from wall and other
# forces. The total velocity increment, including K, enters the work.
vnew := v+(J+K)/m:
vbar := (v+vnew)/2:
thermal := J*(u-vbar):
assertEqual("external wall work",expand(m*(vnew^2-v^2)/2+thermal-K*vbar-u*J),0):
assertEqual("Galilean invariance",expand(subs({v=v+D,u=u+D},thermal)-thermal),0):
assertEqual("cross term missed using wall-only velocity",
            expand(J*(u-v-J/(2*m))-thermal),J*K/(2*m)):
printf("PASS piston jump, simple wave, initial image gradient and accepted impulse work\n"):
