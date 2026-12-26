# Unit-area piston with initially affine flow. L0>0, b fixed, 0<w*t<L0.
restart:
check := proc(expr, msg)
    if simplify(expr) <> 0 then error "%1: %2", msg, expr end if
end proc:
ell := L0-w*t:
a := b-ell:
v := w*(b-x)/ell:
rho := rho0*L0/ell:
p := p0*(L0/ell)^g:
E := p/(g-1)+rho*v^2/2:
check(subs(x=a,v)-diff(a,t), "piston"):
check(subs(x=b,v), "end cap"):
check(diff(rho,t)+diff(rho*v,x), "mass"):
check(diff(rho*v,t)+diff(rho*v^2+p,x), "momentum"):
check(diff(E,t)+diff((E+p)*v,x), "energy"):
check(int(rho*v,x=a..b)-rho0*L0*w/2, "total momentum"):
check(int(rho*v^2/2,x=a..b)-rho0*L0*w^2/6, "kinetic energy"):
W := (p*ell-p0*L0)/(g-1):
check(diff(W,t)-p*w, "wall power"):
check(subs(t=0,W), "initial work"):
endstate := evalf[16](subs(g=7/5,L0=3/2,w=3/8,t=2,rho0=1,p0=1,[rho,p,W])):
printf("Compression at t=2 [rho,p,W] %a\n",endstate):
# Classic Sod shock into stationary gas. Match the left simple-wave velocity
# to the right compressive Hugoniot. Ahead of the shock pR=1/10, rhoR=1/8.
Digits := 32:
gamma0 := 7/5:
cL := sqrt(gamma0):
pR := 1/10:
rhoR := 1/8:
fan := 2*cL/(gamma0-1)*(1-q^((gamma0-1)/(2*gamma0))):
jump := (q-pR)*sqrt(2/rhoR/((gamma0+1)*q+(gamma0-1)*pR)):
star := fsolve(fan=jump,q=pR..1):
speed := evalf((star-pR)/(rhoR*subs(q=star,jump))):
printf("Sod [p*, speed, arrival at x0 + 1/2] %a\n",[star,speed,1/(2*speed)]):
# Before the first boundary interaction the flow is planar. Use similarity
# coordinate z=(x-x0)/t. The constant regions on either side of the
# contact have different densities and the same pressure and speed.
ustar := evalf(subs(q=star,jump)):
rho3 := star^(1/gamma0):
rho4 := rhoR*speed/(speed-ustar):
tail := ustar-sqrt(gamma0*star/rho3):
uf := 2*(z+cL)/(gamma0+1):
rhof := (1-(gamma0-1)*uf/(2*cL))^(2/(gamma0-1)):
if not evalb(-evalf(cL) < tail and tail < 0 and ustar < speed) then
    error "unexpected ordering of Sod waves"
end if:
moment := proc(n)
    local fanIntegral;
    fanIntegral := int(expand(rhof*uf^n),z=-cL..tail);
    evalf(fanIntegral + ustar^n*(rho3*(ustar-tail)+rho4*(speed-ustar)))
end proc:
if abs(moment(1)-(1-pR)) > 10^(-24) then error "Sod momentum balance" end if:
printf("Sod [u*, fan tail, momentum/t, kinetic energy/t] per unit height %a\n",
       [ustar,tail,moment(1),moment(2)/2]):
printf("PASS axial balances and planar shock reference\n"):
