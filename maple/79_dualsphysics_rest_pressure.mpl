# Hydrostatic pressure for a barotropic Tait fluid, at depth d below p=0.
restart:
assume(b>0, rho0>0, g>0, GammaLaw>1, d>=0):
p := r -> b*((r/rho0)^GammaLaw-1):
rho := z -> rho0*(1+(GammaLaw-1)*rho0*g*z/(b*GammaLaw))^(1/(GammaLaw-1)):
head := unapply(p(rho(d)), d):

if simplify(diff(head(d),d) - g*rho(d),symbolic) <> 0 then
    error "hydrostatic derivative";
end if:
if simplify(head(0)) <> 0 or simplify(rho(0)-rho0) <> 0 then
    error "free surface value";
end if:
if simplify(limit(head(d), b=infinity) - rho0*g*d, symbolic) <> 0 then
    error "constant-density limit";
end if:
printf("Tait pressure: %a\n", head(d)):
printf("PASS Tait hydrostatic profile and incompressible limit\n"):
