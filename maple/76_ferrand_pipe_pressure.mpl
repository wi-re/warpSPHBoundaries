# Ferrand (17), (23) and (28) on the published pipe lattice.
# Defaults are the comparison driver's nominal values. The frozen driver
# supplies FERRAND_PIPE_INPUTS with the exact binary values used by Warp.
restart:
read FileTools:-JoinPath([FileTools:-ParentDirectory(__FILE__), "moment_reference.mpl"]):

dx := 1/100:
H := 4*dx:
pressure := 25:
density := (1+7*pressure/20^2)^(1/7):
period := 10*dx:
wallY := -21/200:
fluidX := [seq(-period/2+i*dx,i=0..9)]:
fluidY := [seq(wallY+i*dx,i=1..20)]:
vertexX := fluidX:
particleMass := density*dx^2:
vertexMass := particleMass/2:
inputs := getenv("FERRAND_PIPE_INPUTS"):
if type(inputs,string) and inputs <> "" then
    read inputs;
end if:
solid := ["polygon", [[[-2,-2],[2,-2],[2,0],[-2,0]]]]:

KernelDerivative := proc(offsetX, offsetY)
    local x, r2, r;
    x := offsetX-period*floor(offsetX/period+1/2);
    r2 := x^2+offsetY^2;
    if r2 >= H^2 then return 0; end if;
    r := sqrt(r2)/H;
    return evalf[24](140*offsetY*(1-r)^3/(Pi*H^4));
end proc:

for row from 1 to 4 do
    # A support near the lower wall cannot touch the upper wall or
    # encounter two images of a periodic particle.
    height := (fluidY[row]-wallY)/H:
    supportFraction := 1-MomentReference:-Moment(solid,[0,height],1,"Wendland2","W",[0,0]):
    fluidSum := 0:
    vertexSum := 0:
    for xQuery in fluidX do
        fluidSum := fluidSum +
            add(add(KernelDerivative(x-xQuery,y-fluidY[row]),x in fluidX),y in fluidY):
        vertexSum := vertexSum + add(KernelDerivative(x-xQuery,wallY-fluidY[row]),x in vertexX):
    end do:
    fluidSum := particleMass/density*fluidSum/nops(fluidX):
    vertexSum := vertexMass/density*vertexSum/nops(fluidX):
    wallSum := MomentReference:-EdgeGradient([2,0],[-2,0],[0,height],1,"Wendland2")[2]/H:
    fluid := -2*pressure*fluidSum/(density*supportFraction):
    vertices := -2*pressure*vertexSum/(density*supportFraction):
    segments := -2*pressure*wallSum/(density*supportFraction):
    printf("row,%d,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g\n",
           row, evalf[24](supportFraction), evalf[24](fluid), evalf[24](vertices),
           evalf[24](segments), evalf[24](fluid+vertices+segments/2),
           evalf[24](fluid+vertices+segments)):
end do:
if abs(evalf(supportFraction)-1) > 1e-12 then
    error "the fourth row must have complete analytic support";
end if:
printf("PASS published pressure terms on the periodic pipe lattice\n"):
quit:
