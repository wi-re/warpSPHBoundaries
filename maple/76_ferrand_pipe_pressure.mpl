# Ferrand (17), (23) and (28) on the published pipe lattice.
# Pressure and sound speed are the comparison driver's stated assumptions.
restart:
read FileTools:-JoinPath([FileTools:-ParentDirectory(__FILE__), "moment_reference.mpl"]):

dx := 1/100:
H := 4*dx:
pressure := 25:
density := (1+7*pressure/20^2)^(1/7):
solid := ["polygon", [[[-2,-2],[2,-2],[2,0],[-2,0]]]]:

KernelDerivative := proc(offsetX, offsetY)
    local r;
    if offsetX^2+offsetY^2 >= 16 then return 0; end if;
    r := sqrt(offsetX^2+offsetY^2)/4;
    return 140*offsetY*(1-r)^3/(4*Pi*H^3);
end proc:

for row from 1 to 4 do
    # A support near the lower wall cannot touch the upper wall or
    # encounter two images of a periodic particle.
    height := row/4:
    supportFraction := 1-MomentReference:-Moment(solid,[0,height],1,"Wendland2","W",[0,0]):
    fluidSum := add(add(dx^2*KernelDerivative(i,j), i=-3..3), j=1-row..3):
    vertexSum := add(dx^2/2*KernelDerivative(i,-row), i=-3..3):
    wallSum := MomentReference:-EdgeGradient([2,0],[-2,0],[0,height],1,"Wendland2")[2]/H:
    fluid := -2*pressure*fluidSum/(density*supportFraction):
    vertices := -2*pressure*vertexSum/(density*supportFraction):
    segments := -2*pressure*wallSum/(density*supportFraction):
    printf("row,%d,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g\n",
           row, evalf[24](supportFraction), evalf[24](fluid), evalf[24](vertices),
           evalf[24](segments), evalf[24](fluid+vertices+segments/2),
           evalf[24](fluid+vertices+segments)):
end do:
if evalf(supportFraction) <> 1 then
    error "the fourth row must have complete analytic support";
end if:
printf("PASS published pressure terms on the periodic pipe lattice\n"):
quit:
