restart:
read "maple/cylinder_horizontal_pressure_reference.mpl":
Digits:=55:

check:=proc(label,value)
    if not is(abs(evalf(value))<10^(-48)) then error "%1: %2",label,value end if;
end proc:

# The plane is fully occupied in this control. Integrating the radial
# primitive in the entire plane gives 2 Pi W(c), and the X part is odd.
full:=horizontalPressure("Wendland2",2,3/4,1/2):
mirrorFull:=horizontalPressure("Wendland2",2,3/4,-1/2):
check("full footprint transverse reflection",full[1]):
check("full footprint 2 Pi c W(c)",full[2]-63/32):
check("symmetric slab Hessian",mirrorFull[2]-full[2]+63/16):

# For an offset partial disk, X stays positive under axial reflection.
partial:=horizontalPressure("Wendland2",1/2,3/4,1/2):
mirrorPartial:=horizontalPressure("Wendland2",1/2,3/4,-1/2):
check("offset-plane axial reflection of X",partial[1]-mirrorPartial[1]):
check("offset-plane axial reflection of z",partial[2]+mirrorPartial[2]):
if not (is(partial[1]>0) and is(partial[2]>0)) then
    error "the partial reference must include both physical components"
end if:
printf("PASS horizontal cylinder pressure traces and symmetric slab Hessian\n"):
