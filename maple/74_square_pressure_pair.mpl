# Continuum traction for the cell-centred square tank and its square obstacle.
# The normal points out of the fluid. Side lengths follow from the aligned
# 63-cell tank and 15-cell obstacle, with dx=1/64 and unit depth.
restart:
dx := 1/64:
for field in [[constant,0,0],[x,1,0],[y,0,1],[oblique,1,-1/2]] do
    for body in [[obstacle,15*dx,-1],[box,63*dx,1]] do
        side := body[2]:
        points := [[-side/2,-side/2],[side/2,-side/2],[side/2,side/2],[-side/2,side/2]]:
        for k to 4 do
            a := points[k]:
            b := points[irem(k,4)+1]:
            tx := b[1]-a[1]:
            ty := b[2]-a[2]:
            p := 5+field[2]*(a[1]+t*tx)+field[3]*(a[2]+t*ty):
            fx := int(body[3]*ty*p,t=0..1):
            fy := int(-body[3]*tx*p,t=0..1):
            printf("%a %a %d %.16e %.16e\n",field[1],body[1],k,evalf[25](fx),evalf[25](fy)):
        end do:
    end do:
end do:
quit:
