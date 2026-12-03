# Physical disc geometry with query offsets given in world coordinates.
# obstaclePair has R=1/4 and h=1/16 at its configured resolution.
read "maple/moment_reference.mpl":
Digits := 120:
if not assigned(profileName) then profileName := "Wendland4" end if:
h := 1/16:
probes := [[1/4,21/128,28/128],[1/4,-21/128,28/128],
           [1/4,25/128,0],[1/4,0,25/128],[1/4,0,0],
           [3/128,0,0],[3/128,3/2^23,4/2^23]]:
for i to nops(probes) do
    R,x,y := op(probes[i]):
    M := (p,a) -> MomentReference:-Moment(["disc",[0,0],R],[x,y],h,profileName,p,a):
    L := a -> M("Wrr",a)-M("K1",a):
    Lxx := L([2,0]): Lyy := L([0,2]):
    vals := [Lxx,L([1,1]),Lyy,Lxx+Lyy,
             M("Wrr/r^2",[2,0])+M("Wr/r^3",[0,2]),
             M("Wrr/r^2",[1,1])-M("Wr/r^3",[1,1]),
             M("Wrr/r^2",[0,2])+M("Wr/r^3",[2,0])]:
    for j to nops(vals) do
        low := evalf[70](vals[j]): high := evalf[105](vals[j]):
        if not type(high,realcons) or not type(low,realcons) or
           abs(high-low)>10^(-45)*max(1,abs(high)) then
            error "unresolved world reference %1 %2", i,j
        end if:
        printf("WORLD %a %a %a %a %d %.26e\n",R,x,y,h,j-1,high)
    end do:
end do:
printf("PASS Disc world moments %s\n",profileName):
