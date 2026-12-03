# All rows are evaluated on dyadic chart coordinates shared by FP32 and FP64.
# The receipt generator sets profileName and may override the probe list.
read "maple/disc_inventory_reference.mpl":
Digits := 120:
with(DiscInventoryReference):
if not assigned(profileName) then profileName:="Wendland2" end if:
if not assigned(points) then
    points := [[1/4,0],[1,0],[1,1/1048576],[2,1/2],[3/4,5/4],[1/4,3/8],[3/4,7/8],[1,3/8],
               [1/2,1/2],[2,2],[2,9/4],[4,63/16],[1,31/16],[1,2],[1,17/8]]:
end if:
gate := [3/5,4/5]:
for pt in points do
    R,d := op(pt):
    B := (p,i,j) -> Bulk(R,d,profileName,p,i,j):
    G := (i,j) -> Bulk(R,d,profileName,"Wr/r^3",i,j,gate):
    L := (i,j) -> B("Wrr",i,j)-B("K1",i,j):
    Lxx := L(2,0): Lyy := L(0,2):
    A := (p,i,j) -> Arc(R,d,profileName,p,i,j,0,Pi/2):
    C := (p,i,j) -> Cutoff(R,d,profileName,p,i,j):
    vol := [B("W",0,0),B("W",1,0),B("K1",0,0),B("K1",2,0),B("K1",0,2),
            B("Wrr",0,0),L(1,0),Lxx,Lyy,Lxx+Lyy]:
    ten := [B("Wr/r^3",2,0),B("Wr/r^3",0,2),B("Wr/r^3",1,1),
            B("Wrr/r^2",2,0),B("Wrr/r^2",0,2),B("Wrr/r^2",1,1),G(2,0),G(0,2),G(1,1)]:
    surf := [A("unit",0,0)/R,A("unit",0,0),A("unit",1,0),A("unit",0,1),
             A("W",0,0),A("W",1,0),A("W",0,1),3/Pi*A("cone",0,0),
             B("coneK1",1,0),B("coneK1",0,1),B("unit",0,0),Bulk(R,d,profileName,"unit",0,0,gate),
             C("unit",0,0),C("W",0,0),C("W",1,0),C("W",0,1),
             C("K1",0,0),C("K1",1,0),C("K1",0,1),-4/5*C("K1",1,0)+3/5*C("K1",0,1)]:
    if is(evalf[80](surf[12]) < -1e-55) or
       is(evalf[80](surf[12]) > evalf[80](Pi/2)+1e-55) then
        error "gated area outside half-support %1",pt
    end if:
    for family in ["volume","tensor","surface"] do
        values:=table(["volume"=vol,"tensor"=ten,"surface"=surf])[family]:
        for j to nops(values) do
            low:=evalf[70](values[j]): high:=evalf[105](values[j]):
            if not type(high,realcons) or not type(low,realcons) or
               abs(high-low)>10^(-45)*max(1,abs(high)) then
                error "unresolved reference %1 %2 %3 %4",pt,family,j,values[j]
            end if:
            printf("REF %s %a %a %s %d %.26e\n",profileName,R,d,family,j-1,high);
        end do:
    end do:
end do:
# At this partial intersection both complementary cuts carry signal.
R:=3/4: d:=7/8:
for ij in [[2,0],[0,2],[1,1]] do
    pos:=Bulk(R,d,profileName,"Wr/r^3",op(ij),gate):
    neg:=Bulk(R,d,profileName,"Wr/r^3",op(ij),[-3/5,-4/5]):
    whole:=Bulk(R,d,profileName,"Wr/r^3",op(ij)):
    if abs(evalf[70](pos+neg-whole))>1e-50 then error "cut partition failed %1",ij end if:
end do:
printf("PASS Disc inventory reference %s\n",profileName):
