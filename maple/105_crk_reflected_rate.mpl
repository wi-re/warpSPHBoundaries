# Independent fixed-basis solve on the fourth reflected shock midpoint.
restart:
read FileTools:-JoinPath([FileTools:-ParentDirectory(__FILE__),"crk_interval_terms.mpl"]):
read FileTools:-JoinPath([FileTools:-ParentDirectory(__FILE__),"crk_trace_terms.mpl"]):
Digits := 36:
caseName,precision,edges,data := JSON:-ParseFile(getenv("CRK_RATE"))[]:
check("shock comparison",caseName,"shockReflection"):
check("registered gas rows",nops(data),368):
gas := map(row -> map(decode,row),data):
eps := ifelse(precision="float32",2^(-23),2^(-52)):
# Explicit physical image positions, no solver adjacency or RK factors.
donors := [seq([j,gas[j][1],gas[j][4]],j=1..nops(gas))]:
for edge in edges do
    b,e := map(decode,edge)[]:
    for j to nops(gas) do
        y := 2*b-gas[j][1]:
        if min(b,e)<=y and y<=max(b,e) then
            donors := [op(donors),[j,y,-gas[j][4]]]:
        end if:
    end do:
end do:
read FileTools:-JoinPath([FileTools:-ParentDirectory(__FILE__),"crk_reflected_basis.mpl"]):
reference := proc(i)
    local a,da,C,Vmass,Vvol,D,entry,r,w,dw,j,donor,phi,grad,rho,rate,dr,ds;
    a,da,C := fixedBasis(i)[];
    Vmass,Vvol,D := 0,0,0;
    for entry in C do
        r,w,dw,donor := entry[];
        j := donor[1];
        phi,grad := shape(a,da,r,w,dw)[];
        Vmass,Vvol := Vmass+phi*gas[j][3],Vvol+phi*volume(j);
        D := D+grad*(donor[3]-gas[i][4]);
    end do;
    rho := Vmass/Vvol;
    rate := -rho*D;
    dr := abs(rho-gas[i][5])/rho;
    # Initial sound speed of state 2 is sqrt(gamma p2/rho2).
    ds := abs(rate-gas[i][6])/(rho*200*sqrt((7/5)*(9/2)/(8/3)));
    printf("%d,%.14g,%.14g,%.8g,%.8g\n",i,evalf(rho),evalf(rate),evalf(dr),evalf(ds));
    check(["density",i],evalb(dr<96*eps),true);
    check(["density rate",i],evalb(ds^2<(96*eps)^2),true);
    if i=1 then check("resolved recession",evalb(rate< -50*rho),true) end if;
end proc:
# The third query receives an image outside its own gather support.
sep := gas[1][1]+gas[3][1]-2*decode(edges[1][1]):
check("nonzero scatter beyond gather radius",evalb(gas[3][2]<sep and sep<gas[1][2]),true):
printf("row,density,rate,relative_density_error,rate_error_over_acoustic_scale\n"):
for i to 5 do reference(i) end do:
printf("PASS independent exact density and rate at the receding shock face\n"):
