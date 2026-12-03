# Scalar surface moments for constant, affine and tested affine wall fields.
restart:
read "maple/capped_flux_euler_export.mpl":
read "maple/cap_trace_reference.mpl":
Digits:=80:

check := proc(label,a,b)
    if not is(simplify(a-b)=0) then error "%1: %2 differs from %3",label,a,b end if;
end proc:
onAxis := (a,face)->CappedFluxReference:-Surface(0,1/8,[-1/4,3/8],a,"geometry",face)[1]:
check("coaxial side area",onAxis([0,0,0],"side"),5*Pi/32):
check("coaxial side xx",onAxis([2,0,0],"side"),5*Pi/4096):
check("coaxial cap yy",onAxis([0,2,0],"upper"),Pi/16384):
check("signed bottom z",onAxis([0,0,1],"lower"),-Pi/256):
check("offset full footprint",CappedFluxReference:-Surface(1/4,2,[0,1/2],[2,0,0],"geometry","upper")[1],9*Pi/64):
check("disjoint cap",CappedFluxReference:-Surface(2,1,[0,1/2],[0,0,0],"geometry","lower")[1],0):

d:=3/4: R:=1/2: caps:=[0,1/2]:
for kernelName in kernelNames do
    for face in ["side","lower","upper"] do
        for a in [[0,0,0],[1,0,0],[0,0,1],[2,0,0],[0,2,0],[1,0,1],[0,0,2]] do
            termName:=cat(face,"-",sprintf("%d%d%d",op(a)));
            rows:=CappedFluxReference:-Surface(d,R,caps,a,kernelName,face);
            CappedFluxEulerExport:-PrintRequest("mixed",kernelName,termName,rows);
        end do;
        if face<>"side" then
            c:=`if`(face="lower",caps[1],caps[2]);
            capCheck:=evalf(capTrace(kernelName,R,d,abs(c)));
            if abs(Im(capCheck))>10^(-60) then error "nonreal independent cap trace" end if;
            printf("REF mixed %s %s-000 %.70e\n",kernelName,face,Re(capCheck));
        end if;
    end do;
end do:
printf("PASS physical side and cap surface moments at unit support\n"):
