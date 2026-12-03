# Exact-input unit-support controls for the assembled capped-cylinder terms.
restart:
Digits:=90:
read "maple/capped_flux_euler_export.mpl":

kernel:="Wendland2":
terms:=[["occupancy","W",[0,0,0]],["gradient-x","K1",[1,0,0]],
        ["laplacian","L",[0,0,0]]]:
controls:=[["mixed",1/2,3/4,0,1/2],
           ["two-caps",3/4,1/2,-3/4,1/2],
           ["two-caps-tangent",3/4,1/4,-7/8,3/8],
           ["interior-offset",3/4,1/2,-9/8,1/8],
           ["outside-one-cap",3/4,1,-13/8,-3/8],
           ["log-period-gap",9/16,11/16,0,1/16],
           ["coaxial",1/2,0,-1/4,1/2],
           ["radius-8-inside",8,31/4,-1,1], ["radius-8-outside",8,33/4,-1,1],
           ["radius-128-inside",128,511/4,-1,1], ["radius-128-outside",128,513/4,-1,1]]:
for control in controls do
    caseName,R,d,lower,upper:=op(control);
    printf("GEOMETRY %s %a %a %a %a\n",caseName,R,d,lower,upper);
    for entry in terms do
        term,family,alpha:=op(entry);
        answer:=CappedFluxReference:-DetailedFlux(d,R,[lower,upper],alpha,
                    CappedFluxReference:-Kernel(kernel,family));
        CappedFluxEulerExport:-PrintRequest(caseName,kernel,term,answer);
    end do;
end do:

# The wall has no cylindrical side inside the support in these cases.
# Integrate horizontal slices exactly, using s ds = r dr at fixed z.
radialKernel:=21/(2*Pi)*(1-r)^4*(1+4*r):
lap:=expand(diff(radialKernel,r$2)+2*diff(radialKernel,r)/r):
for control in [["ball",2,1/4,-2,2],["plane",2,1/4,-2,-1/4]] do
    caseName,R,d,lower,upper:=op(control);
    printf("GEOMETRY %s %a %a %a %a\n",caseName,R,d,lower,upper);
    for entry in [["occupancy",radialKernel],["gradient-x",0],["laplacian",lap]] do
        term,f:=op(entry);
        slice:=2*Pi*int(expand(r*f),r=-z..1);
        answer:=int(slice,z=-1..min(0,upper));
        if upper>0 then answer:=answer+int(subs(z=-z,slice),z=0..1) end if;
        CappedFluxEulerExport:-PrintRequest(caseName,kernel,term,[simplify(answer),[]]);
    end do;
end do:
printf("GEOMETRY disjoint 1/2 7/4 0 1/2\n"):
for entry in terms do
    CappedFluxEulerExport:-PrintRequest("disjoint",kernel,entry[1],[0,[]]);
end do:
printf("PASS assembled capped Wendland2 exact-input reference\n"):
