# Independent flux reductions on normalized, binary-exact geometries for all profiles.
restart:
Digits:=90:
read "maple/capped_flux_euler_export.mpl":
read "maple/kernel_profiles.mpl":
# Double the derivative of atan(lambda*Y) with respect to v in the
# Legendre measure and decompose the resulting rational function.
nprime := -l*(n-m)/(n+l):
lambda2 := (n-m)/(1+l/n):
Y2 := v*(1-l*v)/(1+m*v):
density2 := v*(1-l*v)*(1+m*v):
numerator := 1-2*l*v-l*m*v^2:
denominator := (1+n*v)*(1+nprime*v):
if normal(density2*diff(Y2,v)^2/(Y2*(1+lambda2*Y2)^2)
          -(numerator/denominator)^2)<>0
   or normal(numerator/denominator-m*(l+n)/(n*(n-m))
             -(l+n)/(n*(1+n*v))+(l+m)/((n-m)*(1+nprime*v)))<>0 then
    error "reciprocal characteristic differential failed";
end if:
for control in [["whole",1/4,1/8,-1/4,3/8],["tangent",3/4,1/4,-7/8,3/8],
                ["mixed",1/2,3/4,0,1/2],["large",8,33/4,-1/4,1/2],
                ["near-wall",3/4,3/4+2^(-20),0,1/2],["near-axis",3/4,2^(-24),0,1/2]] do
    caseName,R,d,lo,hi:=op(control):
    printf("GEOMETRY %s %a %a %a %a\n",caseName,R,d,lo,hi):
    selected:=kernelNames:
    if caseName in {"near-wall","near-axis"} then selected:=["Wendland2"] end if:
    for kernel in selected do
        for entry in [["occupancy","W",[0,0,0]],["gradient-x","K1",[1,0,0]],["laplacian","L",[0,0,0]]] do
            answer:=CappedFluxReference:-DetailedFlux(d,R,[lo,hi],entry[3],
                                                      CappedFluxReference:-Kernel(kernel,entry[2])):
            CappedFluxEulerExport:-PrintRequest(caseName,kernel,entry[1],answer):
        end do:
    end do:
end do:
printf("PASS capped solid controls\n"):
