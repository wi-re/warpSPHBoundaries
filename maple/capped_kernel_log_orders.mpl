# Highest logarithmic order for each compact layer of the three solid operators.
restart:
read "maple/kernel_profiles.mpl":
read "maple/cylinder_reference.mpl":

logCoefficient:=proc(P)
    local n,axial;
    # r^-1 in W'/r is possible for an individual truncated-power layer.
    axial:=add(coeff(expand(r*P),r,n+1)*CylinderReference:-AxialPrimitive(0,n,u,z),
               n=-1..degree(expand(r*P),r)-1);
    return coeff(expand(subs(arcsinh(z/sqrt(u))=L,axial)),L,1);
end proc:

for kernel in kernelNames do
    knots:=profiles[kernel][2]; outside:=0;
    for i from nops(knots) by -1 to 1 do
        H:=knots[i]; lo:=0;
        if i>1 then lo:=knots[i-1] end if;
        inside:=expand(profiles[kernel][3](r,(lo+H)/2));
        W:=expand(inside-outside); outside:=inside;
        Q:=expand(int(s^2*subs(r=s,W),s=0..r)/r^3);
        orders:=[seq(degree(expand((v0+v1*T)*subs(u=a+w*T,logCoefficient(P))),T),
                     P in [Q-subs(r=H,Q),W,diff(W,r)/r])];
        oddDegree:=max(seq(`if`(coeff(W,r,n)<>0,n,-1),n=1..degree(W,r),2));
        if orders<>[(oddDegree+3)/2,(oddDegree+3)/2,(oddDegree+1)/2] then
            error "unexpected log degree %1 at %2: %3",kernel,H,orders;
        end if;
        printf("%s knot=%a highest odd radial power=%d orders=%a\n",kernel,H,oddDegree,orders);
    end do;
end do:
printf("PASS all capped-cylinder log orders\n"):
