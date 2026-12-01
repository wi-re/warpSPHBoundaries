# Exact finite Bernstein weights for the Wendland tangential first moment.
restart:
read "maple/kernel_profiles.mpl":

Check := proc(label, difference)
    if normal(expand(difference))<>0 then error "failed %1",label end if;
end proc:

Verify := proc()
    local spec,kernel,m,c2,c3,c4,radial_profile,P,p,k,j,weight,a,r,t,width;
    for spec in [["Wendland2",4,4,0,0],["Wendland4",6,6,35/3,0],["Wendland6",8,8,25,32]] do
        kernel,m,c2,c3,c4 := op(spec);
        radial_profile := profiles[kernel];
        P := r+c2*r^2+c3*r^3+c4*r^4;
        Check("positive Wendland factorization",r*radial_profile[3](r,1/2)-(1-r)^m*P);

        p := [a*(1+a*(c2+a*(c3+a*c4))),
              width*(1+a*(2*c2+a*(3*c3+4*a*c4))),
              width^2*(c2+a*(3*c3+6*a*c4)),
              width^3*(c3+4*a*c4),
              width^4*c4];
        Check("positive interval coefficients",subs(r=a+width*t,P)-add(p[j+1]*t^j,j=0..4));

        for k from 0 to m do
            weight := 1/(m+1);
            for j from 0 to 4 do
                Check("integrated Bernstein basis",weight-
                    int(expand(binomial(m,k)*t^(k+j)*(1-t)^(m-k)),t=0..1));
                weight := weight*(k+j+1)/(m+j+2);
            end do;
        end do;
    end do;
end proc:

Verify():

printf("PASS positive Wendland factors, interval coefficients and exact Bernstein weights\n"):
quit:
