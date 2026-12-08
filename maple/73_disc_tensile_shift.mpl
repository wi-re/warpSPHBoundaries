# Stationary circular wall. The radial component is positive out of the solid.
restart:
read "maple/moment_reference.mpl":
Digits := 150:

# Dimensionless R and dist. Project the physical-arc normal using
# cos(phi)=(dist^2+R^2-q^2)/(2*dist*R) on either half of the circle.
radial := proc(K,H,R,dist,p)
    local a,b,u,spec,w,P,j,S;
    a:=abs(dist-R); b:=dist+R; u:=min(1,b);
    if dist=0 or R=0 or a>=u then return 0 end if;
    spec:=profiles[K]; w:=spec[3](q,1/2);
    P:=expand((dist^2+R^2-q^2)*w^p);
    S:=add(coeff(P,q,j)*evalf(MomentReference:-circlePower(j,a,u,a^2,b^2)),
           j=0..degree(P,q));
    return -spec[1]*S/(p*H*dist);
end proc:

H:=1/16: R:=4:
for K in ["Wendland2","Wendland4"] do
    spec:=profiles[K]; w:=spec[3](q,1/2);
    slope:=factor(-w^4*diff(w,q));
    if K="Wendland4" then
        if simplify(slope-(56/3)*q*(1+5*q)*(1-q)^29*(1+6*q+35*q^2/3)^4)<>0 then
            error "C4 shell weight"
        end if;
    end if;
    # Independent query-centred volume check: dist=R=1/2, chord q*sqrt(1-q^2).
    P:=expand(-q*slope);
    shell:=spec[1]/H*add(coeff(P,q,j)*Beta((j+1)/2,3/2),j=0..degree(P,q));
    if abs(evalf(radial(K,H,1/2,1/2,5)-shell))>10^(-90) then error "shell vs arc" end if;
    if radial(K,H,R,0,5)<>0 or radial(K,H,R,R-1,5)<>0 or radial(K,H,R,R+1,5)<>0 then
        error "centre or tangency"
    end if;
    for gapdx in [-1/2,0,1/2,1,2,3] do
        dist:=R+gapdx/4;
        G:=evalf(radial(K,H,R,dist,1)); T:=evalf(radial(K,H,R,dist,5));
        if not (G<T and T<0) then error "radial sign or size" end if;
        if K="Wendland4" then
            qref:=1/(4*(2171239/1000000));
            ratio:=T/(4*subs(q=qref,w)^4*G);
            printf("C4 gap/dx=%g G_radial=%.12g T_radial=%.12g scaled_ratio=%.12g\n",
                   evalf(gapdx),G,T,ratio);
        end if;
    end do;
end do:
printf("PASS disc tensile shift, C2 and C4 arc, contact-shell identity and wake signs\n"):
quit:
