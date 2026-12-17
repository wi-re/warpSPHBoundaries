# Exact disc tensile gradient for tests/test_disc_tensile_gradient.py.
#
# For a query x with support H and W = C/H^2 w(|x-y|/H), w(0) = 1,
#   T = int_disc (W/W(0,H))^4 grad_x W dy = -C/(5H) int_(arc within support) n w(r)^5 ds,
# with n the outward normal of the solid. `radial` returns the component
# of T along x - centre, from the exact arc moments of MomentReference's
# circlePower. p = 1 gives the kernel gradient G with the same projection.
# Reading this file runs its identity checks; the PASS line prints only
# after all of them. A Maple error at top level does not stop the script.
Digits := 150:

read FileTools:-JoinPath([FileTools:-ParentDirectory(__FILE__), "moment_reference.mpl"]):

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

# Vector T at query x for a disc with this centre and signed radius. A
# negative radius is the exterior of the circle: T over the whole support
# vanishes, so the exterior gives the opposite of the disc.
discTensile := proc(K,x,H,centre,radius)
    local v,dist,d,t;
    v := x -~ centre; dist := sqrt(v[1]^2+v[2]^2);
    if dist=0 then return [0,0] end if;
    # Keep exact rational distances at the contact and tangency probes.
    d := dist/H;
    if not type(d,rational) then d := evalf(d) end if;
    t := evalf(signum(radius)*radial(K,H,abs(radius)/H,d,5)/evalf(dist));
    # A floating distance leaves a signed zero imaginary part in the
    # elliptic endpoint values; anything larger is a branch error.
    if Im(t)<>0 then error "complex tensile radial %1",t end if;
    t := Re(t);
    return evalf([t*v[1],t*v[2]]);
end proc:

checkDiscTensile := proc()
    local H,R,K,spec,w,slope,P,shell,j,gapdx,dist,G,T,exact,qref,ratio;
    H:=1/16; R:=4;
    for K in ["Wendland2","Wendland4"] do
        spec:=profiles[K]; w:=spec[3](q,1/2);
        slope:=factor(-w^4*diff(w,q));
        if K="Wendland2" then
            if degree(expand(w^5),q)<>25 or simplify(slope-20*q*(1-q)^19*(1+4*q)^4)<>0 then
                error "C2 fifth power or shell weight"
            end if;
        else
            if degree(expand(w^5),q)<>40 or
               simplify(slope-(56/3)*q*(1+5*q)*(1-q)^29*(1+6*q+35*q^2/3)^4)<>0 then
                error "C4 fifth power or shell weight"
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
            # The p = 1 projection is MomentReference's exact disc gradient.
            exact:=evalf(MomentReference:-Gradient(["disc",[0,0],R*H],[dist*H,0],H,K));
            if abs(exact[1]-G)>10^(-80)*abs(G) or exact[2]<>0 then error "gradient projection" end if;
            if K="Wendland4" then
                qref:=1/(4*(2171239/1000000));
                ratio:=T/(4*subs(q=qref,w)^4*G);
                printf("C4 gap/dx=%g G_radial=%.12g T_radial=%.12g scaled_ratio=%.12g\n",
                       evalf(gapdx),G,T,ratio);
            end if;
        end do;
    end do;
    printf("PASS disc tensile shift, C2 and C4 arc, contact-shell identity, gradient projection and wake signs\n");
end proc:
checkDiscTensile():
