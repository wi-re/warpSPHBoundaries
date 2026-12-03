# Symbolic verification of the general ungated capped-cylinder flux reduction.
restart:
read "maple/kernel_profiles.mpl":
read "maple/cylinder_reference.mpl":

check := proc(tag,residual)
    local value;
    value:=simplify(residual);
    if not evalb(value=0) then error "%1: %2",tag,value end if;
end proc:

# Test the radial divergence and origin exponent for actual profiles,
# independently of the side and cap primitives.
profileMonomials:={}:
for kernelName in kernelNames do
    lo:=0;
    for hi in profiles[kernelName][2] do
        w:=expand(profiles[kernelName][3](r,(lo+hi)/2));
        if lo=0 and coeff(w,r,1)<>0 then error "nonregular centre %1",kernelName end if;
        for f in [[0,0,1],[0,-2,-n],[0,-2,n*(n-1)],
                  [0,-2,n*(n+1)],[2,-4,n],[2,-4,n*(n-1)],[2,-4,n*(n-2)]] do
            base,radialShift,multiplier:=op(f);
            for powerIndex from 0 to degree(w,r) do
                if coeff(w,r,powerIndex)*subs(n=powerIndex,multiplier)=0 then next end if;
                for m from base to base+2 do
                    p:=powerIndex+radialShift;
                    if m+p+3<=0 or (lo=0 and m+p<0) then
                        error "nonintegrable flux power %1 %2 %3",kernelName,m,p;
                    end if;
                    profileMonomials:=profileMonomials union {[m,p]};
                end do;
            end do;
        end do;
        lo:=hi;
    end do;
end do:
profileMonomials:=profileMonomials union {[0,0],[0,1],[1,-1],[2,-3]}:
for pair in profileMonomials do
    m,p:=op(pair);
    # The additive constant enforces continuity with the preceding knot.
    primitive:=anchor+(r^(m+p+3)-ell^(m+p+3))/(m+p+3);
    J:=primitive*r^(-m-3);
    check("radial divergence",r*diff(J,r)+(m+3)*J-r^p);
    check("continuous radial prefix",subs(r=ell,primitive)-anchor);
    check("constant exterior prefix",r*diff(anchor*r^(-m-3),r)+(m+3)*anchor*r^(-m-3));
    for j from 0 to floor(m/2) do
        if 2*j-m-1>=0 then error "exterior cap resonance" end if;
    end do;
end do:

# Verify that the shared axial primitive has a single possible
# transcendental atom, and that it occurs linearly, for every spatial
# and radial power needed here including the exterior continuation.
axialCount:=0:
for k from 0 to 4 do
    for p from -7 to 11 do
        A:=CylinderReference:-AxialPrimitive(k,p,u,z);
        check("signed axial monomial",simplify(diff(A,z)-z^k*(u+z^2)^(p/2)) assuming u>0,z::real);
        atoms:=indets(A,specfunc(anything,arcsinh))
               union indets(A,specfunc(anything,arctan))
               union indets(A,specfunc(anything,ln));
        if nops(atoms)>1 then error "more than one axial seed %1 %2",k,p end if;
        if nops(atoms)=1 then
            B:=subs(atoms[1]=logAtom,A);
            if not type(B,polynom(anything,logAtom)) or degree(B,logAtom)>1 then
                error "nonlinear axial seed %1 %2",k,p;
            end if;
        end if;
        axialCount:=axialCount+1;
    end do;
end do:

# Fixed-cap signed log arguments and spherical half-angle chart.
check("fixed cap rationalized log",normal((t+c)^2/(t^2-c^2)-(t+c)/(t-c))):
check("fixed cap atan derivative",
    diff(ln((s+I*c)/(s-I*c))/(2*I),s)-diff(arctan(c/s),s)):
Z:=2*K*t/(1+t^2): S:=K*(1-t^2)/(1+t^2):
check("spherical chart",S^2+Z^2-K^2):
check("spherical asinh argument",(K+Z)/S-(1+t)/(1-t)):
check("spherical atan argument",(S+I*Z)/(S-I*Z)-((1+I*t)/(1-I*t))^2):
check("spherical log seed derivative",
      diff(ln((1+t)/(1-t)),t)-2/(1-t^2)):

# Reflected rim measure, cap angular derivative, and transverse moments.
a:=(d-R)^2: b:=(d+R)^2: discriminant:=(u-a)*(b-u):
v:=(u+d^2-R^2)/(2*d*sqrt(u)):
check("transverse discriminant",1-v^2-discriminant/(4*d^2*u)):
check("cap angle derivative numerator",
      2*d*sqrt(u)*diff(v,u)-(u-d^2+R^2)/(2*u)):
for i from 0 to 4 do
    for j from 0 to 4-i do
        A:=CylinderReference:-AngularMoment(i,j,theta);
        if irem(j,2)=1 then
            check("transverse reflection",A);
        else
            check("transverse angular derivative",diff(A,theta)-2*cos(theta)^i*sin(theta)^j);
            if irem(i,2)=1 then
                check("odd angular mean",subs(theta=Pi,A));
            else
                check("even angular mean",subs(theta=Pi,A)
                      -2*Pi*factorial(i)*factorial(j)/(4^((i+j)/2)*factorial(i/2)*factorial(j/2)*factorial((i+j)/2)));
            end if;
        end if;
    end do;
end do:

# Independent Cartesian polynomial integration in a translated cylinder
# fully within support. Boundary flux uses its physical side and caps.
offset:=1/4: radius:=1/8: lower:=-1/4: upper:=3/8:
for ind in [[0,0,0],[1,0,0],[0,0,1],[2,0,0],[1,0,1],[0,2,1],[2,0,2]] do
    i,j,k:=op(ind); m:=i+j+k;
    for p in [0,2,4] do
        sample:=expand((offset+rho*cos(phi))^i*(rho*sin(phi))^j*z^k*
                       ((offset+rho*cos(phi))^2+(rho*sin(phi))^2+z^2)^(p/2));
        volume:=int(int(int(rho*sample,phi=0..2*Pi),rho=0..radius),z=lower..upper);
        side:=int(int(expand(radius*(radius+offset*cos(phi))*subs(rho=radius,sample)),
                      phi=0..2*Pi),z=lower..upper);
        caps:=int(int(expand(rho*(upper*subs(z=upper,sample)-lower*subs(z=lower,sample))),
                      phi=0..2*Pi),rho=0..radius);
        check("translated-cylinder flux",volume-(side+caps)/(m+p+3));
    end do;
end do:
printf("PASS ungated radial flux, %d radial power pairs and %d signed axial primitives\n",
       nops(profileMonomials),axialCount):
