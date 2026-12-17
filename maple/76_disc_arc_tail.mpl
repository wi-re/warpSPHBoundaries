# Independent coefficient audit for the normalized disc Carlson chart.
# Run from the checkout root with maple/verify_scripts.sh. To include measured
# chart rows, set DISC_ARC_CHARTS to a CSV with case,rho,distance,q,knot,A,Y,Z
# and DISC_ARC_PRECISION to 32 or 64. Rational columns use exact fractions.
restart:
read "maple/moment_reference.mpl":

# For v=A/(T+A), the measure including one factor v is
# sqrt(v) dv/[2 sqrt((A+(1-A)v)(1+(Y-1)v)(1+(Z-1)v))].
# Return RF and its monomial moments in v using the Legendre endpoint.
# At A=0, the runtime stores zero as an unused RF value. RF itself diverges
# and only the vanishing limit of a*RF enters the physical contractions.
LegendreMoments := proc(A,Y,Z,N)
    local v,L,u,k,i,j,m,x,y,h,k2,n,g,c,raw,moments,lo,boundary,rf,F,E,D;
    if A=0 then
        # The v factors cancel. Integrate the remaining quadratic analytically.
        g:=expand((1+(Y-1)*v)*(1+(Z-1)*v));
        c:=degree(g,v);
        if c=0 then return 0,[seq(1/(2*k+2),k=0..N)] end if;
        if c=1 then
            moments[0]:=1/(sqrt(evalf(subs(v=1,g)))+1);
        else
            D:=evalf(sqrt(discrim(g,v)));
            moments[0]:=(arcsin(evalf(coeff(g,v,1))/D)
                      -arcsin(evalf(2*coeff(g,v,2)+coeff(g,v,1))/D))
                      /(2*sqrt(evalf(-coeff(g,v,2))));
        end if;
        for k from 1 to N do
            j:=k-c+1;
            if j < 0 then next end if;
            lo:=`if`(j=0,1,0);
            raw[j]:=expand(g*diff(v^j,v)+diff(g,v)*v^j/2);
            moments[k]:=(evalf((sqrt(subs(v=1,g))-lo)/2)
              -add(coeff(raw[j],v,i)*moments[i],i=j-1..k-1))/coeff(raw[j],v,k);
        end do;
        return 0,[seq(moments[k],k=0..N)];
    end if;

    x:=A*Y; y:=A*Z;
    # Separate A and Z rounding can put y above one. Exchange that ordinary
    # argument with the unit argument and rescale by Carlson homogeneity.
    if y>1 then
        rf,raw[0]:=LegendreMoments(A/y,Y,1/A,N);
        return rf/sqrt(evalf(y)),raw[0] /~ sqrt(evalf(y));
    end if;
    h:=1-x;
    if h=0 then
        if y<>1 or A<>1 then error "unexpected collapsed chart %1",[A,Y,Z] end if;
        return 1,[seq(1/(2*k+3),k=0..N)];
    end if;
    k2:=(1-y)/h;
    g:=u*(1-u)*(1-k2*u);
    F:=evalf(EllipticF(sqrt(h),sqrt(k2)));
    E:=evalf(EllipticE(sqrt(h),sqrt(k2)));
    rf:=F/sqrt(evalf(h));
    # With u=h/(T+1), each v is A*u/(h-(1-A)*u). At A=1 this
    # is just u/h, so ordinary powers from F and E suffice.
    if A=1 then
        moments[0]:=F;
        c:=degree(g,u);
        if c=3 then moments[1]:=(F-E)/k2 end if;
        for k from c-2 to N do
            j:=k-c+2;
            raw[j]:=expand(g*diff(u^j,u)+diff(g,u)*u^j/2);
            moments[k+1]:=(evalf(h^j*sqrt(subs(u=h,g))/2)
               -add(coeff(raw[j],u,i)*moments[i],i=max(0,j-1)..k))/coeff(raw[j],u,k+1);
        end do;
        return rf,[seq(moments[k+1]/(h^(k+1)*sqrt(evalf(h))),k=0..N)];
    end if;

    # L=1-n*u and v=(A/(1-A))*(1/L-1).
    # Differentiate sqrt(g)*L^(1-j). Its endpoint value relates the
    # jth inverse power of L to the preceding three. If g vanishes at
    # L=0, use its first nonzero coefficient in the same identity.
    n:=(1-A)/h;
    g:=expand(g);
    raw[-1]:=F-n*`if`(k2=0,(F-evalf(sqrt(h*(1-h))))/2,(F-E)/k2);
    raw[0]:=F;
    raw[1]:=evalf(EllipticPi(sqrt(h),n,sqrt(k2)));
    c:=expand(subs(u=(1-L)/n,g));
    m:=ldegree(c,L);
    boundary:=evalf(sqrt(subs(u=h,g)))/n;
    for k from 2 to N+1 do
        j:=k+m;
        raw[k]:=(boundary*A^(1-j)
            -add((2*(j-1)-i)*coeff(c,L,i)*raw[j-i],i=m+1..degree(c,L)))
            /((2*(j-1)-m)*coeff(c,L,m));
    end do;
    return rf,[seq((A/(1-A))^(k+1)*add(binomial(k+1,i)*(-1)^(k+1-i)*raw[i],i=0..k+1)
                      /sqrt(evalf(h)),k=0..N)];
end proc:

# The independent reference coefficients are power moments and moments of
# Chebyshev U_k. The latter generate 1/(1-2*z*t+t^2).
Coefficients := proc(moments,N,cheb,t)
    local f,v,k,j,i;
    for k from 0 to N do
        f:=expand(`if`(cheb,orthopoly:-U(k,2*v-1),(2*v-1)^k));
        j[k]:=add(coeff(f,v,i)*moments[i+1],i=0..k);
    end do;
    return add(j[k]*t^k,k=0..N);
end proc:

# Cross-check the chart moments without its Legendre recurrence. The
# independent geometry reference integrates r^j over the physical arc.
PhysicalMoments := proc(rho,d,q,N)
    local a,b,s,k,j,r,P,raw,u,lo,rim,lower,rf;
    a:=abs(rho-d); b:=rho+d;
    s:=sqrt((q^2-a^2)/(b^2-a^2));
    lo:=`if`(a=0,0,-1);
    for k from lo to 1 do
        raw[k]:=evalf(MomentReference:-circlePower(k,a,q,a^2,b^2));
    end do;
    rim:=evalf(sqrt((q^2-a^2)*(b^2-q^2)));
    for k from 2 to N do
        lower:=`if`(k>2 and a>0,(k-2)*a^2*b^2*raw[k-4],0);
        raw[k]:=((k-1)*(a^2+b^2)*raw[k-2]-lower-2*q^(k-2)*rim)/k;
    end do;
    for j from 0 to N do
        P:=expand(((r-a)/(q-a))^(j+1));
        u[j]:=evalf((q+a)/(4*s)*add(coeff(P,r,k+1)*raw[k],k=lo..j));
    end do;
    rf:=`if`(a=0,0,evalf((q+a)/(4*s)*raw[-1]));
    return rf,[seq(u[j],j=0..N)];
end proc:

# Polynomial arithmetic in t modulo t^(N+1), at Maple working precision.
Truncate := (p,t,N) -> rem(expand(p),t^(N+1),t):
SeriesQuotient := proc(a,b,t,N)
    local c,k,j,b0;
    b0:=coeff(b,t,0);
    for k from 0 to N do
        c[k]:=(coeff(a,t,k)-add(coeff(b,t,j)*c[k-j],j=1..k))/b0;
    end do;
    return add(c[j]*t^j,j=0..N);
end proc:
Compose := proc(a,q,t,N)
    local k,p;
    p:=0;
    for k from N by -1 to 0 do p:=Truncate(p*q,t,N)+coeff(a,t,k) end do;
    return p;
end proc:

# Independent reconstruction of the finite RC truncation. The exact weighted
# RC sum C is the reference W poleNumerator the exact scaled RJ remainder; thus
# theta^2=4^-m determinant*(C/root_plus)^2 without the runtime S recurrence.
# The cos and sinc Taylor coefficients about theta^2 at t=0 are taken from
# their entire Maclaurin series, with 48 extra terms for decimal convergence.
RcError := proc(C,det,poleDenominator,step,t,N)
    local c,q,q0,cc,sc,k,j,ratio,e,rc;
    q:=4^(-step)*SeriesQuotient(Truncate(det*Truncate(C*C,t,N),t,N),poleDenominator,t,N);
    q0:=coeff(q,t,0);
    for k from 0 to N do
        cc[k]:=evalf(add((-1)^j*binomial(j,k)*q0^(j-k)/(2*j)!,j=k..k+48));
        sc[k]:=evalf(add((-1)^j*binomial(j,k)*q0^(j-k)/(2*j+1)!,j=k..k+48));
    end do;
    c:=Compose(add(cc[k]*t^k,k=0..N),q-q0,t,N);
    ratio:=SeriesQuotient(Compose(add(sc[k]*t^k,k=0..N),q-q0,t,N),c,t,N);
    e:=Truncate(q*Truncate(ratio*ratio,t,N),t,N);
    rc:=0;
    for k from 5 by -1 to 0 do rc:=1/(2*k+1)-Truncate(rc*e,t,N) end do;
    return Truncate(C*(Truncate(ratio*rc,t,N)-1),t,N);
end proc:

# Exact-arithmetic duplication at the constant coefficient. The old and
# proposed policies differ only in their minimum counts.
Stop := proc(A,Y,Z,floor,precision)
    local x,y,z,p,m,sx,sy,sz,lambda,hi,lo,spread,cap;
    x:=evalf(A*Y); y:=evalf(A*Z); z:=1; p:=A;
    spread:=`if`(precision=32,2^(-5),2^(-10));
    cap:=`if`(precision=32,14,22);
    for m to cap do
        sx:=sqrt(x); sy:=sqrt(y); sz:=sqrt(z);
        lambda:=sx*(sy+sz)+sy*sz;
        x:=(x+lambda)/4; y:=(y+lambda)/4; z:=(z+lambda)/4; p:=(p+lambda)/4;
        hi:=max(x,y,z,p); lo:=min(x,y,z,p);
        if m>=floor and (A=0 or hi-lo<=spread*hi) then break end if;
    end do;
    return [x,y,z,p,min(m,cap)];
end proc:

# RJ remainder with the fixed positive argument p as expansion centre.
# Expand the three square roots using the small post-duplication spreads,
# then integrate each exact monomial. The R_J integral has exponent 5/2
# before multiplying by either the deviation power or the moving pole.
RjReference := proc(x,y,z,p,w,poleDenominator,kappa,t,N)
    local u,d,g,j,k,pole,value,weighted;
    d:=[1-x/p,1-y/p,1-z/p];
    if max(seq(abs(j),j in d))>1/25 then
        error "shifted chart outside diagnostic expansion: %1",d;
    end if;
    # The ratio is below 0.04. 96 terms leave ample digits for this audit.
    g:=convert(series(mul((1-j*u)^(-1/2),j in d),u=0,96),polynom);
    pole:=1;
    value:=0;
    for k from 0 to N do
        weighted:=add(coeff(g,u,j)/(j+k+3/2),j=0..95);
        value:=value+weighted*pole;
        pole:=Truncate(pole*w/p*kappa,t,N);
    end do;
    return w/(2*p*sqrt(p))*SeriesQuotient(value,poleDenominator,t,N);
end proc:

# The degree-five expansion used by the runtime, built independently from
# the binomial weights at the moving mean and Newton's coefficient identity.
RjDegreeFive := proc(x,y,z,p,w,poleDenominator,kappa,t,N)
    local a,r,delta,s,i,j,k,h,value,pref;
    r:=p-w*kappa;
    a:=Truncate((x+y+z+2*r)/5,t,N);
    delta:=[seq(SeriesQuotient(a-k,a,t,N),k in [x,y,z,r])];
    for j from 1 to 5 do
        s[j]:=0;
        for k to 4 do
            h[k]:=`if`(j=1,delta[k],Truncate(h[k]*delta[k],t,N));
            s[j]:=s[j]+`if`(k=4,1,1/2)*h[k];
        end do;
    end do;
    h[0]:=1;
    for j from 1 to 5 do
        h[j]:=add(Truncate(h[j-i]*s[i],t,N),i=1..j)/j;
    end do;
    value:=add(h[j]/(j+3/2),j=0..5);
    pref:=convert(series(a^(-3/2),t=0,N+1),polynom);
    return w/2*SeriesQuotient(Truncate(value*pref,t,N),poleDenominator,t,N);
end proc:

TailErrors := proc(A,Y,Z,W,shifted,cheb,t,N)
    local x,y,z,p,m,w,poleDenominator,poleNumerator,det,kappa,R,errJ,errC;
    x,y,z,p,m:=op(shifted);
    w:=A*4^(-m);
    poleDenominator:=`if`(cheb,(1+t)^2,1+t);
    poleNumerator:=`if`(cheb,(1-t)^2,1-t);
    det:=expand((poleNumerator-Y*poleDenominator)*(poleNumerator-Z*poleDenominator)*(A*poleNumerator-poleDenominator));
    if A=0 then
        R:=0;
        errJ:=0;
    else
        kappa:=SeriesQuotient(poleDenominator-poleNumerator,poleDenominator,t,N);
        R:=RjReference(x,y,z,p,w,poleDenominator,kappa,t,N);
        errJ:=RjDegreeFive(x,y,z,p,w,poleDenominator,kappa,t,N)-R;
    end if;
    errC:=RcError(W-R,det,poleDenominator,m,t,N);
    return errC,errJ;
end proc:

Emit := proc(name,basis,precision,count,t,k,ref,errC,errJ)
    printf("row,%s,%s,%d,%d,%d,%.30e,%.18e,%.18e,%.18e\n",
           name,basis,precision,count,k,coeff(ref,t,k),coeff(errC,t,k),
           coeff(errJ,t,k),coeff(errC+errJ,t,k));
end proc:

FinalChebyshev := proc(W,t,N)
    return (coeff(W,t,0)+Truncate((1-t^2)*W,t,N))/2;
end proc:

# Contract the C4 fifth-power flux on the exact physical test arc.
# Independently integrate n·axis*w^5 with the original radial arc powers.
C4Contraction := proc(rho,d,q,M,errorC,errorJ,t)
    local a,b,H,r,z,radial,poly,weight,normal,k,scale,expected,ref,dC,dJ;
    a:=abs(rho-d); b:=rho+d; H:=q-a;
    r:=a+H*(1+z)/2;
    poly:=expand(r*(r+a)*(1-(r-a)/(b-a))*(1+(r-a)/(b+a))*
                 (1-r)^29*(1+5*r)*(1+6*r+35*r^2/3)^4);
    scale:=-4*(9/Pi)*rho*(56/3)*H*2*sqrt((q^2-a^2)/(b^2-a^2))/(q+a);
    ref:=0; dC:=0; dJ:=0;
    for k from 42 by -1 to 0 do
        weight:=coeff(poly,z,k)/`if`(k=0,1,2^(k-1));
        poly:=expand(poly-weight*orthopoly:-T(k,z));
        ref:=ref+weight*coeff(M,t,k);
        dC:=dC+weight*coeff(errorC,t,k);
        dJ:=dJ+weight*coeff(errorJ,t,k);
    end do;
    if poly<>0 then error "C4 polynomial degree mismatch" end if;
    radial:=profiles["Wendland4"][3](z,1/2);
    normal:=expand((d^2+rho^2-z^2)*radial^5);
    expected:=-9/(5*Pi*d)*add(coeff(normal,z,k)
             *evalf(MomentReference:-circlePower(k,a,q,a^2,b^2)),k=0..degree(normal,z));
    ref,dC,dJ:=op(evalf(scale *~ [ref,dC,dJ]));
    if abs(expected-ref)>10^(-60)*abs(expected) then
        error "C4 exact radial and Chebyshev contractions disagree";
    end if;
    return ref,dC,dJ;
end proc:

Audit := proc(name,A,Y,Z,precision,physical,withTails)
    local N,D,d,rf,mom,mom2,P,W,t,n,kind,old,new,count,shifted,errC,errJ,unit;
    local coefficient,reference,originalDigits,rf2,u,flux,fluxC,fluxJ;
    N:=42;
    # The independent route intentionally tolerates cancellation in the
    # binomial basis conversion. Scale the working precision with the closest
    # static Legendre degeneracy and, for a physical check, with the arc width.
    d:=min(op(select(x->x>0,[1,1-A,1-Y,Z-1,abs(1-A*Z),op(physical)])));
    D:=max(145,ceil(evalf(-2*(N+1)*log10(d)))+90);
    originalDigits:=Digits;
    try
        Digits:=D+35;
        if nops(physical)=0 then
            rf2,mom2:=LegendreMoments(A,Y,Z,N);
        else
            rf2,mom2:=PhysicalMoments(op(1..3,physical),N);
        end if;
        Digits:=D;
        if nops(physical)=0 then
            rf,mom:=LegendreMoments(A,Y,Z,N);
        else
            rf,mom:=PhysicalMoments(op(1..3,physical),N);
            if 1/8<A and A<7/8 then
                u,reference:=LegendreMoments(A,Y,Z,N);
                if abs(u-rf)>10^(-65) or max(seq(abs(mom[n]-reference[n]),n=1..N+1))>10^(-65) then
                    error "chart and independent physical moment disagree at %1",name;
                end if;
            end if;
        end if;
        if abs(rf-rf2)>10^(-70) or max(seq(abs(mom[n]-mom2[n]),n=1..N+1))>10^(-70) then
            error "independent reference precision failed at %1",name;
        end if;
        P:=Coefficients(mom,15,false,t);
        W:=Coefficients(mom,42,true,t);
        Emit(name,"rf",precision,0,t,0,rf,0,0);
        for n from 0 to 15 do Emit(name,"power",precision,0,t,n,P,0,0) end do;
        for n from 0 to N do
            Emit(name,"cheb_raw",precision,0,t,n,W,0,0);
            Emit(name,"cheb",precision,0,t,n,FinalChebyshev(W,t,N),0,0);
        end do;
        if withTails then
            old:=`if`(precision=32,3,5);
            unit:=`if`(precision=32,2^(-24),2^(-53));
            for kind in ["power","cheb27","cheb42"] do
                n:=`if`(kind="power",15,`if`(kind="cheb27",27,42));
                new:=`if`(precision=32,`if`(n=15,6,11),`if`(n=15,8,13));
                coefficient:=`if`(kind="power",P,Truncate(W,t,n));
                for count in [old,new] do
                    shifted:=Stop(A,Y,Z,count,precision);
                    errC,errJ:=TailErrors(A,Y,Z,coefficient,shifted,kind<>"power",t,n);
                    if kind<>"power" then
                        errC:=FinalChebyshev(errC,t,n);
                        errJ:=FinalChebyshev(errJ,t,n);
                        reference:=FinalChebyshev(coefficient,t,n);
                    else
                        reference:=coefficient;
                    end if;
                    if nops(physical)>0 and kind="cheb42" and
                       member(name,{"whole-contact","openFlow-near-inner-tangent","Couette-cavity"}) then
                        flux,fluxC,fluxJ:=C4Contraction(op(1..3,physical),reference,errC,errJ,t);
                        Emit(name,"C4-tensile",precision,shifted[5],t,0,flux,fluxC,fluxJ);
                    end if;
                    for d from 0 to n do
                        if count=new and abs(coeff(errC+errJ,t,d))>unit*mom[1] then
                            error "proposed floor exceeds the unit-roundoff bound at %1 %2 %3",name,kind,d;
                        end if;
                        Emit(name,kind,precision,shifted[5],t,d,reference,errC,errJ);
                    end do;
                end do;
            end do;
        end if;
    finally
        Digits:=originalDigits;
    end try;
end proc:

# These exact rational geometries are coefficient diagnostics. The binary-chart
# CSV route accepts separately recorded representable Warp inputs.
CheckPhysical := proc()
    local examples,point,name,rho,d,q,a,b,p;
    examples:=[
        ["whole-contact",1/2,1/2,1],["openFlow-contact",1,1,1],
        ["openFlow-near-inner-tangent",1,1/32,1],
        ["obstaclePair-near-contact",4,4+2^(-52),1],["Couette-cavity",6,11/2,1],
        ["small-whole",3/8,1/8,1/2],["contained-near-centre",1/2,2^(-58),1/2+2^(-58)],
        ["outer-tangent-neighbour",3/4,1/4+2^(-24),1],
        ["inner-tangent-neighbour",4,3+2^(-52),1],
        ["wide-obstacle",2^24,2^24-1/2,1]
    ];
    for point in examples do
        name,rho,d,q:=op(point);
        a:=abs(rho-d); b:=rho+d;
        for p in [32,64] do
            Audit(name,2*a/(a+q),(b-q)/(b-a),(b+q)/(b+a),p,[rho,d,q,q-a],true);
        end do;
    end do;
end proc:

CheckCharts := proc(path,precision)
    local fd,line,fields,k,A,Y,Z,withTails;
    fd:=fopen(path,READ,TEXT);
    line:=readline(fd);
    if StringTools:-Trim(line)<>"case,rho,distance,q,knot,A,Y,Z" then
        error "expected chart CSV header";
    end if;
    withTails:=getenv("DISC_ARC_TAILS")="1";
    do
        line:=readline(fd);
        if line=0 then break end if;
        fields:=StringTools:-Split(StringTools:-Trim(line),",");
        A,Y,Z:=seq(parse(fields[k]),k=6..8);
        if not type([A,Y,Z],[rational,rational,rational]) then error "non-rational chart %1",line end if;
        Audit(fields[1],A,Y,Z,precision,[],withTails);
    end do;
    fclose(fd);
end proc:

# Exact rational certificate for the Cauchy majorants in the derivation.
# Use sqrt(2)<99/70, tan(u)/u <= 1/(1-u^2/2), and Q^(3/2)<=Q^2 for Q>=1.
# The Cauchy radii for k>0 include the final Chebyshev coefficient difference.
Majorants := proc(N,s,m,rC,rJ,spread)
    local C,fC,fJ,G,b,u2,e,Brc,d,eta,h,Brj;
    C:=8*(99/70)*4^(-m);
    fC:=`if`(s=1,1,(1+rC^2)/2);
    G:=`if`(s=1,(1+rC)^2*(1+3*rC)/(1-rC),(1+rC)^4*(1+6*rC+rC^2)/(1-rC)^2);
    b:=(1+C)/(1-rC)^s;
    u2:=4^(-m)*G*b^2;
    if not(0<u2 and u2<1) then error "invalid angle bound" end if;
    e:=u2/(1-u2/2)^2;
    if e>=1 then error "invalid circular tail ratio" end if;
    Brc:=rC^(-N)*b/(1-u2/2)*e^6/(13*(1-e));
    fJ:=`if`(s=1,1,(1+rJ^2)/2);
    d:=spread/(1-spread);
    eta:=2/5*4^(1-m)*`if`(s=1,2*rJ/(1-rJ),4*rJ/(1-rJ)^2);
    if eta>=1 then error "invalid Carlson mean bound" end if;
    h:=(d+3/2*eta)/(1-eta);
    if 15*h/14>=1 then error "invalid third-kind tail ratio" end if;
    Brj:=rJ^(-N)*C*((1+d)/(1-eta))^2/(1-rJ)^s
         * pochhammer(3/2,6)/6!*h^6/(1-15/14*h);
    return fC*Brc,fJ*Brj,Brc+Brj;
end proc:

CheckMajorants := proc()
    local row,N,s,m,rC,rJ,precision,spread,unit,j,cap,minExponent,Brc,Brj,raw,d;
    for row in [[15,1,6,32/100,86/100,32],[15,1,8,32/100,83/100,64],
                [27,2,11,44/100,95/100,32],[27,2,13,44/100,94/100,64],
                [42,2,11,44/100,95/100,32],[42,2,13,44/100,94/100,64]] do
        N,s,m,rC,rJ,precision:=op(row);
        spread,unit,j,cap,minExponent:=op(`if`(precision=32,
                                [1/32,2^(-24),8,14,149],[1/1024,2^(-53),11,22,1074]));
        # After j shifts, minimum/maximum >= A^(2^-j)/4 >= 1/8.
        # After cap-j further shifts the ordinary spread has fallen by 4^-(cap-j).
        if minExponent>2^j or 8*4^(-(cap-j))>spread/(1-spread) then
            error "spread bound at the cap exceeds the scalar spread allowance";
        end if;
        d:=spread/(1-spread);
        # The scalar RF sixth-order remainder uses (1/2)_n/n!.
        if (1+d)*pochhammer(1/2,6)/6!*d^6/(1-d)>unit then
            error "scalar RF above unit roundoff";
        end if;
        if s=2 and rC^(-N)*(1+rC^2)/2<1 then error "invalid constant coefficient bound" end if;
        if s=2 and rJ^(-N)*(1+rJ^2)/2<1 then error "invalid constant coefficient bound" end if;
        Brc,Brj,raw:=Majorants(N,s,m,rC,rJ,spread);
        if not(Brc>0 and Brj>0 and Brc+Brj<=raw and raw<=unit) then
            error "floor insufficient %1: %2",row,evalf(raw/unit);
        end if;
        printf("bound,%d,%d,%d,%.9g,%.9g,%.9g,%.9g\n",N,precision,m,
               evalf(Brc/unit),evalf(Brj/unit),evalf((Brc+Brj)/unit),evalf(raw/unit));
    end do;
end proc:

RunAudit := proc()
    local chartPath,p;
    printf("record,case,basis,precision,steps,order,reference,rc_error,rj_error,total_error\n");
    CheckMajorants();
    chartPath:=getenv("DISC_ARC_CHARTS");
    if type(chartPath,string) and length(chartPath)>0 then
        p:=parse(getenv("DISC_ARC_PRECISION"));
        if not member(p,[32,64]) then error "DISC_ARC_PRECISION must be 32 or 64" end if;
        CheckCharts(chartPath,p);
    else
        CheckPhysical();
    end if;
    printf("PASS independent Maple disc arc coefficient agreement and truncation diagnostics\n");
end proc:
RunAudit():
