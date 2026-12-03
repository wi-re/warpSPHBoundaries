# Exact normalized formulas and independent Euler panels for the bare capped log.
restart:
Digits:=80:

check:=proc(label,residual)
    if simplify(residual,symbolic)<>0 then error "%1: %2",label,residual end if;
end proc:

# In knot units: A=abs(g), B=(1-q)/q, a=A^2, b=B^2.
chart:={g=(d-R)/H,q=H/(H+d+R)}:
check("inverse axis distance",subs(chart,H*((1-q)/q+g)/2)-d):
check("inverse cylinder radius",subs(chart,H*((1-q)/q-g)/2)-R):
check("bounded conic factor",
      expand((1-q)^2-q^2*u)-(1-q-q*sqrt(u))*(1-q+q*sqrt(u))):

# For u in the cap-controlled interval, V=1-c^2 and s=sqrt(1-u).
# The cap correction is asinh((V-u)/(s*sqrt(u+c^2)+c)).
check("rationalized defect numerator",
      (1-u)*(u+c^2)-c^2-u*(1-c^2-u)):
check("rationalized defect square",
      expand((sqrt(1-u)*sqrt(u+c^2)-c)*(sqrt(1-u)*sqrt(u+c^2)+c))
      -u*(1-c^2-u)):

# Far-rim power moments after u=a+t^2. Check the elementary moment
# primitives and polynomial divisions used by the exact candidate.
check("fixed-cap log differential",
      diff(arcsinh(c/sqrt(a+t^2)),t)+c*t/((a+t^2)*sqrt(a+c^2+t^2))):
check("sphere log differential",
      diff(arctanh(sqrt(1-a-t^2)),t)+t/((a+t^2)*sqrt(1-a-t^2))):
check("cap pole primitive",
      diff(arctan(c*t/(sqrt(a)*sqrt(a+c^2+t^2)))/sqrt(a),t)
      -c/((a+t^2)*sqrt(a+c^2+t^2))):
check("sphere pole primitive",
      diff(arctan(t/(sqrt(a)*sqrt(1-a-t^2)))/sqrt(a),t)
      -1/((a+t^2)*sqrt(1-a-t^2))):

# The Warp cap contraction carries both positive roots in conic moments.
Conic:=(s-L)*(R-s):
for n from 1 to 18 do
    check("centered conic moment",
          sqrt(Conic)*diff(s^(n-1)*sqrt(Conic),s)
          -((n-1/2)*(L+R)*s^(n-1)-(n-1)*L*R*s^(n-2)-n*s^n)):
end do:
P:=(1+alpha*s)*(1+beta*s):
G:=1/sqrt(P): F:=G*ln(1+s):
check("smooth cap weight differential",P*diff(G,s)+diff(P,s)*G/2):
check("smooth cap logarithm differential",
      (1+s)*(P*diff(F,s)+diff(P,s)*F/2)-P*G):
check("direct short-span cap differential",
      diff(arcsinh(c/sqrt(m*(1+s))),s)+c/(2*(1+s)*sqrt(m*(1+s)+c^2))):

for j from 1 to 12 do
    check("cap power recurrence",diff(t^(2*j-1)*sqrt(a+c^2+t^2),t)
          -((2*j-1)*(a+c^2)*t^(2*j-2)+2*j*t^(2*j))/sqrt(a+c^2+t^2)):
    check("sphere power recurrence",diff(t^(2*j-1)*sqrt(1-a-t^2),t)
          -((2*j-1)*(1-a)*t^(2*j-2)-2*j*t^(2*j))/sqrt(1-a-t^2)):
end do:
for n from 0 to 12 do
    P:=add(binomial(n,j)*a^(n-j)*t^(2*j+1)/(2*j+1),j=0..n):
    H:=add(binomial(n,j)*a^(n-j)*X^j/(2*j+1),j=0..n):
    check("conic antiderivative",diff(P,t)-(a+t^2)^n):
    check("pole extraction",X*H-quo(X*H,X+a,X)*(X+a)-rem(X*H,X+a,X)):
    check("shared pole coefficient",
          rem(X*H,X+a,X)+a*coeff(quo(X*H,X+a,X),X,0)):
    for j from 0 to n do
        if not is(coeff(subs(a=1,quo(X*H,X+a,X)),X,j)>0) then
            error "nonpositive normalized moment contraction"
        end if;
    end do;
end do:

far:=proc(A,z,N)
    local a,c,S2,T,P,Q,angle,base,n,j,C,E,moments;
    a:=A^2; S2:=1-a; c:=min(abs(z),sqrt(S2));
    if c=0 then return [0$N] end if;
    T:=sqrt(S2-c^2);
    C[0]:=evalf(arcsinh(T/sqrt(a+c^2)));
    E[0]:=evalf(arctan(c,T));
    angle:=evalf((1-A)*E[0]-A*arctan((1-A)*c*T,A*T^2+c^2));
    base:=2*(c*C[0]+angle);
    for j from 1 to N-1 do
        C[j]:=(T^(2*j-1)-(2*j-1)*(a+c^2)*C[j-1])/(2*j);
        E[j]:=(T^(2*j-1)*c+(2*j-1)*S2*E[j-1])/(2*j);
    end do;
    moments:=[];
    for n from 0 to N-1 do
        P:=add(binomial(n,j)*a^(n-j)*X^(j+1)/(2*j+1),j=0..n);
        Q:=quo(P,X+a,X);
        moments:=[op(moments),coeff(Q,X,0)*base
                             +2*add(coeff(Q,X,j)*(c*C[j]+E[j]),j=1..n)];
    end do;
    return moments;
end proc:

emit:=proc(name,g,q,z)
    local A,B,a,b,c,U,V,M,k,N,partial,bound,h;
    A:=abs(g); B:=(1-q)/q; a:=A^2; b:=B^2;
    c:=min(abs(z),1); U:=min(b,1); V:=max(a,min(U,1-c^2));
    if A>B or A>1 then error "nonphysical normalized input" end if;
    printf("PERIOD %s %a %a %a\n",name,g,q,z);
    if z=0 or a=1 then
        printf("EXACT %s 0\n",name);
    elif A=B then
        h:=min(c,sqrt(1-a));
        printf("EXACT %s %.60e\n",name,evalf(signum(z)*Pi*arcsinh(h/A)));
    else
        if V>a then
            printf("ATOM %s %a %a %a %a %a\n",name,a+c^2,V+c^2,a+c^2,b+c^2,c);
        end if;
        if U>V then
            printf("ATOM %s %a %a %a %a 1\n",name,1-U,1-V,1-b,1-a);
        end if;
    end if;

    if B>=4 and A<1 and c>0 then
        M:=far(A,z,13);
        for N in [1,6,13] do
            partial:=add(binomial(2*k,k)*(1/(4*B^2))^k*M[k+1],k=0..N-1);
            bound:=binomial(2*N,N)*(1/(4*B^2))^N/(1-1/B^2);
            printf("FAR %s %d %.60e %.60e\n",name,N,evalf(signum(z)*partial),evalf(bound));
        end do;
    end if;
end proc:

emit("mixed",1/4,4/9,1/2):
emit("mixed-reflected",-1/4,4/9,-1/2):
emit("fixed-cap",1/8,8/11,3/8):
emit("on-side",0,2/5,1/4):
emit("far-tangent",1/4,1/2,1/2):
emit("far-tangent-before",1/4,1/(2-2^(-20)),1/2):
emit("far-tangent-after",1/4,1/(2+2^(-20)),1/2):
emit("saturated",1/4,4/9,1):
emit("axis",-1/4,4/5,1/2):
emit("near-axis",-1/4,1/(5/4+2^(-20)),1/2):
emit("zero-height",0,1/2,0):
emit("near-tangent",1,1/3,1/2):
emit("far-mixed",1/4,1/5,1/2):
emit("far-side",0,1/5,1/8):
emit("far-shallow-cap",1/4,1/5,2^(-10)):
emit("far-grazing",1-2^(-10),1/5,1/64):
emit("far-saturated",1/4,1/5,1):
emit("far-wide",1/4,1/257,1/2):
emit("far-wide-side",0,1/4097,-1/4):
emit("far-tangent-saturated",1/4,1/2,1):
printf("CHECK far-tangent-saturated %.60e\n",
       evalf(4*Im(polylog(2,I*sqrt(3/5))))):

for row in [[0,1/2],[2^(-40),1/2],[3/4-2^(-40),1/2],[3/4,1/2],[1/16,1/4],
            [1/2,1/4],[1/16,2^(-10)]] do
    u,c:=op(row);
    defect:=evalf(ln((1+sqrt(1-u))/(c+sqrt(u+c^2))));
    printf("DEFECT %a %a %.60e\n",u,c,defect);
end do:
for B in [3/4,1,3/2] do
    c:=2^(-30);
    V:=min(B^2,1-c^2);
    m:=B/sqrt(B^2+c^2);
    slope:=2*(EllipticK(m)-EllipticF(sqrt(1-V/B^2),m))/sqrt(B^2+c^2);
    theta:=arcsin(min(1,1/B));
    leading:=2/B*ln(4*B*tan(theta/2)/c);
    if not is(abs(evalf(slope-leading))<3*c) then error "on-side small cap slope" end if;
    printf("On-side small-cap slope at B=%a differs from its logarithmic asymptote by %.8e\n",
           B,evalf(slope-leading));
end do:
printf("PASS normalized capped logarithmic period and elementary far-rim moments\n"):
