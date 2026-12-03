# Independent quartic Euler export of K7 on the physical intersecting arc.
restart:
# The independent Ti2 witness can cancel powers of 1/(1-a) on grazing arcs.
Digits:=210:

check:=proc(label,residual)
    if simplify(residual,symbolic)<>0 then error "%1: %2",label,residual end if;
end proc:

for j from 0 to 6 do
    conic:=T*(1-kappa*T);
    check("backward log moment",sqrt(conic)*diff(T^j*sqrt(conic),T)
          -(j+1/2)*T^j+kappa*(j+1)*T^(j+1));
end do:
check("seed gain at far tangency",
      mul((j+1)/(j+1/2),j=0..6)-4^7/binomial(14,7)):
for m from 0 to 4 do for n from 0 to 4 do
    check("saturated shifted Appell coefficient",
          pochhammer(15/2,m)*pochhammer(3/2,n)/pochhammer(9,m+n)
          *pochhammer(1/2,m)/m!*pochhammer(1/2,n)/pochhammer(3/2,n)
          -pochhammer(15/2,m)*pochhammer(1/2,m)*pochhammer(1/2,n)*pochhammer(1,n)
           /(m!*n!*pochhammer(9,m+n)));
end do end do:

u:=a+Delta*x:
affineRoot:=sqrt(a+c^2+Delta*x):
check("active cap logarithm differential",
      diff(arcsinh(c/sqrt(u)),x)+c*Delta/(2*u*affineRoot)):
check("affine-root moment ladder",diff(x^p*affineRoot,x)
      -p*(a+c^2)*x^(p-1)/affineRoot-(p+1/2)*Delta*x^p/affineRoot):
check("affine-root pole ladder",Delta*x^p/(u*affineRoot)-x^(p-1)/affineRoot
      +a*x^(p-1)/(u*affineRoot)):
G:=(1-v*x)^(13/2)/sqrt(1+r*x):
P:=(1-v*x)*(1+r*x):
A:=-(13*v+r)/2-6*v*r*x:
check("short sphere smooth factor",P*diff(G,x)-A*G):
B:=arctanh(sqrt(e*x))/sqrt(e*x):
check("short sphere product ladder",
      (1-e*x)*(2*x*P*diff(G*B,x)+(P-2*x*A)*G*B)-P*G):

sphereRoot:=sqrt(1-a-Delta*x):
check("sphere logarithm differential",
      diff(arctanh(sphereRoot),x)+Delta/(2*u*sphereRoot)):
check("sphere lower root ladder",diff(x^p*sqrt(1-lambda*x),x)
      -p*x^(p-1)/sqrt(1-lambda*x)+(p+1/2)*lambda*x^p/sqrt(1-lambda*x)):
check("far affine root ladder",diff(x^p*sqrt(alpha+beta*x),x)
      -p*alpha*x^(p-1)/sqrt(alpha+beta*x)
      -(p+1/2)*beta*x^p/sqrt(alpha+beta*x)):
rimFactor:=(1-h*x)^(15/2)/((1-r*x)*sqrt(1-lambda*x)):
rimDen:=(1-h*x)*(1-r*x)*(1-lambda*x):
rimNum:=-15*h*(1-r*x)*(1-lambda*x)/2+r*(1-h*x)*(1-lambda*x)
        +lambda*(1-h*x)*(1-r*x)/2:
check("far logarithm smooth factor",rimDen*diff(rimFactor,x)-rimNum*rimFactor):

panel:=proc(name,a,b,U,cap,lo,hi,kind)
    local w,L,H,A,B,pole;
    if hi<=lo then return end if;
    w:=U-a;
    if kind="cap" then
        L:=lo+cap^2; H:=hi+cap^2;
        A:=a+cap^2; B:=b+cap^2; pole:=cap;
    else
        L:=1-hi; H:=1-lo;
        A:=1-b; B:=1-a; pole:=1;
    end if;
    # U/eta times the seventh power of T(t), kept factored at close roots.
    printf("ATOM %s %a %a %a %a %a %a %a %a %s\n",name,L,H,A,B,pole,w,U,w/(b-a),kind);
end proc:

witness:=proc(a)
    local w,k,j,ratio,D;
    w:=1-a;
    k:=evalf(4*Im(polylog(2,I*sqrt(w)/(1+sqrt(a)))));
    ratio:=a/w;
    D:=(1-sqrt(ratio)*arctan(1,sqrt(ratio)))/sqrt(w);
    for j from 0 to 6 do
        k:=((j+1/2)*k-D)/(j+1);
        D:=1/(sqrt(w)*(2*j+3))-ratio*D;
    end do;
    return k;
end proc:

emit:=proc(name,g,q,c)
    local a,b,U,V;
    a:=g^2; b:=((1-q)/q)^2;
    U:=min(1,b);
    if not (a<=U and b>a and c>=0) then error "nonphysical intersecting rim" end if;
    printf("PERIOD %s %a %a %a\n",name,g,q,c);
    if c=0 or U=a then
        printf("EXACT %s 0\n",name);
    else
        V:=max(a,min(U,1-c^2));
        panel(name,a,b,U,c,a,V,"cap");
        panel(name,a,b,U,c,V,U,"sphere");
        if b=1 and V=a then printf("CHECK %s %.65e\n",name,witness(a)) end if;
    end if;
end proc:

printf("PASS exact normalized K7 Euler differential and seven-step recurrence\n"):
