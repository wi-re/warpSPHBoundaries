# Clipped support volume from horizontal circle sections and Legendre periods.
# Primitive evaluated from the upper rim, using ordinary Legendre integrals.
partialPrimitive:=proc(R,d,z,L,U)
    local a,B,w,D,m,s,theta,P,F,E,S1,S2,T,J,t,p;
    a:=(R-d)^2; B:=R^2-d^2; w:=min(U,U-L); D:=max(U,U-L);
    p:=1-z^2; t:=sqrt(U-z^2);
    if is(z^2=U) then
        theta:=piecewise(R>d,Pi,R=d,Pi/2,0);
    else
        theta:=arctan(t*sqrt(z^2-L),p-B);
    end if;
    if L=0 then
        J:=-t*(U-t^2/3);
        if B<>0 then J:=J+B*t-signum(R-d)*(R+d)*arctan(t/abs(R-d)) end if;
    else
        m:=w/D; s:=t/sqrt(w);
        F:=evalf(EllipticF(s,sqrt(m))); E:=evalf(EllipticE(s,sqrt(m)));
        S1:=(F-E)/m;
        S2:=(s*sqrt((1-s^2)*(1-m*s^2))-F+2*(1+m)*S1)/(3*m);
        J:=U^2*F-2*U*w*S1+w^2*S2;
        if B<>0 then
            P:=evalf(EllipticPi(s,-w/a,sqrt(m)));
            J:=J+B*(P/a-F-U*F+w*S1);
        end if;
        J:=-J/sqrt(D);
    end if;
    # Integrate the two circular segments at this height.
    if is(z^2=U) then
        T:=piecewise(R>d,Pi*p,0);
    elif is(z^2=L) then
        T:=Pi*R^2;
    else
        T:=p*theta+R^2*arctan(t*sqrt(z^2-L),2*d^2-p+B)-t*sqrt(z^2-L)/2;
    end if;
    return evalf(z*T+2*(z^3*theta-J)/3);
end proc:
slab:=proc(R,d,l,h)
    local lo,hi,L,U,V,f,g,t,top;
    lo:=max(0,l); hi:=min(1,h);
    if hi<=lo or d>=R+1 then return 0 end if;
    f:=z->Pi*z*(1-z^2/3);
    if R>=d+1 then return f(hi)-f(lo) end if;
    L:=1-(R+d)^2; U:=1-(R-d)^2; t:=sqrt(max(0,L)); top:=sqrt(U);
    V:=Pi*R^2*max(0,min(hi,t)-lo);
    if d<=R and is(hi>top) then V:=V+f(hi)-f(max(lo,top)) end if;
    if d>0 and is(min(hi,top)>max(lo,t)) then
        V:=V+partialPrimitive(R,d,min(hi,top),L,U)-partialPrimitive(R,d,max(lo,t),L,U);
    end if;
    return V;
end proc:
volume:=(R,d,l,h)->slab(R,d,l,h)+slab(R,d,-h,-l):
