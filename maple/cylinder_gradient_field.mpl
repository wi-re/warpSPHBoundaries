# Direct Maple reference on the whole-ring slice of the shared radius/gap grid.
# Sparse direct calls on clipped arcs cross-check the collapsed mpmath evaluation.
restart:
read "maple/cylinder_wendland2_gradient.mpl":
Digits:=42:
gradient := proc(R,d)
    local gap,delta,x,F;
    if d=0 or R=0 then return 0 end if;
    gap:=abs(R-d);
    if gap>=1 then return 0 end if;
    delta:=1-gap^2; x:=delta/(4*d*R);
    if x=1 and delta=1 then
        return evalf(21/(2*Pi)*(7295/448-555*Catalan/32));
    elif x=1 or (x>1 and d=R) then
        # On the side the real elliptic endpoint already implements the real
        # coalescent-root and unit-second-argument limits of the continued Appell function.
        return evalf(Re(80*d*R^2*normalization*add(z,z in endpoints(d,R))));
    else
        F:=Re(AppellF3(-1/2,2,3/2,3/2,6,evalf(x),evalf(delta)));
    end if;
    return evalf(21/32*sqrt(R/d)*delta^5*F);
end proc:
for i from 1 to 256 do
    R:=i/32;
    for j from -256 to 256 do
        d:=R+j/256;
        if d>=0 and (d+R<=1 or (irem(i,19)=1 and irem(j,29)=0)) then
            G:=gradient(R,d);
            if not type(G,realcons) or not is(G>=0) then error "gradient at %1 %2",R,d end if;
            printf("FIELD %d %d %.27e\n",i,j,G);
        end if;
    end do;
end do:
printf("PASS whole ring and clipped controls\n"):
