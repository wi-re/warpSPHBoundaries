# Emit algebraic Euler differentials for the complete lateral W trace and G_x.
restart: Digits:=90:
read "maple/cap_trace_reference.mpl":
read "maple/cylinder_reference.mpl":
# At a cap fix z=c and use t=r. At a sphere fix r=H and use t=z.
# The logarithm is 1/2 log|(t+b)/(t-b)| in both charts.
sideAtom:=proc(caseName,kernel,which,mode,R,d,c,H,lo,hi,coeffs,norm,sign)
    local a,b,u,z,r,L,i,P,angular,T,A,B,t,rows,lo2,hi2,b0,b1,lr;
    a:=(R-d)^2; b:=(R+d)^2;
    if mode="cap" then
        u:=t^2-c^2; z:=c; r:=t; lr:=c;
        lo2:=lo+c^2; hi2:=hi+c^2; b0:=a+c^2; b1:=b+c^2;
    else
        u:=H^2-t^2; z:=t; r:=H; lr:=H;
        lo2:=H^2-hi; hi2:=H^2-lo; b0:=H^2-b; b1:=H^2-a;
    end if;
    if lo2=hi2 then return end if;
    P[0]:=z; P[1]:=(z*r+u*L)/2;
    for i from 2 to nops(coeffs)-1 do P[i]:=(z*r^i+i*u*P[i-2])/(i+1) end do;
    angular:=`if`(which="side-W",1,(R^2+d^2-u)/(2*R*d));
    T:=expand(4*R*norm*sign*angular*add(coeffs[i+1]*P[i],i=0..nops(coeffs)-1));
    A:=coeff(T,L,0); B:=coeff(T,L,1)/2;
    printf("ATOM %s %s %s %a %a %a %a %a",caseName,kernel,which,lo2,hi2,b0,b1,lr);
    for rows in [A,B] do
        printf(" |");
        for i from 0 to max(0,degree(rows,t)) do printf(" %.70e",evalf(coeff(rows,t,i))) end do;
    end do;
    printf("\n");
end proc:
dump:=proc(caseName,R,d,c0,c1)
    local kernel,parts,norm,part,sgn,zc,c,E,H,a,b,U,V,which;
    a:=(R-d)^2; b:=(R+d)^2;
    for kernel in kernelNames do
        parts,norm:=slices(kernel);
        for part in parts do for E in [[part[1],-1],[part[2],1]] do
            H:=E[1]; U:=min(H^2,b);
            if U<=a then next end if;
            for zc in [[c0,-1],[c1,1]] do
                c:=abs(zc[1]); if c=0 then next end if;
                sgn:=E[2]*zc[2]*signum(zc[1]); V:=min(U,max(a,H^2-c^2));
                for which in ["side-W","gradient-x"] do
                    sideAtom(caseName,kernel,which,"cap",R,d,c,H,a,V,part[3],norm,sgn);
                    sideAtom(caseName,kernel,which,"sphere",R,d,c,H,V,U,part[3],norm,sgn);
                end do;
            end do;
        end do end do;
    end do;
end proc:
for p from 0 to 11 do
    P:=CylinderReference:-AxialPrimitive(0,p,u,z);
    if simplify(diff(P,z)-(u+z^2)^(p/2),symbolic)<>0 then error "axial polynomial" end if;
end do:
# Euler's generating function: D f' = T f, and a log-factor weight gives T_log.
Dpoly:=(1-x*s)*(1-y*s):
f:=(1-x*s)^m*(1-y*s)^n:
Tpoly:=-m*x*(1-y*s)-n*y*(1-x*s):
if simplify(Dpoly*diff(f,s)-Tpoly*f)<>0 then error "Euler coefficients" end if:
if simplify(Dpoly*diff(f*ln((1-x*s)/(1-y*s)),s)
   -Tpoly*f*ln((1-x*s)/(1-y*s))-f*(y-x))<>0 then error "log derivative" end if:
dump("mixed",1/2,3/4,0,1/2):
dump("cap-plus",1/2,3/4,0,1/2+2^(-30)):
dump("cap-minus",1/2,3/4,0,1/2-2^(-30)):
dump("no-caps",1/2,3/4,-2,2):
dump("on-side",3/4,3/4,0,1/4):
dump("coalesced",1/2,1/2,-2,2):
dump("whole-rim",1/4,1/8,-1/4,3/8):
# Independent endpoint derivatives: the cap plane trace of xK1 for Gx,
# and the line integral of W on the circular rim for the side surface.
read "maple/cylinder_horizontal_pressure_reference.mpl":
read "maple/moment_reference.mpl":
R:=1/2: d:=3/4: c:=1/2: a:=(R-d)^2+c^2: b:=(R+d)^2+c^2:
for kernel in kernelNames do
    parts,C3:=slices(kernel); rim:=0;
    for part in parts do
        lo:=max(sqrt(a),part[1]); hi:=min(sqrt(b),part[2]);
        if is(lo<hi) then
            rim:=rim+add(part[3][j+1]*MomentReference:-circlePower(j,lo,hi,a,b),
                         j=0..nops(part[3])-1);
        end if;
    end do;
    printf("DERIV %s %.55e %.55e\n",kernel,evalf(2*R*C3*rim),horizontalPressure(kernel,R,d,c)[1]);
end do:
printf("PASS finite solid lateral Euler periods for all seven physical profiles\n"):
