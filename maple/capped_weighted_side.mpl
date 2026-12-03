# Exact log moments on the physical conic interval and independent complete-volume controls.
restart: Digits:=80:
read "maple/capped_flux_euler_export.mpl":
check:=proc(label,residual)
    if simplify(residual,symbolic)<>0 then error "%1: %2",label,residual end if;
end proc:
weight:=w0+w1*T:
U:=a+width*T:
axialLog:=p1*U/2+3*p3*U^2/8+5*p5*U^3/16:
poly:=expand(weight*(p1/2+3*p3*U/8+5*p5*U^2/16)):
check("four scaled moments",weight*axialLog-U*add(coeff(poly,T,k)*T^k,k=0..3)):
check("normalized conic Jacobian squared",
      width^2/(width*T*(span-width*T))-(width/span)/(T*(1-width/span*T))):
check("transverse cosine weight",(2*R)*(1-2*(width/(4*R*d))*T)-(2*R-width*T/d)):
check("radial flux weight",(width*T-2*R*(d-R))-(subs(a=(d-R)^2,U)+R^2-d^2)):
# Recover the four lower log moments backwards from one highest moment.
# The remaining integrals contain only algebraic factors.
conic:=T*(1-kappa*T):
for j from 0 to 3 do
    check("reverse conic ladder",sqrt(conic)*diff(T^j*sqrt(conic),T)
          -(j+1/2)*T^j+kappa*(j+1)*T^(j+1));
end do:
check("fixed cap derivative", diff(arcsinh(c/sqrt(U)),T)
      +width*c/(2*U*sqrt(U+c^2))):
check("support derivative",diff(arctanh(sqrt(1-U)),T)
      +width/(2*U*sqrt(1-U))):
# On a saturated support-clipped arc the Taylor coefficients of K4
# follow by integrating the positive beta weight term by term.
for m from 0 to 5 do for n from 0 to 5 do
    betaRatio:=pochhammer(9/2,m)*pochhammer(3/2,n)/pochhammer(6,m+n);
    check("saturated F3 coefficient",betaRatio*pochhammer(1/2,m)/m!
          *pochhammer(1/2,n)/pochhammer(3/2,n)
          -pochhammer(1/2,m)*pochhammer(9/2,m)*pochhammer(1/2,n)*pochhammer(1,n)
           /(m!*n!*pochhammer(6,m+n)));
end do end do:
# t is the terminal radius on a fixed cap, or the terminal z on the sphere.
# du*ell = +/- t*log|(t+pole)/(t-pole)| dt in both cases.
panel:=proc(caseName,h,a,b,width,eta,kind,lo,hi)
    local t,v,pole,lo2,hi2,b0,b1,k,j,P;
    if hi<=lo then return end if;
    if kind="cap" then
        v:=t^2-h^2; pole:=h; lo2:=lo+h^2; hi2:=hi+h^2; b0:=a+h^2; b1:=b+h^2;
    else
        v:=1-t^2; pole:=1; lo2:=1-hi; hi2:=1-lo; b0:=1-b; b1:=1-a;
    end if;
    for k from 0 to 4 do
        if k=4 then P:=expand((a+width)*((v-a)/width)^4/eta)
        else P:=expand(v*((v-a)/width)^k/eta) end if;
        printf("MOMENT %s %a %d %a %a %a %a %a |",caseName,h,k,lo2,hi2,b0,b1,pole);
        for j from 0 to degree(P,t) do printf(" %.68e",evalf(coeff(P,t,j))) end do;
        printf("\n");
    end do;
    # D_j = coefficient * integral (u-a)^(j+1/2)*(b-u)^(1/2)/(u*sqrt(|u-root|)) du.
    for j from 0 to 3 do
        P:=(a+width)/(2*eta*(b-a)*width^j);
        if kind="cap" then P:=P*h end if;
        printf("ALGEBRAIC %s %a %d %a %a %a %a %a %.68e\n",caseName,h,j,lo,hi,a,b,
               `if`(kind="cap",-h^2,1),evalf(P));
    end do;
end proc:
emit:=proc(caseName,R,d,lower,upper)
    local a,b,top,width,eta,h,junction,request,entry;
    a:=(R-d)^2; b:=(R+d)^2; top:=min(1,b);
    width:=top-a; eta:=sqrt(width/(4*R*d));
    printf("GEOMETRY %s %a %a %a %a\n",caseName,R,d,lower,upper);
    for h in {abs(lower),abs(upper)} minus {0} do
        junction:=max(a,min(top,1-h^2));
        panel(caseName,h,a,b,width,eta,"cap",a,junction);
        panel(caseName,h,a,b,width,eta,"sphere",junction,top);
    end do;
    for entry in [["occupancy","W",[0,0,0]],["gradient-x","K1",[1,0,0]],["laplacian","L",[0,0,0]]] do
        request:=CappedFluxReference:-DetailedFlux(d,R,[lower,upper],entry[3],
                     CappedFluxReference:-Kernel("Wendland2",entry[2]));
        CappedFluxEulerExport:-PrintRequest(caseName,"Wendland2",entry[1],request);
    end do;
end proc:
for rad in [1,3/2,2,5/2,3,4,6,8,16,32,64,128] do
    emit(sprintf("full-%a",rad),rad,rad+1/4,-1,1);
end do:
for rad in [1/2,2,8,128] do emit(sprintf("cut-%a",rad),rad,rad+1/4,-1/4,1/2) end do:
emit("cap-gap",9/16,11/16,0,1/16):
emit("interior",3/4,1/2,-3/4,1/2):
emit("tangent",3/4,1/4,-7/8,3/8):
emit("whole",1/4,1/8,-1/4,3/8):
emit("on-side",3/4,3/4,0,1/4):
emit("near-axis",1/2,1/128,-1/4,3/8):
emit("grazing",2,2+63/64,-1,1):
emit("thin-same-side",4,17/4,1/4,1/4+1/128):
printf("PASS physical-arc Wendland2 weighted logarithmic moments\n"):
