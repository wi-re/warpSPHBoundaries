# Independent finite-cylinder surface references at unit support.
restart:
Digits:=80:
read "maple/cap_trace_reference.mpl":
read "maple/moment_reference.mpl":
read "maple/cylinder_reference.mpl":

# Integrate query-polar angle first. The x moment of a fully covered radial
# ring is zero. A partial ring gives sqrt((u-a)*(b-u))/(2*d) du.
capFirst:=proc(R,d,c,parts)
    local part,p,a,b,lo,hi,total,moment;
    if d=0 or R=0 or c>=1 then return 0 end if;
    a:=(R-d)^2+c^2; b:=(R+d)^2+c^2;
    total:=0;
    for part in parts do
        lo:=max(sqrt(a),part[1]); hi:=min(sqrt(b),part[2]);
        if is(hi<=lo) then next end if;
        moment:=n -> evalf(MomentReference:-circlePower(n,lo,hi,a,b));
        for p from 0 to nops(part[3])-1 do
            if part[3][p+1]<>0 then
                total:=total+part[3][p+1]*(-moment(p+4)+(a+b)*moment(p+2)-a*b*moment(p));
            end if;
        end do;
    end do;
    return evalf(total/(2*d));
end proc:

# Legendre endpoint reduction independent from the Warp Carlson coefficient
# propagation. P_n are integrals of sin(theta)^(2*n)/sqrt(1-m*sin(theta)^2).
sideEndpoint:=proc(A,S,height)
    local span,s,t,k,m,J0,J1,J2,E,edge,scale,first;
    if is(height^2>=A) then return [0,0,0,0] end if;
    span:=min(A,S);
    s:=sqrt(min(1,(A-height^2)/span));
    scale:=sqrt(span/S);
    t:=evalf(arcsin(scale*s));
    first:=(t-scale*s*sqrt(1-scale^2*s^2))/2;
    if S=A then return [t,first,s,s^3/3] end if;
    m:=span/max(A,S); k:=sqrt(m);
    E:=evalf(EllipticE(s,k));
    J0:=evalf(EllipticF(s,k));
    J1:=(J0-E)/m;
    edge:=s*sqrt((1-s^2)*(1-m*s^2));
    J2:=(edge-J0+2*(1+m)*J1)/(3*m);
    if is(S<A) then return [t,first,E,J1-m*J2] end if;
    return [t,first,scale*(J0-J1),scale*m*(J1-J2)];
end proc:
sidePositive:=proc(R,d,A,lo,hi)
    local S,l,h,dt,du,area,sine,axial,base;
    if is(hi<=lo or lo>=sqrt(A)) then return [0,0,0,0] end if;
    if d=0 then
        h:=min(hi,sqrt(A));
        area:=2*Pi*R*(h-lo);
        return [area,0,0,(h+lo)*area/2];
    end if;
    S:=4*R*d;
    l:=sideEndpoint(A,S,lo); h:=sideEndpoint(A,S,hi);
    dt:=l[1]-h[1]; du:=l[2]-h[2];
    area:=(hi-lo)*h[1]+sqrt(A)*(l[3]-h[3])-lo*dt;
    sine:=(hi-lo)*h[2]+sqrt(A)*(l[4]-h[4])-lo*du;
    axial:=((hi^2-lo^2)*h[1]+(A-lo^2)*dt-S*du)/2;
    base:=4*R;
    return base*[area,2*sine-area,(d-R)*area+2*R*sine,axial];
end proc:
side:=proc(R,d,lo,hi)
    local A,p,n;
    A:=1-(R-d)^2;
    if R=0 or A<=0 or hi<=lo then return [0,0,0,0] end if;
    p:=sidePositive(R,d,A,max(0,lo),hi);
    n:=sidePositive(R,d,A,max(0,-hi),-lo);
    return [p[1]+n[1],p[2]+n[2],p[3]+n[3],p[4]-n[4]];
end proc:
cap:=proc(name,R,d,c)
    local area, x, W, xW, parts, norm;
    area:=capPowers(R,d,abs(c),1)[1];
    x:=capFirst(R,d,abs(c),[[0,1,[1]]]);
    W:=capTrace(name,R,d,abs(c));
    parts,norm:=slices(name);
    xW:=norm*capFirst(R,d,abs(c),parts);
    return [area,x,c*area,W,xW,c*W];
end proc:

assertNear:=proc(actual,expected,name)
    if not is(abs(evalf(actual-expected))<10^(-60)) then error "%1",name end if;
end proc:
assertNear(side(3/4,0,-1/8,1/4)[1],9*Pi/16,"axis lateral area"):
assertNear(side(1/2,1/2,-2,2)[1],4,"coalesced lateral area"):
assertNear(side(1/2,1/2,-2,2)[2],-4/3,"coalesced lateral normal"):
assertNear(side(1/2,1/2,-2,2)[3],4/3,"coalesced lateral first x"):
assertNear(side(1/2,1/2,-2,2)[4],0,"side axial reflection"):
assertNear(cap("Wendland2",1/4,1/8,0)[2],Pi/128,"contained cap first x"):
for kernelName in kernelNames do
    # At c=0 the independent Maple disc first moment has the same radial
    # profile and normalization apart from the known 3D/2D factor.
    parts,C3:=slices(kernelName);
    disc:=MomentReference:-Moment(["disc",[1/2,0],3/4],[0,0],1,kernelName,"W",[1,0]);
    assertNear(cap(kernelName,3/4,1/2,0)[5],C3*disc/profiles[kernelName][1],"cap first x vs disc");
    for controlsPoint in [
        ["coaxial",3/4,0,-1/8,1/4], ["small-contained",1/8,3/16,-1/8,1/4],
        ["lower-outside",3/4,1/2,-3/2,1/4], ["short-rim",3/4,7/8,-1/64,1/32],
        ["inside-bands",3/4,1/8,0,2], ["upper-only",1/2,1/2,-2,0],
        ["mirror",1/2,1/2,0,2], ["symmetric",3/4,1,-1/8,1/8],
        ["no-hit",1/4,3/2,-1/4,1/2], ["side-only",3/4,1/2,-2,2],
        ["one-sided",1/4,1/2,1/4,3/4], ["on-side",3/4,3/4,-1/4,1/4],
        ["flat-inside",128,128-3/8,-2,1/4], ["flat-outside",512,512+3/8,-1/8,1/4],
        ["grazing",1,7/4,-1/16,1/2], ["near-axis",3/4,1/1024,-1/4,1/8]
    ] do
        caseName,R,d,lo,hi:=op(controlsPoint);
        s:=side(R,d,lo,hi);
        if not is(s[1]>=0) then error "negative side area" end if;
        a:=cap(kernelName,R,d,lo); b:=cap(kernelName,R,d,hi);
        printf("CONTROL %s %s %.18g %.18g %.18g %.18g",kernelName,caseName,evalf(R),evalf(d),evalf(lo),evalf(hi));
        for result in [op(s),op(a),op(b),-a[1],b[1]] do printf(" %.24e",evalf(result)) end do;
        printf("\n");
    end do;
end do:
# Exact chart coordinates of the worst negative retained W6 cap trace.
probe:=capTrace("Wendland6",3/4,1,29/32):
if not is(probe>0) then error "unresolved positive cap trace" end if:
printf("DIAGNOSTIC retained-Wendland6-cap 3/4 1 29/32 %.24e\n",probe):
printf("PASS finite-cylinder lateral and end-cap surface controls\n"):
