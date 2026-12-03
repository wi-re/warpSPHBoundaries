# Constant-stress lever-by-normal tensor at unit support.
restart:
Digits:=80:
read "maple/cap_trace_reference.mpl":
read "maple/moment_reference.mpl":

# Integrate the axial coordinate directly. A positive-z strip has a flat
# interval ending at its outer cap and a curved interval ending on the sphere.
sideBand:=proc(R,d,A,l,h)
    local S,H,t0,t1,weights,t,elliptic,p,k,left,right,B,J,bound,n,C,D,flat,curved,axial;
    H:=sqrt(A);
    if is(h<=l or l>=H) then return [0,0,0] end if;
    if d=0 then
        B:=Pi*R^2*(min(h,H)-l);
        return [B,B,0];
    end if;
    S:=4*R*d;
    t0:=arcsin(sqrt(min(1,max(0,A-h^2)/S)));
    t1:=arcsin(sqrt(min(1,(A-l^2)/S)));
    C:=2*sin(t)^2-1;
    D:=(d+R*C)*C;
    # The y entry is y n_y=R sin(phi)^2 and cos(phi)=C.
    weights:=[D,R*(1-C^2),C];
    flat:=[seq(evalf(int(expand(weights[n]),t=0..t0)),n=1..3)];
    curved:=[seq(evalf(int(expand(weights[n]),t=t0..t1)),n=1..3)];
    axial:=evalf(int(expand((A-l^2-S*sin(t)^2)*C),t=t0..t1));
    elliptic:=proc(phi)
        local s,m,J,n,B,scale,k,u;
        scale:=sqrt(min(A,S)/S);
        s:=evalf(sin(phi)/scale);
        if is(abs(s-1)<10^(-75)) then s:=1 end if;
        if A=S then return [seq(s^(2*n+1)/(2*n+1),n=0..2)] end if;
        m:=min(A,S)/max(A,S); k:=sqrt(m);
        J:=[evalf(EllipticF(s,k))];
        J:=[op(J),(J[1]-evalf(EllipticE(s,k)))/m];
        B:=s*sqrt((1-s^2)*(1-m*s^2));
        for n from 1 to 2 do
            J:=[op(J),(s^(2*n-2)*B-(2*n-1)*J[n]+2*n*(1+m)*J[n+1])/((2*n+1)*m)];
        end do;
        u:=scale^2;
        if S<A then return [seq(J[n+1]-m*J[n+2],n=0..2)] end if;
        return [seq(scale*u^n*(J[n+1]-J[n+2]),n=0..2)];
    end proc;
    left:=elliptic(t0); right:=elliptic(t1);
    J:=[seq(right[n]-left[n],n=1..3)];
    p:=subs(sin(t)=k,expand(D));
    B:=add(coeff(p,k,2*n)*J[n+1],n=0..2);
    bound:=add(coeff(expand(R*(1-(2*k-1)^2)),k,n)*J[n+1],n=0..2);
    return 4*R*[(h-l)*flat[1]+H*B-l*curved[1],
                (h-l)*flat[2]+H*bound-l*curved[2],
                ((h^2-l^2)*flat[3]+axial)/2];
end proc:

sideStress:=proc(R,d,l,h)
    local A,p,n;
    A:=1-(R-d)^2;
    if R=0 or A<=0 or h<=l then return [0,0,0] end if;
    p:=sideBand(R,d,A,max(0,l),h);
    n:=sideBand(R,d,A,max(0,-h),-l);
    return [p[1]+n[1],p[2]+n[2],p[3]-n[3]];
end proc:

capStress:=proc(R,d,c,normal)
    local a,b,x,s,mpow;
    if abs(c)>=1 then return [0,0] end if;
    s:=capPowers(R,d,abs(c),1)[1];
    x:=0;
    a:=(R-d)^2+c^2; b:=(R+d)^2+c^2;
    if d<>0 and R<>0 and a<1 then
        mpow:=n->evalf(MomentReference:-circlePower(n,sqrt(a),min(1,sqrt(b)),a,b));
        x:=(-mpow(4)+(a+b)*mpow(2)-a*b*mpow(0))/(2*d);
    end if;
    return normal*[x,c*s];
end proc:

assertNear:=proc(actual,expected,label)
    if not is(abs(evalf(actual-expected))<10^(-54)) then
        error "%1: %2 versus %3",label,actual,expected;
    end if;
end proc:

controls:=[
    ["coaxial",3/4,0,-1/8,1/4],["full-surface",1/8,3/16,-1/8,1/4],
    ["lower-outside",3/4,1/2,-3/2,1/4],["short-rim",3/4,7/8,-1/64,1/32],
    ["inside-bands",3/4,1/8,0,2],["lower-mirror",1/2,1/2,-2,0],
    ["upper-mirror",1/2,1/2,0,2],["symmetric",3/4,1,-1/8,1/8],
    ["no-hit",1/4,3/2,-1/4,1/2],["side-only",3/4,1/2,-2,2],
    ["one-sided",1/4,1/2,1/4,3/4],["on-side",3/4,3/4,-1/4,1/4],
    ["flat-inside",128,128-3/8,-2,1/4],["flat-outside",512,512+3/8,-1/8,1/4],
    ["grazing",1,7/4,-1/16,1/2],["near-axis",3/4,1/1024,-1/4,1/8],
    ["narrow-cut",3/4,1/2,511/1024,513/1024],
    ["tip",1,1/4,677/1024,678/1024],["contained-cap",2,1/4,-1/4,1/8]
]:
for fixture in controls do
    caseName,R,d,l,h:=op(fixture);
    side:=sideStress(R,d,l,h);
    bottom:=capStress(R,d,l,-1);
    top:=capStress(R,d,h,1);
    if caseName="full-surface" then
        # Divergence theorem on the closed cylinder entirely within support.
        vol:=Pi*R^2*(h-l);
        assertNear(side[1],vol,"closed xx");
        assertNear(side[2],vol,"closed yy");
        assertNear(bottom[2]+top[2],vol,"closed zz");
        assertNear(bottom[1]+top[1],0,"closed xz");
        assertNear(side[3],0,"closed zx");
    elif caseName="upper-mirror" then
        # A=span=1 on this geometry. All angular integrals have elementary values.
        assertNear(side[1],2/15,"coalesced xx");
        assertNear(side[2],8/15,"coalesced yy");
        assertNear(side[3],-Pi/8,"coalesced zx");
    elif caseName="coaxial" then
        assertNear(side[1],side[2],"rotation invariant transverse tensor");
        assertNear(side[3],0,"rotation invariant transverse-axial tensor");
    end if;
    printf("CONTROL %s %.22g %.22g %.22g %.22g",caseName,evalf(R),evalf(d),evalf(l),evalf(h));
    for result in [op(side),op(bottom),op(top)] do printf(" %.39e",evalf(result)) end do;
    printf("\n");
end do:
printf("PASS finite-cylinder constant-stress tensor controls\n"):
