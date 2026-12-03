# Explicit side/cap differentials for an ungated, filled circular cylinder.
read FileTools:-JoinPath([FileTools:-ParentDirectory(__FILE__),"cylinder_reference.mpl"]):
read FileTools:-JoinPath([FileTools:-ParentDirectory(__FILE__),"kernel_profiles.mpl"]):

CappedFluxReference := module()
option package;
export Coordinate, Polynomial, Kernel, Reduce, ReduceFlux, DetailedFlux, Hessian, Surface;
local u, exact, before, ordered, normalization, profilePower, prefixLayers, checkGeometry,
      symmetryZero, ball, coaxial, appendRow, logRows, axialRows, sideRows, capRows, coaxialSurface, scaled, plain, reduced;
Coordinate := () -> u;
exact := x -> type(x,realcons) and indets(x,float)={};
before := (x,y) -> is(x<y);
ordered := x -> sort(convert(convert(x,set),list),before);

normalization := proc(kernelName)
    option remember;
    local k,lo,hi,sumValue,r;
    k:=profiles[kernelName];
    lo:=0; sumValue:=0;
    for hi in k[2] do
        sumValue:=sumValue+int(r^2*k[3](r,(lo+hi)/2),r=lo..hi);
        lo:=hi;
    end do;
    return 1/(4*Pi*sumValue);
end proc;
profilePower := proc(family,n)
    if family="W" then return n,1
    elif family="K1" then return n-2,-n
    elif family="Wrr" then return n-2,n*(n-1)
    elif family="L" then return n-2,n*(n+1)
    elif family="A" then return n-4,n
    elif family="D" then return n-4,n*(n-1)
    elif family="HAngular" then return n-4,n*(n-2)
    else error "unknown radial profile %1",family
    end if;
end proc;

# A profile is a list of [lo,hi,[[radial power,coefficient],...]].
# Coefficients include the normalization supplied by the caller.
Polynomial := proc(knots::list, expressions::list, variable::name, family::string:="W")
    local k,lo,hi,w,p,n,rows,layer,multiplier,coefficient;
    if nops(knots)<>nops(expressions) or nops(knots)=0 or knots[-1]<>1
        or not andmap(exact,knots) then error "expected exact knots ending at one";
    end if;
    lo:=0; rows:=[];
    for k to nops(knots) do
        hi:=knots[k];
        if not before(lo,hi) then error "unordered knots" end if;
        w:=expand(expressions[k]);
        if not type(w,polynom(realcons,variable)) or indets(w,float)<>{} then
            error "expected an exact polynomial at knot %1",hi;
        end if;
        layer:=[];
        if w<>0 then
            for n from 0 to degree(w,variable) do
                p,multiplier:=profilePower(family,n);
                coefficient:=multiplier*coeff(w,variable,n);
                if coefficient<>0 then layer:=[op(layer),[p,coefficient]] end if;
            end do;
        end if;
        rows:=[op(rows),[lo,hi,layer]];
        lo:=hi;
    end do;
    return rows;
end proc;

Kernel := proc(kernelName::string,family::string)
    option remember;
    local spec,lo,hi,coefficients,r,scale;
    if family="volume" then return [[0,1,[[0,1]]]]
    elif family="cone" then return [[0,1,[[0,3/Pi],[1,-3/Pi]]]]
    elif family="cone-gradient" then return [[0,1,[[-1,3/Pi]]]]
    end if;
    if not member(kernelName,kernelNames) then error "unknown simulation kernel %1",kernelName end if;
    spec:=profiles[kernelName]; scale:=normalization(kernelName);
    lo:=0; coefficients:=[];
    for hi in spec[2] do
        coefficients:=[op(coefficients),scale*spec[3](r,(lo+hi)/2)];
        lo:=hi;
    end do;
    return Polynomial(spec[2],coefficients,r,family);
end proc;

checkGeometry := proc(d,R,caps,alpha,profile)
    local m,lo,hi,entry,term,p;
    if not type(caps,list) or nops(caps)<>2 or not andmap(exact,[d,R,op(caps)])
        or not (is(d>=0) and is(R>0) and before(op(caps))) then error "invalid exact cylinder geometry";
    end if;
    if not type(alpha,list(nonnegint)) or nops(alpha)<>3 or add(p,p in alpha)>4 then
        error "expected three Cartesian powers through total degree four";
    end if;
    m:=add(p,p in alpha); lo:=0;
    for entry in profile do
        if not type(entry,[anything,anything,list]) or entry[1]<>lo or not exact(entry[2])
            or not before(lo,entry[2]) then error "invalid radial layer";
        end if;
        hi:=entry[2];
        for term in entry[3] do
            if not type(term,[integer,anything]) or not exact(term[2]) or m+term[1]+3<=0 then
                error "invalid or nonintegrable radial power";
            end if;
        end do;
        lo:=hi;
    end do;
    if lo<>1 then error "expected radial support one" end if;
end proc;

prefixLayers := proc(profile,m)
    local entry,term,lo,hi,p,c,prefix,terms,rows,q,constant,powers;
    prefix:=0; rows:=[];
    for entry in profile do
        lo,hi,terms:=op(entry); constant:=prefix; powers:=[];
        for term in terms do
            p,c:=op(term); q:=m+p+3;
            constant:=constant-c*lo^q/q;
            prefix:=prefix+c*(hi^q-lo^q)/q;
            if c<>0 then powers:=[op(powers),[p,c/q]] end if;
        end do;
        if constant<>0 then powers:=[op(powers),[-m-3,constant]] end if;
        rows:=[op(rows),[lo,hi,powers]];
    end do;
    return [op(rows),[1,infinity,[[ -m-3,prefix ]]]];
end proc;

symmetryZero := proc(alpha,caps)
    return irem(alpha[2],2)=1 or (irem(alpha[3],2)=1 and is(caps[1]=-caps[2]));
end proc;
ball := proc(profile,alpha)
    local m,k,entry,term,p,c,solidAngle,value;
    if ormap(x->irem(x,2)=1,alpha) then return 0 end if;
    m:=add(k,k in alpha);
    solidAngle:=2*mul(GAMMA((k+1)/2),k in alpha)/GAMMA((m+3)/2);
    value:=0;
    for entry in profile do
        for term in entry[3] do
            p,c:=op(term);
            value:=value+c*(entry[2]^(m+p+3)-entry[1]^(m+p+3))/(m+p+3);
        end do;
    end do;
    return simplify(solidAngle*value);
end proc;
coaxial := proc(profile,alpha,R,caps)
    local entry,term,p,c,value;
    value:=0;
    for entry in profile do
        for term in entry[3] do
            p,c:=op(term);
            if c<>0 then
                value:=value+c*CylinderReference:-CoaxialMoment(alpha,p,entry[1..2],R,caps);
            end if;
        end do;
    end do;
    return simplify(value);
end proc;

appendRow := proc(rows,boundary,bounds,coefficient,argument,source::list:=[])
    if coefficient=0 then return rows end if;
    return [op(rows),[boundary,bounds,coefficient,argument,source]];
end proc;

# Split affine combinations of log atoms without absorbing constant
# logarithms into the algebraic coefficient.
logRows := proc(rows,boundary,bounds,expression,weight,source)
    local atom,atoms,mark,linear,coef,arg,left;
    atoms:=indets(expression,specfunc(anything,ln));
    linear:=expression; left:=rows;
    for atom in atoms do
        linear:=subs(atom=0,linear);
        mark:=subs(atom='_fluxLog',expression);
        coef:=coeff(expand(mark),'_fluxLog',1);
        arg:=op(1,atom);
        if arg<>1 then left:=appendRow(left,boundary,bounds,weight*coef,arg,source) end if;
    end do;
    return appendRow(left,boundary,bounds,weight*linear,1);
end proc;
axialRows := proc(rows,bounds,z,k,p,weight)
    local F,kind;
    if irem(k,2)=1 then kind:="radial"
    elif irem(p,2)=0 then kind:="atan"
    else kind:="asinh" end if;
    F:=CylinderReference:-AxialPrimitive(k,p,u,'_fluxZ');
    F:=subs(arcsinh('_fluxZ'/sqrt(u))=ln((sqrt(u+'_fluxZ'^2)+'_fluxZ')/sqrt(u)),
            arctan('_fluxZ'/sqrt(u))=ln((sqrt(u)+I*'_fluxZ')/(sqrt(u)-I*'_fluxZ'))/(2*I),F);
    F:=subs('_fluxZ'=z,F);
    return logRows(rows,"side",bounds,F,weight,[kind,z]);
end proc;

sideRows := proc(d,R,caps,alpha,layers,normalMeasure)
    local a,b,D,weight,i,j,k,entry,lo,hi,powers,events,edge,cell,U,mid,high,low,
          bands,band,bottom,top,z,p,c,rows,term;
    i,j,k:=op(alpha); a:=(d-R)^2; b:=(d+R)^2; D:=(u-a)*(b-u);
    weight:=((u+d^2-R^2)/(2*d))^i*(D/(4*d^2))^(j/2)*normalMeasure/sqrt(D);
    rows:=[];
    for entry in layers do
        lo,hi,powers:=op(entry);
        if nops(powers)=0 or not before(a,hi^2) then next end if;
        events:=[a,b];
        for edge in [lo^2,hi^2,seq(lo^2-z^2,z in caps),seq(hi^2-z^2,z in caps)] do
            if before(a,edge) and before(edge,b) then events:=[op(events),edge] end if;
        end do;
        events:=ordered(events);
        for cell to nops(events)-1 do
            U:=events[cell..cell+1]; mid:=(U[1]+U[2])/2;
            if not before(mid,hi^2) then next end if;
            if hi=infinity then high:=infinity else high:=sqrt(hi^2-u) end if;
            if before(mid,lo^2) then
                low:=sqrt(lo^2-u);
                bands:=[[-high,-low],[low,high]];
            else
                bands:=[[-high,high]];
            end if;
            for band in bands do
                bottom,top:=op(band);
                if before(subs(u=mid,bottom),caps[1]) then bottom:=caps[1] end if;
                if before(caps[2],subs(u=mid,top)) then top:=caps[2] end if;
                if not before(subs(u=mid,bottom),subs(u=mid,top)) then next end if;
                for term in powers do
                    p,c:=op(term);
                    if c=0 then next end if;
                    rows:=axialRows(rows,U,top,k,p,c*weight);
                    rows:=axialRows(rows,U,bottom,k,p,-c*weight);
                end do;
            end do;
        end do;
    end do;
    return rows;
end proc;

capRows := proc(d,R,cap,normalMeasure,alpha,layers,boundary)
    local a,b,D,v,r,lo,hi,powers,left,right,low,top,angular,mean,algebraic,rows,
          i,j,k,capFactor,entry,term,theta,p,c,H,current,prefix,n,m;
    if normalMeasure=0 then return [] end if;
    i,j,k:=op(alpha); a:=(d-R)^2; b:=(d+R)^2; D:=(u-a)*(b-u);
    v:=(u+d^2-R^2)/(2*d*sqrt(u));
    r:=sqrt(u+cap^2);
    angular:=CylinderReference:-AngularMoment(i,j,theta);
    mean:=simplify(subs(theta=Pi,angular)/Pi);
    algebraic:=simplify(subs(theta=0,subs({sin(theta)=sqrt(D)/(2*d*sqrt(u)),cos(theta)=v},
                                        angular-mean*theta)));
    capFactor:=normalMeasure*cap^k/2; rows:=[]; prefix:=0;
    if capFactor=0 then return [] end if;
    for entry in layers do
        lo,hi,powers:=op(entry);
        left:=max(0,lo^2-cap^2); right:=min(b,hi^2-cap^2);
        if not before(left,right) then next end if;
        low:=max(a,left); top:=right;
        if before(low,top) and algebraic<>0 then
            for term in powers do
                p,c:=op(term);
                rows:=appendRow(rows,boundary,[low,top],capFactor*c*u^((i+j)/2)*r^p*algebraic,1);
            end do;
        end if;
        if mean=0 then next end if;
        m:=(i+j)/2; H:=0;
        for term in powers do
            p,c:=op(term);
            for n from 0 to m do
                current:=2*c*binomial(m,n)*(-cap^2)^(m-n);
                if 2*n+p+2=0 then
                    H:=H+current*ln(r);
                else
                    H:=H+current*r^(2*n+p+2)/(2*n+p+2);
                end if;
            end do;
        end do;
        H:=prefix+H-subs(u=left,H);
        if before(low,top) then
            rows:=logRows(rows,boundary,[low,top],H,
                          capFactor*mean*(u-d^2+R^2)/(2*u*sqrt(D)),["radial",cap]);
        end if;
        prefix:=subs(u=right,H);
    end do;
    return rows;
end proc;

DetailedFlux := proc(d,R,caps::list,alpha::list,profile::list)
    local m,layers,k;
    checkGeometry(d,R,caps,alpha,profile);
    if symmetryZero(alpha,caps) then return [0,[]] end if;
    if d=0 then return [coaxial(profile,alpha,R,caps),[]] end if;
    m:=add(k,k in alpha);
    layers:=prefixLayers(profile,m);
    return [0,[op(sideRows(d,R,caps,alpha,layers,u+R^2-d^2)),
               op(capRows(d,R,caps[1],-caps[1],alpha,layers,"lower")),
               op(capRows(d,R,caps[2],caps[2],alpha,layers,"upper"))]];
end proc;

# Scalar surface measure on one physical face. Cap orientation and stress
# contractions belong to the caller. All inputs are in support units.
coaxialSurface := proc(R,caps,alpha,layers,boundary)
    local i,j,k,z,r,angular,total,layer,lo,hi,c,band,lower,upper,power,weight,F,term,L,H;
    i,j,k:=op(alpha);
    if irem(i,2)=1 or irem(j,2)=1 then return 0 end if;
    angular:=CylinderReference:-AngularMoment(i,j,Pi); total:=0;
    for layer in layers do
        lo,hi:=op(layer[1..2]);
        if boundary="side" then
            if not before(R,hi) then next end if;
            L:=sqrt(max(0,lo^2-R^2)); H:=sqrt(hi^2-R^2);
            for band in [[-H,-L],[L,H]] do
                lower:=max(caps[1],band[1]); upper:=min(caps[2],band[2]);
                if not before(lower,upper) then next end if;
                for term in layer[3] do
                    power,weight:=op(term);
                    F:=CylinderReference:-AxialPrimitive(k,power,R^2,z);
                    total:=total+weight*R^(i+j+1)*(subs(z=upper,F)-subs(z=lower,F));
                end do;
            end do;
        else
            if boundary="lower" then c:=caps[1] else c:=caps[2] end if;
            lower:=max(abs(c),lo); upper:=min(sqrt(R^2+c^2),hi);
            if not before(lower,upper) then next end if;
            for term in layer[3] do
                power,weight:=op(term);
                total:=total+weight*c^k*int(expand((r^2-c^2)^((i+j)/2)*r^(power+1)),r=lower..upper);
            end do;
        end if;
    end do;
    return simplify(angular*total);
end proc;

Surface := proc(d,R,caps::list,alpha::list,kernelName::string,boundary::string)
    local profile,c,h;
    if not member(boundary,{"side","upper","lower"}) then error "expected a physical side or cap" end if;
    if kernelName="geometry" then profile:=Kernel(kernelName,"volume") else profile:=Kernel(kernelName,"W") end if;
    checkGeometry(d,R,caps,alpha,profile);
    if irem(alpha[2],2)=1 then return [0,[]] end if;
    if d=0 then return [coaxialSurface(R,caps,alpha,profile,boundary),[]] end if;
    if boundary="side" then
        if symmetryZero(alpha,caps) then return [0,[]] end if;
        return [0,sideRows(d,R,caps,alpha,profile,2*R)];
    end if;
    if boundary="lower" then c:=caps[1] else c:=caps[2] end if;
    if is(c^2>=1) then return [0,[]] end if;
    h:=sqrt(1-c^2);
    if is(d>=R+h) then return [0,[]] end if;
    if is(d+h<=R) then return [coaxialSurface(h,caps,alpha,profile,boundary),[]] end if;
    # Beyond support the angular primitive is constant. Keep its remaining
    # arc up to the far rim when integrating the angular mean by parts.
    return [0,capRows(d,R,c,1,alpha,[op(profile),[1,infinity,[]]],boundary)];
end proc;

reduced := proc(d,R,caps::list,alpha::list,profile::list)
    checkGeometry(d,R,caps,alpha,profile);
    if symmetryZero(alpha,caps) or is(max(d-R,0)^2+max(caps[1],-caps[2],0)^2>=1) then
        return [0,[]];
    end if;
    if is(d+1<=R) and is(caps[1]<=-1) and is(caps[2]>=1) then
        return [ball(profile,alpha),[]];
    end if;
    return DetailedFlux(d,R,caps,alpha,profile);
end proc;

plain := proc(result)
    local row;
    return [result[1],[seq(row[1..4],row in result[2])]];
end proc;
ReduceFlux := (d,R,caps,alpha,profile) -> plain(DetailedFlux(d,R,caps,alpha,profile));
Reduce := (d,R,caps,alpha,profile) -> plain(reduced(d,R,caps,alpha,profile));

scaled := proc(result,factor)
    local row;
    return [factor*result[1],[seq([row[1],row[2],factor*row[3],row[4],row[5]],row in result[2])]];
end proc;
Hessian := proc(d,R,caps::list,kernelName::string,beta::list,axes::list,detail::truefalse:=false)
    local angular,j,index,diagonal;
    if not type(axes,[posint,posint]) or max(op(axes))>3
        or not type(beta,[nonnegint,nonnegint,nonnegint]) or add(j,j in beta)>2 then
        error "expected Hessian component indices and a spatial test through degree two";
    end if;
    index:=[seq(beta[j]+piecewise(j=axes[1],1,0)+piecewise(j=axes[2],1,0),j=1..3)];
    angular:=reduced(d,R,caps,index,Kernel(kernelName,"HAngular"));
    if axes[1]=axes[2] then
        diagonal:=scaled(reduced(d,R,caps,beta,Kernel(kernelName,"K1")),-1);
        angular:=[angular[1]+diagonal[1],[op(angular[2]),op(diagonal[2])]];
    end if;
    if detail then return angular end if;
    return plain(angular);
end proc;
end module:
