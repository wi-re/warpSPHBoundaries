# Exact compact-flux contours for unweighted cone coverage in a capped cylinder.
# A contour is [constant, origin rows, side rows, cap rows]. A row is
# [first, last, differential] in one finite half-angle chart.
CappedObliqueCone := module()
option package;
export Contour, Volume;
local truth, roots, partition, witness, dot, circle, basis, direction, gate,
      sideRows, capForm, capRows, originRows;

truth:=proc(statement)
    local decision;
    decision:=is(statement);
    if decision=FAIL then error "unresolved exact comparison %1",statement end if;
    return decision;
end proc;

roots:=proc(f,t)
    local q,p,out;
    p:=numer(normal(f)); out:={};
    if not has(p,t) then return out end if;
    for q in [RealDomain:-solve(p,t)] do
        if truth(-1<q) and truth(q<1) then out:=out union {q} end if;
    end do;
    return out;
end proc;

partition:=proc(events,t)
    local f,ends,sorted,distinct,q;
    ends:={-1,1};
    for f in events do ends:=ends union roots(f,t) end do;
    sorted:=sort([op(ends)],(p,q)->truth(p<q));
    distinct:=[sorted[1]];
    for q in sorted[2..-1] do
        if truth(distinct[-1]<q) then distinct:=[op(distinct),q] end if;
    end do;
    return distinct;
end proc;

# A rational witness isolates the sign on an already exact open cell.
witness:=proc(lo,hi)
    local left,right,mid;
    left:=-1; right:=1;
    do
        mid:=(left+right)/2;
        if truth(mid<=lo) then left:=mid
        elif truth(mid>=hi) then right:=mid
        else return mid
        end if;
    end do;
end proc;

dot:=(p,q)->p[1]*q[1]+p[2]*q[2]+p[3]*q[3];
circle:=(t,sign)->[sign*(1-t^2)/(1+t^2),sign*2*t/(1+t^2)];

basis:=proc(n)
    local q,v;
    q:=sqrt(n[1]^2+n[2]^2);
    if q=0 then return [[1,0,0],[0,n[3],0]] end if;
    v:=[-n[2]/q,n[1]/q,0];
    return [v,[-n[3]*n[1]/q,-n[3]*n[2]/q,q]];
end proc;

direction:=proc(t,sign,n,mu)
    local b,w,s,i;
    b:=basis(n); w:=circle(t,sign); s:=sqrt(1-mu^2);
    return [seq(normal(mu*n[i]+s*(b[1][i]*w[1]+b[2][i]*w[2])),i=1..3)];
end proc;

# Keep the sign discarded when squaring the cone inequality.
gate:=proc(w,r2,mu)
    if mu=-1 then return true end if;
    if truth(mu>=0) then
        return truth(w>=0) and truth(w^2>=mu^2*r2);
    end if;
    return truth(w>=0) or truth(w^2<=mu^2*r2);
end proc;

sideRows:=proc(t,R,d,l,h,n,mu)
    local sg,p,x,y,u,w,A,B,events,ends,j,mid,um,wm,bounds,k,lo,hi,z,zm,sgn,
          rv,signedRoot,rows,ds,loValue,hiValue;
    rows:=[];
    A:=n[3]^2-mu^2;
    for sg in [1,-1] do
        p:=circle(t,sg); x:=d+R*p[1]; y:=R*p[2];
        u:=normal(x^2+y^2);
        w:=normal(n[1]*x+n[2]*y);
        B:=normal(w^2+A*u);
        events:=[u,u-1,u+l^2-1,u+h^2-1];
        if mu<>-1 then
            events:=[op(events),w,B,
                (w+n[3]*l)^2-mu^2*(u+l^2),(w+n[3]*h)^2-mu^2*(u+h^2),
                (w-mu)^2-n[3]^2*(1-u),(w+mu)^2-n[3]^2*(1-u)];
        end if;
        ends:=partition(events,t);
        ds:=normal(2*R*(R+d*p[1])/(3*(1+t^2)));
        for j to nops(ends)-1 do
            mid:=witness(ends[j],ends[j+1]); um:=eval(u,t=mid);
            if truth(um>=1) then next end if;
            wm:=eval(w,t=mid);
            bounds:=[[l,0],[h,0],[-sqrt(1-u),1],[sqrt(1-u),1]];
            if mu=0 then
                if n[3]<>0 then bounds:=[op(bounds),[-w/n[3],0]] end if;
            elif mu<>-1 then
                if A<>0 and truth(eval(B,t=mid)>=0) then
                    bounds:=[op(bounds),[(-w*n[3]-abs(mu)*sqrt(B))/A,2],
                                        [(-w*n[3]+abs(mu)*sqrt(B))/A,2]];
                elif A=0 and truth(wm<>0) then
                    bounds:=[op(bounds),[(mu^2*u-w^2)/(2*w*n[3]),2]];
                end if;
            end if;
            # Keep only the cone roots on the unsquared sheet.
            if mu<>0 and mu<>-1 then
                bounds:=select(root->root[2]<>2 or
                               truth(eval((w+n[3]*root[1])/mu,t=mid)>0),bounds);
            end if;
            bounds:=sort(bounds,(p,q)->truth(eval(p[1]-q[1],t=mid)<0));
            for k to nops(bounds)-1 do
                lo,hi:=bounds[k],bounds[k+1];
                loValue:=eval(lo[1],t=mid); hiValue:=eval(hi[1],t=mid);
                if not truth(loValue<hiValue) then next end if;
                zm:=(loValue+hiValue)/2;
                if truth(zm<l) or truth(zm>h) or truth(um+zm^2>=1)
                    or not gate(wm+n[3]*zm,um+zm^2,mu) then next end if;
                for sgn in [-1,1] do
                    if sgn=-1 then signedRoot:=lo else signedRoot:=hi end if;
                    z:=signedRoot[1];
                    if z=0 then next end if;
                    if signedRoot[2]=1 then rv:=1;
                    elif signedRoot[2]=2 then
                        rv:=(w+n[3]*z)/mu;
                    else rv:=sqrt(u+z^2);
                    end if;
                    rows:=[op(rows),[ends[j],ends[j+1],sgn*ds*(z-z/(u*rv))]];
                end do;
            end do;
        end do;
    end do;
    return rows;
end proc;

capForm:=(x,y,r,c,t)->(1/2-1/(abs(c)*r*(r+abs(c))))*(x*diff(y,t)-y*diff(x,t));

capRows:=proc(t,R,d,c,normalSign,n,mu)
    local h,curves,curve,sg,p,x,y,r2,w,B,U,ends,j,mid,xx,yy,rr,ww,grad,
          e,ez,r,body,sphere,rows,diffForm;
    if c=0 or truth(abs(c)>=1) then return [] end if;
    h:=sqrt(1-c^2); rows:=[];
    curves:=[[d,R],[0,h]];
    if d=0 and truth(R=h) then curves:=[[d,R]] end if;
    for curve in curves do
        for sg in [1,-1] do
            p:=circle(t,sg); x:=curve[1]+curve[2]*p[1]; y:=curve[2]*p[2];
            B:=normal((x-d)^2+y^2-R^2); U:=normal(x^2+y^2-h^2);
            r2:=normal(x^2+y^2+c^2);
            w:=normal(n[1]*x+n[2]*y+n[3]*c);
            ends:=partition([B,U,w,w^2-mu^2*r2],t);
            diffForm:=normalSign*c/3*capForm(x,y,sqrt(r2),c,t);
            for j to nops(ends)-1 do
                mid:=witness(ends[j],ends[j+1]); ww:=eval(w,t=mid); rr:=sqrt(eval(r2,t=mid));
                if truth(eval(B,t=mid)>0) or truth(eval(U,t=mid)>0) or not gate(ww,rr^2,mu)
                    then next end if;
                # At coincidence the circle contributes only when its
                # inward normal points into the cone.
                if mu<>-1 and truth(ww=mu*rr) then
                    xx:=eval(x,t=mid); yy:=eval(y,t=mid);
                    grad:=(n[1]*rr-mu*xx)*(curve[1]-xx)-(n[2]*rr-mu*yy)*yy;
                    if not truth(grad>0) then next end if;
                end if;
                rows:=[op(rows),[ends[j],ends[j+1],diffForm]];
            end do;
        end do;
    end do;
    if mu=-1 then return rows end if;
    for sg in [1,-1] do
        e:=direction(t,sg,n,mu); ez:=e[3];
        if ez=0 then next end if;
        r:=normal(c/ez);
        x:=normal(r*e[1]); y:=normal(r*e[2]);
        body:=normal((c*e[1]-d*ez)^2+(c*e[2])^2-R^2*ez^2);
        sphere:=normal(c^2-ez^2);
        # A coincident circle came from its disk boundary above.
        if body=0 or sphere=0 then next end if;
        ends:=partition([ez,body,sphere],t);
        diffForm:=normal(normalSign*abs(c)/3*capForm(x,y,r,c,t));
        for j to nops(ends)-1 do
            mid:=witness(ends[j],ends[j+1]);
            if truth(eval(r,t=mid)>0) and truth(eval(body,t=mid)<0)
                and truth(eval(sphere,t=mid)<0) then
                rows:=[op(rows),[ends[j],ends[j+1],diffForm]];
            end if;
        end do;
    end do;
    return rows;
end proc;

originRows:=proc(t,R,d,l,h,n,mu)
    local hemispheres,hnormal,sg,e,q,ends,j,mid,rows,events,allowed,weight;
    if truth(d>R) or truth(l>0) or truth(h<0) then return [0,[]] end if;
    hemispheres:=[];
    if truth(d=R) then hemispheres:=[[1,0,0]] end if;
    if l=0 then hemispheres:=[op(hemispheres),[0,0,1]] end if;
    if h=0 then hemispheres:=[op(hemispheres),[0,0,-1]] end if;
    if mu=-1 then return [4*Pi/(3*2^nops(hemispheres)),[]] end if;
    if nops(hemispheres)=0 then return [2*Pi*(1-mu)/3,[]] end if;
    if mu=0 then
        for hnormal in hemispheres do
            if truth(dot(hnormal,n)=-1) then return [0,[]] end if;
        end do;
        hemispheres:=select(q->not truth(dot(q,n)=1),hemispheres);
    end if;
    rows:=[];
    for sg in [1,-1] do
        e:=direction(t,sg,n,mu);
        events:=[seq(dot(q,e),q in hemispheres)];
        ends:=partition(events,t);
        for j to nops(ends)-1 do
            mid:=witness(ends[j],ends[j+1]); allowed:=true;
            for q in events do if truth(eval(q,t=mid)<0) then allowed:=false; break end if end do;
            if allowed then rows:=[op(rows),[ends[j],ends[j+1],2*(1-mu)/(3*(1+t^2))]] end if;
        end do;
        for hnormal in hemispheres do
            weight:=dot(n,hnormal);
            if weight=0 then next end if;
            e:=direction(t,sg,hnormal,0);
            events:=[normal(dot(n,e)-mu),seq(dot(q,e),q in hemispheres)];
            ends:=partition(events,t);
            for j to nops(ends)-1 do
                mid:=witness(ends[j],ends[j+1]); allowed:=true;
                for q in events do if truth(eval(q,t=mid)<0) then allowed:=false; break end if end do;
                if allowed then
                    rows:=[op(rows),[ends[j],ends[j+1],2*weight/(3*(1+t^2)*(1+dot(n,e)))]];
                end if;
            end do;
        end do;
    end do;
    return [0,rows];
end proc;

Contour:=proc(t::name,R,d,caps::list,n::list,mu)
    local l,h,origin,side,cap;
    if nops(caps)<>2 or nops(n)<>3 or indets([R,d,caps,n,mu],float)<>{}
        or not truth(dot(n,n)=1) or not truth(-1<=mu and mu<=1)
        or not truth(R>=0 and d>=0) then error "expected exact normalized geometry and cone" end if;
    l,h:=op(caps);
    if mu=1 or R=0 or truth(l>=h) or truth(l>=1) or truth(h<=-1)
        or truth(d-R>=1) then return [0,[],[],[]] end if;
    origin:=originRows(t,R,d,l,h,n,mu);
    side:=sideRows(t,R,d,l,h,n,mu);
    cap:=[op(capRows(t,R,d,l,-1,n,mu)),op(capRows(t,R,d,h,1,n,mu))];
    return [op(origin),side,cap];
end proc;

# Inert exact endpoint integrals. Calling value is separate from construction.
Volume:=proc(t::name,R,d,caps::list,n::list,mu)
    local row,contour;
    contour:=Contour(t,R,d,caps,n,mu);
    return contour[1]+add(Int(row[3],t=row[1]..row[2]),
                        row in [op(contour[2]),op(contour[3]),op(contour[4])]);
end proc;
end module:
