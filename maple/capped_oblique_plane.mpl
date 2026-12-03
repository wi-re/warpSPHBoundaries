# Exact contour for a tilted pressure plane intersecting a finite solid cylinder.
# Output rows [t0,t1,differential] are ordered along one oriented boundary piece.
# t is supplied by the caller. No numerical integration takes place.
CappedPressurePlane := module()
option package;
export Contour;
local realRoots, addPiece;
realRoots:=proc(f,t,a,b)
    local r,v;
    if not has(f,t) then return {} end if;
    return {seq(`if`(is(r::real) and is(a<r) and is(r<b),r,NULL),
                r in [solve(numer(normal(f)),t)])};
end proc;

addPiece:=proc(X,Y,t,a,b,left,right,h,pieces,j,split)
    local q2,events,knots,row,r,k,v,mid,rr,P,P0,expr,cut,answer,s,i,A,w,rrPoly;
    q2:=normal(X^2+Y^2); rr:=h^2+q2;
    events:={a,b,op(realRoots(X-left,t,a,b)),op(realRoots(X-right,t,a,b))};
    P0:=0;
    for row in pieces do
        k:=row[1];
        if is(abs(h)<k) then
            P0:=row[2](abs(h));
            break;
        end if;
    end do;
    # All piece boundaries split the contour regardless of the foot radius.
    for row in pieces do events:=events union realRoots(rr-row[1]^2,t,a,b) end do;
    cut:=sort([op(events)],(s,i)->is(s<i)); answer:=[];
    for i to nops(cut)-1 do
        mid:=(cut[i]+cut[i+1])/2;
        v:=eval(X,t=mid);
        if is(v<left) or is(v>right) then next end if;
        P:=0;
        for row in pieces do
            if is(eval(rr,t=mid)<row[1]^2) then
                P:=row[2](w); break;
            end if;
        end do;
        if j=0 then
            expr:=h*(P0-P)/q2*(X*diff(Y,t)-Y*diff(X,t));
            if h=0 then expr:=0 end if;
        elif j=1 then expr:=-P*diff(Y,t);
        else expr:=P*diff(X,t);
        end if;
        if expr<>0 then
            rrPoly:=rem(expand(expr),w^2-rr,w);
            if split then
                answer:=[op(answer),[cut[i],cut[i+1],normal(coeff(rrPoly,w,0)),normal(coeff(rrPoly,w,1)),normal(rr)]];
            else
                answer:=[op(answer),[cut[i],cut[i+1],normal(eval(rrPoly,w=sqrt(rr))) ]];
            end if;
        end if;
    end do;
    return answer;
end proc;

# In global coordinates n=(nt,0,nz), cylinder axis at (cx,cy).
# In-plane coordinates are along (nz,0,-nt) and (0,1,0).
Contour:=proc(t::name,R,cx,cy,lower,upper,h,nt,nz,pieces::list,j::nonnegint,split::boolean:=false)
    local left,right,o,a,b,x,y,H,sgn,answer,v,dir,u;
    if not is(nt^2+nz^2=1) or not is(nt>0) or nz=0 or j>2 then
        error "expected tilted unit normal with positive transverse component and component 0..2";
    end if;
    if not is(upper>lower and R>0) then return [] end if;
    left:=(h*nz-upper)/nt; right:=(h*nz-lower)/nt;
    a:=R/abs(nz); b:=R; o:=(cx-h*nt)/nz;
    if is(right<=o-a or left>=o+a) then return [] end if;
    answer:=[];
    # Two finite charts (-1..1) together traverse the ellipse counterclockwise.
    for sgn in [1,-1] do
        x:=o+sgn*a*(1-t^2)/(1+t^2); y:=cy+sgn*b*2*t/(1+t^2);
        answer:=[op(answer),op(addPiece(x,y,t,-1,1,left,right,h,pieces,j,split))];
    end do;
    for dir in [-1,1] do
        u:=`if`(dir=-1,left,right);
        if is(abs(u-o)<a) then
            H:=b*sqrt(1-((u-o)/a)^2);
            answer:=[op(answer),op(addPiece(u,cy+dir*H*t,t,-1,1,left,right,h,pieces,j,split))];
        end if;
    end do;
    return answer;
end proc;
end module:
