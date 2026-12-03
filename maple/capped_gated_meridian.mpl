# Exact meridian integrands for volume moments with simultaneous field gates.
# Angles and inputs are exact. A returned row contains [v0,v1,f(v)].
CappedMeridian:=module()
option package;
export Cells, Axisymmetric;
local events, dot;
dot:=(x,y)->x[1]*y[1]+x[2]*y[2]+x[3]*y[3];
events:=proc(P,v)
    local f,q,out;
    f:=numer(normal(P)); out:={};
    if has(f,v) then
        for q in [solve(f,v)] do
            if is(q::real) and is(q>0) and is(q<1) then out:=out union {q} end if;
        end do;
    end if;
    return out;
end proc;
# gates is a list of [A(v),B(v)] constructed below, each representing A+B*r>=0.
# pressure = [constant, gradient], approach = [relative velocity, symmetric strain],
# cone = [unit direction,cosine]. [] omits the corresponding field restriction.
Cells:=proc(v::name,index::list(nonnegint),power::integer,knots::list,
    R,d,caps::list,azimuth::list,hemisphere,pressure::list,approach::list,cone::list)
    local radial,z,e,discriminant,center,gates,S,b,i,j,n,ends,turns,t,
          cell,sample,lo,hi,A,B,root,g,visible,m,angular,rows,interval,p,q,term;
    if not is(azimuth[1]^2+azimuth[2]^2=1) or not member(hemisphere,{-1,1})
            or not is(R>0 and d>=0 and caps[1]<caps[2])
            or not is(0<=knots[1] and knots[1]<knots[2] and knots[2]<=1) then
        error "invalid normalized cylinder, azimuth, hemisphere or shell";
    end if;
    discriminant:=R^2-(d*azimuth[2])^2;
    if is(discriminant<=0) then return [] end if;
    center:=d*azimuth[1]; radial:=2*v/(1+v^2); z:=hemisphere*(1-v^2)/(1+v^2);
    e:=[azimuth[1]*radial,azimuth[2]*radial,z];
    gates:=[[-knots[1],1],[knots[2],-1],[-caps[1],z],[caps[2],-z],
            [-center+sqrt(discriminant),radial],[center+sqrt(discriminant),-radial]];
    if nops(pressure)>0 then gates:=[op(gates),[pressure[1],dot(pressure[2],e)]] end if;
    if nops(approach)>0 then
        b,S:=op(approach);
        gates:=[op(gates),[dot(b,e),-add(add(e[i]*S[i,j]*e[j],j=1..3),i=1..3)]];
    end if;
    if nops(cone)>0 and normal(dot(cone[1],e)-cone[2])<>0 then
        gates:=[op(gates),[dot(cone[1],e)-cone[2],0]];
    end if;
    # Zero of a slope reverses the inequality. Crossing two candidate radii
    # changes which one is active. No sampling is used to locate those events.
    turns:={0,1}; ends:=[];
    for g in gates do
        A,B:=op(g); turns:=turns union events(A,v) union events(B,v);
        if normal(B)<>0 then ends:=[op(ends),normal(-A/B)] end if;
    end do;
    for i to nops(ends) do for j from i+1 to nops(ends) do
        turns:=turns union events(ends[i]-ends[j],v);
    end do end do;
    interval:=sort([op(turns)],(p,q)->is(p<q)); rows:=[];
    m:=add(t,t in index)+power+3;
    if m<=0 then error "radial power outside the finite-moment inventory" end if;
    angular:=4*v/(1+v^2)^2*mul(e[i]^index[i],i=1..3)/m;
    for cell to nops(interval)-1 do
        sample:=(interval[cell]+interval[cell+1])/2; lo:=knots[1]; hi:=knots[2]; visible:=true;
        for g in gates do
            A,B:=op(g);
            if normal(B)=0 then
                if is(eval(A,v=sample)<=0) then visible:=false; break end if;
            else
                root:=normal(-A/B);
                if is(eval(B,v=sample)>0) then
                    if is(eval(root-lo,v=sample)>0) then lo:=root end if;
                elif is(eval(root-hi,v=sample)<0) then hi:=root;
                end if;
            end if;
        end do;
        if visible and is(eval(hi-lo,v=sample)>0) then
            term:=normal(angular*(hi^m-lo^m));
            if term<>0 then rows:=[op(rows),[interval[cell],interval[cell+1],term]] end if;
        end if;
    end do;
    return rows;
end proc;
# Exact FULL volume at d=0 with axial pressure, an axial relative velocity,
# transverse-isotropic strain, and an axial cone. Odd transverse moments vanish.
Axisymmetric:=proc(index::list(nonnegint),power::integer,knots::list,R,caps::list,
                  pressure::list,approach::list,cone::list)
    local i,j,k,theta,he,v,cells,row,p,g,c,direction,b,st,sz,angular,value;
    i,j,k:=op(index);
    if irem(i,2)=1 or irem(j,2)=1 then return 0 end if;
    angular:=2*Beta((i+1)/2,(j+1)/2);
    # This representative has both transverse components nonzero. Remove
    # its azimuthal monomial after integrating the two rational meridians.
    direction:=[3/5,4/5]; p:=[]; g:=[]; c:=[];
    if nops(pressure)>0 then p:=[pressure[1],[0,0,pressure[2]]] end if;
    if nops(approach)>0 then
        b,st,sz:=op(approach);
        g:=[[0,0,b],Matrix([[st,0,0],[0,st,0],[0,0,sz]])];
    end if;
    if nops(cone)>0 then c:=[[0,0,1],cone[1]] end if;
    value:=0;
    for he in [-1,1] do
        cells:=Cells(v,index,power,knots,R,0,caps,direction,he,p,g,c);
        for row in cells do
            value:=value+int(row[3],v=row[1]..row[2]);
        end do;
    end do;
    return simplify(value*angular/(direction[1]^i*direction[2]^j));
end proc;
end module:
