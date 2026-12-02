# Query at the origin, disc centre (-d,0), support radius 1.
# Independent Legendre arc primitives from the area oracle. Split only at
# profile knots and intersections of the physical circle with the cut line.
read "maple/moment_reference.mpl":
DiscInventoryReference := module()
option package;
export Bulk, Arc, Cutoff;
local radial, power, r, clippedArc;
radial := proc(kernel, profile, degree, surface)
    local layers, spec, lo, hi, w, f;
    if not surface then
        layers := MomentReference:-radialLayers(1,kernel,profile,degree,false);
        return subs(MomentReference:-r=r,layers);
    end if;
    spec := profiles[kernel]; lo := 0; layers := [];
    for hi in spec[2] do
        w := expand(spec[1]*spec[3](r,(lo+hi)/2));
        if profile="W" then f := w
        elif profile="K1" then f := -diff(w,r)/r
        elif profile="unit" then f := 1
        elif profile="cone" then f := 1-r
        else error "unknown surface profile %1",profile end if;
        layers := [op(layers),[lo,hi,f]]; lo := hi;
    end do;
    return layers;
end proc:
power := proc(f,lo,hi,a,b)
    local p,j,total;
    p := expand(f); total := 0;
    if p=0 then return 0 end if;
    for j from ldegree(p,r) to degree(p,r) do
        if coeff(p,r,j)<>0 then
            total := total+coeff(p,r,j)*MomentReference:-circlePower(j,lo,hi,a,b);
        end if;
    end do;
    return total;
end proc:

# On each half-circle r is monotone. For odd transverse degree,
# y_y d(phi) = +/- r dr / d. A radial divergence field has zero
# normal flux on the straight segment through the query.
clippedArc := proc(R,d,kernel,profile,i,j,bulk,gate,philo,phihi)
    local L,layers,s,ra,rb,lo,hi,ends,disc,sgn,t,v,x,y2,mid,fy,
          a,b,l,u,k,g,total,theta,ang,primitive,angle,
          phiA,phiB,knots,c;
    if d=0 then
        if gate<>[0,0] then angle := arctan(gate[2],gate[1]) end if;
        knots := [philo,phihi];
        if gate<>[0,0] then
            for k from -3 to 3 do
                c := angle+Pi/2+k*Pi;
                if is(philo<c) and is(c<phihi) then knots := [op(knots),c] end if;
            end do;
        end if;
        knots := sort(knots,(l,u)->is(l<u));
        ang := 0;
        for k to nops(knots)-1 do
            l := knots[k]; u := knots[k+1]; mid := (l+u)/2;
            if gate=[0,0] or is(gate[1]*cos(mid)+gate[2]*sin(mid)>0) then
                ang := ang+int(cos(theta)^i*sin(theta)^j,theta=l..u);
            end if;
        end do;
        layers := radial(kernel,profile,i+j,not bulk);
        for L in layers do
            if is(R<=L[2]) then
                if bulk then return ang*subs(r=R,R^(i+j+2)*L[3]) end if;
                return ang*R^(i+j+1)*subs(r=R,L[3]);
            end if;
        end do;
        return 0;
    end if;
    a := (R-d)^2; b := (R+d)^2; x := (R^2-d^2-r^2)/(2*d);
    y2 := (r^2-a)*(b-r^2)/(4*d^2); total := 0;
    layers := radial(kernel,profile,i+j,not bulk);
    for s in [-1,1] do
        if s=1 then phiA:=max(0,philo); phiB:=min(Pi,phihi)
        else phiA:=max(0,-phihi); phiB:=min(Pi,-philo) end if;
        if is(phiB<=phiA) then next end if;
        ra:=sqrt(d^2+R^2-2*d*R*cos(phiA)); rb:=sqrt(d^2+R^2-2*d*R*cos(phiB));
        ends := [ra,rb];
        if gate<>[0,0] then
            # The normal is unit. Parameterize the cut by t*(-ny,nx).
            disc := R^2-d^2*gate[1]^2;
            if is(disc>0) then
                for sgn in [-1,1] do
                    t := d*gate[2]+sgn*sqrt(disc); v := abs(t);
                    if is(s*t*gate[1]>0) and is(ra<v) and is(v<rb) then
                        ends := [op(ends),v];
                    end if;
                end do;
            end if;
        end if;
        ends := sort(ends,(l,u)->is(l<u));
        for k to nops(ends)-1 do
            l:=ends[k]; u:=ends[k+1]; mid:=(l+u)/2;
            if gate<>[0,0] and is(subs(r=mid,gate[1]*x+s*gate[2]*sqrt(y2))<=0) then next end if;
            for L in layers do
                lo := max(l,L[1]); hi := min(u,L[2]); if is(hi<=lo) then next end if;
                fy := x^i*y2^iquo(j,2)*L[3];
                if bulk then fy := fy*(r^2+R^2-d^2)/2 else fy:=fy*R end if;
                if irem(j,2)=0 then total:=total+power(fy,lo,hi,a,b)
                else
                    primitive:=int(expand(s*fy*r/d),r);
                    total:=total+subs(r=hi,primitive)-subs(r=lo,primitive);
                end if;
            end do;
        end do;
    end do;
    return total;
end proc:
Bulk := proc(R,d,k,p,i,j,gate:=[0,0])
    local unit;
    if gate=[0,0] then
        return MomentReference:-Moment(["disc",[0,0],R],[d,0],1,k,p,[i,j]);
    end if;
    if d>=R+1 then return 0 end if;
    unit := gate /~ sqrt(gate[1]^2+gate[2]^2);
    if R>=d+1 then return clippedArc(1,0,k,p,i,j,true,unit,-Pi,Pi) end if;
    return clippedArc(R,d,k,p,i,j,true,unit,-Pi,Pi);
end proc:
Arc := proc(R,d,k,p,i,j,philo,phihi)
    return clippedArc(R,d,k,p,i,j,false,[0,0],philo,phihi);
end proc:
Cutoff := proc(R,d,k,p,i,j)
    local n,t,b,delta,lo,hi,L,u,poly,total;
    n:=[3/5,4/5]; t:=[-4/5,3/5]; b:=1/8;
    delta:=R^2-(b+d*n[1])^2;
    if delta<=0 then return 0 end if;
    lo:=-d*t[1]-sqrt(delta); hi:=-d*t[1]+sqrt(delta);
    poly:=expand((b*n[1]+u*t[1])^i*(b*n[2]+u*t[2])^j);
    total:=0;
    for L in radial(k,p,i+j,true) do
        total:=total+MomentReference:-ballTrace(L[2],lo,hi,b,poly,u,subs(r=MomentReference:-r,L[3]))
                    -MomentReference:-ballTrace(L[1],lo,hi,b,poly,u,subs(r=MomentReference:-r,L[3]));
    end do;
    return total;
end proc:
end module:
