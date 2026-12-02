# Exact face and tetrahedron reference, on rational physical coordinates.
read FileTools:-JoinPath([FileTools:-ParentDirectory(__FILE__), "kernel_profiles.mpl"]):
read FileTools:-JoinPath([FileTools:-ParentDirectory(__FILE__), "edge_primitives.mpl"]):

PolyhedralReference := module()
option package;
export EdgeTraces, FaceTraces, GradientLaplacian;
local dot, cross, shape, dividedPower, edgeIntegral, face, validate;
dot := (a,b) -> a[1]*b[1]+a[2]*b[2]+a[3]*b[3];
cross := (a,b) -> [a[2]*b[3]-a[3]*b[2],a[3]*b[1]-a[1]*b[3],a[1]*b[2]-a[2]*b[1]];

# Compute C3 independently by exact ball normalization, sharing only the
# dimension-independent shape and knots with the planar reference.
shape := proc(kernel)
    option remember;
    local spec,lo,hi,q,w,z,pieces;
    spec := profiles[kernel]; lo := 0; z := 0; pieces := [];
    for hi in spec[2] do
        w := expand(spec[3](q,(lo+hi)/2));
        z := z+int(q^2*w,q=lo..hi);
        pieces := [op(pieces),[hi,unapply(int(q*w,q),q),unapply(-w,q)]];
        lo := hi;
    end do;
    return pieces,1/(4*Pi*z);
end proc;

# Integral endpoint of r^n/(t^2+w^2), with r^2=t^2+w^2+a^2.
dividedPower := proc(n,t,w,a)
    local d;
    d := sqrt(a^2+w^2);
    if n=0 then return arctan(t/abs(w))/abs(w) end if;
    if n=1 then
        if a=0 then return arcsinh(t/d) end if;
        return arcsinh(t/d)+a/abs(w)*arctan(a*t/(abs(w)*sqrt(t^2+d^2)));
    end if;
    return EdgePrimitives:-Monomial(0,n-2,t,d)+a^2*dividedPower(n-2,t,w,a);
end proc;

edgeIntegral := proc(w,a,start,finish,pieces)
    local cuts,hi,t,c,upper,lower,atMid,base,H,k,j,n,tot,entry,primitive,r,cap;
    if w=0 then return [0,0] end if;
    cuts := [start,finish];
    for entry in pieces do
        cap := simplify(entry[1]^2-a^2-w^2);
        if is(cap>0) then
            for t in [-sqrt(cap),sqrt(cap)] do
                if is(start<t) and is(t<finish) then cuts := [op(cuts),t] end if;
            end do;
        end if;
    end do;
    cuts := sort(cuts,(x,y)->is(x<y)); tot := [0,0];
    for j to nops(cuts)-1 do
        lower := cuts[j]; upper := cuts[j+1];
        atMid := a^2+w^2+((lower+upper)/2)^2;
        base := a; H := [0,0];
        for entry in pieces do
            hi := entry[1];
            if is(hi<=a) then next end if;
            if is(atMid<hi^2) then t := r else t := hi end if;
            H := [seq(expand(H[k]+entry[k+1](t)-entry[k+1](base)),k=1..2)];
            if t=r then break end if;
            base := hi;
        end do;
        for n from 0 to max(degree(H[1],r),degree(H[2],r)) do
            c := [seq(coeff(H[k],r,n),k=1..2)];
            if c=[0,0] then next end if;
            primitive := w*(dividedPower(n,upper,w,a)-dividedPower(n,lower,w,a));
            tot := tot +~ (primitive *~ c);
        end do;
    end do;
    return tot;
end proc;

validate := proc(query,h,kernel)
    if not type(query,[rational,rational,rational]) or not type(h,rational) or h<=0 then
        error "expected a rational 3D query and positive rational support"
    end if;
    if not member(kernel,kernelNames) then error "unknown simulation kernel %1",kernel end if;
end proc;

face := proc(v,kernel)
    local N,len,n,a,w,d,i,j,e,lo,hi,pieces,C,result;
    N := cross(v[2]-~v[1],v[3]-~v[1]); len := sqrt(dot(N,N));
    if len=0 then error "triangle has zero area" end if;
    n := N /~ len; a := simplify(dot(v[1],n));
    if is(a^2>=1) then return [0,0],n,a end if;
    pieces,C := shape(kernel); result := [0,0];
    for i to 3 do
        j := irem(i,3)+1; e := v[j]-~v[i]; d := sqrt(dot(e,e));
        w := simplify(dot(v[i],cross(e,N))/(d*len));
        lo := dot(v[i],e)/d; hi := dot(v[j],e)/d;
        result := result +~ edgeIntegral(w,abs(a),lo,hi,pieces);
    end do;
    return C *~ result,n,a;
end proc;

# Unit-support signed edge shares, face z=0, +x tangent and -y conormal.
EdgeTraces := proc(q::list(rational),length::positive,kernel)
    local pieces,C;
    validate(q,1,kernel);
    pieces,C := shape(kernel);
    if abs(q[3])>=1 then return [0,0] end if;
    return C *~ edgeIntegral(q[2],abs(q[3]),-q[1],length-q[1],pieces);
end proc;

FaceTraces := proc(vertices::list([rational,rational,rational]),query,h,kernel)
    local traces,n,a;
    validate(query,h,kernel);
    if nops(vertices)<>3 then error "expected a triangular face" end if;
    traces,n,a := face(map(p->(p-~query)/~h,vertices),kernel);
    return [traces[1]/h,traces[2]/h^3];
end proc;

GradientLaplacian := proc(vertices::list([rational,rational,rational]),query,h,kernel)
    local v,det,orientation,traces,n,a,f,G,L;
    validate(query,h,kernel);
    if nops(vertices)<>4 then error "expected a tetrahedron" end if;
    v := map(p->(p-~query)/~h,vertices);
    det := dot(v[2]-~v[1],cross(v[3]-~v[1],v[4]-~v[1]));
    if det=0 then error "tetrahedron has zero volume" end if;
    orientation := signum(det); G := [0,0,0]; L := 0;
    for f in [[1,3,2],[1,2,4],[1,4,3],[2,3,4]] do
        traces,n,a := face(map(i->v[i],f),kernel);
        G := G -~ ((orientation*traces[1]/h) *~ n);
        L := L-orientation*a*traces[2]/h^2;
    end do;
    return [G,L];
end proc;
end module:
