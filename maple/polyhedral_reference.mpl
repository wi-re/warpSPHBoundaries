# Exact face and tetrahedron reference, on rational physical coordinates.
read FileTools:-JoinPath([FileTools:-ParentDirectory(__FILE__), "kernel_profiles.mpl"]):
read FileTools:-JoinPath([FileTools:-ParentDirectory(__FILE__), "edge_primitives.mpl"]):

PolyhedralReference := module()
option package;
export EdgeInventory, EdgeTraces, FaceTraces, GradientLaplacian, TetMoments,
       FaceMatrix, SolidMatrix, TetMatrix;
local dot, cross, shape, dividedPower, edgeIntegral, face, validate, inventoryProfiles,
      chordMoment, lineInventory, faceMatrix;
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
    if n=-1 then
        if a=0 then return t/(w^2*sqrt(t^2+d^2)) end if;
        return arctan(a*t/(abs(w)*sqrt(t^2+d^2)))/(a*abs(w));
    end if;
    if n=0 then return arctan(t/abs(w))/abs(w) end if;
    if n=1 then
        if a=0 then return arcsinh(t/d) end if;
        return arcsinh(t/d)+a/abs(w)*arctan(a*t/(abs(w)*sqrt(t^2+d^2)));
    end if;
    return EdgePrimitives:-Monomial(0,n-2,t,d)+a^2*dividedPower(n-2,t,w,a);
end proc;

edgeIntegral := proc(w,a,start,finish,pieces)
    local cuts,hi,t,c,upper,lower,atMid,base,H,k,j,n,tot,entry,primitive,r,cap,zeros,hp;
    zeros := [0$(nops(pieces[1])-1)];
    if w=0 then return zeros end if;
    cuts := [start,finish];
    for entry in pieces do
        cap := simplify(entry[1]^2-a^2-w^2);
        if is(cap>0) then
            for t in [-sqrt(cap),sqrt(cap)] do
                if is(start<t) and is(t<finish) then cuts := [op(cuts),t] end if;
            end do;
        end if;
    end do;
    cuts := sort(cuts,(x,y)->is(x<y)); tot := zeros;
    for j to nops(cuts)-1 do
        lower := cuts[j]; upper := cuts[j+1];
        atMid := a^2+w^2+((lower+upper)/2)^2;
        base := a; H := zeros;
        for entry in pieces do
            hi := entry[1];
            if is(hi<=a) then next end if;
            if is(atMid<hi^2) then t := r else t := hi end if;
            H := [seq(expand(H[k]+entry[k+1](t)-entry[k+1](base)),k=1..nops(zeros))];
            if t=r then break end if;
            base := hi;
        end do;
        H := map(p->expand(r*p),H);
        for n from -1 to max(seq(degree(hp,r),hp in H))-1 do
            c := [seq(coeff(H[k],r,n+1),k=1..nops(zeros))];
            if c=zeros then next end if;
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

face := proc(v,kernel,firstMoment := false)
    local N,len,n,a,w,d,i,j,e,lo,hi,pieces,C,result,line,faces;
    N := cross(v[2]-~v[1],v[3]-~v[1]); len := sqrt(dot(N,N));
    if len=0 then error "triangle has zero area" end if;
    n := N /~ len; a := simplify(dot(v[1],n));
    result := `if`(firstMoment,[0,0,0],[0,0]);
    if is(a^2>=1) then return result,n,a end if;
    pieces,C := shape(kernel);
    if firstMoment then
        line,faces := inventoryProfiles(kernel);
        pieces := [seq([op(pieces[i]),faces[i][2]],i=1..nops(pieces))];
    end if;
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

# J(r) = -int_r^1 s W(s) ds and compact F(r) = -int_r^1 s^2 W(s) ds/r^3.
# Integrate the exact radial-power pieces backwards from the support rim.
inventoryProfiles := proc(kernel)
    option remember;
    local spec,i,hi,lo,W,J,M,r,jTop,mTop,line,faces;
    spec := profiles[kernel]; hi := 1; jTop := 0; mTop := 0; line := []; faces := [];
    for i from nops(spec[2]) by -1 to 1 do
        if i=1 then lo := 0 else lo := spec[2][i-1] end if;
        W := expand(spec[3](r,(lo+hi)/2));
        J := int(r*W,r); J := expand(J-eval(J,r=hi)+jTop);
        M := int(r^2*W,r); M := expand(M-eval(M,r=hi)+mTop);
        line := [[hi,unapply(W,r),unapply(J,r)],op(line)];
        faces := [[hi,unapply(int(r*J,r),r),unapply(int(expand(M/r^2),r),r)],op(faces)];
        jTop := eval(J,r=lo); mTop := eval(M,r=lo); hi := lo;
    end do;
    return line,faces;
end proc;

chordMoment := proc(P,j,L,H,c)
    local n,r,p;
    p := expand(P(r));
    return add(coeff(p,r,n)*(EdgePrimitives:-Monomial(j,n,H,c)-EdgePrimitives:-Monomial(j,n,L,c)),
               n=0..degree(p,r));
end proc;

lineInventory := proc(a,w,lo,hi,line)
    local c,entry,old,cap,L,H,total,j,k,P,sections,e;
    c := sqrt(a^2+w^2); total := [0,0,0]; old := 0;
    for entry in line do
        if is(entry[1]<=c) then next end if;
        cap := sqrt(entry[1]^2-c^2);
        sections := [[max(lo,-cap),min(hi,-old)],[max(lo,old),min(hi,cap)]];
        for e in sections do
            L,H := op(e);
            if is(L>=H) then next end if;
            for k to 3 do
                if k=3 then P := entry[3] else P := entry[2] end if;
                j := `if`(k=2,1,0);
                total[k] := total[k]+chordMoment(P,j,L,H,c);
            end do;
        end do;
        old := cap;
    end do;
    return total;
end proc;

EdgeInventory := proc(q::list(rational),length::positive,kernel)
    local a,w,lo,hi,line,faces,pieces,C,T,V;
    validate(q,1,kernel);
    a := -q[3]; w := q[2]; lo := -q[1]; hi := length-q[1];
    if abs(a)>=1 then return [0$7] end if;
    pieces,C := shape(kernel); line,faces := inventoryProfiles(kernel);
    T := edgeIntegral(w,abs(a),lo,hi,pieces);
    if a=0 then faces := map(e->[e[1],e[2],x->0],faces) end if;
    V := edgeIntegral(w,abs(a),lo,hi,faces);
    return C *~ [op(T),op(lineInventory(a,w,lo,hi,line)),V[1],a*V[2]];
end proc;

FaceTraces := proc(vertices::list([rational,rational,rational]),query,h,kernel)
    local traces,n,a;
    validate(query,h,kernel);
    if nops(vertices)<>3 then error "expected a triangular face" end if;
    traces,n,a := face(map(p->(p-~query)/~h,vertices),kernel);
    return [traces[1]/h,traces[2]/h^3];
end proc;

TetMoments := proc(vertices::list([rational,rational,rational]),query,h,kernel)
    local v,det,orientation,traces,n,a,f,G,L,m;
    validate(query,h,kernel);
    if nops(vertices)<>4 then error "expected a tetrahedron" end if;
    v := map(p->(p-~query)/~h,vertices);
    det := dot(v[2]-~v[1],cross(v[3]-~v[1],v[4]-~v[1]));
    if det=0 then error "tetrahedron has zero volume" end if;
    orientation := signum(det); G := [0,0,0]; L := 0; m := [0,0,0];
    for f in [[1,3,2],[1,2,4],[1,4,3],[2,3,4]] do
        traces,n,a := face(map(i->v[i],f),kernel,true);
        m := m +~ ((orientation*h*traces[3]) *~ n);
        G := G -~ ((orientation*traces[1]/h) *~ n);
        L := L-orientation*a*traces[2]/h^2;
    end do;
    return [G,L,m];
end proc;
GradientLaplacian := proc(vertices,query,h,kernel)
    return TetMoments(vertices,query,h,kernel)[1..2];
end proc;

# Exact radial power integrals with a separate signed solid angle for the
# regular occupancy. This reference never uses the Warp edge recurrence.
faceMatrix := proc(v,h,kernel,regular := true)
    local N,n,ell,a,c,d,t,w,mu,lo,hi,pieces,profiles,C,radial,line,res,T,U,J,
          m,Tq,Uq,Uqq,Ty,Uy,Uyy,Id,A,G,L,L1,L2,j,k,f,s,uv,omega,den;
    N := cross(v[2]-~v[1],v[3]-~v[1]); ell := sqrt(dot(N,N));
    if ell=0 then error "triangle has zero area" end if;
    n := N /~ ell;
    a := simplify(dot(n,v[1]));
    pieces,C := shape(kernel);
    line,profiles := inventoryProfiles(kernel);
    radial := [seq([op(pieces[j]),op(profiles[j][2..3])],j=1..nops(pieces))];
    if a=0 then radial := map(f->[op(f[1..4]),x->0],radial) end if;
    T,U,J,m := 0,0,0,0;
    Tq,Uq := [0,0,0],[0,0,0];
    Uqq := Matrix(3,3,0);
    for j to 3 do
        k := irem(j,3)+1;
        d := v[k]-~v[j];
        c := sqrt(dot(d,d));
        t := d /~ c;
        mu := cross(t,n);
        w := simplify(dot(v[j],mu));
        lo := simplify(dot(v[j],t)); hi := simplify(dot(v[k],t));
        res := C *~ edgeIntegral(w,abs(a),lo,hi,radial);
        uv := C *~ lineInventory(a,w,lo,hi,line);
        T,U,J,m := T+res[1],U+res[2],J+res[3],m+a*res[4];
        Tq := Tq +~ (uv[3] *~ mu);
        Uq := Uq -~ (uv[1] *~ mu);
        s := (uv[2] *~ t) +~ ((w*uv[1]) *~ mu);
        Uqq := Uqq - Matrix(3,3,(f,k)->mu[f]*s[k]);
    end do;
    if a<>0 and regular then
        s := map(p->sqrt(dot(p,p)),v);
        den := s[1]*s[2]*s[3] + dot(v[1],v[2])*s[3] + dot(v[2],v[3])*s[1] + dot(v[3],v[1])*s[2];
        omega := 2*arctan(simplify(dot(v[1],cross(v[2],v[3]))),den);
        m := m+omega/(4*Pi);
    end if;
    Id := LinearAlgebra:-IdentityMatrix(3);
    Ty := Tq +~ ((a*T) *~ n);
    Uy := Uq +~ ((a*U) *~ n);
    Uyy := Uqq + Matrix(3,3,(j,k)->(Id[j,k]-n[j]*n[k])*T+
                                        a*(n[j]*Uq[k]+Uq[j]*n[k])+a^2*n[j]*n[k]*U);
    A := m*Id - Matrix(3,3,(j,k)->n[j]*Ty[k]);
    G := (-T/h) *~ n;
    L := -a*U/h^2;
    L1 := (-a/h) *~ Uy +~ G;
    L2 := -a*Uyy - Matrix(3,3,(j,k)->n[j]*Ty[k]+Ty[j]*n[k]) + 2*m*Id;
    return [m,op(G),op((h*J) *~ n),seq(seq(A[j,k],k=1..3),j=1..3),L,op(L1),
            seq(seq(L2[j,k],k=j..3),j=1..3),LinearAlgebra:-Trace(L2)];
end proc;

FaceMatrix := proc(vertices::list([rational,rational,rational]),query,h,kernel)
    validate(query,h,kernel);
    return faceMatrix(map(p->(p-~query)/~h,vertices),h,kernel,false);
end proc;

SolidMatrix := proc(vertices::list([rational,rational,rational]),faces,query,h,kernel)
    local v,f,total;
    validate(query,h,kernel);
    v := map(p->(p-~query)/~h,vertices);
    total := [0$27];
    for f in faces do
        total := total +~ faceMatrix(map(i->v[i],f),h,kernel);
    end do;
    return total;
end proc;

TetMatrix := proc(vertices::list([rational,rational,rational]),query,h,kernel)
    local det,faces;
    det := dot(vertices[2]-~vertices[1],cross(vertices[3]-~vertices[1],vertices[4]-~vertices[1]));
    if det=0 then error "tetrahedron has zero volume" end if;
    faces := [[1,3,2],[1,2,4],[1,4,3],[2,3,4]];
    if det<0 then faces := map(f->ListTools:-Reverse(f),faces) end if;
    return SolidMatrix(vertices,faces,query,h,kernel);
end proc;
end module:
