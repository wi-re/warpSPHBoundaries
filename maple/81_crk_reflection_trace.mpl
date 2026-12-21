# A posteriori test of the endpoint reconstruction on accepted sampled states.
restart:
read FileTools:-JoinPath([FileTools:-ParentDirectory(__FILE__), "kernel_profiles.mpl"]):
Digits := 40:
decode := proc(pair)
    if not type(pair,[integer,posint]) then error "inexact trajectory input" end if;
    pair[1]/pair[2]
end proc:
W := proc(r,H)
    local q;
    q := abs(r)/H;
    if q>=1 then return 0 end if;
    823543/92160*profiles["B7"][3](q,q)/H
end proc:

# Donors are gas rows whose own support contains the face. Recompute
# the gather volume on all sampled rows at the exported positions.
traceFace := proc(t,rows,n,face)
    local i,j,k,x,H,J,b,d,w,m,D,N,psi,p,rho,u,blend,linear,volInv,eta,umin,umax;
    b := n*face;
    x := map(row -> row[1],rows);
    H := map(row -> row[2],rows);
    if min(op(H))<=0 then error "nonpositive support" end if;
    J := select(i -> abs(b-x[i])<H[i], [seq(i,i=17..384)]);
    for i in J do
        d[i] := n*(b-x[i]);
        volInv := add(W(x[i]-x[j],H[i]),j=1..400);
        w[i] := W(d[i],H[i])/volInv;
        rho[i] := rows[i][3];
        p[i] := 2/5*rho[i]*rows[i][4];
        u[i] := n*rows[i][5];
        if min(w[i],rho[i],p[i])<=0 then error "nonpositive incident data" end if;
    end do;
    for k from 0 to 2 do m[k] := add(w[i]*d[i]^k,i in J) end do;
    D := m[0]*m[2]-m[1]^2;
    if D<=0 then
        error "singular trace at t=%1 normal=%2 with %3 donors",t,n,nops(J);
    end if;
    eta := D/(m[0]*m[2]+m[1]^2);
    for i in J do psi[i] := w[i]*(m[2]-m[1]*d[i])/D end do;
    if add(psi[i],i in J)<>1 or add(psi[i]*d[i],i in J)<>0 then
        error "failed exact endpoint reproduction"
    end if;
    N := add(max(0,-psi[i]),i in J);
    blend := f -> add(w[j]*f[j],j in J)/m[0];
    linear := f -> add(psi[j]*f[j],j in J);
    umin := min(seq(u[i],i in J));
    umax := max(seq(u[i],i in J));
    if nops(J)=2 and linear(u)<>(d[J[2]]*u[J[1]]-d[J[1]]*u[J[2]])/(d[J[2]]-d[J[1]]) then
        error "two-point extrapolation mismatch"
    end if;
    printf("%.10f,%d,%d,%.18g,%.18g,%.18g,%.18g,%.18g,%.18g,%.18g,%.18g,%.18g,%.18g,%.18g\n",
        t,n,nops(J),eta,m[2],1+2*N,blend(p),linear(p),blend(rho),linear(rho),blend(u),linear(u),umin,umax);
end proc:
record := JSON:-ParseFile(getenv("CRK_REFLECTION")):
face := decode(record[1]):
frames := record[2]:
if nops(frames)<2 then error "missing trajectory" end if:
printf("time,normal,donors,relative_schur,m2,L1,p_mean,p_linear,rho_mean,rho_linear,approach_mean,approach_linear,approach_min,approach_max\n"):
lastTime := -1:
for frame in frames do
    t := decode(frame[1]):
    if t<=lastTime or nops(frame[2])<>400 then error "invalid frame" end if:
    rows := map(row -> map(decode,row),frame[2]):
    traceFace(t,rows,-1,face):
    traceFace(t,rows,1,face):
    lastTime := t:
end do:
printf("PASS inspected %d exported states at both endpoints\n", nops(frames)):
