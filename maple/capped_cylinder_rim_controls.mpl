restart:
Digits:=90:
read "maple/cap_trace_reference.mpl":
read "maple/moment_reference.mpl":
# Carlson-coordinate pole and the reflected circular-rim normal factor.
p0:=S*(Q+c)/(N+c):
if normal((N*y+S*Q)/((N+c)*y+S*(Q+c))
          -N/(N+c)-S*c*(Q-N)/((N+c)^2*(y+p0)))<>0 then error "regular cap pole" end if:
if expand(2*R*(R-d*cos(v))-(R^2+d^2-2*R*d*cos(v)+R^2-d^2))<>0 then error "rim normal" end if:
R:=3/4: d:=1/2: c:=1/4: step:=1/10^14:
a:=(R-d)^2+c^2: b:=(R+d)^2+c^2:
for kn in kernelNames do
    parts,C3:=slices(kn);
    atPlane:=evalf(C3/profiles[kn][1]*MomentReference:-Moment(["disc",[0,0],R],[d,0],1,kn,"W",[0,0]));
    if abs(atPlane-capTrace(kn,R,d,0))>1e-55 then error "2D disc trace %1",kn end if;
    # Radius derivative of the area trace, measured directly on the displaced circular rim.
    rim:=0;
    for part in parts do
        lo:=max(sqrt(a),part[1]); hi:=min(sqrt(b),part[2]);
        if is(hi<=lo) then next end if;
        for j from 1 to nops(part[3]) do
            if part[3][j]<>0 then
                rim:=rim+part[3][j]*evalf(MomentReference:-circlePower(j-1,lo,hi,a,b));
            end if;
        end do;
    end do;
    deriv:=(capTrace(kn,R+step,d,c)-capTrace(kn,R-step,d,c))/(2*step);
    if abs(evalf(2*R*C3*rim-deriv))>1e-24 then error "shape derivative %1",kn end if;
    for g in [["small",1/8,3/16,-1/2,1/4],["short",3/4,7/8,-1/64,1/32],
              ["inside",3/4,1/8,0,2],["upper",1/2,1/2,-2,0],["symmetric",3/4,1,-1/8,1/8],
              ["close-inside",1,1-1/2^20,-1/4,3/4],["close-outside",1,1+1/2^20,-1/4,3/4],
              ["flat-inside",128,128-3/8,-2,1/4],["flat-outside",2048,2048+3/8,-2,1/4],
              ["exact-tangent",1,7/4,-2,1],["grazing",1,1+3/4,-2,1/2]] do
        tag,r0,d0,c0,c1:=op(g); gg:=capTrace(kn,r0,d0,abs(c0))-capTrace(kn,r0,d0,abs(c1));
        printf("CONTROL %s %s %.18g %.18g %.18g %.18g %.24e %.24e\n",kn,tag,evalf(r0),evalf(d0),evalf(c0),evalf(c1),capTrace(kn,r0,d0,abs(c1)),gg);
    end do;
end do:
printf("PASS planar trace, cap radius derivative and off-axis length controls\n"):
