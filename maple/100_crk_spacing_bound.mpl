# Can ANY regularly spaced, equal-weight continuation match this reflected
# gas stencil? Certify an error floor by bounding the entire parameter set.
restart:
read FileTools:-JoinPath([FileTools:-ParentDirectory(__FILE__),"crk_face_state.mpl"]):
check("registered shock",raw[1],"shockReflection"):
Digits := 24:
# Dimensionless H W and H^2 |W'| on the positive half axis.
countTerm := q -> C1*radialValue(q):
normTerm := proc(q) local k; 6*C1*add(layers[k]*max(0,radialKnots[k]-q)^5,k=1..4); end proc:
# Bernstein convex hull bound for the second derivative of the norm.
curv := 0:
for k to nops(radialCuts)-1 do
    lo,hi := radialCuts[k],radialCuts[k+1]:
    p := -C1*diff(bandProfile(q,(lo+hi)/2),q$3):
    p := expand(subs(q=lo+(hi-lo)*u,p)):
    for j from 0 to 3 do
        curv := max(curv,abs(add(coeff(p,u,i)*binomial(j,i)/binomial(3,i),i=0..j))):
    end do:
end do:
# Select the first saved state at or beyond the registered t=0.32 comparison.
frame := select(f -> decode(f[1])>=8/25,frames)[1]:
rows := map(decodeRow,frame[2]):
depths := sort([seq(faces[2]-r[2],r in rows)]):
check("contained gas",evalb(depths[1]>0),true):
queries := sort([seq([faces[2]-r[2],r[3]],r in rows)],(a,b)->evalb(a[1]<b[1])):
makeTarget := proc(row)
    local d,h,t,gas,wall;
    d,h := row[];
    wall := [add(countTerm((t+d)/h),t in depths),add(normTerm((t+d)/h),t in depths)];
    gas := [add(countTerm(abs(t-d)/h),t in depths),add(normTerm(abs(t-d)/h),t in depths)];
    [d,h,wall,gas+wall];
end proc:
targets := map(makeTarget,queries[1..2]):
reach := max(seq(v[2]-v[1],v in targets)):
tol := 1/80:
check("two positive cap widths",evalb(min(seq(v[2]-v[1],v in targets))>0),true):
check("positive first count required",evalb(targets[1][3][1]>tol*targets[1][4][1]),true):
check("solid covers both caps",evalb(0<reach and reach<depth),true):
# A rectangle covers a <= first <= A, b <= gap <= B. A partial
# sum bounds either positive statistic below, even as gap tends to zero.
excluded := proc(a,A,b,B,tol)
    local v,d,h,w,scale,j,l,r,cLow,cHigh,nLow,nHigh,p,q,slack;
    for v in targets do
        d,h,w,scale := v[];
        cLow,cHigh,nLow,nHigh := 0,0,0,0;
        for j from 0 to 16 do
            l := (d+a+j*b)/h;
            if l>=1 then
                if cHigh<w[1]-tol*scale[1] or nHigh<w[2]-tol*scale[2] then return true end if;
                break;
            end if;
            r := min(1,(d+A+j*B)/h);
            cLow := cLow+countTerm(r);
            cHigh := cHigh+countTerm(l);
            if cLow>w[1]+tol*scale[1] then return true end if;
            p,q := normTerm(l),normTerm(r);
            slack := curv*(r-l)^2/8;
            nLow := nLow+max(0,min(p,q)-slack);
            nHigh := nHigh+max(p,q)+slack;
            if nLow>w[2]+tol*scale[2] then return true end if;
        end do;
    end do;
    false;
end proc:
certify := proc(a,A,b,B,level)
    local x,y;
    if excluded(a,A,b,B,tol) then return 1 end if;
    if level>=18 then error "unresolved rectangle %1",evalf([a,A,b,B]) end if;
    x,y := (a+A)/2,(b+B)/2;
    certify(a,x,b,y,level+1)+certify(a,x,y,B,level+1)
       +certify(x,A,b,y,level+1)+certify(x,A,y,B,level+1);
end proc:
printf("time %.15g, norm curvature bound %.10g, target pairs %a\n",
       evalf(decode(frame[1])),evalf(curv),evalf(targets,8)):
# Independent check against direct donor sums on one feasible rectangle
# at looser error. An enclosure that prunes this point is invalid.
witness := proc(first,gap)
    local v,d,h,w,scale,j,c,n,peak;
    peak := 0;
    for v in targets do
        d,h,w,scale := v[];
        c := add(countTerm((d+first+j*gap)/h),j=0..ceil(reach/gap));
        n := add(normTerm((d+first+j*gap)/h),j=0..ceil(reach/gap));
        peak := max(peak,abs(c-w[1])/scale[1],abs(n-w[2])/scale[2]);
    end do;
    peak;
end proc:
a0,b0 := 225/1000000,1145/1000000:
upper := witness(a0,b0):
check("comparison point brackets target",evalb(tol<upper and upper<3/200),true):
check("feasible point survives",excluded(a0,a0,b0,b0,upper),false):
check("infeasible point rejected",excluded(a0,a0,b0,b0,tol),true):
printf("Two-row comparison point, joint relative error %.10g\n",evalf(upper)):
leaves := certify(0,reach,0,reach,0):
if type(leaves,posint) then
printf("PASS strict joint relative error above %a on %d excluded rectangles\n",tol,leaves):
else error "incomplete cover" end if:
