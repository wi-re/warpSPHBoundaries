restart:
read FileTools:-JoinPath([FileTools:-ParentDirectory(__FILE__),"crk_interval_terms.mpl"]):
read FileTools:-JoinPath([FileTools:-ParentDirectory(__FILE__),"crk_trace_terms.mpl"]):
Digits := 25:
pointKernel := W:
targetNominal := 200*(1-2^(-21)):
Hnom := 4:
check("nominal full lattice",add(pointKernel(k,Hnom),k=-4..4),1-2^(-21)):
dNom := [1/2,3/2,5/2,7/2]:
tNom := [1/2,3/2,5/2]:
donorsNom := [seq(add(pointKernel(dNom[i]+t,Hnom),t in tNom),i=1..4)]:
check("nominal fourth count",donorsNom[4],0):
check("nominal first three positive",evalb(min(op(donorsNom[1..3]))>0),true):
# Local theoretical witness with compact continuous quadratic pulses.
pulseResponse := proc(d,H,a,b)
    local t,lo,hi,left,right,k,c;
    lo := a;
    hi := min(b,H-d);
    c := 0;
    for k from 1 to nops(radialKnots) do
        left := lo;
        right := min(hi,H*radialKnots[k]-d);
        if right > left then
            c := c+C1/H*layers[k]*int(
              6/(b-a)^3*(t-a)*(b-t)*(radialKnots[k]-(d+t)/H)^6,t=left..right);
        end if;
    end do;
    c;
end proc:
pulse := [seq([t,t+1/100000],t in tNom)]:
A := Matrix(4,3,(i,j)->pulseResponse(dNom[i],Hnom,op(pulse[j]))):
for i from 1 to 4 do
    for j from 1 to 3 do
        if i+j>4 then check(["nominal zeros",i,j],A[i,j],0) end if:
        if i+j=4 then check(["nominal positive pivots",i,j],evalb(A[i,j]>0),true) end if:
    end do:
end do:
w := LinearAlgebra:-LinearSolve(A[1..3,1..3], Vector(donorsNom[1..3])):
check("nominal pulse weights are positive",evalb(min(op(convert(w,list)))>0),true):
check("nominal exact all-four count fit",convert(A . w,list),donorsNom):
printf("nominal count-only weights %.12g %.12g %.12g\n",seq(evalf(w[j]),j=1..3)):

source := cat(getenv("CRK_REST_DIR"),"/"):
evaluate := proc(build)
    local profile, rows, X, Hinit, Hlive, bulk, C, left, right, i, j, k,
          side,face,t,x,B, miss, spread, p, r, d, D, a, polys, weights, countByFace, dByFace;
    profile := JSON:-ParseFile(cat(source,"profile-",build,".json"))[3];
    rows := JSON:-ParseFile(cat(source,build,".json"));
    X := [seq(decode(r["x"]),r in rows)];
    Hinit := decode(profile[1][4]);
    Hlive := [seq(decode(r["H"]),r in rows)];
    left := decode(profile[1][2]);
    right := decode(profile[2][2]);
    check([build,"common initial support"],decode(profile[2][4]),Hinit);
    check([build,"registered count"],nops(X),168);
    for i from 1 to 4 do
        check([build,"left registered initializer positions",i],X[i],decode(profile[1][3][i]));
        check([build,"right registered initializer positions",i],X[-i],decode(profile[2][3][i]));
    end do;
    for k in ["initial","first-RHS-retained"] do
        if k="initial" then
            C := [Hinit$nops(X)];
        else
            C := Hlive;
        end if;
        bulk := select(i-> X[i]-left >= C[i] and right-X[i]>=C[i],
                  [seq(i,i=1..nops(X))]);
        B := [seq(add(pointKernel(X[i]-X[j],C[i]),j=1..nops(X)),i in bulk)];
        check([build,k,"wall-invisible rows"],nops(bulk),160);
        spread := max(op(B))-min(op(B));
        check([build,k,"strict wall-invisible volume variation"],evalb(spread>0),true);
        printf("%s,%s,%d,%.12g,%.12g,%.12g\n",build,k,nops(bulk),evalf(spread),
               evalf(min(op(B))-targetNominal),evalf(max(op(B))-targetNominal));
    end do;
    for p in profile do
        side := p[1];
        face := decode(p[2]);
        x := map(decode,p[3]);
        t := map(y->side*(decode(y)-face),p[5]);
        d := map(z -> side*(face-z),x);
        D := [seq(add(pointKernel(d[i]+a,Hinit),a in t),i=1..4)];
        countByFace[side] := D;
        dByFace[side] := d;
        # One pulse per cutoff band. The shallow pulse can have zero mass.
        a := [1/1600,seq(max(t[j],Hinit-d[5-j]),j=1..3)];
        polys := Matrix(4,4,(i,j)->pulseResponse(d[i],Hinit,a[j],a[j]+1/20000000));
        weights := LinearAlgebra:-LinearSolve(polys,Vector(D));
        check([build,side,"single-face nonnegative count-only weights"],
              evalb(min(op(convert(weights,list)))>=0),true);
        check([build,side,"single-face exact count-only fit"],
              convert(polys . weights,list),D);
        miss := [seq(targetNominal-add(pointKernel(x[i]-X[j],Hinit),j=1..nops(X)),i=1..4)];
        check([build,side,"nominal target already exceeded on row four"],
              evalb(miss[4]<0),true);
        printf("%s,%d,nominal target minus exact binary gas count,%.12g,%.12g,%.12g,%.12g\n",
               build,side,seq(evalf(miss[j]),j=1..4));
    end do;
    if StringTools:-IsSuffix("float32",build) then
        check([build,"shallower left gas row four"],evalb(dByFace[-1][4]<dByFace[1][4]),true);
        check([build,"sampled left missing count row four"],countByFace[-1][4],0);
        check([build,"sampled right missing count row four positive"],evalb(countByFace[1][4]>0),true);
        printf("%s,positive right fourth missing count,%.12g\n",build,evalf(countByFace[1][4]));
    else
        check([build,"same query clearances at both walls"],dByFace[-1],dByFace[1]);
        check([build,"same missing counts at both walls"],countByFace[-1],countByFace[1]);
    end if;
end proc:
for build in ["cpu-float32","cpu-float64","cuda-float32","cuda-float64"] do
    evaluate(build):
end do:
printf("PASS exact volume-only witness and binary wall-invisible checks\n"):
