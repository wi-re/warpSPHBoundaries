# Exact certificates for the registered closedBox initializer, from the repo root.
restart:
read FileTools:-JoinPath([FileTools:-ParentDirectory(__FILE__), "crk_interval_terms.mpl"]):
read FileTools:-JoinPath([FileTools:-ParentDirectory(__FILE__), "crk_trace_terms.mpl"]):
Digits := 24:

# P = H W/C1 and Q = H^2 |dW/dx|/(6 C1), parametrized by
# the dimensionless distance s inside the support rim.
P := s -> radialValue(1-s):
Q := proc(s)
    local j;
    add(layers[j]*max(0,radialKnots[j]-1+s)^5,j=1..4);
end proc:
knot := 2/7:
check("outer B7 value", expand(bandProfile(1-s,6/7)), expand(s^6)):
check("outer B7 gradient", expand(diff(bandProfile(1-s,6/7),s)/6), expand(s^5)):
check("next B7 value", expand(bandProfile(1-s,4/7)), expand(s^6-7*(s-knot)^6)):
check("next B7 gradient", expand(diff(bandProfile(1-s,4/7),s)/6),
      expand(s^5-7*(s-knot)^5)):
check("inner band positive P lower factor", evalb(1-7/2^6 > 0), true):
check("inner band positive Q lower factor", evalb(1-7/2^5 > 0), true):

# Spacing units: d_i=i-1/2, t_j=j-1/2, H=4.
d := [seq(i-1/2,i=1..4)]:
t := [seq(j-1/2,j=1..16)]:
q := (i,j) -> (d[i]+t[j])/4:
check("fourth row has a visible continuum cap",4-d[4],1/2):
check("fourth row front in outer band", evalb(d[4]/4 > 5/7), true):
check("fourth row sampled count",add(P(1-q(4,j)),j=1..16),0):
check("fourth row sampled norm",add(Q(1-q(4,j)),j=1..16),0):
for i from 3 by -1 to 1 do
    nextDonor := 4-i:
    check(["ordered nominal peeled atom",i],q(i,nextDonor),3/4):
    check(["following atom on the rim",i],q(i,nextDonor+1),1):
    check(["residual sampled count",i],add(P(1-q(i,j)),j=nextDonor..16),1/4^6):
    check(["residual sampled norm",i],add(Q(1-q(i,j)),j=nextDonor..16),1/4^5):
    # On s in (0,1/4], Q-4 P=s^5(1-4s). It is positive
    # away from s=1/4 and the inactive endpoint s=0.
    check(["nonnegative nominal residual certificate",i],
          factor(s^5-4*s^6),-s^5*(4*s-1)):
end do:
printf("PASS nominal count and norm require exactly the three visible donor atoms\n"):

checkSnapshot := proc(label,side,face,x,H,y)
    local d, t, sAt, active3, active4, s1,s2, a, s, w, j, gNum, gCoeff,
          g, L, B, tangentSlope, depth, maxS, raw, gap;
    d := [seq(side*(face-x[j]),j=1..nops(x))];
    t := [seq(side*(y[j]-face),j=1..nops(y))];
    check([label,side,"physical ordering"],evalb(min(op(d))>0 and min(op(t))>0
          and sort(t)=t),true);
    check([label,side,"common initialized support"],H,[H[1]$nops(H)]);
    check([label,side,"near-wall widths"],
          evalb(d[3]/H[3]>3/7 and d[3]/H[3]<5/7 and d[4]/H[4]>5/7 and d[4]<H[4]),true);
    sAt := (i,j) -> 1-(d[i]+t[j])/H[i];
    active3 := select(j -> sAt(3,j)>0,[seq(j,j=1..nops(t))]);
    active4 := select(j -> sAt(4,j)>0,[seq(j,j=1..nops(t))]);
    s1 := sAt(3,1);
    a := (d[4]-d[3])/H[3];
    check([label,side,"nearest active donor on the third row"],evalb(0<s1 and s1<knot),true);

    if active3=[1] then
        # Raw fit moments span (s-s1)^2P because s is affine in
        # signed query-minus-source distance. Its only active zero is s1.
        maxS := 1-d[3]/H[3];
        check([label,side,"third fit has positive kernel on its open support"],
              evalb(0<maxS and maxS<2*knot),true);
        raw := [seq(add(sAt(3,j)^depth*P(sAt(3,j)),j in active3),depth=0..2)];
        check([label,side,"zero sampled weighted variance"],
              raw[3]-2*s1*raw[2]+s1^2*raw[1],0);
        check([label,side,"fourth row has no active sampled donor"],active4,[]);
        printf("%s,%d,%a,%a,third-row weighted variance\n",label,side,active3,active4);
        if StringTools:-IsSuffix("float64",label) then
            # Strict margins permit arbitrarily narrow smooth nonnegative
            # count/norm bumps. The fit certificate still demands the atom.
            for j from 1 to 3 do
                check([label,side,"outer band at fitted bump center",j],
                    evalb(0<sAt(4-j,j) and sAt(4-j,j)<knot),true);
                check([label,side,"strict zero on next farther query",j],
                    evalb(sAt(5-j,j)<0),true);
                check([label,side,"three visible and only three sampled donors",j],
                    select(depth -> sAt(4-j,depth)>0,[seq(depth,depth=1..nops(t))]),
                    [seq(depth,depth=1..j)]);
            end do;
            gap := min(seq(-sAt(5-j,j),j=1..3));
            printf("  strict FP64 next-row margin in units of H = %.16g\n",evalf(gap));
        end if;
        return;
    end if;

    check([label,side,"two third-row atoms"],active3,[1,2]);
    check([label,side,"one fourth-row atom"],active4,[1]);
    s2 := sAt(3,2);
    check([label,side,"relative knot ordering"],evalb(0<s2 and s2<a and a<s1
          and s1<knot and knot<1-d[3]/H[3] and 2*s2<knot),true);
    B := (s-2*s2)*s^6+s2^2*s^5;
    check([label,side,"outer branch factored base"],normal(B-s^5*(s-s2)^2),0);
    gNum := expand((w+a)^5*(w+a-s2)^2);
    gCoeff := [seq(coeff(gNum,w,j),j=0..7)];
    check([label,side,"strictly positive coefficients"],evalb(min(op(gCoeff))>0),true);
    # Dividing by w^5 gives powers -5..2, all convex or affine.
    g := B/(s-a)^5;
    tangentSlope := eval(diff(g,s),s=s1);
    L := eval(g,s=s1)+tangentSlope*(s-s1);
    check([label,side,"tangent touches the first atom"],eval(B-(s-a)^5*L,s=s1),0);
    check([label,side,"second atom below fourth support"],eval(B,s=s2),0);

    # The initial box has its fourth radius entirely on the outer B7
    # branch. The tangent is negative over the third row's inner band,
    # where the base stays strictly positive by s>2s2, P>0 and Q>0.
    check([label,side,"tangent continues decreasing"],evalb(tangentSlope<0),true);
    check([label,side,"tangent negative at inner band start"],evalb(eval(L,s=knot)<0),true);
    raw := add((sAt(3,j)-2*s2)*P(sAt(3,j)) + s2^2*Q(sAt(3,j))
           - eval(L,s=sAt(3,j))*Q(sAt(4,j)),j=1..nops(t));
    check([label,side,"sampled dual action"],raw,0);
    printf("%s,%d,%a,%a,positive outer-band tangent dual\n",label,side,active3,active4);
end proc:

inlet := getenv("CRK_PROFILE_INPUTS"):
if not type(inlet,string) or not FileTools:-Exists(inlet) then
    error "set CRK_PROFILE_INPUTS to the binary-rational initializer export"
end if:
printf("build,side,active-donors-row-3,active-donors-row-4,certificate\n"):
device,precision,snapshots := JSON:-ParseFile(inlet)[]:
check("both sides",map(r -> r[1],snapshots),[-1,1]):
for snapshot in snapshots do
    check("initial gas queries",nops(snapshot[3]),4):
    check("registered solid layers",nops(snapshot[5]),16):
    checkSnapshot(cat(device,"/",precision),snapshot[1],decode(snapshot[2]),
                  map(decode,snapshot[3]),[decode(snapshot[4])$4],map(decode,snapshot[5])):
end do:
printf("PASS differentiated fit forces atomic support on the checked representable inlets\n"):
