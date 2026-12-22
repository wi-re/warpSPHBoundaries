# Exact clipped uniform midpoint lattice discrepancy for 1D B7.
# Run from the boundary checkout. CRK_REST optionally names saved binary
# gas rows as produced by scripts/report_crk_rest.py.
restart:
Digits := 30:
read FileTools:-JoinPath([FileTools:-ParentDirectory(__FILE__), "crk_lattice_terms.mpl"]):
# Formal identity for every polynomial degree used below. B evaluated at
# the first lattice site after hi/lo gives the telescoping antiderivative.
for power from 0 to 8 do
    antiderivative := u^(power+1)/(power+1):
    emPrimitive := antiderivative:
    for j from 1 to power+1 do
        if j=1 then endpointDerivative := u^power
        else endpointDerivative := diff(u^power,u$(j-1)) end if:
        emPrimitive := emPrimitive+step^j*B(j,theta)*endpointDerivative/j!:
    end do:
    check(["EM primitive",power],expand(emPrimitive-
        step^(power+1)*B(power+1,u/step+theta)/(power+1)),0):
    check(["telescoping Bernoulli",power],expand(
        (B(power+1,u+1)-B(power+1,u))/(power+1)-u^power),0):
end do:

oracleSum := proc(a,b,x,H,delta,alpha)
    local s,i,j,k,r,sign,profile,weights,derivatives,sumv;
    sumv := [0$7];
    for i from 0 to ceil((b-a)/delta)-1 do
        s := a+(i+alpha)*delta;
        if s>=b or abs(x-s)>=H then next end if;
        r := (x-s)/H;
        # Set the radial sign using the fixed centre. At r=0, use the
        # innermost even polynomial, retaining d(r W)/dx = W(0).
        sign := `if`(r<0,-1,1);
        profile := bandProfile(sign*j/H,abs(r));
        weights := [seq(j^k*C1/H*profile,k=0..2)];
        derivatives := map(f -> diff(f,j),weights);
        sumv := sumv + delta*subs(j=x-s,[op(weights),op(derivatives),
                                                    -signum(r)*derivatives[1]]);
    end do;
    sumv;
end proc:

checkGeometry := proc(a,b,x,H,delta,alpha)
    local direct,exact,defect;
    direct := directIntegrals(a,b,x,H);
    exact := oracleSum(a,b,x,H,delta,alpha);
    defect := latticeDefect(a,b,x,H,delta,alpha);
    check(["interval lattice defect",a,b,x,H,delta,alpha],
          defect, exact-[op(direct[1]),op(direct[2]),direct[3]]);
    defect;
end proc:

# Nominal registered closedBox on both ends and all gas rows.
delta := 1/200:
depth := 16*delta:
H0 := 4*delta:
edge := 21/50:
printf("orientation,row,delta_occupancy,delta_count,delta_psi,delta_psiH,delta_M1,delta_M2,delta_D0,delta_D1,delta_D2,delta_U\n"):
for orientation in [-1,1] do
    a,b := min(orientation*edge,orientation*(edge+depth)),max(orientation*edge,orientation*(edge+depth)):
    for row from 0 to 83 do
        x := orientation*(edge-(row+1/2)*delta):
        defect := checkGeometry(a,b,x,H0,delta,1/2):
        halfTerms := latticeHalfTerms(abs(x-orientation*edge),H0,delta,orientation):
        check("registered wall depth covers all nominal donor sites",
              delta*[op(halfTerms[1]),op(halfTerms[2]),halfTerms[3]],
              oracleSum(a,b,x,H0,delta,1/2)):
        if row<=4 then
            printf("%d,%d",orientation,row):
            for entryValue in [defect[1],defect[1]/delta,H0*defect[1]/delta,
                          H0^2*defect[7]/delta,op(defect[2..7])] do
                printf(",%.12g",evalf(entryValue)):
            end do:
            printf("\n"):
        end if:
    end do:
end do:

fullLattice := oracleSum(-9*delta/2,9*delta/2,0,H0,delta,1/2):
check("bulk lattice count",fullLattice[1],2097151/2097152):
faceCount := 2*delta*latticeHalfTerms(0,H0,delta,1)[1][1]:
check("face count ratio",faceCount,24159220729/24159191040):
printf("Midpoint face count times spacing: %a\n",faceCount):
for first in [0,delta/4,delta/2,3*delta/2,4*delta] do
    terms := latticeHalfTerms(delta/2,H0,delta,1,first):
    check(["shifted first site",first],delta*[op(terms[1]),op(terms[2]),terms[3]],
          oracleSum(first,depth,-delta/2,H0,delta,0)):
end do:
printf("Full lattice delta*sum(W) at H/delta=4: %a (%.15g)\n",
       fullLattice[1], evalf(fullLattice[1])):
# Arbitrary phase probes retain the registered intervals and spacing.
# For the first left gas row, every knot crossing of a wall site or a
# physical endpoint is evaluated both at the crossing and between crossings.
# The symbolic identity above covers continuously varying inputs.
a,b := -edge-depth,-edge:
x := b+delta/2:
for alpha in [0,1/7,1/2,6/7] do
    events := convert([a,b,seq(a+(j+alpha)*delta,j=0..15)],set):
    radii := sort(convert({seq(seq(abs(x-s)/k,k in radialKnots),s in events)},list)):
    for j from 1 to nops(radii) do
        checkGeometry(a,b,x,radii[j],delta,alpha):
        if j>1 then checkGeometry(a,b,x,(radii[j]+radii[j-1])/2,delta,alpha) end if:
    end do:
    checkGeometry(a,b,x,radii[1]/2,delta,alpha):
    checkGeometry(a,b,x,2*radii[-1],delta,alpha):
    # Mathematical origin check, outside the gas-side consumer's scope.
    checkGeometry(a,b,b,H0,delta,alpha):
    checkGeometry(a,b,a+(5+alpha)*delta,H0,delta,alpha):
end do:

# Optional replay holds the observed x and retained H fixed at their exact
# binary values. The adjacent lattice here is ideal midpoint geometry with
# uniform delta about the recorded face, even if initialized wall sites have
# small binary rounding deviations. No solver step or state is recomputed.
replay := getenv("CRK_REST"):
if type(replay,string) and replay<>"" then
    supportInput := JSON:-ParseFile(getenv("CRK_SUPPORT")):
    check("registered support input",supportInput[1],"closedBox"):
    faces := supportInput[3]:
    rows := JSON:-ParseFile(replay):
    check("registered gas rows",nops(rows),168):
    printf("replay %s\n",replay):
    for row from 1 to nops(rows) do
        entry := rows[row]:
        x,H := seq(entry[key][1]/entry[key][2],key in ["x","H"]):
        orientation := signum(x):
        face := faces[(orientation+3)/2][1]/faces[(orientation+3)/2][2]:
        a,b := min(face,face+orientation*depth),max(face,face+orientation*depth):
        defect := checkGeometry(a,b,x,H,delta,1/2):
        if row<=5 or row>nops(rows)-5 then
            printf("%d,%d,%.12g,%.12g\n",orientation,row,evalf(defect[1]/delta),
                                                      evalf(H^2*defect[7]/delta)):
        end if:
    end do:
end if:
printf("PASS exact B7 midpoint half-lattice defects for occupancy, norm, signed moments and query derivatives\n"):
