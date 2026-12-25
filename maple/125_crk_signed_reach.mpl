# Exact candidate geometry for signed images at the existing CRK walls.
restart:
Digits := 32:
assertOK := proc(ok::truefalse, explanation::string)
    if not ok then error "%1", explanation end if;
end proc:
identity := proc(expression, explanation::string)
    local residual;
    residual := normal(radnormal(expression));
    if residual<>0 then error "%1, obtained %2", explanation, residual end if;
end proc:
dot2 := (x,z) -> x[1]*z[1]+x[2]*z[2]:

# In signed normal coordinates a and b the tangential part cancels.
# Same-side rows have ab>=0. For opposite signs a=-p, b=d, with
# p,d>=0, split at d=p to evaluate |a+b|. The increase in absolute
# normal distance is at most 2p and at most 2d.
identity((a-b)^2-(a+b)^2+4*a*b, "plane squared distance difference"):
identity((p+d)-(d-p)-2*p, "opposite sides with d>=p"):
identity((p+d)-(p-d)-2*d, "opposite sides with p>=d"):
# The triangle inequality in displacement components now gives H+2P.
# Positive eps arbitrarily close to zero gives the following sharp family.
planeQuery := -P:
planeDonor := H+P-eps:
identity(planeDonor-planeQuery-(H+2*P-eps), "sharp plane real distance"):
identity(planeDonor+planeQuery-(H-eps), "sharp plane image distance"):

# At a corner use the plane inequality in each orthogonal component.
# The positive displacement increase vector is bounded componentwise
# by twice the max of the two nonnegative penetration vectors. For each
# component max(u,v)^2<=u^2+v^2 (the unused square is nonnegative).
# Their squared norms sum to at most 2P^2. This bounds the increase
# of the displacement norm by 2 sqrt(2) P.
m := P+(H-eps)/sqrt(2):
cornerQuery := [-P,m]:
cornerDonor := [m,-P]:
cornerReal := cornerQuery-cornerDonor:
cornerImage := cornerQuery+cornerDonor:
identity(dot2(cornerReal,cornerReal)-(H+2*sqrt(2)*P-eps)^2, "sharp corner real distance"):
identity(dot2(cornerImage,cornerImage)-(H-eps)^2, "sharp corner image distance"):

# Circular image of the donor r=R+d is on the same ray at R-d.
# Its donor displacement is 2|d|. For penetrating donors this is
# at most 2P, and for any donor in 0<r<2R it is less than 2R.
radiusImage := r -> 2*R-r:
identity(radiusImage(R+d)-(R-d), "signed radial map"):
identity(radiusImage(R-p)-(R+p), "penetrated donor image"):
identity(((R+d)-radiusImage(R+d))^2-4*d^2, "radial image shift"):
identity((radiusImage(R-p)/(R-p))-((R+p)/(R-p)), "signed area Jacobian"):

# For an exterior donor, project an inside query from radius R-p to R.
# Projection costs p<=P. Triangle inequality raises its image distance
# to at most S=H+P; a second use returns to the live query after applying
# the exterior reach F(S,R). For an already exterior query no projection
# is needed. The exterior reach is at least S, so F(S,R)+P also covers
# the penetrating-donor bound H+2P.
identity((R-(R-p))^2-p^2, "query projection length"):
real2 := A^2+(R+d)^2-2*A*(R+d)*c:
image2 := A^2+(R-d)^2-2*A*(R-d)*c:
identity(image2-(A-R+d)^2-2*A*(R-d)*(1-c), "radial gap lower bound"):
identity(real2-image2-2*d/(R-d)*(image2-d^2-(A^2-R^2)), "exterior reach identity"):
# On 0<S<R, d<S for an active exterior image. Write eta=S/R,
# t=d/S. The positive term in real2/S^2 is bounded by either
# 4eta or 4eta/(3 sqrt(3) (1-eta)). These are the two polynomial
# certificates, using 1-eta*t >= 1-eta for the second.
substitution := {R=S/eta,d=S*t}:
identity(subs(substitution,2*d/(R-d)*(S^2-d^2)/S^2)
         -2*eta*t*(1-t^2)/(1-eta*t), "dimensionless disc bound"):
identity(2*(1-eta*t)-t*(1-t^2)-(1-t)^2*(2+t)-2*t*(1-eta), "uniform exterior certificate"):
tc := 1/sqrt(3):
identity(2/(3*sqrt(3))-t*(1-t^2)-(t-tc)^2*(t+2*tc), "cubic exterior certificate"):
F := (s,r) -> s*sqrt(1+min(4*s/r,4*s/(3*sqrt(3)*(r-s)))):
# When S>=R, H+2R follows directly from the donor displacement.
# It is sharp as eps tends to zero from above. Here H<R and
# 0<2eps<H, and query depth is R-H+2eps, giving S=R+2eps.
insideRadius := H-2*eps:
oppositeDonorRadius := 2*R-eps:
identity(insideRadius+radiusImage(oppositeDonorRadius)-(H-eps), "wide disc image distance"):
identity(insideRadius+oppositeDonorRadius-(H+2*R-3*eps), "sharp wide disc reach"):

# Nominal registered bowShock first midpoint. Gas initially rests, so it
# is still on the input lattice at this stage. The body translates by
# the prescribed velocity times half the configured initial acoustic step.
dx := (13/5)/400:
R := 1/10:
H := 4*dx:
height := 6/5:
xi := (1595/1000)*(11425/10000)*(2325170/1000000):
center0 := 3/10:
center := center0+3*H/(10*xi):
position := (i,j,o) -> [(i+1/2)*dx-o,(j+1/2)*dx-height/2]:
# Use two exterior lattice sites at the initial pose and the support scale
# reached by the expanding wake. The same image is visible already at H=R.
u := position(61,93,center0):
v := position(46,121,center0):
v2 := dot2(v,v):
assertOK(evalb(dot2(u,u)>R^2 and R^2<v2 and v2<4*R^2), "wide exterior donor and query"):
wideScale := 2*R/sqrt(v2)-1:
wideImage := [wideScale*v[1],wideScale*v[2]]:
wideReal2 := dot2(u-v,u-v):
wideImage2 := dot2(u-wideImage,u-wideImage):
assertOK(is(wideImage2<R^2), "image contributes at H=R"):
assertOK(evalb((11*R/10)^2<wideReal2 and wideReal2<(3*R)^2),
         "real donor outside both supports and within the wide reach"):
printf("wide pair real/R=%.12g image/R=%.12g\n",evalf(sqrt(wideReal2)/R),evalf(sqrt(wideImage2)/R)):
penetrations := []:
for i from floor((center-R)/dx-1/2) to ceil((center+R)/dx-1/2) do
    for j from floor((height/2-R)/dx-1/2) to ceil((height/2+R)/dx-1/2) do
        x0 := position(i,j,center0):
        x := position(i,j,center):
        r2 := dot2(x,x):
        if dot2(x0,x0)>=R^2 and r2<R^2 then
            penetrations := [op(penetrations),r2]:
        end if:
    end do:
end do:
assertOK(evalb(nops(penetrations)=9), "registered first midpoint inclusions"):
minRadius2 := min(op(penetrations)):
P := R-sqrt(minRadius2):
assertOK(evalb(H^2<minRadius2), "registered signed reach uses exterior projection"):
# This rational certificate also gives 11H/10 < H+2P <= signedReach.
assertOK(evalb(H/20<R and minRadius2<(R-H/20)^2), "registered penetration exceeds H/20"):
signedReach := F(H+P,R)+P:
for witness in [[[65,94],[61,93],-1],[[58,101],[62,100],1]] do
    query, donor, donorSide := witness[]:
    initialX := position(query[],center0):
    initialZ := position(donor[],center0):
    assertOK(evalb(dot2(initialX,initialX)>R^2 and dot2(initialZ,initialZ)>R^2),
             "witnesses initialized as gas"):
    x := position(query[],center):
    z := position(donor[],center):
    A2, B2, crossDot := dot2(x,x), dot2(z,z), dot2(x,z):
    qr, dr := sqrt(A2), sqrt(B2):
    assertOK(evalb(donorSide*(B2-R^2)>0 and donorSide*(A2-R^2)<0 and 0<B2 and B2<4*R^2),
             "mixed signs inside the radial chart"):
    jacobian := (2*R-dr)/dr:
    y := [jacobian*z[1],jacobian*z[2]]:
    realDistance2 := dot2(x-z,x-z):
    realDistance := sqrt(realDistance2):
    imageDistance := sqrt(dot2(x-y,x-y)):
    # imageDistance^2 = base - correction/dr. Compare exact rationals
    # by squaring the two positive sides of (base-H^2) dr < correction.
    base := A2+B2+4*R^2+2*crossDot:
    correction := 4*R*(B2+crossDot):
    identity(imageDistance^2-base+correction/dr, "midpoint image distance from the exact radial map"):
    assertOK(evalb(correction>0 and base>H^2 and B2*(base-H^2)^2<correction^2),
             "signed image lies within the physical support"):
    assertOK(evalb(H^2<realDistance2 and realDistance2<(11*H/10)^2),
             "unpadded gas reach misses but the signed disc reach contains the donor"):
    printf("query=(%d,%d), donor=(%d,%d), query_gap=%.15g, donor_gap=%.15g, real/H=%.15g, image/H=%.15g, J=%.15g\n",
           query[],donor[],evalf(qr-R),evalf(dr-R),evalf(realDistance/H),evalf(imageDistance/H),evalf(jacobian)):
end do:
printf("H=%.15g, max_depth=%.15g, signed_disc_reach/H=%.15g\n",evalf(H),evalf(P),evalf(signedReach/H)):
printf("PASS signed plane, rectangular corner and radial disc reach\n"):
