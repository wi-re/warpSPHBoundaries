# Direct normal second K1 moment on a complete chord.
restart:
check := proc(label, expr)
    if normal(expr) <> 0 then error "failed %1", label end if
end proc:

# P is the regular radial solution of div(y*y_n^2*P) = y_n^2*K1.
# Each source is W=(R-r)^p. The two expressions for r^4*P are
# independent (a radial antiderivative and the endpoint-basis polynomial).
for p from 1 to 11 do
    P := add((k+1)*(k+2)*R^(p-1-k)*(R-r)^k,k=0..p-1)/(r*(p+1)*(p+2)):
    F := int(expand(p*s^2*(R-s)^(p-1)),s=0..r):
    check("radial antiderivative", r^4*P-F):
    check("weighted divergence",r*diff(P,r)+4*P-p*(R-r)^(p-1)/r):
    check("rim coefficient",R^4*subs(r=R,P)-2*R^(p+2)/((p+1)*(p+2))):
end do:

# Circular arc and its conditioned half-angle representation.
A := theta-sin(theta)*cos(theta):
if simplify(diff(A,theta)-2*sin(theta)^2) <> 0 then error "arc" end if:
# t=tan(theta/2), M=(t-arctan(t))/t^3. Leave atan(t) as the symbol a.
check("angular remainder", 2*a-2*t*(1-t^2)/(1+t^2)^2
      -2*t^3*((3+t^2)/(1+t^2)^2-(t-a)/t^3)):

# Tangential integration by parts: -s*d_s W = s^2*K1; its area
# integral equals the occupancy because W vanishes on the circular rim.
rad := sqrt(s^2+d^2):
check("tangential derivative", -s*diff((R-rad)^6,s)-s^2*6*(R-rad)^5/rad):
# Independent area reference for a genuine slab and its complementary cap.
read "maple/moment_reference.mpl":
R := 1: height := 3/5: chord := 4/5: Digits := 90:
mono := m -> 2*EdgePrimitives:-Monomial(0,m,chord,height):
slab := proc(k)
    local j,l,usable,arc;
    arc := arcsin(height)-height*chord;
    usable := add((j+1)*(j+2)*add((-1)^l*binomial(j,l)*mono(l-1),l=0..j),j=0..k-1);
    return (height^3*usable+2*arc)/((k+1)*(k+2));
end proc:
C := profiles["Wendland2"][1]:
N := C*(5*slab(4)-4*slab(5)):
J := C*add((-1)^l*(5*binomial(4,l)-4*binomial(5,l))*mono(l),l=0..5):
rectangle := (lo,hi) -> ["polygon",[[[-2,lo],[2,lo],[2,hi],[-2,hi]]]]:
for pair in [[N,rectangle(0,height),[0,2]],[N+height*J,rectangle(0,height),[2,0]],
             [1/2-N,rectangle(height,2),[0,2]],[1/2-N-height*J,rectangle(height,2),[2,0]]] do
    wanted := MomentReference:-Moment(pair[2],[0,0],1,"Wendland2","K1",pair[3]):
    if abs(evalf(pair[1]-wanted))>10^(-75) then error "failed direct area check" end if;
end do:
printf("PASS radial primitive, arc and complete-chord tensor against direct Maple area moments\n"):
quit:
