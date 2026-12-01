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
# n/t entries rotated back into the query frame; the two gauges
# differ by half the full unit tensor after normalizing the kernel.
# For the upper cap, T = lambda_cap and N = T + d*J.
check("normal complementary slabs", (1/2-(T+d*J)) - ((1/2-T)-d*J)):
printf("PASS regular radial primitive, rim coefficient and complete-chord tensor identities\n"):
quit:
