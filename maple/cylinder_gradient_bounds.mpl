# Validation-only enclosure of the clipped Wendland2 cylinder gradient.
# The scoped exact formulas below are independent of Appell evaluation.
read "maple/cylinder_wendland2_gradient.mpl":

# Positive integral coefficients for the normalized transverse moments.
# The beta values also follow by integrating t^k (1-t)^3 exactly.
beta3 := k -> 6/((k+1)*(k+2)*(k+3)*(k+4)):
radialWeight := proc(n::nonnegint,s)
    local j,width;
    width:=1-s;
    return add(binomial(n+1,j)*(2*s)^(n+1-j)*width^j
           *(s*beta3(n+1+j)+width*beta3(n+2+j)),j=0..n+1);
end proc:
transverseMean := (n,s) ->
    2*binomial(2*n+2,n+1)*radialWeight(n,s)
    /(4^(n+1)*(1+s)^n*radialWeight(0,s)):

# Validate the weights against an independent direct radial integration.
for n from 0 to 3 do
    direct:=int(expand(r*(r^2-s^2)^(n+1)*(1-r)^3),r=s..1):
    check("positive radial weight",direct-(1-s)^(n+5)*radialWeight(n,s)):
    check("transverse angular weight",
          int(cos(theta)^(2*n+2),theta=0..Pi/2)
          -Pi*binomial(2*n+2,n+1)/(2*4^(n+1))):
end do:
check("planar pressure gradient",
      2*Pi*normalization*int(expand(r*(1-r)^4*(1+4*r)),r=s..1)
      -3/2*(1-s)^5*(1+5*s+8*s^2)):
check("flat expectation normalization",
      20*Pi*normalization*int(expand(r*(r^2-s^2)*(1-r)^3),r=s..1)
      -3/2*(1-s)^5*(1+5*s+8*s^2)):
# With c = sqrt(1-y), this is the exact residual after the y and y² terms.
check("bounded radical remainder",
      1-c-(1-c^2)/2-(1-c^2)^2/8-(1-c)^3*(3+c)/8):
check("monotone radical remainder factor",
      diff((3+c)/(1+c)^3,c)+(8+2*c)/(1+c)^4):

CylinderGradientBounds := proc(d,R)
    local s,width,x,c,scale,upper,remainder;
    if not (is(d>0) and is(R>0) and is(d+R>=1) and is(abs(d-R)<1)) then
        error "expected a positive-gap-width clipped cylinder interaction";
    end if;
    s:=abs(d-R);
    width:=4*d*R;
    x:=(1-s)*(1+s)/width;
    c:=sqrt((d+R-1)*(d+R+1)/width);
    scale:=3/2*(1-s)^5*(1+5*s+8*s^2)*sqrt(R/d);
    upper:=1-x*transverseMean(1,s)/2-x^2*transverseMean(2,s)/8;
    remainder:=transverseMean(3,s)*x^3*(3+c)/(8*(1+c)^3);
    return [scale*(upper-remainder),scale*upper];
end proc:

for location in [
    ["internal-far-tangency",1/4,3/4], ["side-far-tangency",1/2,1/2],
    ["external-far-tangency",3/4,1/4],
    ["inside-clipped",1/4,1], ["side-clipped",3/4,3/4], ["outside-clipped",5/4,1/2],
    ["nearly-axial",1/1024,1], ["small-curved-radius",1,1/1024],
    ["inside-grazing",1/256,1], ["outside-grazing",3/2-1/256,1/2],
    seq([cat("flat-inside-",R),R-3/4,R],R in [2,16,128,512]),
    seq([cat("flat-side-",R),R,R],R in [2,16,128,512]),
    seq([cat("flat-outside-",R),R+3/4,R],R in [2,16,128,512])
] do
    caseName,d,R:=op(location);
    lower,upper:=op(CylinderGradientBounds(d,R));
    G:=80*d*R^2*normalization*add(term,term in endpoints(d,R));
    if not is(0<lower) or not is(evalf(lower)<G and G<evalf(upper)) then
        error "%1 bracket: lower %2 gradient %3 upper %4",caseName,lower,G,upper;
    end if;
    printf("BOUND %s %.48e %.48e %.48e %.48e %.48e %.12e\n",caseName,
           evalf(d),evalf(R),evalf(lower),G,evalf(upper),evalf((upper-lower)/G));
end do:
printf("PASS clipped Wendland2 cylinder planar-gradient enclosure\n"):
