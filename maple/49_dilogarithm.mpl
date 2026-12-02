# Exact checks for the logarithmic-coordinate dilogarithm and its
# imaginary projection. Reference values use Maple's own polylog.
restart:

check := proc(ok, label)
    if not ok then error "%1", label end if
end proc:

generator := convert(series(w/(exp(w)-1), w=0, 22), polynom):
check(coeff(generator,w,0)=1 and coeff(generator,w,1)=-1/2, "Bernoulli initial terms"):
for n to 10 do
    check(coeff(generator,w,2*n)/(2*n+1)=bernoulli(2*n)/(2*n+1)!, "dilogarithm coefficient");
    check(coeff(generator,w,2*n+1)=0, "odd Bernoulli term");
end do:

check(normal(evalc(Im((u+I*v)^3*(p+I*v*q)))/v -
      ((3*u^2-v^2)*p+u*(u^2-3*v^2)*q))=0,
      "imaginary projection of the Horner tail"):

Digits := 75:
check(abs(evalf(Im(polylog(2,I))-Catalan)) < 10^(-65), "unit-circle control"):
for z in [3/5+I/4, 1-2^(-40)+I*2^(-24), -3/4+I/12] do
    check(abs(evalf(Im(polylog(2,z))+Im(polylog(2,conjugate(z))))) < 10^(-65),
          "complex conjugation");
    check(abs(evalf(Im(polylog(2,z))-Im(polylog(2,1-conjugate(z)))
          +Im(ln(z)*ln(1-z)))) < 10^(-65), "principal reflection");
end do:
printf("PASS imaginary dilogarithm identities\n"):
