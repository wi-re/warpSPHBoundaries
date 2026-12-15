# Independent imaginary dilogarithm identities using Maple polylog.
restart:

check := proc(ok, label)
    if not ok then error "%1", label end if
end proc:

Digits := 75:
check(abs(evalf(Im(polylog(2,I))-Catalan)) < 10^(-65), "unit-circle control"):
for z in [3/5+I/4, 1-2^(-40)+I*2^(-24), -3/4+I/12] do
    check(abs(evalf(Im(polylog(2,z))+Im(polylog(2,conjugate(z))))) < 10^(-65),
          "complex conjugation");
    check(abs(evalf(Im(polylog(2,z))-Im(polylog(2,1-conjugate(z)))
          +Im(ln(z)*ln(1-z)))) < 10^(-65), "principal reflection");
end do:
printf("PASS imaginary dilogarithm identities\n"):
