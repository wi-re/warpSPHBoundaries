# Check the 1/z connection route of hypergeometric_reference.mpl against
# direct hypergeom at moderate negative arguments, where both are fast.
read "maple/hypergeometric_reference.mpl":
Digits := 80:
worst := 0:
for p in [[3/4, 2/7, 5/2], [-13/8, 7/5, -3/2], [1/3, 1/3+2^(-40), -11/9],
          [7/4, -21/10, 1/8], [41/2, 3/5, 85/2], [-5/3, 9/7, 1/2]] do
    for z in [-9/4, -3, -10, -77/2] do
        direct := evalf(hypergeom([op(1..2, p)], [p[3]], z));
        inverse := Gauss2F1Inverse(op(p), z);
        worst := max(worst, abs(inverse - direct)/abs(direct));
    end do;
end do:
printf("largest relative difference %.3e\n", worst);
if worst > 10^(-60) then error "connection route disagrees" end if;
printf("PASS\n");
