# Exact signed Laplacian on the registered obstaclePair disc.
# The radius is 1/4 and the support is 1/16 at nx=128, L=2.
# Use the separate area moments from the existing independent reference.
read "maple/moment_reference.mpl":
Digits := 40:
R := 1/4:
h := 1/16:
for d in [-1/64,-1/256,0,1/256,1/128,1/64,1/48,1/32,1/16,1/8,1/4,1/2] do
    L0 := MomentReference:-Laplacian(["disc",[0,0],R],[R+h*d,0],h,"Wendland4"):
    printf("%.12e %.16e\n",evalf(d),evalf(h^2*L0)):
end do:
