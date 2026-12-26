# Finite bottom edge and completed gather on the registered Sod lattice.
# Read the common B7 profile and check the primitive on a clipped interval.
# A stage comparison evaluates the formulas at the exported binary inputs,
# including its physical support H_i and its completed incident pressure p_i.
restart:
Digits := 50:
read FileTools:-JoinPath([FileTools:-ParentDirectory(__FILE__), "kernel_profiles.mpl"]):
check := proc(expr, label)
    if simplify(expr,radical) <> 0 then error "%1", label end if;
end proc:

knots := [1,5/7,3/7,1/7]:
weights := [1,-7,21,-35]:
C2 := profiles["B7"][1]:
for k to 4 do
    lo := 0;
    if k<4 then lo := knots[k+1] end if;
    check(expand(add(weights[j]*(knots[j]-q)^6,j=1..k)
            -profiles["B7"][3](q,(lo+knots[k])/2)), "radial piece");
end do:
check(2*Pi*C2*add(weights[j]*knots[j]^8/56,j=1..4)-1, "B7 area normalization"):

# In support units d=(y-floor)/H>0, s=(x'-x)/H. Truncate each layer
# of radius a to [-sqrt(a^2-d^2),sqrt(a^2-d^2)] intersected with
# [-x/H,(L-x)/H]. The odd primitive below works at either endpoint.
r := sqrt(s^2+d^2):
I0 := s:
I1 := (s*r+d^2*ln((s+r)/d))/2:
check(diff(I1,s)-r, "linear radial primitive"):
J := table([0=I0,1=I1]):
for k from 2 to 6 do
    J[k] := (s*r^k+k*d^2*J[k-2])/(k+1);
    check(diff(J[k],s)-r^k, "radial primitive");
end do:
A := add(binomial(6,k)*a^(6-k)*(-1)^k*J[k],k=0..6):
check(diff(A,s)-(a-r)^6,"finite B7 primitive"):

# With X=x, Y=y-floor, represent real and reflected bottom-corner
# donors by all (Xj, Yj), (Xj,-Yj) and their left or right mirrors.
# At the actual bottom strip the wedge and the upper wall are remote.
# Orthogonal reflection of a centred cell maps its integer index j to
# -1-j or 2*N-1-j. Check the two composed corner maps as well.
cell := j -> (j+1/2)*dx:
check(cell(-1-j)+cell(j), "left or bottom mirror"):
check(cell(2*N-1-j)+cell(j)-2*N*dx, "right mirror"):
offset2 := (u,v) -> (cell(i)-u)^2+(cell(l)-v)^2:
check(offset2(cell(-1-j),cell(-1-k))-dx^2*((i+j+1)^2+(l+k+1)^2),
      "left-bottom corner"):
check(offset2(cell(2*N-1-j),cell(-1-k))-dx^2*((i+j+1-2*N)^2+(l+k+1)^2),
      "right-bottom corner"):

# S is the sum of the dimensionless B7 shape over all in-support donors
# including self. T is the finite line integral in support units from A.
# With the gas at rest, the downward force on the floor has magnitude
# 2*p*V*G. Kernel normalization cancels only for the fitted area V.
V := H^2/(C2*S):
G := C2*T/H:
check(2*p*V*G-2*p*H*T/S,"apparent-area force"):
check(2*p*mass/rho*G-2*p*V*G*(mass/rho)/V,"density-area control"):
printf("B7 bottom reaction magnitude per query = %a\n",simplify(2*p*V*G)):
