# Exact force and pressure-shift tests on the frozen registered closedBox
# geometry and gas-only legacy volume/density from Maple 84. Forces and
# pressures are measured in p0 A and p0. Run from the boundary checkout.
restart:
read FileTools:-JoinPath([FileTools:-ParentDirectory(__FILE__), "crk_volume_lattice.mpl"]):

leftCount := gasCount/2:
for i from 0 to leftCount+3 do
    fits[i] := fit(Z(i),gasVolume,0,gasCount-1);
    P[i] := density(i,fits[i][1],gasVolume,0,gasCount-1);
end do:
faceWeights := fit(0,gasVolume,0,gasCount-1)[1]:
alpha := i -> `if`(i < 4,faceWeights[i],0):
K := (i,j) -> (gasVolume(i)*fits[i][2][j]-gasVolume(j)*fits[j][2][i])/2:
assertEqual("unit wall force",add(alpha(i),i=0..3),1):
assertEqual("wall coordinate reproduction",add(alpha(i)*Z(i),i=0..3),0):

# Prefix force from the physical pressure load p*/p0=1+shift and the
# unchanged pairs crossing a cut after its first k rows. The finite
# range is part of the independently derived exact B7 stencil.
sectionResidual := proc(k,s)
    local i,j;
    (1+s)*add(alpha(i),i=0..k-1)
       -add(add((P[i]+P[j]+2*s)*K(i,j),j=k..i+3),i=max(0,k-3)..k-1);
end proc:
for k from 1 to leftCount do
    R[k] := sectionResidual(k,0);
end do:
assertEqual("local rest residual is compact",[seq(R[k],k=9..leftCount)],[seq(0,k=9..leftCount)]):
if R[8]=0 then error "row eight should require a correction" end if:

# Use the already present consecutive pair at each affected cut. This
# is an existence witness for the frozen model and changes the pair law.
deltaK := k -> `if`(k>=1 and k<9,R[k]/(P[k-1]+P[k]),0):
newSectionResidual := proc(k,s)
    sectionResidual(k,s)-(P[k-1]+P[k]+2*s)*deltaK(k);
end proc:
for k from 1 to leftCount do
    assertEqual(["corrected section",k],newSectionResidual(k,0),0);
end do:
for i from 0 to leftCount-1 do
    rawForce[i] := alpha(i) - add((P[i]+P[j])*K(i,j),j=max(0,i-3)..i+3);
    correctedForce[i] := rawForce[i]
        + `if`(i=0,0,(P[max(0,i-1)]+P[i])*deltaK(i))
        - (P[i]+P[i+1])*deltaK(i+1);
    assertEqual(["corrected row",i],correctedForce[i],0);
end do:
assertEqual("uniform interior pressure",P[leftCount],fullSum):
assertEqual("shift derivative on an untouched cut",coeff(expand(newSectionResidual(leftCount,s)),s),1-fullVolume):
assertEqual("unit shift mismatch",newSectionResidual(leftCount,1),-1/2097151):
printf("Frozen CRK max |raw row force|/p0A = %a\n",evalf[10](max(seq(abs(rawForce[i]),i=0..8)))):
printf("Frozen CRK max |nearest-edge coefficient change|/A = %a\n",evalf[10](max(seq(abs(deltaK(k)),k=1..8)))):
printf("Frozen CRK signed fitted p*/p0 = %a\n",evalf[10](add(alpha(i)*P[i],i=0..3))):
printf("Frozen CRK corrected nearest-edge coefficient minimum/A = %a\n",evalf[10](min(seq(K(k-1,k)+deltaK(k),k=1..8)))):
printf("Frozen CRK deepest corrected pair crosses cut 8, max compact shift residual/p0A per unit shift = %a\n",evalf[10](max(seq(abs(coeff(expand(newSectionResidual(k,s)),s)),k=1..leftCount)))):

# Arbitrary nondegenerate planar simplex. Enforce zero resultant and
# torque by eliminating three load components before forming edge forces.
X := [Vector([0,0]),Vector([a,0]),Vector([b,c])]:
rows := [Vector([-m-n,-t-(c*n-b*t)/a]),Vector([m,(c*n-b*t)/a]),Vector([n,t])]:
g := [Vector([-1/a,(b-a)/(a*c)]),Vector([1/a,-b/(a*c)]),Vector([0,1/c])]:
S := Matrix(2,2,proc(p,q)
    local ell;
    add(rows[ell][p]*X[ell][q],ell=1..3);
end proc):
for i from 1 to 3 do
    recovered := Vector([0,0]);
    for j from 1 to 3 do
        kij := add(add(g[j][p]*S[p,q]*g[i][q],q=1..2),p=1..2);
        kji := add(add(g[i][p]*S[p,q]*g[j][q],q=1..2),p=1..2);
        assertEqual(["symmetric central edge coefficient",i,j],simplify(kij-kji),0);
        recovered := recovered + kij*(X[j]-X[i]);
    end do;
    for j from 1 to 2 do
        assertEqual(["recovered force component",i,j],simplify(recovered[j]-rows[i][j]),0);
    end do;
end do:
printf("PASS compact CRK equilibrium witness, shift obstruction, and symbolic simplex lift\n"):
