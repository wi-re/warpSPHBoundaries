# Analytic pressure traction and normal-direction compatibility on the tank.
# TANK_BALANCE contains frozen-column.json from --pressure-balance.
restart:
with(LinearAlgebra):
Digits := 32:
# On an immersed disc the fluid's outward normal points into the disc.
# Integrate about an arbitrary body origin, with a constant pressure offset,
# an affine gradient and a rigid wall velocity. The same identities follow
# from Gauss on any closed solid having this area and centroid.
nx := cos(theta): ny := sin(theta):
armX := cx+radius*nx: armY := cy+radius*ny:
pressureAtArc := pCentre+radius*(px*nx+py*ny):
tractionX := -radius*pressureAtArc*nx: tractionY := -radius*pressureAtArc*ny:
arcIntegral := f -> int(expand(f),theta=0..2*Pi):
forceX := arcIntegral(tractionX): forceY := arcIntegral(tractionY):
torque := arcIntegral(armX*tractionY-armY*tractionX):
wallWork := arcIntegral((vx-omega*armY)*tractionX+(vy+omega*armX)*tractionY):
if simplify(forceX+Pi*radius^2*px)<>0 or simplify(forceY+Pi*radius^2*py)<>0
   or simplify(torque-cx*forceY+cy*forceX)<>0
   or simplify(wallWork-vx*forceX-vy*forceY-omega*torque)<>0 then
    error "disc traction, torque or power identity failed"
end if:
printf("PASS exact closed disc force, off-centre torque and rigid pressure work\n"):

tank := JSON:-ParseFile(FileTools:-JoinPath([getenv("TANK_BALANCE"), "frozen-column.json"])):
rows := tank["rows"]:
N := nops(rows):
dx := convert(tank["dx"],rational):
bed := convert(tank["floor"],rational):
width := tank["count_x"]*dx:
y := Vector(N,i -> convert(rows[i]["y"],rational)):
one := Vector(N,1):
if not Equal(y,Vector(N,i -> bed+(i-1/2)*dx)) or N<4 then error "expected midpoint tank rows" end if:

# Per unit horizontal length, constant-area cells have H_ii=dx.
# Their two endpoint traces extrapolate affine data from the first/last two centres.
ceiling := bed+N*dx:
bottom := Vector(N): top := Vector(N):
bottom[1] := 3/2: bottom[2] := -1/2:
top[N] := 3/2: top[N-1] := -1/2:
E := top.Transpose(top)-bottom.Transpose(bottom):
# Construct Q = E/2 + S, S skew, on edges one and two rows apart.
# At row i the earlier rows determine the lower triangle. The two
# upcoming edges must supply the remaining constant and linear moments.
Q := E/2:
for i to N-2 do
    constantRemainder := -add(Q[i,j],j=max(1,i-2)..min(N,i+2));
    linearRemainder := 1-add(Q[i,j]*(y[j]-y[i])/dx,j=max(1,i-2)..min(N,i+2));
    second := linearRemainder-constantRemainder;
    first := constantRemainder-second;
    Q[i,i+1] := Q[i,i+1]+first; Q[i+1,i] := Q[i+1,i]-first;
    Q[i,i+2] := Q[i,i+2]+second; Q[i+2,i] := Q[i+2,i]-second;
end do:
first := -add(Q[N-1,j],j=N-3..N):
Q[N-1,N] := Q[N-1,N]+first: Q[N,N-1] := Q[N,N-1]-first:
if not Equal(Q+Transpose(Q),E) or not Equal(Q.one,Vector(N))
   or not Equal(Q.y,dx*one) then error "compatible row identities failed" end if:
if DotProduct(top,y)<>ceiling or DotProduct(bottom,y)<>bed then error "endpoint trace error" end if:
printf("PASS all %d equal-volume rows, constant/affine derivative and pressure-work identity (exact)\n",N):

# Extend to the actual periodic tank columns using affine surface traces
# between consecutive x centres. Their Gram matrix is the exact segment
# integral. Tensor factors suffice to check the full 2-D operators.
nxTank := tank["count_x"]:
horizontalMass := Matrix(nxTank,nxTank,storage=sparse):
horizontalDiff := Matrix(nxTank,nxTank,storage=sparse):
hat := [1-t,t]:
for i to nxTank do
    j := irem(i,nxTank)+1;
    segmentNodes := [i,j];
    horizontalDiff[i,j] := 1/2; horizontalDiff[j,i] := -1/2;
    for a to 2 do for b to 2 do
        ia := segmentNodes[a]; ib := segmentNodes[b];
        horizontalMass[ia,ib] := horizontalMass[ia,ib]+dx*int(hat[a]*hat[b],t=0..1);
    end do end do;
end do:
onesX := Vector(nxTank,1):
if not Equal(horizontalMass,Transpose(horizontalMass)) or not Equal(horizontalMass.onesX,dx*onesX)
   or not Equal(horizontalDiff,-Transpose(horizontalDiff)) or not Equal(horizontalDiff.onesX,Vector(nxTank))
   or not Equal(Q.one,Vector(N)) or not Equal(Q.y,dx*one) then error "tensor-product identities failed" end if:
# Across the seam use local neighbour displacements -dx,+dx for the
# coordinate test; a non-periodic global ramp is not a periodic field.
for i to nxTank do
    if (horizontalDiff[i,irem(i,nxTank)+1]-horizontalDiff[i,irem(i+nxTank-2,nxTank)+1])*dx<>dx then
        error "horizontal affine derivative failed",i;
    end if;
end do:
printf("PASS 2D equal-volume tensor construction, %d particles, exact tangential face moments and periodic stencil\n",nxTank*N):

# Shift the affine pressure's atmospheric datum to the midpoint control's
# upper face. For gravity alone at reference density its slope is unchanged.
rho0 := convert(tank["rho0"],rational): g := -convert(rows[1]["gravity_y"],rational):
pressure := rho0*g*(ceiling*one-y):
if not Equal(-Q.pressure-dx*rho0*g*one,Vector(N)) then error "affine force balance failed" end if:
floorLoad := width*DotProduct(bottom,pressure):
if floorLoad<>width*rho0*g*(ceiling-bed) then error "floor traction error" end if:
printf("PASS resting affine column (equal density), floor load %.12g, top pressure %.12g\n",
       evalf(floorLoad),evalf(DotProduct(top,pressure))):

# Now use actual stage volume, per unit width. The constant/linear Green
# identities first fix the only possible top then constrain the centroid.
# Coordinates relative to the bed keep the two moments interpretable.
depth := add(rows[i]["mass"]/rows[i]["density"]/dx,i=1..N):
firstMoment := add(rows[i]["mass"]/rows[i]["density"]/dx*(y[i]-bed),i=1..N):
printf("volume-implied depth %.14g, top %.14g, sampled geometric centroid above floor %.14g\n",
       depth,bed+depth,firstMoment/depth):
printf("required centroid %.14g, centroid defect %.14g, linear moment defect per unit width %.14g\n",
       depth/2,firstMoment/depth-depth/2,firstMoment-depth^2/2):

# Continuum hydrostatic equilibrium at the captured total mass and zero
# top gauge pressure. Its free-surface height is an output. In the tank's
# isothermal EOS, layer thickness follows by integrating dp/(g*rho(p)).
massPerArea := add(rows[i]["mass"]/dx,i=1..N):
floorPressure := g*massPerArea:
cSquared := tank["c0"]^2:
equilibriumDepth := cSquared/g*ln(1+floorPressure/(rho0*cSquared)):
printf("mass-constrained continuum: floor pressure %.12g, load %.12g, depth %.12g, top %.12g\n",
       floorPressure,width*floorPressure,equilibriumDepth,bed+equilibriumDepth):
