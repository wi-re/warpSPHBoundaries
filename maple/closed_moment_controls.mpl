# Unit-support Cartesian controls independent of the edge, arc and face implementations.
read "maple/kernel_profiles.mpl":
Digits := 80:
emit := proc(shape,profileKey,label,value)
    printf("%s,%s,%s,%.40e\n",shape,profileKey,label,evalf(value));
end proc:

# With z = r/(2R) and query on the circle, the two angular weights are
# acos(z) +/- z*sqrt(1-z^2). S_n is an elementary primitive of z^n/sqrt(1-z^2).
S := proc(n,z) option remember;
    if n=0 then return arcsin(z)
    elif n=1 then return -sqrt(1-z^2) end if;
    ((n-1)*S(n-2,z)-z^(n-1)*sqrt(1-z^2))/n;
end proc:
arcWeight := (n,z,parity) -> (z^(n+1)*arccos(z)+S(n+1,z))/(n+1)
                            + parity*(S(n+1,z)-S(n+3,z)):

writeControls := proc(profileKey)
    local spec,c2,w0,radial,diag,lo,hi,w,j,r,f,n,sgn,c3,sj,k,sk,omega;
    spec := profiles[profileKey]:
    c2 := spec[1]:
    w0 := spec[3](0,spec[2][1]/2):
    # Square in x<0,y>0. The reflected quadrant has a positive projected xy.
    emit("quadrant",profileKey,"Pxx",-c2*w0*Pi/4):
    emit("quadrant",profileKey,"Pxy", c2*w0/2):
    emit("quadrant",profileKey,"Pyy",-c2*w0*Pi/4):
    emit("quadrant",profileKey,"M", c2*w0*Pi/2):

    radial := Array(1..3,fill=0):
    diag := Array(1..2,fill=0):
    lo := 0:
    for hi in spec[2] do
        w := expand(spec[3](r,(lo+hi)/2)):
        for j to 3 do radial[j] := radial[j]+int(r^j*w,r=lo..hi) end do:
        # For R = d = 5/8 every shell cuts the circle. Multiply Δw by r³.
        f := expand(r^3*diff(w,r$2)+r^2*diff(w,r)):
        for j to 2 do
            sgn := (-1)^(j-1):
            diag[j] := diag[j]+add(coeff(f,r,n)*(5/4)^(n+1)*(
                arcWeight(n,4*hi/5,sgn)-arcWeight(n,4*lo/5,sgn)),n=0..degree(f,r)):
        end do:
        lo := hi:
    end do:
    emit("contact-disc",profileKey,"parallel",c2*diag[1]):
    emit("contact-disc",profileKey,"perpendicular",c2*diag[2]):
    emit("contact-disc",profileKey,"trace",c2*(diag[1]+diag[2])):

    # Direction (3/5,-4/5), centre displacement (3/8,-1/2).
    emit("contact-disc",profileKey,"world xx",c2*(9*diag[1]+16*diag[2])/25):
    emit("contact-disc",profileKey,"world xy",c2*12*(diag[2]-diag[1])/25):
    emit("contact-disc",profileKey,"world yy",c2*(16*diag[1]+9*diag[2])/25):

    # The cube [-2,0] x [0,2]^2 occupies one reflected spherical octant at 0.
    # Its angular integrals of 1, |e_i|, e_i², |e_i e_j| are π/2, π/4, π/6, 1/3.
    # Two integrations by parts give ∫r^(m+2)Δw dr = m(m+1) ∫r^m w dr.
    c3 := 1/(4*Pi*radial[2]):
    emit("octant",profileKey,"occupancy",1/8): emit("octant",profileKey,"L0",0):
    for j from 0 to 2 do
        sj := `if`(j=0,-1,1):
        emit("octant",profileKey,cat("G",j),sj*Pi*c3*radial[1]/2):
        emit("octant",profileKey,cat("m",j),sj*Pi*c3*radial[3]/4):
        emit("octant",profileKey,cat("L1_",j),sj*Pi*c3*radial[1]/2):
        for k from 0 to 2 do
            sk := `if`(k=0,-1,1):
            omega := `if`(j=k,Pi/6,sj*sk/3):
            emit("octant",profileKey,cat("C",j,k),3*omega/(4*Pi)):
            if j<=k then emit("octant",profileKey,cat("L2_",j,k),6*omega/(4*Pi)) end if:
        end do:
    end do:
    emit("octant",profileKey,"trace",3/4):
end proc:
map(writeControls, kernelNames):
quit:
