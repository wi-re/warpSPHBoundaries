# Exact pressure compatibility on the nominal closedBox lattice used in Maple 79.
# Positions are in particle spacings, so the diagonal volume is one.
restart:
read FileTools:-JoinPath([FileTools:-ParentDirectory(__FILE__), "crk_rest_lattice.mpl"]):

checkCompatibility := proc()
    local i, j, k, cut, neighbours, left, right, gradients, sample,
          band, interiorMoment, signedMoment, raw, weights, mk, boundary,
          boundaryAffine, constantDefect, weakDefect, directDefect,
          strongRow, pressureCoordinate, numberOfCuts,
          distances, lo, hi, weakLower, directLower, minNegative;

    left := fit(0)[1];
    right := fit(N)[1];
    for i from 0 to N-1 do
        sample := fit(X(i));
        gradients[i] := sample[2];
    end do;
    band := [seq(gradients[6][6+k],k=1..3)];
    if add(k*band[k],k=1..3) <> 1/2 then
        error "incorrect interior section load";
    end if;
    # Across a cut at c, the k interior pairs contribute
    # k*c^2 - k*(2*k^2+1)/12 to the product of the two endpoint positions.
    interiorMoment := add(k*(2*k^2+1)*band[k]/12,k=1..3);
    signedMoment := add(left[i]*X(i)^2,i=0..3);
    for i from 0 to 3 do
        raw := X(i)/4;
        weights[i] := b7(raw,raw);
    end do;
    for k from 0 to 3 do
        mk[k] := add(weights[i]*X(i)^k,i=0..3);
    end do;
    if signedMoment <> (mk[2]^2-mk[1]*mk[3])/(mk[0]*mk[2]-mk[1]^2)
           or signedMoment >= 0 or interiorMoment <= 0 then
        error "incorrect section or signed trace moment";
    end if;

    # On the existing graph, a crossing edge has scaled product
    # a_ij=(c-x_i)(x_j-c)/dx^2. Its extrema give the minimum possible
    # total magnitude of negative coefficients from the section moments.
    distances := [seq(seq((j+1/2)*(k-j-1/2),j=0..k-1),k=1..3)];
    lo := min(op(distances));
    hi := max(op(distances));
    minNegative := target -> (lo/2-target)/(hi-lo);
    weakLower := minNegative(0);
    directLower := minNegative(signedMoment/2);
    if lo<>1/4 or hi<>9/4 or weakLower<>1/16 or directLower<=weakLower then
        error "incorrect negative coefficient bound"
    end if;
    printf("minimum negative magnitude per cut, weak and direct bounds = %.12g, %.12g\n",
           evalf(weakLower),evalf(directLower));

    # Assemble the two row defects independently of the section formula.
    for i from 0 to N-1 do
        neighbours := [seq(j,j=max(0,i-3)..min(N-1,i+3))];
        boundary := 0;
        boundaryAffine := 0;
        if i < 4 then
            boundary := -left[i];
        elif i >= N-4 then
            boundary := right[i];
            boundaryAffine := N*right[i];
        end if;
        strongRow := add((gradients[i][j]-gradients[j][i])/2,j in neighbours);
        pressureCoordinate :=
            add((gradients[i][j]-gradients[j][i])*X(j)/2,j in neighbours);
        constantDefect[i] := -boundary/2-strongRow;
        weakDefect[i] := 1-boundaryAffine/2-pressureCoordinate;
        directDefect[i] := 1-boundaryAffine+boundary*X(i)/2-pressureCoordinate;
    end do;
    if add(constantDefect[i],i=0..N-1) <> 0
       or add(weakDefect[i]+X(i)*constantDefect[i],i=0..N-1) <> 0
       or add(directDefect[i]+X(i)*constantDefect[i],i=0..N-1) <> 0
       or add(X(i)*weakDefect[i],i=0..N-1) <> 0
       or add(X(i)*directDefect[i],i=0..N-1) <> 0 then
        error "whole-domain moment compatibility failed";
    end if;

    numberOfCuts := 0;
    for cut from 6 to N-6 do
        if add(constantDefect[i],i=0..cut-1) <> 0
           or add(weakDefect[i]+X(i)*constantDefect[i],i=0..cut-1) <> 0
           or add(directDefect[i]+X(i)*constantDefect[i],i=0..cut-1) <> 0
           or add(X(i)*weakDefect[i],i=0..cut-1) <> interiorMoment
           or add(X(i)*directDefect[i],i=0..cut-1) <> interiorMoment-signedMoment/2 then
            error "section compatibility check failed at cut %1",cut;
        end if;
        numberOfCuts := numberOfCuts+1;
    end do;
    printf("weak and direct affine defects divided by spacing squared = %.12g, %.12g\n",
           evalf(interiorMoment),evalf(interiorMoment-signedMoment/2));
    printf("PASS exact assembled and section affine defects on all %d interior cuts\n",
           numberOfCuts);
end proc:
checkCompatibility():
