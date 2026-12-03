read "maple/cylinder_horizontal_pressure_reference.mpl":

extendedAxial := proc(kernelName,R,d,lower,upper)
    local low,high,gradZ,twiceXZ;
    low:=horizontalPressure(kernelName,R,d,lower);
    high:=horizontalPressure(kernelName,R,d,upper);
    gradZ:=capTrace(kernelName,R,d,abs(lower))-capTrace(kernelName,R,d,abs(upper));
    twiceXZ:=2*cappedMixedXZ(kernelName,R,d,lower,upper);
    return [
        cappedFirstAxial("mass",kernelName,R,d,lower,upper,"xz"),
        cappedFirstAxial("laplacian",kernelName,R,d,lower,upper,"xz"),
        cappedFirstAxial("radial-second",kernelName,R,d,lower,upper),
        cappedFirstAxial("radial-second",kernelName,R,d,lower,upper,"xz"),
        lower^2*low[1]-upper^2*high[1]+twiceXZ,
        lower*low[2]-upper*high[2]+gradZ
    ];
end proc:

axialConeGradient := proc(R,d,lower,upper)
    local A,B;
    A:=capPowers(R,d,abs(lower),1,1);
    B:=capPowers(R,d,abs(upper),1,1);
    return evalf(3/Pi*(A[1]-A[2]-B[1]+B[2]));
end proc:
