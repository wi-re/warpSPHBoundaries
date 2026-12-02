# Independent Legendre references for the ordered normalized Carlson chart.
# Maple takes the sine of the amplitude and the elliptic modulus.
CarlsonEndpoint := proc(x, y, suppliedSine)
    local sine, m, F, E, D;
    if y = 0 then
        return [infinity, infinity, infinity, suppliedSine];
    elif x = 1 then
        return [1, 1, suppliedSine, suppliedSine];
    end if;

    sine := sqrt(1-x);
    m := (1-y)/(1-x);
    if m = 0 then
        F := arcsin(sine);
        E := F;
        D := (F-sine*sqrt(x))/2;
    elif m = 1 then
        F := ln((1+sine)/sqrt(x));
        E := sine;
        D := (F-E)/m;
    else
        F := EllipticF(sine,sqrt(m));
        E := EllipticE(sine,sqrt(m));
        D := (F-E)/m;
    end if;
    # D is Legendre's integral of sin(theta)^2/sqrt(1-m*sin(theta)^2).
    # Homogeneity gives the normalized Carlson values.
    return [F/sine, 3*D/sine^3, suppliedSine*(F/sine), suppliedSine*(E/sine)];
end proc:
