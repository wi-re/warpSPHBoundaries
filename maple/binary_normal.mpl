# Round a normal-range value to the nearest binary significand, ties to even.
binary := proc(value, bits)
    local magnitude, scale, fraction, lower, delta;
    magnitude := abs(convert(value,rational,exact));
    if magnitude=0 then return 0 end if;
    scale := 1;
    while magnitude < scale do scale := scale/2 end do;
    while magnitude >= 2*scale do scale := scale*2 end do;
    scale := scale/2^(bits-1);
    fraction := magnitude/scale;
    lower := floor(fraction);
    delta := fraction-lower;
    if delta>1/2 or (delta=1/2 and type(lower,odd)) then lower := lower+1 end if;
    return signum(value)*scale*lower;
end proc:
