# Independent references for wrapped physical arcs and zero-offset cutoffs.
read "maple/disc_inventory_reference.mpl":
Digits := 220:

Emit := proc(family, key, kernel, values)
    local item, low, high;
    printf("REF %s %d %s",family,key,kernel);
    for item in values do
        low := evalf[130](item); high := evalf[220](item);
        if not type(high,realcons) or not type(low,realcons) or
           abs(high-low)>10^(-100)*max(1,abs(high)) then
            error "unresolved surface reference %1 %2 %3",family,key,kernel
        end if;
        printf(" %.34e",high);
    end do;
    printf("\n");
end proc:

spans := [[[3*Pi/4,Pi],[-Pi,-Pi/4]],[[-Pi/4,3*Pi/4]],[[-Pi,Pi]],
          [[-Pi/3,Pi/6]],[[-Pi/6,Pi/3]],[[0,Pi/2]]]:
points := [[1/4,3/8],[3/4,7/8]]:
for pair to nops(points) do
    R,d := op(points[pair]):
    for span to nops(spans) do
        for k in kernelNames do
            A := proc(profile,i,j)
                local endpoints;
                return add(DiscInventoryReference:-Arc(R,d,k,profile,i,j,op(endpoints)),
                           endpoints in spans[span]);
            end proc:
            cone := 0:
            if span in {1,3} then cone := DiscInventoryReference:-Bulk(R,d,k,"coneK1",1,0) end if:
            E := [A("unit",0,0)/R,A("unit",0,0),A("unit",1,0),A("unit",0,1),
                  A("W",0,0),A("W",1,0),A("W",0,1),3/Pi*A("cone",0,0),cone,0]:
            Emit("arc",(pair-1)*nops(spans)+span,k,E):
        end do:
    end do:
end do:

# Equal unit circles near coincidence. For the gate y>-(3/4)x, the
# narrower vertical slice switches circles at x=-d/2. The right
# line meets the lower disc branch at the positive root xg.
P := z -> (z*sqrt(1-z^2)+arcsin(z))/2:
HalfLens := proc(d)
    local split, xg;
    split := -d/2; xg := (-16*d+4*sqrt(25-9*d^2))/25;
    return P(split)-P(-4/5)+3/8*(split^2-16/25)
         + P(xg+d)-P(d/2)+3/8*(xg^2-split^2)
         + 2*(P(1)-P(xg+d));
end proc:
offsets := [2^(-20),2^(-25),2^(-28),2^(-34),2^(-53)]:
for j to nops(offsets) do
    d := offsets[j]:
    for k in kernelNames do
        A := (profile,i,j) -> DiscInventoryReference:-Arc(1,d,k,profile,i,j,0,Pi/2):
        cone := DiscInventoryReference:-Bulk(1,d,k,"coneK1",1,0):
        E := [A("unit",0,0),A("unit",0,0),A("unit",1,0),A("unit",0,1),
              A("W",0,0),A("W",1,0),A("W",0,1),3/Pi*A("cone",0,0),cone,0,
              2*arccos(d/2)-d*sqrt(1-d^2/4),HalfLens(d)]:
        Emit("near",j,k,E):
    end do:
end do:

# The zero-offset horizontal line intersects this disc from x=-1 to x=0.
# Along the cut, radius is just -x. Reversing the normal reverses the
# tangent scalar, and the zero-offset vertical line is tangent at x=0.
Ray := proc(kernel, profile, order)
    local z, lo, hi, spec, W, g, total;
    spec := profiles[kernel]; lo := 0; total := 0;
    for hi in spec[2] do
        W := expand(spec[1]*spec[3](z,(lo+hi)/2));
        g := W;
        if profile="K1" then g := normal(-diff(W,z)/z) end if;
        total := total + int(expand(z^order*g),z=lo..hi);
        lo := hi;
    end do;
    return total;
end proc:
for k in kernelNames do
    w := Ray(k,"W",0): xw := -Ray(k,"W",1):
    k0 := Ray(k,"K1",0): xk := -Ray(k,"K1",1):
    Emit("cutoff",1,k,[1,w,xw,0,k0,xk,0,-xk]):
    Emit("cutoff",2,k,[1,w,xw,0,k0,xk,0,xk]):
    Emit("cutoff",3,k,[0$8]):
end do:
printf("PASS disc surface controls\n"):
