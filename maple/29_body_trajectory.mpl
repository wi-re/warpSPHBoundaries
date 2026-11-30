# Exact motion of planar rigid bodies for tests/test_body_loads.py.
# A dynamic body of mass m in a uniform field g has m q'' = m g for each
# position component and I theta'' = 0 about its centre of mass. A prescribed
# body keeps its velocity. The driver supplies binary-rational inputs.

# Solve m q'' = f, q(0) = q0, q'(0) = u0 once, symbolically.
bodyMotion := rhs(dsolve({bodyM*diff(bodyQ(t),t,t) = bodyF, bodyQ(0) = bodyQ0,
                          D(bodyQ)(0) = bodyU0}, bodyQ(t))):

checkBodies := proc(poses, velocities, masses, inertias, gravity, dynamic, times)
    local b, c, k, m, f, motion, speed, position, rate;
    Digits := 40;
    for b to nops(poses) do
        # Components 1 and 2 are the centre of mass, component 3 the angle.
        for c to 3 do
            if c < 3 then
                m := masses[b];
                f := `if`(dynamic[b], masses[b]*gravity[c], 0);
            else
                m := inertias[b];
                f := 0;
            end if;
            motion := eval(bodyMotion, [bodyM = m, bodyF = f, bodyQ0 = poses[b][c],
                                        bodyU0 = velocities[b][c]]);
            speed := diff(motion, t);
            for k to nops(times) do
                position := eval(motion, t = times[k]);
                rate := eval(speed, t = times[k]);
                printf("state,%d,%d,%d,%a,%a\n", k-1, b-1, c-1, evalf(position), evalf(rate));
            end do;
        end do;
        # The weight on the body, force and torque about the centre of mass.
        printf("weight,%d,%a,%a,%a\n", b-1, evalf(masses[b]*gravity[1]),
               evalf(masses[b]*gravity[2]), 0);
    end do;
    printf("bodies-complete\n");
end proc:
