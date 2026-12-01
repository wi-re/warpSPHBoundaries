# Exact pressure loads on sampled rigid bodies for tests/test_pressure_loads.py.
#
# Core's 2D kernels are W(r) = C/h^2 k(r/h), q = r/h <= 1 (kernel_profiles.mpl),
# so grad_b W(x_b - x_f) = C/h^3 k'(q) (x_b - x_f)/r. A pair with supports h_b
# and h_f averages the gradients of both supports. Displacements take the
# minimum image along each periodic axis.
#
# A fluid particle f takes from a wall sample b the delta-SPH pressure
# acceleration a_f = -(1/rho_f) V_b p_fb grad_f W, V = m/rho, with the Antuono
# pair pressure of the fluid particle: p_fb = P_b + s_f P_f, s_f = +1 where
# P_f >= 0 or f is a free-surface particle and -1 elsewhere. The force on the
# wall sample is the opposite of m_f a_f,
#   F_b = -V_b sum_f V_f p_fb grad_b W(x_b - x_f),
# and a body's load is the sum over its wall samples with torque
# (x_b - c) x F_b about its centre c in the same image. Each wall and body also
# prints a rounding scale: the absolute sum of its terms with the kernel slope
# replaced by |k'(q)| + |k''(q)|, V_b V_f (|P_b| + |P_f|) C/h^3 (|k'| + |k''|).
# The second part bounds a relative error in q, which grows like 1/(1 - q)
# against k' near the edge of the support. The driver supplies binary-rational
# inputs.
Digits := 40:

read FileTools:-JoinPath([FileTools:-ParentDirectory(__FILE__), "kernel_profiles.mpl"]):

# The n-th derivative of k at q on the knot interval that contains q, zero
# outside the support.
profileDerivative := proc(kernel, q, n)
    local knots, i, x;
    if q >= 1 then return 0 end if;
    knots := [0, op(profiles[kernel][2])];
    for i from 2 to nops(knots) do
        if q < knots[i] then
            return eval(diff(profiles[kernel][3](x, (knots[i-1]+knots[i])/2), x$n), x = q);
        end if;
    end do;
    return 0;
end proc:

minimumImage := proc(d, periods)
    return [seq(`if`(periods[a] = 0, d[a], d[a] - periods[a]*round(d[a]/periods[a])), a = 1..2)];
end proc:

# walls: [body, x, y, h, m, rho, P]; fluids: [x, y, h, m, rho, P, surface];
# pairs: [wall, fluid] (1-based); centres: [x, y] per body; periods: [Lx, Ly], 0 if not periodic.
checkLoads := proc(kernel, periods, walls, fluids, pairs, centres)
    local C, F, A, i, b, f, d, r, g, gs, hh, s, p, Vb, Vf, bodyF, bodyT, bodyA, bodyTA, k, lever, term;
    C := profiles[kernel][1];
    F := Array(1..nops(walls), 1..2, fill = 0);
    A := Array(1..nops(walls), fill = 0);
    for i to nops(pairs) do
        b := walls[pairs[i][1]]; f := fluids[pairs[i][2]];
        d := minimumImage([b[2] - f[1], b[3] - f[2]], periods);
        r := sqrt(d[1]^2 + d[2]^2);
        if r = 0 then next end if;
        g := 0; gs := 0;
        for hh in [b[4], f[3]] do
            g := g + C/(2*hh^3)*profileDerivative(kernel, evalf(r/hh), 1);
            gs := gs + C/(2*hh^3)*(abs(profileDerivative(kernel, evalf(r/hh), 1))
                                   + abs(profileDerivative(kernel, evalf(r/hh), 2)));
        end do;
        if gs = 0 then next end if;
        s := `if`(f[6] >= 0 or f[7] = 1, 1, -1);
        p := b[7] + s*f[6];
        Vb := b[5]/b[6]; Vf := f[4]/f[5];
        term := evalf(-Vb*Vf*p*g/r);
        F[pairs[i][1], 1] := F[pairs[i][1], 1] + term*d[1];
        F[pairs[i][1], 2] := F[pairs[i][1], 2] + term*d[2];
        A[pairs[i][1]] := A[pairs[i][1]] + evalf(Vb*Vf*(abs(b[7]) + abs(f[6]))*gs);
    end do;
    bodyF := Array(1..nops(centres), 1..2, fill = 0);
    bodyT := Array(1..nops(centres), fill = 0);
    bodyA := Array(1..nops(centres), fill = 0);
    bodyTA := Array(1..nops(centres), fill = 0);
    for i to nops(walls) do
        k := walls[i][1] + 1;
        lever := minimumImage([walls[i][2] - centres[k][1], walls[i][3] - centres[k][2]], periods);
        printf("wall,%d,%.30e,%.30e,%.30e\n", i-1, F[i,1], F[i,2], A[i]);
        bodyF[k,1] := bodyF[k,1] + F[i,1];
        bodyF[k,2] := bodyF[k,2] + F[i,2];
        bodyT[k] := bodyT[k] + lever[1]*F[i,2] - lever[2]*F[i,1];
        bodyA[k] := bodyA[k] + A[i];
        bodyTA[k] := bodyTA[k] + evalf(sqrt(lever[1]^2 + lever[2]^2))*A[i];
    end do;
    for k to nops(centres) do
        printf("body,%d,%.30e,%.30e,%.30e,%.30e,%.30e\n", k-1, bodyF[k,1], bodyF[k,2], bodyT[k],
               bodyA[k], bodyTA[k]);
    end do;
    printf("loads-complete\n");
end proc:
