# DualSPHysics periodic array of circular cylinders

The earlier CUDA warpSPH benchmark ran a unit square doubly periodic cell
with one cylinder of radius 0.2 m, a 48 × 48 lattice, support radius
$4\Delta p$, kinematic viscosity 0.0185 m²/s and streamwise acceleration
0.03 m/s². Start from rest at density 1 kg/m³. The matched fluid lattice
applies a half-spacing clearance and has 1,988 particles. The archived
mirror and guarded complement runs reached 40 s and reported mean
resistance coefficients 26.9705 and 26.4278 over 35–40 s. [Matched historical runs](../../warpSPHDevelopment/curvatureBoundaries/results/matched-stokes-disc-20261126/README.md)

DualSPHysics 5.4.355 CPU uses fluid plus 284 fixed cylinder centres,
no-slip mDBC2, laminar viscosity, Wendland C2, Symplectic stepping,
time step 0.5 ms, DDT1 with coefficient 0.1, Tait sound speed 10 m/s
and no shifting or no-penetration correction. The archive uses a
0.2 ms step and an analytic disc with shifting. Both use the body force
on the fluid.

Write $U_s=\sum_i m_i u_i/(\rho_i L^2)$ for superficial speed and
$F_{\rm wall}=M f-\mathrm d(\sum_i m_i u_i)/\mathrm dt$ for the total
wall reaction inferred from fluid momentum. DualSPHysics' built-in force
gauge computes the pressure contribution separately. Compare the
resistance $F_{\rm wall}/(\rho_0\nu U_s)$ with the archive convention
$(1-c)K_{\rm SA}$, where $c=\pi R^2/L^2$ and $K_{\rm SA}$ is the
full-cell pressure-gradient coefficient from the Sangani–Acrivos
square-array expansion. This gives a reference of 26.4897. The local
intrinsic-velocity Reynolds number uses $U_s/(1-c)$ and diameter $2R$.
[Sangani and Acrivos](https://doi.org/10.1016/0301-9322(82)90029-5)

The DualSPHysics run reached 40 s with all 1,988 fluid IDs. Across
35–40 s the mean superficial speed was 0.05255 m/s, pressure reaction
0.01248 N/m and total inferred reaction 0.02585 N/m against 0.02589 N/m
of applied force. Mean resistance was **26.593**, 0.39% above the
reference. The preceding 30–35 s mean was 26.747. The actual Reynolds
number was 1.30. This compares the archived finite drive to the
Stokes reference and leaves convergence in the creeping-flow limit
open. Four centres entered the disc in the worst saved frame, and the
minimum clearance was −1.51 mm. Resistance and containment assess
different parts of the simulation. [History and force balance](../results/dual-case-survey/stokes-array/n48/stokes-drag.png) · [Numerical measurements](../results/dual-case-survey/stokes-array/n48/summary.json)

```bash
root=results/dual-case-survey/stokes-array/n48
scripts=scripts/experiments/dualsphysics
python "$scripts/run_stokes_array.py" "$root" --solver /path/to/DualSPHysics5.4CPU_linux64
python "$scripts/compare_stokes_array.py" "$root"
```
