# DualSPHysics circular-cylinder wake at Re = 100

The previously run cylinder has diameter 1 m, speed 1 m/s, kinematic viscosity
0.01 m²/s, and density 1 kg/m³. Its 34 m × 20 m domain gives 5% blockage.
With 16 spacings per diameter, a cell-centred lattice gives 173,872 fluid and
208 fixed cylinder sites before open-boundary buffers. The wall geometry
uses analytic normals to the circle. The GenCase deck rasterizes the same
set of cell centres used in the earlier comparison.
[Earlier warpSPH inputs and force records](../results/cylinder-re100-current-pair-d16/comparison.json) · [GenCase input](../scripts/experiments/dualsphysics/CylinderRe100_Def.xml)

DualSPHysics 5.4.355 uses Wendland C2, $h=1.5\Delta p$, $c_0=26$ m/s,
laminar viscosity, no-slip sampled mDBC2, mode-1 density diffusion with
$\delta=0.1$, and no-penetration correction off. The inlet prescribes 1 m/s
and extrapolates density. The outlet extrapolates velocity and prescribes
reference density. At initialization the solver exchanges 640 overlapping
fluid particles for inlet/outlet buffers. The transverse direction is
periodic. The earlier warpSPH run used Wendland C4, an imposed streamwise
velocity across its periodic streamwise seam and its own shifting law.
These input and boundary differences limit attribution to solver equations.

Force coefficients use $C=F/(\rho U^2D/2)$ per unit span. The stock solver
reports pressure force at 0.05 s intervals. Stock ComputeForces evaluates
the total reaction from the 1 s particle outputs with the solver's
laminar viscosity. A second pass at zero viscosity gives the pressure
component on those same frames. The difference gives the reported viscous
component. The pressure gauge and the zero-viscosity postprocessor agree
within 0.000066 in drag coefficient on the 70 matching unshifted frames.
[DualSPHysics gauge equation](https://github.com/DualSPHysics/DualSPHysics/blob/ef3721a8/src/source/JDsGauge_ker.cu#L532-L547) · [Official postprocessing tools](https://dual.sphysics.org/sphcourse/DualSPHysics-bin/dualsphysics/bin/)

Qu et al. report $C_D=1.315$, with 0.979 pressure and 0.336 viscous, and
$St=0.165$ in their D2 calculation at Re = 100 (domain height $120D$). Marrone et al. report
$C_D=1.36$ and $St=0.168$ for δ-SPH. Their Table 3 gives 0.164 for the
experimental comparator, which the earlier local JSON labels as SPH. Chan et al. measure $St=0.163$.
The local 45–70 s window spans roughly four shedding cycles. Peak intervals
and the spectral estimate are reported independently. A downstream velocity
probe at three diameters from the cylinder centre checks whether the
lift frequency also appears in the fluid. When the probe has no fluid within
support, its zero output has no velocity interpretation.
[Qu et al., Table 2](https://publications.lib.chalmers.se/records/fulltext/180053/local_180053.pdf#page=15) · [Marrone et al.](https://doi.org/10.1016/j.jcp.2013.03.011) · [Chan et al., Table 2](https://doi.org/10.1017/jfm.2011.134)

## Unshifted wake

Mean total drag was **0.945**, 28% below Qu et al. The mean pressure and
viscous contributions were 0.827 and 0.118. The pressure-lift peaks gave
$St=0.175$ over three intervals, while the spectral estimate was 0.153.
The wake gauge had zero neighbors in 16 of the final 26 particle frames.
At the probe four diameters upstream, the late mean streamwise velocity
estimate was 0.948 m/s. Reconstructed fluid volume between the inlet and
outlet fell from 677.94 to 618.21 m² per unit span. The solver recorded
zero position, density or motion exclusions during evolution. Ordinary
particle exchange at the open ends still occurred. Up to five centres were
inside the cylinder in a saved frame, with a maximum incursion of 40.1 mm.
[Force and frequency measurements](../results/dual-case-survey/cylinder/comparison.json) · [Wake time traces](../results/dual-case-survey/cylinder/wake.png) · [Volume and probe coverage](../results/dual-case-survey/cylinder/probes/containment.csv)

## Stock shifting on the same input

The archived warpSPH sampled wake used shifting. A second DualSPHysics
run enables its built-in full shifting with coefficient −2, leaving the
same particles, boundaries, forces, timestep selection and all other
solver options. The shift reduces the deepest incursion from 40.1 mm
to 6.43 mm and the maximum simultaneous number of centres inside the
cylinder from five to one. Mean total drag rises from 0.945 to **0.963**,
still 27% below Qu D2. Pressure contributes 0.835 and viscosity 0.128.
The pressure-lift peak intervals give $St=0.168$, while the strongest
spectral peak gives 0.281. The wake probe again lacks a single fluid
neighbor in 16 of the final 26 particle frames. At 70 s its nearest
particle is 0.265 m away, beyond the 0.1875 m kernel support.
Reconstructed volume in the flume finishes at 618.86 m², 8.7% below
the initial value. No fluid particles were excluded by density.
These data do not establish a resolved physical shedding frequency.

Both runs used zero background pressure at the reference density.
Marrone et al. §2 and Fig. 1 explicitly demonstrate downstream voids
in a cylinder flow with that choice and describe their positive pressure
offset. The final volume maps locate the depletion behind the cylinder.
The present experiment varied only shifting and cannot isolate the cause
of the voids. The paper also resolves the cylinder with substantially more
particles across its diameter.
[Shifted measurements](../results/dual-case-survey/cylinder-shifted/comparison.json) · [Unshifted volume map](../results/dual-case-survey/cylinder/fluid-coverage.png) · [Shifted volume map](../results/dual-case-survey/cylinder-shifted/fluid-coverage.png) · [Marrone et al., §2 and Tables 3–4](https://doi.org/10.1016/j.jcp.2013.03.011)

The earlier five-percent-blockage warpSPH comparison used Yu, Shao and
Fuhrman as its circular-cylinder reference. Their three grids gave mean
drag 1.48 at Re = 100 in a 40D × 20D domain with free-slip sides and a
zero-velocity-gradient outlet. Against that reference the unshifted and
shifted DualSPHysics drag coefficients are 36.1% and 34.9% low. Qu et al.
provide the separate pressure/viscous split in the wider domain above.
[Yu et al., §3.3.1 and Table 3](https://backend.orbit.dtu.dk/ws/portalfiles/portal/267867658/Journal_of_OMAE.pdf#page=12)

## Reproduction

Run in the checkout root with the official GPU solver, GenCase, PartVTK
and ComputeForces. Set the variables below to the installed executables.
The physical fields are stored every second. The output option also stores
the per-output particle counts and exclusion reasons.

```bash
root=results/dual-case-survey/cylinder
mkdir -p "$root/lattice"
"$gencase" scripts/experiments/dualsphysics/CylinderRe100_Def "$root/lattice/Cylinder"
"$solver" "$root/lattice/Cylinder" "$root/run" -gpu:0 -sv:info -svres:1
python scripts/experiments/dualsphysics/compare_cylinder.py "$root" \
    --partvtk "$partvtk" --computeforces "$computeforces"
shifted=results/dual-case-survey/cylinder-shifted
"$solver" "$root/lattice/Cylinder" "$shifted/run" -gpu:0 -shifting:full -sv:info -svres:1
python scripts/experiments/dualsphysics/compare_cylinder.py "$shifted" --partvtk "$partvtk" --computeforces "$computeforces"
```
