# Native DualSPHysics, the warpSPH DualSPHysics scheme and base deltaSPH

Each case report compares the three solvers at the same physical observable
and gives the independent laboratory or analytic reference where available.
The native column uses the DualSPHysics executable. The two warpSPH columns
use the registered `DualSPHysics` and `deltaSPH` paths. The case reports
identify the source revision, the experimental substitutions, the precision
and the controls used. RMS errors measure agreement over a curve or field.
Peaks, impulses and equilibrium residuals measure different properties.

## Results on shared physical inputs

**The warpSPH DualSPHysics scheme fails moving-tank containment.**
On the same 4 mm SPHERIC release, switching from base deltaSPH to the
DualSPHysics preset increased the deepest particle crossing from 12.715 mm
to 26.43 m, about 2,080 times deeper. The recorded inputs differ only
in scheme selection and output path. Both runs have identical initial
particle hashes, sample times and tank angles. The comparison isolates a
regression in the preset as a whole. The responsible equation remains open.
[Moving-tank trajectories and containment](../results/three-way-rest/sloshing/physical-comparison.json)

| Case and observable | Native DualSPHysics | warpSPH DualSPHysics | Base warpSPH | Physical reference |
|---|---:|---:|---:|---|
| Re = 10 startup channel, streamwise RMS error (mm/s), 0.5–10 s | 8.2104 | 8.2072 | 8.2072 | Exact startup profile |
| Ferrand periodic pipe, RMS pressure error (Pa), 0.25 s | 0.00004967 | 0.00005286 | 0.00006674 | Uniform 25 Pa |
| Periodic hydrostatic floor, RMS speed (mm/s), 2 s | 0.1193 | 1.2557 | 1.6059 | Zero |
| Periodic hydrostatic floor, particle-by-particle RMS velocity difference from native (mm/s), 2 s | 0 | 1.2515 | 1.6113 | Native velocity field |
| Periodic hydrostatic floor, RMS pressure error (Pa), 2 s | 0.02344 | 0.02545 | 0.02442 | Tait hydrostat |
| English still-water wedge, 20 mm, final pressure RMS error (Pa) | 65.17 | 62.38 | 30.53 | Hydrostatic pressure |
| English wedge, final kinetic energy (J/m) | 0.005391 | 0.001177 | 0.001034 | Approx. 0.000738 in the published figure |
| SPHERIC Test Case 10 moving tank, deepest sampled crossing through 7.2 s (m) | 0.001525 | 26.43 | 0.01271 | Zero |
| Lobovský dam break, 5 mm, first 1 kPa arrival (s) | 0.44151 | 0.44151 | 0.43753 | Lab median 0.42785 |
| Lobovský, 10 ms filtered P1 peak (kPa) | 10.80 | 10.96 | 7.93 | Lab median 6.70, central 95% 6.19–7.27 |
| Lobovský, P1 impulse from 0.40–0.60 s (Pa·s) | 644.0 | 658.3 | 554.7 | Lab median 650.3, central 95% 616.2–744.5 |

In the Lobovský case the filtered P1 curve differs from native by 0.297 kPa
RMS with the warpSPH DualSPHysics path and by 1.918 kPa with base warpSPH.
The base peak lies closer to the experiment. Its impulse lies below the
experimental interval. In the channel, both warpSPH streamwise velocity
fields differ from native by 0.0172 mm/s RMS over the same 20 snapshots.
The periodic hydrostatic floor should remain at rest. Over 0–1 s the RMS
speed averaged in time is 0.169 mm/s in native and 0.172 mm/s in the
warpSPH DualSPHysics scheme. Over 1.5–2 s those values are 0.127 and
0.746 mm/s. At the endpoint the warpSPH scheme has 10.5 times the native
RMS speed. Subtracting those two speeds gives 1.1364 mm/s.

Pairing velocities by all 16,384 fluid particle IDs gives a 1.2515 mm/s
vector RMS difference, with 0.3591 mm/s horizontally and 1.1989 mm/s
vertically. Particles initialized in the upper half of the water account
for 99.7% of the squared difference. Within one kernel support of the
periodic seam, the RMS difference is 1.149 mm/s, compared with 1.255 mm/s
elsewhere. Base warpSPH has a stronger seam residual (2.779 mm/s near
the seam, 1.559 mm/s away), with 98.6% of the total squared difference in
the upper half. The measurements use the nearest final frames, at
2.000028 s for native and 2.000118 s for both warpSPH runs. The endpoint
diagnostic reruns reproduce both original warpSPH speed histories.
The native endpoint follows 12,678 fixed steps. Stopping the warpSPH
DualSPHysics scheme after exactly 12,678 steps gives 1.2506 mm/s RMS
against the same native particles. The usual 2 s stop takes two extra
warpSPH steps and gives 1.2515 mm/s.
[Same-step comparison](../results/three-way-rest/periodic-hydrostatic/mdbc/DualSPHysics-native-step-count/paired-velocity.json) ·
[Spatial velocity difference](../results/three-way-rest/periodic-hydrostatic/mdbc/DualSPHysics-velocity/paired-velocity.png) ·
[Registered DualSPHysics velocity comparison](../results/three-way-rest/periodic-hydrostatic/mdbc/DualSPHysics-velocity/paired-velocity.json) ·
[Base velocity comparison](../results/three-way-rest/periodic-hydrostatic/mdbc/deltaSPH-velocity/paired-velocity.json) ·
[Particle matching and spatial reduction](validation.md#historical-experiment-sources) (`dualsphysics/compare_floor_velocity.py`)

The rest measurements use the registered scheme directly. The dam-break
comparisons include four experimental wall-fit and viscosity substitutions.

In the SPHERIC moving tank, both warpSPH schemes use the existing
prescribed rigid-body acceleration stage. A stale runner check previously
rejected the DualSPHysics preset by name. Commit `e933b172` in warpSPH
corrects the check. Through 7.2 s the integrated tank angle agrees with
the measured angle to within 0.079°. The named scheme first sampled a
fluid particle outside at 2.416 s. Its deepest excursion reached 26.43 m
below the floor, compared with 12.71 mm in base warpSPH and 1.525 mm in
native DualSPHysics. Native retained all 5,175 particles. The two warpSPH
runs used fixed 80 µs steps and the measured angular acceleration. Native
used adaptive steps and the measured angle. Native containment was sampled
at 20 ms intervals and warpSPH at 2 ms. Subsampling the named scheme at
the nearest native frames gives the same deepest excursion.

[Channel measurements and reproduction](warpsph-poiseuille-comparison.md) ·
[Sloshing and rest measurements](warpsph-sloshing-rest-comparison.md) ·
[Lobovský and obstacle-flow measurements](warpsph-dambreak-wakes-comparison.md)
