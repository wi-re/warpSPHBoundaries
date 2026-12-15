"""Activate the affine wall viscosity in an isolated matched δ-SPH dam-break run."""
from dataclasses import replace
from functools import partial
from pathlib import Path
import argparse
import json

from experiment_solver import experiment_solver


def run_case(output, base_spec, projected):
    from check_mirrored_hydrostatic_tank import observe, tank_case, tank_system
    from warpSPH.cases.common.plotting import Field, particlePlot
    from warpSPH.modules.deltaSPH.elementWall import requireAffineViscosityWall
    from warpSPH.runner import CaseSpec, run
    from warpSPHPlotting.export import export_particles_vtp, write_time_series_pvd

    output.mkdir(parents=True, exist_ok=True)
    case, default = tank_case(output, shifting=True)
    base = CaseSpec.load(base_spec) if base_spec is not None else default.merged(
        kernel="Wendland4", schemeOverrides={"mdbcNoPenShiftMode": "impulse",
                                            "pressureForceTerm": "nonConservative"})
    spec = base.merged(
        exportRoot=str(output), nSteps=None, tLimit=4., show=False,
        plot=True, plotBackend="vispy", video=True, store=False, progress=True, quiet=False,
        plotInterval=120, stallProgress=1e-3, velocityAlarmPlotInterval=1,
        params={"semiPeriodic": False, **{key: case.params[key] for key in
                ("fillRatio", "fluidWidth", "hydrostaticInit")}},
    )
    spec = spec.merged(schemeOverrides={**spec.schemeOverrides, "elementMirrorPressure": True})
    plot, update = particlePlot([Field("velocities", "Fluid speed (m/s)", mapping="L2Norm")],
                                figsize=(12, 6))
    frames = []
    step = 0
    initial = case.initialConditions

    def initialize(ctx, system):
        initial(ctx, system)
        # Prepare the slip metadata and reject unsupported term requests before stepping.
        requireAffineViscosityWall(system.state, ctx.config, ctx.schemeConfig, projected=projected)

    def record(ctx, system):
        state = system.state
        box = ctx.scratch["interiorDomain"]
        time = ctx.readTime(system)
        path = output / "particles" / f"frame_{len(frames):05d}.vtp"
        export_particles_vtp(
            path, state, dict(uid=state.UIDs, velocity=state.velocities,
                              density=state.densities, mass=state.masses), domain=ctx.config.domain,
            metadata=dict(time=time, dx=ctx.config.dx, lower=box.min.tolist(), upper=box.max.tolist()))
        frames.append((time, path))

    def diagnostics(ctx, system):
        nonlocal step
        if step % 60 == 0:
            record(ctx, system)
        step += 1
        return observe(ctx, system, ceiling=True)

    case = replace(case, buildSystem=partial(tank_system, split_rectangles=True),
                   initialConditions=initialize, diagnostics=diagnostics, setupPlot=plot, updatePlot=update)
    viewer = None
    try:
        from warpsph_remote.publisher import SimulationPublisher
        label = "projected" if projected else "scalar Laplacian"
        viewer = SimulationPublisher(f"Dam break | affine {label} wall viscosity", measurements=True)
        registration = dict(run_id=viewer.id, endpoint=viewer.info["endpoint"])
        case = viewer.bind_case(case)
    except Exception as error:
        registration = dict(error=f"{type(error).__name__}: {error}")
    print(f"Viewer {registration}", flush=True)

    try:
        result = run(case, spec)
        if viewer is not None:
            viewer.finish(result.ctx, result.state, result.nSteps)
    except BaseException:
        if viewer is not None:
            viewer.close(status="failed")
        raise
    else:
        if viewer is not None:
            viewer.close(status="failed" if result.diverged else "completed", message=result.stopReason or "")
    rows = result.trajectory
    if frames[-1][0] != rows[-1]["t"]:
        record(result.ctx, result.state)
    write_time_series_pvd(output / "particles" / "tank.pvd", frames)
    report = dict(projected=projected, viewer=registration, steps=result.nSteps, seconds=result.wallTime,
                  video=result.videoPath, diverged=result.diverged, reason=result.stopReason,
                  final=rows[-1], peak_speed=max(row["peak_speed"] for row in rows),
                  min_wall_gap_dx=min(row["min_wall_gap_dx"] for row in rows),
                  largest_penetrating_count=max(row["inside"] for row in rows))
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    (output / "diagnostics.json").write_text(json.dumps(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--base-spec", type=Path,
                        help="Optional saved CaseSpec to match an earlier baseline")
    parser.add_argument("--projected", action="store_true",
                        help="Continue the two-sided pair-direction-projected viscosity into the wall")
    args = parser.parse_args()
    patch = "projected-wall-viscosity.patch" if args.projected else "affine-wall-viscosity.patch"
    with experiment_solver(changes=[patch]):
        run_case(args.output.resolve(), args.base_spec, args.projected)


if __name__ == "__main__":
    main()
