"""Run walled or periodic Taylor–Green and circular Couette in DualSPHysics."""

import argparse
import json
import os
import subprocess
import xml.etree.ElementTree as ET
from math import hypot, pi
from pathlib import Path


def element(parent, name, **values):
    return ET.SubElement(parent, name, {k: str(v) for k, v in values.items()})


def point(parent, name, x, z):
    return element(parent, name, x=f'{x:.12g}', y=0, z=f'{z:.12g}')


def plate_normals(normals, mk, px, pz, nx, nz):
    plane = element(normals, 'norplane', mkbound=mk)
    point(plane, 'point', px, pz)
    point(plane, 'normal', nx, nz)
    element(plane, 'maxdisth', v=2.5)


def cartesian_points(main, points, dp):
    for mk, group in sorted(points.items()):
        element(main, 'setmkfluid' if mk == 99 else 'setmkbound', mk=0 if mk == 99 else mk)
        selected = ET.SubElement(main, 'drawpoints')
        for x, z in group:
            point(selected, 'point', (x + .5)*dp, (z + .5)*dp)


def square(casedef, cells, band, dp):
    main = casedef.find('geometry/commands/mainlist')
    lo, hi = -cells//2, cells//2
    points = {}
    for i in range(lo-band, hi+band):
        for j in range(lo-band, hi+band):
            key = (int(i >= hi)-int(i < lo), int(j >= hi)-int(j < lo))
            points.setdefault(key, []).append((i, j))
    normals = ET.SubElement(casedef, 'normals')
    for mk, (ix, iz) in enumerate(sorted(points)):
        if ix == iz == 0:
            points[99] = points.pop((ix, iz))
        else:
            points[mk] = points.pop((ix, iz))
            plate_normals(normals, mk, ix*.5, iz*.5, -ix, -iz)
    cartesian_points(main, points, dp)


def annulus(casedef, cells, band, dp, until):
    main = casedef.find('geometry/commands/mainlist')
    points = {0: [], 1: [], 99: []}
    for i in range(-cells//2-band, cells//2+band):
        for j in range(-cells//2-band, cells//2+band):
            r = dp*hypot(i+.5, j+.5)
            if r < .2:
                points[0].append((i, j))
            elif r < .5:
                points[99].append((i, j))
            elif r < .5+band*dp:
                points[1].append((i, j))
    cartesian_points(main, points, dp)
    motion = ET.SubElement(casedef, 'motion')
    inner = element(motion, 'objreal', ref=0)
    element(inner, 'begin', mov=1, start=0)
    rotating = element(inner, 'mvrot', id=1, duration=until+1, anglesunits='radians')
    element(rotating, 'vel', ang=1)
    point(rotating, 'axisp1', 0, 0)
    element(rotating, 'axisp2', x=0, y=1, z=0)
    normals = ET.SubElement(casedef, 'normals')
    for mk, radius, inside in [(0, .2, 'true'), (1, .5, 'false')]:
        cylindrical = element(normals, 'norcylinder', mkbound=mk)
        element(cylindrical, 'center1', x=0, y=-1, z=0)
        element(cylindrical, 'center2', x=0, y=1, z=0)
        element(cylindrical, 'radius', v=radius)
        element(cylindrical, 'inside', v=inside)
        element(cylindrical, 'limit1', v='false')
        element(cylindrical, 'limit2', v='false')
        element(cylindrical, 'maxdisth', v=2.5)


def create_case(path, case, shift, density_diffusion=3):
    green = case == 'green'
    periodic = case == 'periodic'
    if periodic:
        length, cells, until, dt, interval = 2*pi, 256, 2., .001, .02
        sound = .3*(4*length/cells)/(2.171239*dt)
    else:
        length = 1.
        cells, until, dt, interval, sound = (64, 5., .0004, .05, 20.) if green else (50, 25., .00096, .10, 10.)
    dp, band = length/cells, 4
    root = ET.Element('case')
    casedef = ET.SubElement(root, 'casedef')
    constants = ET.SubElement(casedef, 'constantsdef')
    element(constants, 'gravity', x=0, y=0, z=0)
    for key, value in dict(rhop0=1, rhopgradient=1, gamma=7, hdp=2, coefsound=10, cflnumber=.2).items():
        element(constants, key, value=value)
    for key, value in dict(hswl=1, speedsystem=1, speedsound=sound).items():
        element(constants, key, value=value, auto='false')
    element(casedef, 'mkconfig', boundcount=240, fluidcount=9)
    geo = ET.SubElement(casedef, 'geometry')
    definition = element(geo, 'definition', dp=dp)
    point(definition, 'pointref', dp/2, dp/2)
    point(definition, 'pointmin', -1., -1.)
    point(definition, 'pointmax', length+dp, length+dp)
    main = ET.SubElement(ET.SubElement(geo, 'commands'), 'mainlist')
    element(main, 'setdrawmode', mode='full')
    if periodic:
        cartesian_points(main, {99: [(i, j) for i in range(cells) for j in range(cells)]}, dp)
    elif green:
        square(casedef, cells, band, dp)
    else:
        annulus(casedef, cells, band, dp, until)

    parameters = ET.SubElement(ET.SubElement(root, 'execution'), 'parameters')
    viscosity = .01 if periodic else 0. if green else .0185
    for key, value in dict(Boundary=1 if periodic else 2, SlipMode=3 if green else 2, NoPenetration=1,
                           StepAlgorithm=2, Kernel=2, ViscoTreatment=1 if green else 3, Visco=viscosity,
                           DensityDT=density_diffusion, DensityDTvalue=.1, Shifting=shift, ShiftTFS=0,
                           TimeMax=until, TimeOut=interval, DtIni=dt, DtFixed=dt,
                           RhopOutMin=.7, RhopOutMax=1.3).items():
        element(parameters, 'parameter', key=key, value=value)
    if periodic:
        element(parameters, 'parameter', key='XZPeriodic', value=0)
    ET.indent(root)
    ET.ElementTree(root).write(path, encoding='UTF-8', xml_declaration=True)
    return dict(case=case, spacing_m=dp, duration_s=until, output_interval_s=interval, length_m=length,
                dt_s=dt, sound_speed_m_s=sound, shifting=shift, density_diffusion_mode=density_diffusion,
                kinematic_viscosity_m2_s=viscosity)


def run(args):
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    case = output/'CaseRotating'
    definition = case.with_name(case.name+'_Def')
    spec = create_case(definition.with_suffix('.xml'), args.case, args.shifting, args.density_diffusion)
    (output/'spec.json').write_text(json.dumps(spec, indent=2)+'\n')
    gencase = args.gencase.resolve()
    env = dict(os.environ, LD_LIBRARY_PATH=f'{gencase.parent}:{os.environ.get("LD_LIBRARY_PATH", "")}')
    with (output/'gencase.log').open('w') as log:
        subprocess.run([str(gencase), str(definition), str(case), '-save:all'],
                       env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    if args.case in ('green', 'periodic'):
        particles = case.with_suffix('.bi4')
        original = case.with_name(case.name+'-unseeded.bi4')
        particles.rename(original)
        subprocess.run([str(args.initializer.resolve()), str(original), str(particles), args.case], check=True)
    with (output/'solver.log').open('w') as log:
        subprocess.run([str(args.solver.resolve()), str(case), str(output/'run'), '-cpu',
                        f'-ompthreads:{args.threads}', '-sv:binx,info,csv', '-svres:1'], env=env,
                       stdout=log, stderr=subprocess.STDOUT, check=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', choices=('green', 'couette', 'periodic'))
    parser.add_argument('output', type=Path)
    parser.add_argument('--solver', required=True, type=Path)
    parser.add_argument('--gencase', type=Path, default=Path('../DualSPHysics/bin/linux/GenCase_linux64'))
    parser.add_argument('--initializer', type=Path)
    parser.add_argument('--threads', type=int, default=5)
    parser.add_argument('--shifting', type=int, choices=(0, 3), default=3)
    parser.add_argument('--density-diffusion', type=int, choices=(1, 3), default=3)
    args = parser.parse_args()
    if args.case in ('green', 'periodic') and args.initializer is None:
        parser.error('the Taylor–Green cases require the particle initializer')
    run(args)
