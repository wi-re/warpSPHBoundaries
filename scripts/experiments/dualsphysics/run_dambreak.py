"""Run unmodified DualSPHysics CPU for the three prior 2D dam-break benchmarks."""

import argparse
from math import ceil, floor, sqrt
from pathlib import Path
import subprocess
from xml.etree import ElementTree as ET

TANK_LENGTH = 1.61
TANK_HEIGHT = 0.60
RESERVOIR_LENGTH = 0.60
FILL_HEIGHT = 0.30
GAUGE_HEIGHTS = (0.003, 0.015, 0.030, 0.080)
MARRONE_GAUGES = (.160, .584, 1.)
MARRONE_RADIUS = .045
MARRONE_OFFSETS = tuple(i*.01 for i in range(-4, 5))
SOUND_SPEED = 24.26107994298687
GEOMETRIES = {
    'lobovsky': (TANK_LENGTH, TANK_HEIGHT, RESERVOIR_LENGTH, FILL_HEIGHT),
    'martin-moyce': (4., 2., 2/3, 4/3),
    'cruchaga': (.420, .444, .114, .228),
    'marrone': (5.366*.6, 1.8, 1.2, .6),
}
END_TIMES = {'lobovsky': .70, 'martin-moyce': 4., 'cruchaga': 1.20, 'marrone': 1.90}


def marrone_diaphragm_weights():
    """Projected areas of the measured strips across the circular transducer."""
    import numpy as np
    edges = np.clip(np.r_[np.array(MARRONE_OFFSETS)-.005, MARRONE_RADIUS], -MARRONE_RADIUS, MARRONE_RADIUS)
    weights = np.diff(edges*np.sqrt(np.maximum(0, MARRONE_RADIUS**2-edges**2))
                      + MARRONE_RADIUS**2*np.arcsin(edges/MARRONE_RADIUS))
    return weights/weights.sum()


def write_case(path, spacing, case_name):
    def tag(parent, name, **attributes):
        return ET.SubElement(parent, name, {k: f'{v:.10g}' if isinstance(v, float) else str(v)
                                            for k, v in attributes.items()})

    length, height, reservoir, fill = GEOMETRIES[case_name]
    sound_speed = SOUND_SPEED if case_name == 'lobovsky' else 10*sqrt(2*9.81*height)
    if case_name == 'marrone':
        sound_speed = 40*sqrt(9.81*fill)
    case = ET.Element('case')
    definition = tag(case, 'casedef')
    constants = tag(definition, 'constantsdef')
    tag(constants, 'gravity', x=0, y=0, z=-9.81)
    tag(constants, 'rhop0', value=1000)
    tag(constants, 'rhopgradient', value=2)
    tag(constants, 'hswl', value=fill, auto='false')
    tag(constants, 'gamma', value=7)
    tag(constants, 'speedsystem', value=sound_speed/10, auto='false')
    tag(constants, 'coefsound', value=10)
    tag(constants, 'speedsound', value=sound_speed, auto='false')
    # Vargas et al. Table 4 gives coefh=1 for the square-sill SPH comparison.
    tag(constants, 'coefh' if case_name == 'cruchaga' else 'hdp',
        value=1 if case_name == 'cruchaga' else 2)
    tag(constants, 'cflnumber', value=0.2)
    tag(definition, 'mkconfig', boundcount=240, fluidcount=9)
    geometry = tag(definition, 'geometry')
    domain = tag(geometry, 'definition', dp=spacing)
    half = spacing/2
    tag(domain, 'pointref', x=half, y=0, z=half)
    tag(domain, 'pointmin', x=-0.1, y=0, z=-0.1)
    tag(domain, 'pointmax', x=length+0.1, y=0, z=height+0.1)
    drawing = tag(tag(geometry, 'commands'), 'mainlist')
    tag(drawing, 'setdrawmode', mode='full')
    normals = tag(definition, 'normals')

    def box(xmin, xmax, zmin, zmax):
        block = tag(drawing, 'drawbox')
        tag(block, 'boxfill').text = 'solid'
        tag(block, 'point', x=xmin, y=-0.1, z=zmin)
        tag(block, 'size', x=xmax-xmin, y=0.2, z=zmax-zmin)

    tag(drawing, 'setmkfluid', mk=0)
    box(half, floor(reservoir/spacing + 0.5)*spacing-half,
        half, floor(fill/spacing + 0.5)*spacing-half)
    # Five rows per wall. Each body has its own flat mDBC plane.
    # Floor and lid span the corner blocks. Left and right bodies fill the
    # rows between them, so no particle is placed by more than one box.
    outer = 4.5*spacing
    walls = [(-outer, length+outer, -outer, -half, 0, 0, 0, 1),
             (-outer, -half, half, height-half, 0, 0, 1, 0),
             (length+half, length+outer, half, height-half, length, 0, -1, 0)]
    if case_name in ('lobovsky', 'martin-moyce'):
        lid = (-outer, length+outer, height+half, height+outer, 0, height, 0, -1)
        if case_name == 'lobovsky':
            walls.insert(1, lid)
        else:
            walls.append(lid)
    elif case_name == 'cruchaga':
        left, right, top = 2.25*reservoir, 2.75*reservoir, reservoir/2
        first = ceil(left/spacing - 0.5)*spacing + half
        last = floor(right/spacing - 0.5)*spacing + half
        highest = floor(top/spacing - 0.5)*spacing + half
        # The 2018 DualSPHysics study predates mDBC. Use a solid DBC sill.
        walls.append((first, last, half, highest, 0, top, 0, 1))
    for mark, (xmin, xmax, zmin, zmax, px, pz, nx, nz) in enumerate(walls):
        tag(drawing, 'setmkbound', mk=mark)
        box(xmin, xmax, zmin, zmax)
        if case_name != 'cruchaga':
            plane = tag(normals, 'norplane', mkbound=mark)
            tag(plane, 'point', x=px, y=0, z=pz)
            tag(plane, 'normal', x=nx, y=0, z=nz)
            tag(plane, 'maxdisth', v=2.5)
    execution = tag(case, 'execution')
    if case_name == 'lobovsky':
        outputs = tag(tag(execution, 'special'), 'timeout')
        for start, interval in ((0, .005), (.38, .00025), (.65, .001)):
            tag(outputs, 'tout', time=start, timeout=interval)
    parameters = tag(execution, 'parameters')
    for key, value in dict(Boundary=1 if case_name == 'cruchaga' else 2,
                           SlipMode=3 if case_name in ('martin-moyce', 'marrone') else 2,
                           NoPenetration=0, StepAlgorithm=2,
                           Kernel=2, ViscoTreatment=1, Visco=0.01, DensityDT=1,
                           DensityDTvalue=0.1, Shifting=0, RhopOutMin=700, RhopOutMax=1300,
                           TimeMax=END_TIMES[case_name], TimeOut=.001 if case_name == 'marrone' else .005,
                           SavePosDouble=1).items():
        tag(parameters, 'parameter', key=key, value=value)
    if case_name == 'cruchaga':
        # The experimental tank is open. Above-wall splash must stay in the
        # SPH search domain until it actually leaves the observation region.
        simulation_domain = tag(parameters, 'simulationdomain')
        tag(simulation_domain, 'posmax', x='default', y='default', z=1.2)
    ET.indent(case, space='  ')
    ET.ElementTree(case).write(path, encoding='utf-8', xml_declaration=True)


def run(options):
    root = options.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    write_case(root/'DamBreak_Def.xml', options.spacing, options.case)
    bindir = options.bindir.resolve()

    def command(name, executable, *args):
        with (root/f'{name}.log').open('w') as log:
            subprocess.run([executable, *args], cwd=root, stdout=log, stderr=subprocess.STDOUT, check=True)

    command('gencase', bindir/'GenCase_linux64', 'DamBreak_Def', 'DamBreak', '-save:all')
    command('solver', options.solver.resolve(), 'DamBreak', 'run', '-cpu',
            f'-ompthreads:{options.threads}', '-sv:binx,info', '-svres:1')
    if options.case == 'marrone':
        x = GEOMETRIES['marrone'][0]
        heights = [0., *(z+dz for z in MARRONE_GAUGES for dz in MARRONE_OFFSETS)]
        # MeasureTool accepts long probe lists from disk without a command-line size limit.
        (root/'gauge-locations.txt').write_text('POINTS\n' + '\n'.join(
            f'{x:.8f} 0 {height:.8f}' for height in heights) + '\n')
        command('pressure-marrone', bindir/'MeasureTool_linux64', '-dirdata', 'run/data',
                '-points', 'gauge-locations.txt', '-onlytype:-all,+fluid', '-vars:-all,+press,+kcorr',
                '-kcusedummy:0', '-kclimit:0.01', f'-threads:{options.threads}', '-savecsv', 'pressure-marrone')
        return
    if options.case != 'lobovsky':
        return
    # MeasureTool computes the usual normalized SPH interpolant. Retain its
    # kernel sum and sample one spacing inside the tank as a probe control.
    for name, x in [('wall', TANK_LENGTH), ('inside', TANK_LENGTH-options.spacing)]:
        points = ','.join(f'pt={x:g}:0:{height:g}' for height in GAUGE_HEIGHTS)
        command(f'pressure-{name}', bindir/'MeasureTool_linux64', '-dirdata', 'run/data',
                f'-pointsdef:{points}', '-onlytype:-all,+fluid', '-vars:-all,+press,+kcorr',
                '-kcusedummy:0', '-kclimit:0.01', f'-threads:{options.threads}',
                '-savecsv', f'pressure-{name}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('solver', type=Path, help='Uninstrumented DualSPHysics CPU binary')
    parser.add_argument('--bindir', type=Path, default=Path('../DualSPHysics/bin/linux'))
    parser.add_argument('--case', choices=GEOMETRIES, default='lobovsky')
    parser.add_argument('--spacing', type=float)
    parser.add_argument('--threads', type=int, default=4)
    options = parser.parse_args()
    if options.spacing is None:
        options.spacing = {'lobovsky': .005, 'martin-moyce': .015625, 'cruchaga': .002, 'marrone': .015}[options.case]
    run(options)
