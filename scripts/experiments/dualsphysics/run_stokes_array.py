"""Run a square-periodic Stokes array in stock DualSPHysics."""

import argparse
from math import hypot
from pathlib import Path
import subprocess
from xml.etree import ElementTree as ET

from warpSPHCases.dualsphysics import cartesian_points, element, point

LENGTH = 1.
RADIUS = .2
FORCE = .03
VISCOSITY = .0185


def create_case(path, cells):
    root = ET.Element('case')
    case = element(root, 'casedef')
    constants = element(case, 'constantsdef')
    element(constants, 'gravity', x=FORCE, y=0, z=0)
    for key, value in dict(rhop0=1, rhopgradient=1, gamma=7, hdp=2, coefsound=10, cflnumber=.2).items():
        element(constants, key, value=value)
    for key, value in dict(hswl=1, speedsystem=1, speedsound=10).items():
        element(constants, key, value=value, auto='false')
    element(case, 'mkconfig', boundcount=240, fluidcount=9)
    geometry = element(case, 'geometry')
    dp = LENGTH/cells
    lattice = element(geometry, 'definition', dp=dp)
    point(lattice, 'pointref', dp/2, dp/2)
    point(lattice, 'pointmin', -dp, -dp)
    point(lattice, 'pointmax', LENGTH+dp, LENGTH+dp)
    main = element(element(geometry, 'commands'), 'mainlist')
    element(main, 'setdrawmode', mode='full')
    points = {0: [], 99: []}
    for i in range(cells):
        for j in range(cells):
            r = hypot((i+.5)*dp-.5, (j+.5)*dp-.5)
            if r < RADIUS:
                points[0].append((i, j))
            elif r >= RADIUS+dp/2:
                points[99].append((i, j))
    cartesian_points(main, points, dp)
    normals = element(case, 'normals')
    cylinder = element(normals, 'norcylinder', mkbound=0)
    element(cylinder, 'center1', x=.5, y=-1, z=.5)
    element(cylinder, 'center2', x=.5, y=1, z=.5)
    for key, value in dict(radius=RADIUS, inside='true', limit1='false', limit2='false', maxdisth=5).items():
        element(cylinder, key, v=value)
    execution = element(root, 'execution')
    gauges = element(element(execution, 'special'), 'gauges')
    defaults = element(gauges, 'default')
    for key, value in dict(computedt=.05, output='true', outputdt=.05).items():
        element(defaults, key, value=value)
    element(ET.SubElement(gauges, 'force', {'name': 'DiscPressure'}), 'target', mkbound=0)
    parameters = element(execution, 'parameters')
    for key, value in dict(Boundary=2, SlipMode=2, NoPenetration=0, StepAlgorithm=2, Kernel=2,
                           ViscoTreatment=3, Visco=VISCOSITY, DensityDT=1, DensityDTvalue=.1,
                           Shifting=0, TimeMax=40, TimeOut=.2, DtIni=.0005, DtFixed=.0005,
                           XZPeriodic=0, RhopOutMin=.7, RhopOutMax=1.3).items():
        element(parameters, 'parameter', key=key, value=value)
    ET.indent(root)
    ET.ElementTree(root).write(path, encoding='UTF-8', xml_declaration=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--solver', required=True, type=Path)
    parser.add_argument('--bindir', type=Path, default=Path('../DualSPHysics/bin/linux'))
    parser.add_argument('--threads', type=int, default=3)
    parser.add_argument('--cells', type=int, default=48)
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    create_case(root/'Stokes_Def.xml', args.cells)
    commands = {'gen': [args.bindir.resolve()/'GenCase_linux64', 'Stokes_Def', 'Stokes', '-save:all'],
                'solver': [args.solver.resolve(), 'Stokes', 'run', '-cpu', f'-ompthreads:{args.threads}',
                           '-sv:binx,info,csv', '-svres:1']}
    for name, command in commands.items():
        with (root/f'{name}.log').open('w') as log:
            subprocess.run(command, cwd=root, stdout=log, stderr=subprocess.STDOUT, check=True)


if __name__ == '__main__':
    main()
