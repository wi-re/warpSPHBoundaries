"""Build and run the archived circular and square obstacle wake controls."""

import argparse
from math import hypot
from pathlib import Path
import subprocess
from xml.etree import ElementTree as ET

from warpSPHCases.dualsphysics import element, point


CASES = {
    'circle-re20': (16., 12., 6., .05, 10., 20., 12),
    'circle-re40': (30., 15., 10., .025, 10., 150., 10),
    'circle-re100': (22., 11., 7.5, .01, 10., 120., 14),
    'square-re100': (34., 20., 11., .01, 10., 160., 24),
}


def line(main, x0, x1, z):
    segment = element(main, 'drawline')
    point(segment, 'point', x0, z)
    point(segment, 'point', x1, z)


def create_case(path, shape, cells, duration=None):
    width, height, centre, viscosity, sound, end, default_cells = CASES[shape]
    cells = cells or default_cells
    circle = shape.startswith('circle')
    dp = 1 / cells
    z_edge = (height - dp) / 2
    template = Path(__file__).with_name('CylinderRe100_Def.xml')
    root = ET.parse(template).getroot()
    case = root.find('casedef')
    case.find('constantsdef/speedsound').set('value', str(sound))
    constants = case.find('constantsdef')
    constants.find('coefsound').set('value', str(sound))
    constants.find('hdp').set('value', '2')
    lattice = case.find('geometry/definition')
    lattice.set('dp', str(dp))
    for child in list(lattice):
        lattice.remove(child)
    point(lattice, 'pointref', dp / 2, dp / 2)
    point(lattice, 'pointmin', -1., -height / 2 - dp)
    point(lattice, 'pointmax', width + 1., height / 2 + dp)

    main = case.find('geometry/commands/mainlist')
    main.clear()
    element(main, 'setdrawmode', mode='full')
    element(main, 'setmkfluid', mk=0)
    for j in range(round(height * cells)):
        z = -height / 2 + (j + .5) * dp
        if circle and abs(z) < .5 + dp / 2:
            left = [i for i in range(round(width * cells))
                    if (i + .5) * dp < centre and hypot((i + .5) * dp - centre, z) >= .5 + dp / 2]
            line(main, dp / 2, (left[-1] + .5) * dp, z)
            line(main, 2 * centre - (left[-1] + .5) * dp, width - dp / 2, z)
        else:
            line(main, dp / 2, width - dp / 2, z)
    element(main, 'setmkbound', mk=0)
    for j in range(cells):
        z = -.5 + (j + .5) * dp
        xs = [centre - .5 + (i + .5) * dp for i in range(cells)]
        if circle:
            xs = [x for x in xs if hypot(x - centre, z) < .5]
        line(main, xs[0], xs[-1], z)

    normals = case.find('normals')
    if circle:
        for node in normals.findall('norcylinder/*'):
            if node.tag.startswith('center'):
                node.set('x', str(centre))
    else:
        normals.clear()
        # Each cell uses the outward normal of its closest flat face.
        for j in range(cells):
            for i in range(cells):
                ix = min(i, cells - i - 1)
                iz = min(j, cells - j - 1)
                x = centre - .5 + (i + .5) * dp
                z = -.5 + (j + .5) * dp
                left, bottom = i < cells / 2, j < cells / 2
                dx = (-1 if left else 1) if ix <= iz else 0
                dz = (-1 if bottom else 1) if iz < ix else 0
                normal = element(normals, 'norplane', mkbound=0)
                region = element(normal, 'onlypos')
                point(region, 'posmin', x - dp / 4, z - dp / 4)
                point(region, 'posmax', x + dp / 4, z + dp / 4)
                point(normal, 'point', centre + dx / 2, dz / 2)
                point(normal, 'normal', dx, dz)
                element(normal, 'maxdisth', v=8)
                element(normal, 'clear', v='false')

    for inlet, x in zip(root.findall('execution/special/inout/inoutzone'), (0., width)):
        endpoints = inlet.find('zone2d/line')
        endpoints.find('point').attrib.update(x=str(x), z=str(-z_edge))
        endpoints.find('point2').attrib.update(x=str(x), z=str(z_edge))
    gauges = root.find('execution/special/gauges')
    gauges.find("velocity[@name='Wake']/point").attrib.update(x=str(centre+3))
    gauges.find("velocity[@name='Approach']/point").attrib.update(x=str(centre-4))
    parameters = root.find('execution/parameters')
    for key, value in dict(Visco=viscosity, TimeMax=duration or end,
                           TimeOut=.25 if shape == 'circle-re20' else .5).items():
        parameters.find(f"parameter[@key='{key}']").set('value', str(value))
    parameters.find('simulationdomain/posmin').set('x', str(-8 * dp))
    parameters.find('simulationdomain/posmax').set('x', str(width + 8 * dp))
    ET.indent(root)
    ET.ElementTree(root).write(path, encoding='UTF-8', xml_declaration=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', choices=CASES)
    parser.add_argument('output', type=Path)
    parser.add_argument('--solver', required=True, type=Path)
    parser.add_argument('--bindir', type=Path, default=Path('../DualSPHysics/bin/linux'))
    parser.add_argument('--cells', type=int)
    parser.add_argument('--duration', type=float)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--backend', choices=['cpu', 'gpu'], default='cpu')
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    create_case(root/'Obstacle_Def.xml', args.case, args.cells, args.duration)
    commands = {'gen': [args.bindir.resolve()/'GenCase_linux64', 'Obstacle_Def', 'Obstacle', '-save:all'],
                'solver': [args.solver.resolve(), 'Obstacle', 'run', '-' + args.backend, f'-ompthreads:{args.threads}',
                           '-sv:binx,info', '-svres:1']}
    for name, command in commands.items():
        with (root/f'{name}.log').open('w') as log:
            subprocess.run(command, cwd=root, stdout=log, stderr=subprocess.STDOUT, check=True)


if __name__ == '__main__':
    main()
