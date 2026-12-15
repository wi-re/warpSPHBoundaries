"""Generate and run the dry triangular hump or submerged Cantero flume in DualSPHysics."""

import argparse
import json
import os
import subprocess
import xml.etree.ElementTree as ET
from math import ceil, sqrt
from pathlib import Path

import numpy as np


def geometry(case, reference):
    if case == 'triangular':
        return dict(length=8.90, height=.34, gate=4.65, stage=.25, outlet=True,
                    bed=[(0, 0), (6.15, 0), (6.65, .075), (7.15, 0), (8.90, 0)],
                    gauges=[4.50, 4.80, 5.40, 6.15, 6.40, 6.65], depth=.25)
    measured = json.loads(reference.read_text())
    return dict(length=15., height=1., gate=9.275, stage=measured['surface_m'], outlet=False,
                bed=measured['bed'], gauges=[], depth=measured['surface_m'])


def create_case(path, spec, dp, until, interval):
    length, height, gate, stage, depth = [spec[k] for k in ('length', 'height', 'gate', 'stage', 'depth')]
    gravity = 9.81
    x_bed, z_bed = np.asarray(spec['bed']).T
    cells = round(length/dp)
    if abs(cells*dp - length) > 1.e-10:
        raise ValueError('Choose a spacing that divides the flume length.')

    root = ET.Element('case')
    casedef = ET.SubElement(root, 'casedef')
    constants = ET.SubElement(casedef, 'constantsdef')

    def element(parent, name, **values):
        return ET.SubElement(parent, name, {k: str(v) for k, v in values.items()})

    def point(parent, name, x, z):
        return element(parent, name, x=f'{x:.12g}', y=0, z=f'{z:.12g}')

    element(constants, 'gravity', x=0, y=0, z=-gravity)
    for key, value in dict(rhop0=1000, rhopgradient=2, gamma=7, hdp=sqrt(2), coefsound=10, cflnumber=.2).items():
        element(constants, key, value=value)
    for key, value in dict(hswl=depth, speedsystem=sqrt(gravity*depth),
                           speedsound=10*sqrt(gravity*depth)).items():
        element(constants, key, value=value, auto='false')
    element(casedef, 'mkconfig', boundcount=max(240, len(spec['bed']) + 1) if spec.get('mdbc') else 240,
            fluidcount=9)
    geo = ET.SubElement(casedef, 'geometry')
    definition = element(geo, 'definition', dp=dp)
    point(definition, 'pointref', dp/2, dp/2)
    point(definition, 'pointmin', -8*dp, z_bed.min() - 10*dp)
    point(definition, 'pointmax', length+8*dp, height+8*dp)
    main = ET.SubElement(ET.SubElement(geo, 'commands'), 'mainlist')
    element(main, 'setdrawmode', mode='full')
    # All centres share a half-cell lattice. Include the material beneath the
    # crest as well as the support below the local floor and past each end wall.
    walls = []
    for i in range(-4, cells if spec['outlet'] else cells+4):
        x = (i+.5)*dp
        bed = np.interp(x, x_bed, z_bed)
        first = ceil((min(bed, 0.) - 4*dp)/dp-.5)
        top = height if i < 0 or i >= cells else bed
        stop = ceil(top/dp-.5-1.e-9)
        for j in range(first, stop):
            walls.append((x, (j+.5)*dp))
    if spec.get('mdbc'):
        # GenCase builds exactly the same wall sites. Assign each one to the
        # nearest finite surface segment and let its norplane operation derive
        # the normal and mirror distance from that segment's supporting plane.
        hull = [(0., height), *spec['bed']]
        if not spec['outlet']:
            hull.append((length, height))
        vertices = np.asarray(hull)
        directions = np.diff(vertices, axis=0)
        lengths = np.linalg.norm(directions, axis=1)
        tangent = directions / lengths[:, None]
        start_to_wall = np.array(walls)[:, None, :] - vertices[:-1]
        along = np.clip((start_to_wall * tangent).sum(axis=-1), 0., lengths)
        closest = np.argmin(((start_to_wall - along[..., None] * tangent)**2).sum(axis=-1), axis=1)
        normals = ET.SubElement(casedef, 'normals')
        for mark, ((x, z), (tx, tz)) in enumerate(zip(vertices[:-1], tangent, strict=True)):
            element(main, 'setmkbound', mk=mark)
            group = ET.SubElement(main, 'drawpoints')
            for row in np.flatnonzero(closest == mark):
                point(group, 'point', *walls[row])
            plane = element(normals, 'norplane', mkbound=mark)
            point(plane, 'point', x, z)
            point(plane, 'normal', -tz, tx)
            element(plane, 'maxdisth', v=4.)
    else:
        element(main, 'setmkbound', mk=0)
        solid = ET.SubElement(main, 'drawpoints')
        for x, z in walls:
            point(solid, 'point', x, z)
    element(main, 'setmkfluid', mk=0)
    fluid = ET.SubElement(main, 'drawpoints')
    for i in range(ceil(gate/dp-.5-1.e-9)):
        x = (i+.5)*dp
        bed = np.interp(x, x_bed, z_bed)
        for j in range(ceil(bed/dp-.5-1.e-9), ceil(stage/dp-.5-1.e-9)):
            point(fluid, 'point', x, (j+.5)*dp)

    execution = ET.SubElement(root, 'execution')
    parameters = ET.SubElement(execution, 'parameters')
    for key, value in dict(Boundary=2 if spec.get('mdbc') else 1, StepAlgorithm=2, Kernel=2, ViscoTreatment=1, Visco=.01,
                           DensityDT=1, DensityDTvalue=.1, Shifting=0, TimeMax=until, TimeOut=interval).items():
        element(parameters, 'parameter', key=key, value=value)
    if spec.get('mdbc'):
        element(parameters, 'parameter', key='SlipMode', value=2)
        element(parameters, 'parameter', key='NoPenetration', value=0)
    domain = ET.SubElement(parameters, 'simulationdomain')
    if spec['outlet']:
        point(domain, 'posmin', -10*dp, -2.)
        point(domain, 'posmax', length+6., 1.)
    else:
        point(domain, 'posmin', -10*dp, float(z_bed.min())-10*dp)
        point(domain, 'posmax', length+10*dp, 2.)
    ET.indent(root)
    ET.ElementTree(root).write(path, encoding='UTF-8', xml_declaration=True)


def run(args):
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    spec = geometry(args.case, args.reference)
    spec.update(case=args.case, spacing_m=args.dp, duration_s=args.until, output_interval_s=args.interval,
                backend='GPU' if args.gpu else 'CPU', mdbc=args.mdbc)
    (out/'spec.json').write_text(json.dumps(spec, indent=2)+'\n')
    case = out/'CaseWeir'
    definition = case.with_name('CaseWeir_Def')
    create_case(definition.with_suffix('.xml'), spec, args.dp, args.until, args.interval)
    env = dict(os.environ, LD_LIBRARY_PATH=f'{args.gencase.resolve().parent}:{os.environ.get("LD_LIBRARY_PATH", "")}')
    with (out/'gencase.log').open('w') as log:
        subprocess.run([str(args.gencase.resolve()), str(definition), str(case), '-save:all'], env=env,
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    with (out/'solver.log').open('w') as log:
        subprocess.run([str(args.solver.resolve()), str(case), str(out/'run'), '-gpu' if args.gpu else '-cpu',
                        f'-ompthreads:{args.threads}', '-sv:binx,info,csv', '-svres:1'],
                       env=env, stdout=log, stderr=subprocess.STDOUT, check=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', choices=('triangular', 'cantero'))
    parser.add_argument('output', type=Path)
    parser.add_argument('--solver', type=Path, required=True)
    parser.add_argument('--gencase', type=Path, default=Path('../DualSPHysics/bin/linux/GenCase_linux64'))
    parser.add_argument('--reference', type=Path, default=Path('results/dual-case-survey/weir/cantero-reference.json'))
    parser.add_argument('--dp', type=float, required=True)
    parser.add_argument('--until', type=float, default=10.5)
    parser.add_argument('--interval', type=float, default=.02)
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--mdbc', action='store_true', help='Use no-slip mDBC with normals from the flume geometry')
    run(parser.parse_args())
