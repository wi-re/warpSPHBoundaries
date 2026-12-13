"""Generate the physically rolled SPHERIC Test 10 lateral-water tank for GenCase."""

import argparse
from math import cos, radians, sin
from pathlib import Path
import xml.etree.ElementTree as ET


def element(parent, tag, **attributes):
    return ET.SubElement(parent, tag, {key: str(value) for key, value in attributes.items()})


def point(parent, name, x, z, y=0):
    return element(parent, name, x=f'{x:.8g}', y=f'{y:.8g}', z=f'{z:.8g}')


def box(commands, x0, x1, z0, z1):
    draw = element(commands, 'drawbox')
    element(draw, 'boxfill').text = 'solid'
    point(draw, 'point', x0, z0, y=-.1)
    point(draw, 'size', x1-x0, z1-z0, y=.2)


def generate(output, motion_file, dp, time_out, *, effective_gravity=False, record_timesteps=False,
             fixed_dt=None):
    width, height, fill = .9, .508, .093
    left, right = -width/2, width/2
    layers = 4
    half = dp/2
    outer_left, outer_right = left - (layers-.5)*dp, right + (layers-.5)*dp
    bottom, top = -(layers-.5)*dp, height + (layers-.5)*dp
    fluid_rows = int(fill/dp)
    out = output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    drive = []
    with motion_file.open() as measured, (out/'TC10_Roll.dat').open('w') as roll:
        next(measured)
        for line in measured:
            if line.strip():
                time, _, angle, *_ = line.split()
                roll.write(f'{time} {angle}\n')
                if effective_gravity:
                    theta = radians(float(angle))
                    drive.append((time, -9.81*sin(theta), 9.81*(1-cos(theta))))

    case = ET.Element('case')
    setup = element(case, 'casedef')
    constants = element(setup, 'constantsdef')
    point(constants, 'gravity', 0, -9.81)
    for key, value in {'rhop0': 1000, 'rhopgradient': 2, 'gamma': 7,
                       'hdp': 2, 'cflnumber': .2, 'coefsound': 10}.items():
        element(constants, key, value=value)
    element(constants, 'hswl', value=fill, auto='false')
    element(constants, 'speedsound', value=20, auto='false')
    element(constants, 'speedsystem', value=2, auto='false')
    element(setup, 'mkconfig', boundcount=240, fluidcount=9)
    geometry = element(setup, 'geometry')
    definition = element(geometry, 'definition', dp=dp)
    point(definition, 'pointref', left+half, half)
    point(definition, 'pointmin', -.67, -.32)
    point(definition, 'pointmax', .67, .75)
    commands = element(element(geometry, 'commands'), 'mainlist')
    element(commands, 'setdrawmode', mode='full')
    element(commands, 'setmkbound', mk=0)
    box(commands, left+half, right-half, bottom, -half)
    box(commands, left+half, right-half, height+half, top)
    box(commands, outer_left, left-half, bottom, top)
    box(commands, right+half, outer_right, bottom, top)
    element(commands, 'setmkfluid', mk=0)
    box(commands, left+half, right-half, half, (fluid_rows-.5)*dp)

    if not effective_gravity:
        motion = element(element(setup, 'motion'), 'objreal', ref=0)
        element(motion, 'begin', mov=1, start=0)
        rotate = element(motion, 'mvrotfile', id=1, duration=8.35, anglesunits='degrees')
        element(rotate, 'file', name='TC10_Roll.dat')
        # GenCase's tracked gauge then follows the lab's positive roll.
        point(rotate, 'axisp1', 0, 0, y=-1)
        point(rotate, 'axisp2', 0, 0, y=1)

    normals = element(setup, 'normals')
    for x, z, nx, nz, minimum, maximum in [
            (0, 0, 0, 1, (left, bottom-dp), (right, 0)),
            (0, height, 0, -1, (left, height), (right, top+dp)),
            (left, 0, 1, 0, (outer_left-dp, 0), (left, height)),
            (right, 0, -1, 0, (right, 0), (outer_right+dp, height))]:
        plane = element(normals, 'norplane', mkbound=0)
        domain = element(plane, 'onlypos')
        point(domain, 'posmin', *minimum, y=-.1)
        point(domain, 'posmax', *maximum, y=.1)
        point(plane, 'point', x, z)
        point(plane, 'normal', nx, nz)
        element(plane, 'maxdisth', v=2)
        element(plane, 'clear', v='false')
    # Reflect the four exterior corner blocks through the physical corner.
    for xwall, nx in ((left, 1), (right, -1)):
        for zwall, nz in ((0, 1), (height, -1)):
            for ix in range(layers):
                for iz in range(layers):
                    x, z = xwall - nx*(ix+.5)*dp, zwall - nz*(iz+.5)*dp
                    row = element(normals, 'norset', mkbound=0)
                    domain = element(row, 'onlypos')
                    point(domain, 'posmin', x-half, z-half, y=-.1)
                    point(domain, 'posmax', x+half, z+half, y=.1)
                    point(row, 'normal', 2*(xwall-x), 2*(zwall-z))

    execution = element(case, 'execution')
    if effective_gravity or record_timesteps:
        special = element(execution, 'special')
    if effective_gravity:
        acceleration = element(element(special, 'accinputs'), 'accinput', mkfluid=0)
        point(acceleration, 'acccentre', 0, 0)
        element(acceleration, 'globalgravity', value=1)
        element(acceleration, 'acctimesfile', value='TC10_Acceleration.csv')
        with (out/'TC10_Acceleration.csv').open('w') as stream:
            for t, x, z in drive:
                stream.write(f'{t};{x:.17g};0;{z:.17g};0;0;0\n')
    if record_timesteps:
        element(element(special, 'savedt'), 'alldt', value=1)
    parameters = element(execution, 'parameters')
    for key, value in {'Boundary': 2, 'SlipMode': 1, 'StepAlgorithm': 2, 'Kernel': 2,
                       'ViscoTreatment': 1, 'Visco': .01, 'DensityDT': 1, 'DensityDTvalue': .1,
                       'Shifting': 0, 'TimeMax': 7.5, 'TimeOut': time_out,
                       'RhopOutMin': 700, 'RhopOutMax': 1300}.items():
        element(parameters, 'parameter', key=key, value=value)
    if fixed_dt is not None:
        element(parameters, 'parameter', key='DtIni', value=fixed_dt)
        element(parameters, 'parameter', key='DtFixed', value=fixed_dt)
    limits = element(parameters, 'simulationdomain')
    point(limits, 'posmin', -.70, -.35, y=0)
    point(limits, 'posmax', .70, .78, y=0)
    ET.indent(case)
    ET.ElementTree(case).write(out/'TC10_Def.xml', encoding='utf-8', xml_declaration=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('motion', type=Path, help='SPHERIC lateral-water time in column 1, smooth roll in column 3')
    parser.add_argument('--dp', type=float, choices=(.002, .004), default=.002)
    parser.add_argument('--output-step', type=float, default=.002)
    parser.add_argument('--effective-gravity', action='store_true')
    parser.add_argument('--record-timesteps', action='store_true')
    parser.add_argument('--fixed-dt', type=float, help='Fixed accepted timestep in seconds, including the first step')
    args = parser.parse_args()
    if args.fixed_dt is not None and args.fixed_dt <= 0.:
        parser.error('--fixed-dt must be positive')
    generate(args.output, args.motion, args.dp, args.output_step,
             effective_gravity=args.effective_gravity, record_timesteps=args.record_timesteps,
             fixed_dt=args.fixed_dt)
