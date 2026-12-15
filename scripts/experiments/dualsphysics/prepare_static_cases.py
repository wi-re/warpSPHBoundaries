"""Generate the Ferrand pipe, periodic hydrostatic floor, or English still-water wedge."""

import argparse
from math import sqrt
from pathlib import Path
import xml.etree.ElementTree as ET

from warpSPHCases.dualsphysics import box, element, point


def setup_case(dp, width, height, first_x, first_z, rho, c0, gravity, fill):
    case = ET.Element('case')
    setup = element(case, 'casedef')
    constants = element(setup, 'constantsdef')
    point(constants, 'gravity', 0, -gravity)
    for key, value in {'rhop0': rho, 'rhopgradient': 1, 'gamma': 7, 'hdp': 2,
                       'cflnumber': .2, 'coefsound': 10}.items():
        element(constants, key, value=value)
    for key, value in {'hswl': fill, 'speedsound': c0, 'speedsystem': c0/10}.items():
        element(constants, key, value=value, auto='false')
    element(setup, 'mkconfig', boundcount=240, fluidcount=9)
    geometry = element(setup, 'geometry')
    definition = element(geometry, 'definition', dp=dp)
    point(definition, 'pointref', first_x, first_z)
    point(definition, 'pointmin', -width/2 - .5, -.5)
    point(definition, 'pointmax', width/2 + .5, height + .5)
    commands = element(element(geometry, 'commands'), 'mainlist')
    element(commands, 'setdrawmode', mode='full')
    return case, setup, constants, commands


def boundary(commands, mk, x0, x1, z0, z1):
    element(commands, 'setmkbound', mk=mk)
    box(commands, x0, x1, z0, z1)


def normal(normals, mk, x, z, nx, nz):
    plane = element(normals, 'norplane', mkbound=mk)
    point(plane, 'point', x, z)
    element(plane, 'normal', x=f'{nx:.8g}', y=0, z=f'{nz:.8g}')
    element(plane, 'maxdisth', v=2.5)


def make_pipe():
    dp, width, height = .01, .10, .21
    rho0, c0, pressure = 1, 20, 25
    rho = rho0 * (1 + 7*pressure/(rho0*c0**2))**(1/7)
    case, setup, constants, drawing = setup_case(dp, width, height, -width/2 + dp/2, dp, rho0, c0, 0, height)
    x0, x1 = -width/2 + dp/2, width/2 - dp/2
    boundary(drawing, 0, x0, x1, -3*dp, 0)
    boundary(drawing, 1, x0, x1, height, height+3*dp)
    element(drawing, 'setmkfluid', mk=0)
    box(drawing, x0, x1, dp, height-dp)
    for kind in ('fluid', 'bound'):
        element(constants, f'mass{kind}', value=f'{rho*dp**2:.17g}', auto='false')
    element(element(setup, 'initials'), 'densityuniform', mkfluid=0, rhop=f'{rho:.17g}')
    normals = element(setup, 'normals')
    # Keep the lattice on the vertex line. Extend mirror distances one spacing
    # about the line to supply nonzero mDBC ghost offsets on that lattice row.
    normal(normals, 0, 0, dp/2, 0, 1)
    normal(normals, 1, 0, height - dp/2, 0, -1)
    return case, dict(XPeriodicIncZ=0, DtFixed=.0002, TimeMax=.25, TimeOut=.0002,
                      RhopOutMin=.7, RhopOutMax=1.3), 2


def make_periodic():
    dp, width, height, fill = .015625, 4., 2., 1.
    rho0, c0, gravity = 1, 62.6418390534633, 9.81
    first_x, last_x = -width/2 + dp/2, width/2 - dp/2
    case, setup, _, drawing = setup_case(dp, width, height, first_x, dp/2, rho0, c0, gravity, fill)
    boundary(drawing, 0, first_x, last_x, -3.5*dp, -.5*dp)
    element(drawing, 'setmkfluid', mk=0)
    box(drawing, first_x, last_x, dp/2, fill-dp/2)
    level = element(element(setup, 'initials'), 'densitydepth', mkfluid=0)
    point(level, 'posswl', 0, fill)
    normals = element(setup, 'normals')
    normal(normals, 0, 0, 0, 0, 1)
    return case, dict(XPeriodicIncZ=0, DtFixed=.00015775583433864392, TimeMax=2, TimeOut=.02,
                      RhopOutMin=.7, RhopOutMax=1.3), 2


def make_wedge(dp, variant):
    width, height, fill = 2.4, 1.2, .5
    published = variant == 'english-wedge'
    wedge_h = 0. if variant == 'english-flat-archive' else .24
    slope = 1. if published else .24/.2773
    rho0, gravity = (1000 if published else 1), 9.81
    c0 = (10 if published else 20)*sqrt(gravity*fill)
    x_first, x_last = -width/2 + dp/2, width/2 - dp/2
    z_first = .25*dp
    case, setup, _, drawing = setup_case(dp, width, height, x_first, z_first, rho0, c0, gravity, fill)
    boundary(drawing, 0, x_first, x_last, z_first-4*dp, z_first-dp)
    boundary(drawing, 1, x_first-4*dp, x_first-dp, z_first-4*dp, height-z_first)
    boundary(drawing, 2, x_last+dp, x_last+4*dp, z_first-4*dp, height-z_first)
    for column in range(round(width/dp)):
        x = x_first + column*dp
        wedge_rows = sum(z_first + j*dp < wedge_h-slope*abs(x) for j in range(round(wedge_h/dp)))
        if wedge_rows:
            boundary(drawing, 3 if x < 0 else 4, x, x, z_first, z_first+(wedge_rows-1)*dp)
        element(drawing, 'setmkfluid', mk=0)
        box(drawing, x, x, z_first+wedge_rows*dp, z_first+(round(fill/dp)-1)*dp)
    level = element(element(setup, 'initials'), 'densitydepth', mkfluid=0)
    point(level, 'posswl', 0, fill)
    normals = element(setup, 'normals')
    planes = [(0, 0, 0, 0, 1), (1, -width/2, 0, 1, 0), (2, width/2, 0, -1, 0)]
    if wedge_h:
        unit = 1/sqrt(1+slope**2)
        planes.extend([(3, 0, wedge_h, -slope*unit, unit), (4, 0, wedge_h, slope*unit, unit)])
    for mk, x, z, nx, nz in planes:
        normal(normals, mk, x, z, nx, nz)
    return case, dict(TimeMax=4, TimeOut=.01, RhopOutMin=.7*rho0, RhopOutMax=1.3*rho0), 1 if published else 3


def generate(out, name, dp, dbc):
    if name == 'ferrand-pipe':
        case, settings, slip = make_pipe()
    elif name == 'periodic-hydrostatic':
        case, settings, slip = make_periodic()
    else:
        case, settings, slip = make_wedge(dp, name)
    parameters = element(element(case, 'execution'), 'parameters')
    settings.update(Boundary=1 if dbc else 2, SlipMode=slip, NoPenetration=0, StepAlgorithm=2,
                    Kernel=2, ViscoTreatment=1, Visco=.01, DensityDT=1, DensityDTvalue=.1, Shifting=0)
    for key, value in settings.items():
        element(parameters, 'parameter', key=key, value=value)
    out.mkdir(parents=True, exist_ok=True)
    ET.indent(case)
    ET.ElementTree(case).write(out/'Case_Def.xml', encoding='utf-8', xml_declaration=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('case', choices=('ferrand-pipe', 'periodic-hydrostatic', 'english-wedge',
                                         'english-wedge-archive', 'english-flat-archive'))
    parser.add_argument('--dp', type=float, choices=(.01, .02), default=.01)
    parser.add_argument('--dbc', action='store_true')
    args = parser.parse_args()
    generate(args.output, args.case, args.dp, args.dbc)
