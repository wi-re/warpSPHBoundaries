"""Run original mDBC on an existing dam-break or weir release with GenCase normals."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import xml.etree.ElementTree as ET


def prepare(source, output, solver, bindir, threads):
    xml_files = list(source.glob('*_Def.xml'))
    if len(xml_files) != 1:
        raise ValueError(f'Expected one GenCase definition in {source}')
    stem = xml_files[0].name.removesuffix('_Def.xml')
    inputs = {}
    for suffix in ('.xml', '_Def.xml'):
        tree = ET.parse(source / (stem + suffix))
        parameters = {p.get('key'): p for p in tree.findall('execution/parameters/parameter')}
        if parameters['Boundary'].get('value') != '2' or tree.find('casedef/normals/norplane') is None:
            raise ValueError(f'{source} needs an mDBC release with recorded wall normals')
        if any(parameters[key].get('value') != '0' for key in ('Shifting', 'NoPenetration')):
            raise ValueError(f'{source} has shifting or no-penetration enabled')
        parameters['SlipMode'].set('value', '1')
        inputs[suffix] = tree

    output.mkdir(parents=True, exist_ok=False)
    for suffix, tree in inputs.items():
        tree.write(output / (stem + suffix), encoding='utf-8', xml_declaration=True)
    for suffix in ('.bi4', '_All.vtk'):
        shutil.copyfile(source / (stem + suffix), output / (stem + suffix))
    # The weir gauge reader consumes the solver CSVs and the flume dimensions.
    weir = stem == 'CaseWeir'
    if weir:
        shutil.copyfile(source / 'spec.json', output / 'spec.json')
    env = dict(os.environ, LD_LIBRARY_PATH=f'{bindir.resolve()}:{os.environ.get("LD_LIBRARY_PATH", "")}')
    with (output / 'clock.log').open('w') as log:
        subprocess.run([str(solver.resolve()), str(output.resolve() / stem), str(output.resolve() / 'run'),
                        '-cpu', f'-ompthreads:{threads}', '-sv:binx,info,csv' if weir else '-sv:binx,info',
                        '-svres:1'], env=env, stdout=log, stderr=subprocess.STDOUT, check=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, help='Existing case with a generated binary release')
    parser.add_argument('output', type=Path)
    parser.add_argument('solver', type=Path, help='DualSPHysics CPU with observe_accepted_dt.patch')
    parser.add_argument('--bindir', type=Path, default=Path('../DualSPHysics/bin/linux'))
    parser.add_argument('--threads', type=int, default=2)
    args = parser.parse_args()
    prepare(args.source, args.output, args.solver, args.bindir, args.threads)
