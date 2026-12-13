"""Run original-mDBC controls on existing GenCase rest releases at the same fixed step."""
import argparse
from math import sqrt
from pathlib import Path
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET


# Source configuration and time between native outputs.
CONTROLS = (
    ('ferrand-pipe', 'mdbc-first-step', .0002),
    ('periodic-hydrostatic', 'mdbc', .02),
    ('english-flat-archive', 'mdbc-dp20', .04),
    ('english-wedge-archive', 'mdbc-dp20', .04),
)


def run_native(args, case, tag, interval):
    src = args.archive/case/tag
    dst = args.study/'rest'/case/f'{tag}-original'/'native-fixed'
    dst.mkdir(parents=True)
    shutil.copyfile(src/'Case.bi4', dst/'Case.bi4')
    tree = ET.parse(src/'Case.xml')
    params = tree.find('execution/parameters')
    setting = {row.get('key'): row for row in params.findall('parameter')}
    assert setting['Boundary'].get('value') == '2' and setting['Shifting'].get('value') == '0'
    assert setting['NoPenetration'].get('value') == '0'
    setting['SlipMode'].set('value', '1')
    if 'DtFixed' not in setting:
        constants = tree.find('execution/constants')
        prop = {key: float(constants.find(key).get('value')) for key in ('h', 'gamma', 'b', 'rhop0')}
        dt = .2 * prop['h'] / sqrt(prop['gamma']*prop['b']/prop['rhop0'])
        ET.SubElement(params, 'parameter', key='DtFixed', value=f'{dt:.17g}')
    tree.write(dst/'Case.xml', encoding='utf-8', xml_declaration=True)
    with (dst/'native.log').open('w') as stream:
        subprocess.run([args.cpu, str(dst/'Case'), str(dst/'run'), '-cpu', '-ompthreads:3',
                        '-sv:info,csv', '-svres:1', f'-tout:{interval}'], check=True,
                       stdout=stream, stderr=subprocess.STDOUT)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('arm', choices=('native', 'refit-floor', 'replica'))
    parser.add_argument('--study', type=Path, default=Path('results/dual-refit-survey'))
    parser.add_argument('--archive', type=Path, default=Path('results/dual-case-survey'))
    parser.add_argument('--cpu', type=Path)
    parser.add_argument('--warp-source', type=Path)
    args = parser.parse_args()
    for case, tag, interval in CONTROLS:
        if args.arm == 'native':
            run_native(args, case, tag, interval)
        else:
            native = args.study/'rest'/case/f'{tag}-original'/'native-fixed/run'
            out = args.study/'rest-trajectories'/case/f'{tag}-original'
            out.mkdir(parents=True, exist_ok=True)
            with (out/f'{args.arm}.log').open('w') as stream:
                subprocess.run([sys.executable, str(Path(__file__).with_name('run_warp_rest.py')),
                                str(out/args.arm), str(native), case, 'DualSPHysics', '--warp-source',
                                str(args.warp_source), '--precision', 'float64'], check=True,
                               stdout=stream, stderr=subprocess.STDOUT)
