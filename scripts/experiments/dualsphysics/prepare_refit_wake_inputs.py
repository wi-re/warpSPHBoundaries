"""Prepare original-mDBC native control XML files without changing the released particles."""

import argparse
from pathlib import Path
import csv
import hashlib
import json
import xml.etree.ElementTree as ET


def prepare(source, target):
    with (source/'run/Run.csv').open() as stream:
        name = next(csv.DictReader(stream, delimiter=';'))['#RunName']
    geometry = source if (source/f'{name}.xml').is_file() else source/'lattice'
    input_path = geometry/f'{name}.xml'
    target.mkdir(parents=True, exist_ok=False)
    for suffix in ('.xml', '_Def.xml'):
        path = geometry/f'{name}{suffix}'
        if not path.is_file():
            continue
        contents = path.read_bytes()
        old = b'<parameter key="SlipMode" value="2"'
        if contents.count(old) != 1:
            raise ValueError(f'Expected exactly one no-slip mDBC2 input in {path}')
        replacement = contents.replace(old, b'<parameter key="SlipMode" value="1"')
        parameters = {p.get('key'):p.get('value') for p in ET.fromstring(replacement).findall('execution/parameters/parameter')}
        if parameters['Boundary'] != '2' or parameters['SlipMode'] != '1':
            raise ValueError(f'Original mDBC is unavailable in {path}')
        (target/path.name).write_bytes(replacement)
    bi4 = (geometry/f'{name}.bi4').resolve(strict=True)
    (target/bi4.name).symlink_to(bi4)
    provenance = {'source_xml':str(input_path), 'source_sha256':hashlib.sha256(input_path.read_bytes()).hexdigest(),
                  'changed':{'SlipMode':[2,1]}, 'same_bi4':str(bi4)}
    (target/'input-change.json').write_text(json.dumps(provenance, indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('native_archive', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    sources = {'stokes-array':'stokes-array/n48', 'circle-re20':'cylinder-re20', 'circle-re40':'cylinder-re40',
               'circle-re100':'cylinder-re100-archive', 'circle-wide-re100':'cylinder', 'square-re100':'square-re100'}
    for case, path in sources.items():
        prepare(args.native_archive/path, args.output/case)
