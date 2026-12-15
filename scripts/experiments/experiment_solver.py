"""Load an isolated solver copy for the remaining historical experiments."""

from contextlib import contextmanager
from importlib.util import find_spec, spec_from_file_location
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory


@contextmanager
def experiment_solver(*, changes, extra_modules=()):
    patches = Path(__file__).resolve().parent
    package = Path(find_spec('warpSPH').origin).parent
    solver_name = 'warpSPH.schemes.weaklyCompressible.deltaSPH'
    with TemporaryDirectory(prefix='pcbi-solver-') as scratch:
        files = {}
        for name in (solver_name, *extra_modules):
            relative = Path(*name.split('.')[1:]).with_suffix('.py')
            target = Path(scratch) / 'src/warpSPH' / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(package / relative, target)
            files[name] = target
        for change in changes:
            subprocess.run(['patch', '--batch', '--fuzz=0', '-p1', '-i', str(patches / change)],
                           cwd=scratch, check=True)

        # An editable package can take precedence over PYTHONPATH. Select only the
        # isolated experiment files; all other modules use the installed environment.
        class ExperimentSolver:
            def find_spec(self, fullname, path=None, target=None):
                if fullname in files:
                    return spec_from_file_location(fullname, files[fullname])

        finder = ExperimentSolver()
        sys.meta_path.insert(0, finder)
        sys.path.insert(0, str(patches.parent))
        try:
            from warpSPH.schemes.weaklyCompressible import deltaSPH
            for name, file in files.items():
                if name not in sys.modules or Path(sys.modules[name].__file__) != file:
                    raise RuntimeError(f'The experiment did not load the patched {name}')
            yield deltaSPH
        finally:
            sys.meta_path.remove(finder)
            sys.path.remove(str(patches.parent))
