"""Local JIT CPU features; explicit compensated FMAs retain fused rounding."""
from functools import lru_cache
from pathlib import Path
import platform

@lru_cache(maxsize=1)
def host_flags():
    flags=['-O3','-ffp-contract=off']
    # Without this target flag GCC emits external fmaf calls for every
    # compensated product. Only explicit FMAs fuse; ordinary expressions keep
    # contraction disabled. The flags enter the extension identity.
    if platform.machine().lower() in ('x86_64','amd64'):
        try:
            text=Path('/proc/cpuinfo').read_text()
            if any(line.startswith('flags') and 'fma' in line.split(':',1)[1].split() for line in text.splitlines()):flags.append('-mfma')
        except OSError:pass
    return tuple(flags)
