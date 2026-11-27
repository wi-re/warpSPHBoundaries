"""Explicit boundary execution selection; legacy remains the default."""
import os

def is_native():
    value = os.environ.get('WARPSPHBOUNDARIES_BACKEND', 'warp')
    if value not in ('warp', 'native'):
        raise ValueError('WARPSPHBOUNDARIES_BACKEND must be warp or native')
    return value == 'native'


def native_runtime():
    """A native boundary process whose host runtime does not require Warp."""
    import sys
    core = sys.modules.get('warpSPHCore._backend')
    return is_native() and (core is None or core.BACKEND == 'native')
