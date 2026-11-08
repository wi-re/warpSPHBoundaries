"""Explicit boundary execution selection; legacy remains the default."""
import os

def is_native():
    value = os.environ.get('WARPSPHBOUNDARIES_BACKEND', 'warp')
    if value not in ('warp', 'native'):
        raise ValueError('WARPSPHBOUNDARIES_BACKEND must be warp or native')
    return value == 'native'
