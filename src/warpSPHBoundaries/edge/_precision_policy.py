"""Default precision policy; safe before importing either execution backend."""
import os
import sys

def ensure_default():
    """select float64 as the warpSPHCore precision unless the user configured one (environment variable or `warpSPHCore_config`) or warpSPHCore is already imported."""
    if "warpSPHCore" in sys.modules or os.environ.get("warpSPHCore_PRECISION"):
        return
    try:
        import warpSPHCore_config as cfg
    except ModuleNotFoundError:
        return
    if cfg.precision is None:
        cfg.configure(precision="float64", dim=cfg.dim)
