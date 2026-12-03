"""Capture the CUDA resources of the forward kernel shared by the edge field grid."""
import json
from pathlib import Path
import shutil
import subprocess
import sys


def capture(kernel, device, block, folder, ptxas=None, measurement=None):
    from warp._src.codegen import cuda_kernel_forward_name
    from check_straight_moments import ROOT
    sys.path.insert(0, str(ROOT.parent / "warpSPH/scripts/bench"))
    from chain_resources import resources
    sys.path.insert(0, str(ROOT.parent / "warpSPHCore/scripts/benchmarks"))
    from survey_operator_resources import parse_ptxas

    info = resources(kernel, str(device), block).copy()
    artifact = Path(info["compiled_file"])
    info.update(device_name=device.name, architecture=device.arch,
                dynamic_shared_bytes=kernel.module.execs[(device.context, block)].get_kernel_hooks(kernel).forward_smem_bytes,
                global_scratch_bytes=0)
    assembler = ptxas or shutil.which("ptxas")
    if assembler and artifact.suffix == ".ptx":
        # The Warp cache includes NVRTC's trailing NUL. Keep its hash above.
        source = folder / "inventory-grid.ptx"
        source.write_bytes(artifact.read_bytes().rstrip(b"\0"))
        proc = subprocess.run([assembler, "-v", f"-arch=sm_{device.arch}", str(source),
                               "-o", str(folder / "inventory-grid.cubin")], capture_output=True, text=True)
        (folder / "ptxas.log").write_text(proc.stdout + proc.stderr)
        proc.check_returncode()
        entries = parse_ptxas(proc.stdout + proc.stderr)
        entry = cuda_kernel_forward_name(kernel)
        if entry not in entries:
            raise ValueError(f"Expected forward entry {entry}, found {list(entries)}")
        info["offline_ptxas"] = entries[entry]
        info["ptxas_version"] = subprocess.check_output([assembler, "--version"], text=True).strip()
    else:
        # A new driver-only measurement supersedes any older offline assembly.
        for name in ("inventory-grid.ptx", "inventory-grid.cubin", "ptxas.log"):
            (folder / name).unlink(missing_ok=True)
    if measurement:
        info.update(measurement)
    (folder / "inventory-resources.json").write_text(json.dumps(info, indent=2) + "\n")
