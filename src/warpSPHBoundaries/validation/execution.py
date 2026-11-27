"""Opt-in resident execution diagnostics; never imported by the runtime.

Physical fixtures, independent oracles, JIT compilation and explicit status
inspection belong outside these scopes. Static exact plan uploads are allowed.
The guard patches dependency aliases as well as frontend names and records the
Python call paths actually exercised. It is a regression instrument, not a
claim to prove arbitrary Python/native code safe.
"""
from contextlib import ExitStack
import hashlib
import marshal
from pathlib import Path
import sys
from types import ModuleType
from unittest.mock import patch

import warp as wp


def reject(*args, **kwargs):
    raise AssertionError('resident execution: host numerics, transfer, cast, sync or allocation')


class BlockNumerics:
    def __getattr__(self, name):
        reject()


def project_module(name):
    return name.startswith(('warpSPHBoundaries.fluxbridge', 'warpSPHBoundaries.scene',
                            'warpSPH.modules.analyticBoundary._fluxbridge_',
                            'warpSPHCore.radiusSearch', 'warpSPHCore.math'))


# The only permitted host -> device copies serialize exact compiler constants.
STATIC_COPIES = {('_static_array.py', 'static_array'),
                 ('_warp_slots.py', 'WarpHashMapSlots.__init__')}


def static_upload():
    frame = sys._getframe(1)
    while frame and (frame.f_globals.get('__name__', '').startswith('warp.') or
                     frame.f_globals.get('__name__') == __name__):
        frame = frame.f_back
    return frame is not None and (Path(frame.f_code.co_filename).name,
                                 frame.f_code.co_qualname) in STATIC_COPIES


def install_blocks(setattr_, device, allocations=False):
    """Install through pytest MonkeyPatch or an ExitStack, including dependencies."""
    for name, module in tuple(sys.modules.items()):
        if not project_module(name) or module is None:
            continue
        for attr, value in tuple(vars(module).items()):
            origin = value.__name__ if isinstance(value, ModuleType) else getattr(value, '__module__', '')
            if origin and origin.split('.')[0] in ('numpy', 'scipy', 'torch'):
                # Torch array type annotations may be inspected by zero-copy
                # adapters; no tensor arithmetic is allowed through this alias.
                if isinstance(value, type):
                    continue
                setattr_(module, attr, BlockNumerics() if isinstance(value, ModuleType) else reject)
    for name in ('numpy', 'to'):
        setattr_(wp.array, name, reject)
    torch = sys.modules.get('torch')
    if torch is not None:
        for name in ('numpy', 'cpu', 'item', 'tolist', 'to', 'float', 'double', 'half', 'type', 'type_as', '__array__'):
            if hasattr(torch.Tensor, name):
                setattr_(torch.Tensor, name, reject)
    for name in ('synchronize', 'synchronize_device', 'synchronize_stream', 'synchronize_event', 'from_numpy'):
        if hasattr(wp, name):
            setattr_(wp, name, reject)
    # Physical inputs must already be resident. Static schedules use typed
    # constant serialization and never Warp's NumPy sequence loader.
    setattr_(wp.array, '_init_from_data', reject)
    numpy = sys.modules.get('numpy')
    if numpy is not None:
        for name in ('array', 'asarray', 'ascontiguousarray', 'zeros', 'empty', 'full',
                     'ones', 'arange', 'linspace', 'stack', 'concatenate', 'einsum'):
            setattr_(numpy, name, reject)
    from warp._src.context import runtime
    h2d = runtime.core.wp_memcpy_h2d
    def static_h2d(*args, **kwargs):
        if not static_upload():
            reject()
        return h2d(*args, **kwargs)
    setattr_(runtime.core, 'wp_memcpy_h2d', static_h2d)
    for name in ('wp_memcpy_d2h', 'wp_memcpy_p2p', 'wp_cuda_context_synchronize',
                 'wp_cuda_stream_synchronize', 'wp_cuda_event_synchronize'):
        if hasattr(runtime.core, name):
            setattr_(runtime.core, name, reject)
    copy = wp.copy
    def resident_copy(dest, src, *args, **kwargs):
        if dest.device != src.device and not (src.device.is_cpu and static_upload()):
            reject()
        if not wp.types.types_equal(
                getattr(dest.dtype, '_wp_scalar_type_', dest.dtype),
                getattr(src.dtype, '_wp_scalar_type_', src.dtype)):
            reject()
        return copy(dest, src, *args, **kwargs)
    setattr_(wp, 'copy', resident_copy)
    assign = wp.array.assign
    def resident_assign(dest, src):
        if not isinstance(src, wp.array):
            reject()
        return assign(dest, src)
    setattr_(wp.array, 'assign', resident_assign)
    if allocations:
        # Catch low-level calls, including vendor helpers bypassing wp.empty or
        # the selected allocator's Python allocate method.
        for name in ('wp_alloc_host', 'wp_alloc_pinned', 'wp_alloc_device_default',
                     'wp_alloc_device_async', 'wp_alloc_device_managed'):
            if hasattr(runtime.core, name):
                setattr_(runtime.core, name, reject)
        setattr_(wp.utils, 'array_scan', reject)
        setattr_(wp.utils, 'radix_sort_pairs', reject)


class ResidentExecution:
    """Enforce boundaries and fingerprint exercised project/dependency functions."""
    def __init__(self, device, *, allocations=False, precision=None):
        self.device = wp.get_device(device)
        self.allocations = allocations
        self.calls = set()
        self.code_hashes = {}
        self.precision = precision
        self.launches = {}

    def _profile(self, frame, event, arg):
        if event != 'call':
            return
        name = frame.f_globals.get('__name__', '')
        if project_module(name):
            code = frame.f_code
            key = (code.co_filename, code.co_qualname, code.co_firstlineno)
            if key not in self.calls:
                self.calls.add(key)
                self.code_hashes[key] = hashlib.sha256(marshal.dumps(code)).hexdigest()
        # Also catches locally imported Python numerical helpers. Warp's own
        # metadata/JIT internals are distinct from physical numerical assembly.
        if name.split('.')[0] in ('numpy', 'scipy', 'torch'):
            caller = frame.f_back
            if caller and project_module(caller.f_globals.get('__name__', '')):
                reject()

    def __enter__(self):
        self.stack = ExitStack()
        self.old_profile = sys.getprofile()
        def set_(obj, name, value):
            self.stack.enter_context(patch.object(obj, name, value))
        try:
            install_blocks(set_, self.device, self.allocations)
            launch = wp.launch
            def resident_launch(kernel, dim, inputs=None, outputs=None, **kwargs):
                arrays = []
                def collect(value):
                    if isinstance(value, wp.array):
                        scalar = getattr(value.dtype, '_wp_scalar_type_', value.dtype)
                        arrays.append(getattr(scalar, '__name__', str(scalar)))
                        if self.precision and scalar in (wp.float16, wp.float32, wp.float64):
                            if scalar != getattr(wp, self.precision):
                                reject()
                    elif isinstance(value, (list, tuple)):
                        for item in value:
                            collect(item)
                    elif hasattr(value, '_ctype') and hasattr(value, '__dict__'):
                        for item in vars(value).values():
                            collect(item)
                collect(inputs or ())
                collect(outputs or ())
                # Generic Core kernels are specialized inside wp.launch; the
                # generic template itself has no compiled hash. Keep the
                # template name while inspecting all concrete launch arrays.
                key = kernel.key if kernel.is_generic else kernel.get_mangled_name()
                row = self.launches.setdefault(key, dict(kernel=key, module=kernel.module.name,
                    scalar_types=sorted(set(arrays)), launches=0))
                row['launches'] += 1
                return launch(kernel, dim, inputs=inputs or [], outputs=outputs or [], **kwargs)
            set_(wp, 'launch', resident_launch)
            sys.setprofile(self._profile)
        except BaseException:
            self.stack.close()
            raise
        return self

    def __exit__(self, *exc):
        sys.setprofile(self.old_profile)
        return self.stack.__exit__(*exc)

    def receipt(self):
        return [dict(path=p, symbol=s, line=l,
                     sha256=hashlib.sha256(Path(p).read_bytes()).hexdigest() if Path(p).is_file() else None,
                     code_sha256=self.code_hashes[(p, s, l)])
                for p, s, l in sorted(self.calls)]


class AllocationPeak:
    """Native Warp allocator accounting, including allocations freed mid-phase.

    Use in a fresh diagnostic worker. Tracking includes host staging/pinned
    allocations and native Warp temporaries, not Python objects or compiler RSS.
    The CUDA pool high-water mark separately includes allocator granularity and
    asynchronous frees. Synchronization is explicit at diagnostic boundaries.
    """
    def __enter__(self):
        wp.init()
        from warp._src.context import runtime
        self.core = runtime.core
        if self.core.wp_alloc_tracker_is_enabled():
            raise RuntimeError('allocation peak diagnostics require exclusive tracker ownership')
        self.core.wp_alloc_tracker_reset()
        self.core.wp_alloc_tracker_enable(1)
        return self

    def snapshot(self):
        return {key: int(getattr(self.core, 'wp_alloc_tracker_get_' + method)())
                for key, method in (('live_bytes', 'current_bytes'), ('peak_bytes', 'peak_bytes'),
                                    ('allocation_count', 'total_alloc_count'), ('allocated_bytes', 'total_alloc_bytes'))}

    def __exit__(self, *exc):
        self.core.wp_alloc_tracker_enable(0)


class CudaPool:
    """Explicit diagnostic access to the default CUDA pool, not a runtime hook.

    Attribute numbers are CUDA's cudaMemPoolAttr enum (driver_types.h).
    Reset only the high-water counters; live allocations/reservations remain.
    """
    def __init__(self, device):
        import ctypes
        self.ct = ctypes
        self.device = wp.get_device(device)
        if not self.device.is_cuda or not self.device.is_mempool_enabled:
            raise ValueError('CUDA pool diagnostics require the default pooled allocator')
        candidates = ['libcudart.so'] + [str(p) for p in (Path(sys.prefix) / 'lib').glob('libcudart.so*')]
        for path in candidates:
            try:
                self.lib = ctypes.CDLL(path)
                break
            except OSError:
                continue
        else:
            raise RuntimeError('CUDA runtime library unavailable for pool diagnostics')
        self.lib.cudaDeviceGetDefaultMemPool.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int]
        for name in ('cudaMemPoolGetAttribute', 'cudaMemPoolSetAttribute'):
            getattr(self.lib, name).argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
        self.pool = ctypes.c_void_p()
        self.check(self.lib.cudaDeviceGetDefaultMemPool(ctypes.byref(self.pool), self.device.ordinal))

    @staticmethod
    def check(code):
        if code:
            raise RuntimeError(f'CUDA pool diagnostic failed: error {code}')

    def reset_high(self):
        zero = self.ct.c_uint64(0)
        for attr in (6, 8):
            self.check(self.lib.cudaMemPoolSetAttribute(self.pool, attr, self.ct.byref(zero)))

    def snapshot(self):
        result = {}
        for name, attr in (('reserved_bytes', 5), ('reserved_peak_bytes', 6),
                           ('used_bytes', 7), ('used_peak_bytes', 8)):
            value = self.ct.c_uint64()
            self.check(self.lib.cudaMemPoolGetAttribute(self.pool, attr, self.ct.byref(value)))
            result[name] = value.value
        return result
