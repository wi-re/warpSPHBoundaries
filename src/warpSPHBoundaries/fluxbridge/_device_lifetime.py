"""Small device generations for explicit resident updates and retained results.

Pointers describe ownership, not freshness. Generations advance in stream order,
including CUDA graph replay; no physical values or counters are read by Python.
Status 7 means a retained result needs recomputation after an explicit update.
"""
import warp as wp


@wp.kernel(enable_backward=False)
def advance(generation: wp.array(dtype=wp.int64)):
    generation[0]=generation[0]+wp.int64(1)


@wp.kernel(enable_backward=False)
def validate(current: wp.array(dtype=wp.int64),saved: wp.array(dtype=wp.int64),retained_status: wp.array(dtype=int),status: wp.array(dtype=int)):
    code=retained_status[0]
    if current[0]!=saved[0]:code=wp.max(code,7)
    wp.atomic_max(status,0,code)


@wp.kernel(enable_backward=False)
def stage_status(source: wp.array(dtype=int),current: wp.array(dtype=wp.int64),saved: wp.array(dtype=wp.int64),status: wp.array(dtype=int)):
    code=source[0]
    if current[0]!=saved[0]:code=wp.max(code,7)
    status[0]=code


@wp.kernel(enable_backward=False)
def result_status(source: wp.array(dtype=int),query: wp.array(dtype=wp.int64),saved_query: wp.array(dtype=wp.int64),
                  coefficients: wp.array(dtype=wp.int64),saved_coefficients: wp.array(dtype=wp.int64),status: wp.array(dtype=int)):
    code=source[0]
    if query[0]!=saved_query[0] or coefficients[0]!=saved_coefficients[0]:code=wp.max(code,7)
    status[0]=code


@wp.kernel(enable_backward=False)
def environment_status(geometry: wp.array(dtype=wp.int64),saved_geometry: wp.array(dtype=wp.int64),
                       search: wp.array(dtype=wp.int64),saved_search: wp.array(dtype=wp.int64),
                       saved_coefficients: wp.array(dtype=wp.int64),status: wp.array(dtype=int)):
    if geometry[0]!=saved_geometry[0] or search[0]!=saved_search[0] or geometry[0]!=saved_coefficients[0]:
        wp.atomic_max(status,0,7)
