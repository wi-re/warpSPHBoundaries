"""Record the sampled-wall pressure acceleration returned to the fluid RHS for a one-step replay."""
from contextlib import contextmanager
from unittest.mock import patch

import h5py


@contextmanager
def record_stages(path, particle):
    from warpSPH.modules.dualsphysics import interactions
    from warpSPH.io.export import _writeFrameData
    from warpSPHCore import OperationDirection

    original = interactions.computePressureForceSurfaceAware
    with h5py.File(path.with_suffix('.h5'), 'w') as output:
        def observed(state, config, scheme, adjacency, **kwargs):
            acceleration = original(state, config, scheme, adjacency, **kwargs)
            if kwargs['operationMode'] == OperationDirection.BoundaryToFluid:
                g = output.create_group(str(len(output)))
                _writeFrameData(g, dict(position=state.positions, velocity=state.velocities,
                    density=state.densities, pressure=state.pressures, uid=state.UIDs,
                    kind=state.kinds, angle=state.bodyPoses[0,2], wall_acceleration=acceleration))
            return acceleration
        with patch.object(interactions, 'computePressureForceSurfaceAware', observed):
            yield
        if len(output) != 2:
            raise ValueError(f'Expected predictor and corrector, got {len(output)} wall sweeps')
