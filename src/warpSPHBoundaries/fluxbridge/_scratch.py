"""Deprecated: the global per-interaction scratch workspace of the field/material chain.

Polynomial fields, their differentials and direct material integration still
stage collected plan results in a bounded global workspace. The core evaluator
no longer allocates one and rejects request sets that need it. This module keeps
the field/material math runnable until it is ported onto interaction-local
terms; nothing outside that chain may use it.
"""
import warp as wp

from .evaluate import Batch, Evaluator

WORKSPACE_BYTES = 8*1024*1024
CUDA_WORKSPACE_BYTES = 128*1024*1024


def workspace_budget(device):
    return CUDA_WORKSPACE_BYTES if device.is_cuda else WORKSPACE_BYTES


class ScratchEvaluator(Evaluator):
    """Evaluator whose collected plan may need the deprecated workspace."""
    _scratch = True

    def _batch(self, neighbors, **options):
        return ScratchBatch(self, neighbors, **options)


class ScratchBatch(Batch):
    """Batch whose collected pair stages use the deprecated workspace."""
    _scratch = True

    def __init__(self, evaluator, neighbors, columns=None, *, workspace_count=None,
                 transpose_workspace=False, **options):
        super().__init__(evaluator, neighbors, columns, **options)
        api = evaluator.api
        if self.direct or getattr(evaluator, 'polygon_powered_actions', ()):
            workspace_count = 0
        if workspace_count is None:
            per_worker = max(1, evaluator.width*wp.types.type_size_in_bytes(api.work_dtype))
            workspace_count = min(self.count, max(1, workspace_budget(evaluator.device)//per_worker))
            workspace_count = min(workspace_count, evaluator.device.sm_count*512 if evaluator.device.is_cuda else 1024)
            transpose_workspace = evaluator.device.is_cuda
        shape = (workspace_count, evaluator.width)
        self.work_storage = wp.empty(shape[::-1] if transpose_workspace else shape, dtype=api.work_dtype,
                                     device=evaluator.device)
        self.work = self.work_storage.transpose() if transpose_workspace else self.work_storage

    @property
    def bytes(self):
        return super().bytes + self.work_storage.capacity
