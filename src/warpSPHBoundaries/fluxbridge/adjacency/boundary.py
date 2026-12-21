"""The particle-to-element adjacency of every non-particle discretization."""

from dataclasses import dataclass

import torch

from ..elements.state import ElementGroups
from ..types.adjacency import ElementAdjacency


@dataclass(frozen=True, slots=True)
class BoundaryAdjacency:
    """One element list per discretization, beside the particle adjacency.

    `bodies` is the rigid-body roster the element groups were built for;
    group body rows index it. `lists` maps each populated discretization to
    its Core CSR. `status` holds the lists' device flags for the stage that
    prepared them; a nonzero flag leaves no usable interactions.
    """

    bodies: tuple
    groups: ElementGroups
    lists: dict[str, ElementAdjacency]
    status: torch.Tensor

    def evaluate(self, operation, positions, supports, domain, *, inputs=(), outputs=(), by_element=False):
        """Launch `operation[kind]` over every list (see `interactions.evaluate`)."""
        from ..interactions import evaluate

        evaluate(self.lists, positions, supports, domain, operation=operation,
                 status=self.status.amax().reshape(1), inputs=inputs, outputs=outputs, by_element=by_element)
