"""Unchanged storage and geometry policy shared by analytic backends."""
import numpy as np


class DomainPolicy:
    def _check_storage(self,q,h):
        if self.method in ("conditioned_boundary","tet_quadrature"):
            dtype=np.float32 if self.precision=="float32" else np.float64
            with np.errstate(over="ignore",under="ignore",divide="ignore",invalid="ignore"):
                hh=h.astype(dtype)
                factors=np.array([hh**r.scale for r in self.host_plan.requests])
                intermediate=np.array([hh**abs(r.scale) for r in self.host_plan.requests])
            if not (np.isfinite(factors).all() and np.all(factors!=0) and np.isfinite(intermediate).all() and np.all(intermediate!=0)):
                raise ValueError("conditioned support scaling exceeds finite precision storage")
        if self.precision.startswith("float32"):
            with np.errstate(over="ignore",under="ignore"):
                supports=h.astype(np.float32)
                local=q-self.coordinate_origin[:self.geometry.dimension]
                finite=np.isfinite(local.astype(np.float32)).all() and np.isfinite(supports).all()
            if not finite or np.any(supports<=0):
                raise ValueError("queries/supports exceed positive finite fp32 storage range")
    def _check_domain(self,q,h,neighbors):
        if not len(neighbors.element):
            return
        limit=1e4 if self.precision.startswith("float32") else 1e8
        if np.any(self.geometry.condition[neighbors.element]>limit):
            raise ValueError("ill-conditioned geometry: use the arbitrary-precision reference")
        spans=np.ptp(self.geometry.bounds[neighbors.element],axis=1).max(axis=1)
        if self.method in ("conditioned_boundary","tet_quadrature") and np.any(spans/h[neighbors.query]>1e8):
            raise ValueError("conditioned boundary quadrature requires normalized element spans <= 1e8")
        tiny=1e-2 if self.precision.startswith("float32") else 1e-4
        # This conservative rejection is a documented precision policy, not a
        # certified error estimator or a silent quadrature substitution.
        if np.any(spans/h[neighbors.query]<tiny):
            raise ValueError("tiny element relative to support: use the arbitrary-precision reference")

