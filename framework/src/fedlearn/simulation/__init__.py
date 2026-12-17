"""Single-node federated-learning simulation (P0).

This package makes it possible to run a federation of hundreds or thousands of clients
in one process, with no gRPC, no port pool, and no OS processes — while reusing the
*production* :class:`fedlearn.server.coordinator.FLCoordinator` and the production
strategies, so a simulated result exercises the same aggregation code a deployed run does.

Why it exists: the deployed FL path reserves a real TCP port per server from the range
``50000-50010`` (``application.properties``), which caps concurrent federations at 11 and
makes a 1000-client experiment impossible to express. Every published FL result is quoted
at client counts far above that, so without this package the platform cannot produce a
comparable experiments table.

Two design commitments, both load-bearing:

* **Determinism is a property, not an accident.** Each client draws from its own
  :class:`~fedlearn.simulation.rng.ClientRng` stream, derived from a single run seed, so a
  run is bitwise reproducible from its ``meta`` block and adding/removing a client does not
  perturb the others' randomness.
* **The wire stays in the loop.** :class:`~fedlearn.simulation.federation.SimulatedFederation`
  can route any fraction of clients through the real safetensors encode/decode path, so
  simulation never silently stops testing serialization.
"""
from __future__ import annotations

from importlib import import_module

_EXPORTS = {
    "SimulatedFederation": ".federation",
    "SimulationResult": ".federation",
    "RoundRecord": ".federation",
    "dirichlet_partition": ".partition",
    "iid_partition": ".partition",
    "partition_report": ".partition",
    "pathological_partition": ".partition",
    "patient_iid_partition": ".partition",
    "shard_partition": ".partition",
    "ClientRng": ".rng",
    "RunRng": ".rng",
}

__all__ = [
    "SimulatedFederation",
    "SimulationResult",
    "RoundRecord",
    "dirichlet_partition",
    "iid_partition",
    "pathological_partition",
    "patient_iid_partition",
    "shard_partition",
    "partition_report",
    "ClientRng",
    "RunRng",
]


def __getattr__(name: str):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = import_module(_EXPORTS[name], __name__)
    value = getattr(module, name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
