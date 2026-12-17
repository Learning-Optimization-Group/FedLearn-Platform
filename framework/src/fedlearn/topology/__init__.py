"""Hierarchical combiners and differentially private decentralized gossip topologies."""

from __future__ import annotations

from importlib import import_module

_EXPORTS = {
    "DecorSporadicGossip": (".gossip_dp", "DecorSporadicGossip"),
    "EdgeCombiner": (".hierarchical_combiner", "EdgeCombiner"),
    "HierarchicalReducer": (".hierarchical_combiner", "HierarchicalReducer"),
    "PartialAggregate": (".hierarchical_combiner", "PartialAggregate"),
    "SpectralTopologyAdvisor": (".gossip_dp", "SpectralTopologyAdvisor"),
    "algebraic_connectivity": (".gossip_dp", "algebraic_connectivity"),
    "decor_rdp_per_round": (".gossip_dp", "decor_rdp_per_round"),
    "laplacian": (".gossip_dp", "laplacian"),
    "metropolis_hastings_weights": (".gossip_dp", "metropolis_hastings_weights"),
}

__all__ = list(_EXPORTS)


def __getattr__(name: str):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = _EXPORTS[name]
    module = import_module(module_name, __name__)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value
