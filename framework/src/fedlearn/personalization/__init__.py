"""Personalized FL, concept drift adaptation, and federated test-time adaptation."""

from importlib import import_module

_EXPORTS = {
    "PersonalizedStrategy": (".ditto", "PersonalizedStrategy"),
    "DittoStrategy": (".ditto", "DittoStrategy"),
    "DittoClient": (".ditto", "DittoClient"),
    "default_head_key_predicate": (".fedrep", "default_head_key_predicate"),
    "FedRepStrategy": (".fedrep", "FedRepStrategy"),
    "FedRepClient": (".fedrep", "FedRepClient"),
    "project_simplex": (".pfedgraph", "project_simplex"),
    "PFedGraphStrategy": (".pfedgraph", "PFedGraphStrategy"),
    "PFedGraphClient": (".pfedgraph", "PFedGraphClient"),
    "FedDriftStrategy": (".feddrift", "FedDriftStrategy"),
    "TTAClientAdapter": (".fedtta", "TTAClientAdapter"),
    "FedCTTAStrategy": (".fedtta", "FedCTTAStrategy"),
}
__all__ = list(_EXPORTS)


def __getattr__(name: str):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = _EXPORTS[name]
    value = getattr(import_module(module_name, __name__), attr_name)
    globals()[name] = value
    return value
