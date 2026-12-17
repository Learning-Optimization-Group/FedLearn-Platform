# src/fedlearn/server/strategy_factory.py
"""Strategy factory: name -> Strategy instance.

Single dispatch point the server entrypoint / coordinator wiring selects from, so adding a
strategy is a one-line registry entry rather than another if/elif branch scattered across the
launch code. Lives in its own module to avoid a circular import: ``strategy.py`` must not import
``decomfl_strategy`` (which imports ``strategy``), so the factory — which needs both — sits
above them.

Usage:
    from fedlearn.server.strategy_factory import create_strategy
    strategy = create_strategy("fedprox", initial_parameters=params, proximal_mu=0.1)

Names are matched case-insensitively; hyphens/underscores are ignored ("fed_avg" == "FedAvg").
"""

from importlib import import_module
from typing import Callable, Dict, Optional

from .strategy import Strategy, FedAvg, DPFedAvg, FedLoRA, FedProx, FedOpt
from .decomfl_strategy import DeComFL
from .robust_aggregation import RobustAggregator
from .composed_strategy import ComposedStrategy
from .ad_fedadam import ADFedAdam
from .fedbuff import FedBuff, FedBuffStrategy
from .scaffold import SCAFFOLD, SCAFFOLDStrategy
from .fednova import FedNova, FedNovaStrategy
from .fedlora_advanced import FLoRAStrategy, FlexLoRAStrategy, FedSVDStrategy

__all__ = [
    "STRATEGY_REGISTRY",
    "create_strategy",
    "FedBuff",
    "FedBuffStrategy",
    "SCAFFOLD",
    "SCAFFOLDStrategy",
    "FedNova",
    "FedNovaStrategy",
    "FLoRAStrategy",
    "FlexLoRAStrategy",
    "FedSVDStrategy",
]


def _lazy_ctor(
    module_path: str, attr_name: str, fixed_kwargs: Optional[Dict[str, object]] = None
) -> Callable[..., Strategy]:
    """Build a lightweight callable delegating to an optional or lazily imported strategy."""
    defaults = dict(fixed_kwargs) if fixed_kwargs else {}

    def _ctor(*args, **kwargs):
        mod = import_module(module_path, __package__) if module_path.startswith(".") else import_module(module_path)
        cls = getattr(mod, attr_name)
        merged = {**defaults, **kwargs}
        return cls(*args, **merged)

    _ctor.__name__ = attr_name
    _ctor.__qualname__ = attr_name
    return _ctor


# Registry of canonical strategy name -> constructor. Extend here to register a new strategy.
STRATEGY_REGISTRY: Dict[str, Callable[..., Strategy]] = {
    "fedavg": FedAvg,
    "dpfedavg": DPFedAvg,
    "fedprox": FedProx,
    "fedopt": FedOpt,
    "fedlora": FedLoRA,
    "flora": FLoRAStrategy,
    "florastrategy": FLoRAStrategy,
    "flexlora": FlexLoRAStrategy,
    "flexlorastrategy": FlexLoRAStrategy,
    "fedsvd": FedSVDStrategy,
    "fedsvdstrategy": FedSVDStrategy,
    "decomfl": DeComFL,
    "hiso": _lazy_ctor("fedlearn.estimators.hiso_strategy", "HiSoStrategy"),
    "hisostrategy": _lazy_ctor("fedlearn.estimators.hiso_strategy", "HiSoStrategy"),
    "robust": RobustAggregator,
    "composed": ComposedStrategy,
    "adfedadam": ADFedAdam,
    "fedbuff": FedBuff,
    "fedbuffstrategy": FedBuffStrategy,
    "scaffold": SCAFFOLD,
    "scaffoldstrategy": SCAFFOLDStrategy,
    "fednova": FedNova,
    "fednovastrategy": FedNovaStrategy,
    "ditto": _lazy_ctor("fedlearn.personalization.ditto", "DittoStrategy"),
    "dittostrategy": _lazy_ctor("fedlearn.personalization.ditto", "DittoStrategy"),
    "fedrep": _lazy_ctor("fedlearn.personalization.fedrep", "FedRepStrategy"),
    "fedrepstrategy": _lazy_ctor("fedlearn.personalization.fedrep", "FedRepStrategy"),
    "pfedgraph": _lazy_ctor("fedlearn.personalization.pfedgraph", "PFedGraphStrategy"),
    "pfedgraphstrategy": _lazy_ctor("fedlearn.personalization.pfedgraph", "PFedGraphStrategy"),
    "feddrift": _lazy_ctor("fedlearn.personalization.feddrift", "FedDriftStrategy"),
    "feddriftstrategy": _lazy_ctor("fedlearn.personalization.feddrift", "FedDriftStrategy"),
    "fedctta": _lazy_ctor("fedlearn.personalization.fedtta", "FedCTTAStrategy"),
    "fedtta": _lazy_ctor("fedlearn.personalization.fedtta", "FedCTTAStrategy"),
    "fedcttastrategy": _lazy_ctor("fedlearn.personalization.fedtta", "FedCTTAStrategy"),
}


def _normalize(name: str) -> str:
    return str(name).lower().replace("-", "").replace("_", "")


def create_strategy(name: str, **kwargs) -> Strategy:
    """Instantiate the strategy registered under ``name`` with ``kwargs``.

    Raises:
        ValueError: if ``name`` is not registered.
    """
    key = _normalize(name)
    ctor = STRATEGY_REGISTRY.get(key)
    if ctor is None:
        available = ", ".join(sorted(STRATEGY_REGISTRY)) or "(none)"
        raise ValueError(f"Unknown strategy {name!r}; available: {available}")
    return ctor(**kwargs)
