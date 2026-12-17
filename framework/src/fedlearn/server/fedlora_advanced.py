"""Advanced Federated LoRA aggregation strategies.

Implements three heterogeneous / subspace-orthogonal federated LoRA strategies:
  1. ``FLoRAStrategy`` (Wang et al., NeurIPS 2024): noise-free heterogeneous-rank
     LoRA stacking (``B_stack @ A_stack``) eliminating cross-term and zero-padding bias.
  2. ``FlexLoRAStrategy`` (Bai et al., 2024): SVD reconstruction and per-client
     capability rank redistribution from merged LoRA deltas.
  3. ``FedSVDStrategy`` (Lee et al., NeurIPS 2025): adaptive SVD orthogonalization
     prior to L2 clipping and calibrated Gaussian DP perturbation, with privacy accounting.

Uses NumPy linear algebra and conforms to ``Strategy``.
"""
from __future__ import annotations

import logging
import math
from collections import OrderedDict
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

from fedlearn.privacy.dp_accountant import (
    compute_rdp,
    get_epsilon,
    required_noise_multiplier,
)
from fedlearn.privacy.dp_mechanism import ADJACENCY_SENSITIVITY_FACTOR
from fedlearn.privacy.gdp_accountant import (
    gdp_epsilon,
    gdp_required_noise_multiplier,
)
from fedlearn.server._update_normalize import normalize_updates
from fedlearn.server.strategy import FedAvgAggregator, Strategy

log = logging.getLogger(__name__)

_NORM_EPS = 1e-12
_ZERO_SV_EPS = 1e-30
_MAX_SAMPLES = FedAvgAggregator.MAX_SAMPLES


def _is_lora_a_key(key: str) -> bool:
    parts = key.split(".")
    return "lora_A" in parts


def _is_lora_b_key(key: str) -> bool:
    parts = key.split(".")
    return "lora_B" in parts


def _pair_lora_keys(keys: Iterable[str]) -> Tuple[List[Tuple[str, str]], List[str]]:
    """Pair ``lora_A`` and ``lora_B`` keys and return ``(pairs, non_lora_keys)``."""
    key_list = list(keys)
    key_set = set(key_list)
    pairs: List[Tuple[str, str]] = []
    paired: set[str] = set()

    for key in key_list:
        if _is_lora_a_key(key):
            parts = key.split(".")
            idx = parts.index("lora_A")
            b_parts = list(parts)
            b_parts[idx] = "lora_B"
            b_key = ".".join(b_parts)
            if b_key not in key_set:
                raise ValueError(
                    f"Unmatched LoRA A key {key!r}: expected paired key {b_key!r}"
                )
            pairs.append((key, b_key))
            paired.add(key)
            paired.add(b_key)

    for key in key_list:
        if _is_lora_b_key(key) and key not in paired:
            raise ValueError(f"Unmatched LoRA B key {key!r}: missing corresponding lora_A key")

    non_lora = [k for k in key_list if k not in paired]
    return pairs, non_lora


def _to_numpy(value: object) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        arr = value.detach().cpu().numpy()
    else:
        arr = np.asarray(value)
    return np.asarray(arr, dtype=np.float64)


def _infer_device(updates: Sequence[Tuple[Optional[str], Mapping[str, object], int]]) -> torch.device:
    for _cid, params, _n in updates:
        for tensor in params.values():
            if isinstance(tensor, torch.Tensor):
                return tensor.device
    return torch.device("cpu")


def _to_torch(arr: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)).to(device=device)


def _sanitized_updates(
    results: Sequence[tuple],
    *,
    weighted: bool = True,
) -> Tuple[List[Tuple[Optional[str], Dict[str, np.ndarray], int]], List[float], torch.device]:
    """Normalize updates, enforce finiteness/positive sample counts, and compute weights."""
    normalized = normalize_updates(list(results))
    device = _infer_device(normalized)
    sanitized: List[Tuple[Optional[str], Dict[str, np.ndarray], int]] = []

    for cid, params, num_examples in normalized:
        if isinstance(num_examples, bool) or int(num_examples) <= 0:
            continue
        n_clamped = min(int(num_examples), _MAX_SAMPLES)
        np_params: Dict[str, np.ndarray] = {}
        for key, val in params.items():
            arr = _to_numpy(val)
            if not np.isfinite(arr).all():
                raise ValueError(
                    f"Client {cid} update contains non-finite values (NaN or Inf) in parameter {key!r}"
                )
            np_params[key] = arr
        sanitized.append((cid, np_params, n_clamped))

    if not sanitized:
        raise ValueError("No valid client updates after sanitization (require num_examples > 0)")

    if weighted:
        total_examples = float(sum(n for _cid, _p, n in sanitized))
        weights = [float(n) / total_examples for _cid, _p, n in sanitized]
    else:
        weights = [1.0 / float(len(sanitized))] * len(sanitized)

    return sanitized, weights, device


def _validate_lora_pair_arrays(
    a_arr: np.ndarray,
    b_arr: np.ndarray,
    *,
    a_key: str,
    b_key: str,
    expected_out_dim: Optional[int] = None,
    expected_in_dim: Optional[int] = None,
) -> int:
    if a_arr.ndim != 2 or b_arr.ndim != 2:
        raise ValueError(
            f"LoRA pair ({a_key!r}, {b_key!r}) must be 2D matrices, got {a_arr.shape} and {b_arr.shape}"
        )
    r_a, d_in = a_arr.shape
    d_out, r_b = b_arr.shape
    if r_a != r_b or r_a < 1:
        raise ValueError(
            f"LoRA rank mismatch for ({a_key!r}, {b_key!r}): B is {b_arr.shape}, A is {a_arr.shape}"
        )
    if expected_out_dim is not None and d_out != expected_out_dim:
        raise ValueError(
            f"LoRA output dimension mismatch for {b_key!r}: expected {expected_out_dim}, got {d_out}"
        )
    if expected_in_dim is not None and d_in != expected_in_dim:
        raise ValueError(
            f"LoRA input dimension mismatch for {a_key!r}: expected {expected_in_dim}, got {d_in}"
        )
    return int(r_a)


def _aggregate_non_lora_keys(
    sanitized: Sequence[Tuple[Optional[str], Dict[str, np.ndarray], int]],
    weights: Sequence[float],
    keys: Sequence[str],
) -> Dict[str, np.ndarray]:
    out: Dict[str, np.ndarray] = {}
    for key in keys:
        total_w = 0.0
        acc: Optional[np.ndarray] = None
        for (_cid, params, _n), w in zip(sanitized, weights):
            if key not in params:
                continue
            arr = params[key]
            if acc is None:
                acc = np.zeros_like(arr, dtype=np.float64)
            elif arr.shape != acc.shape:
                raise ValueError(
                    f"Shape mismatch for non-LoRA parameter {key!r}: expected {acc.shape}, got {arr.shape}"
                )
            acc += w * arr
            total_w += w
        if acc is not None and total_w > 0.0:
            out[key] = acc / total_w
    return out


def fold_lora_delta(
    lora_b: object,
    lora_a: object,
    *,
    scaling: float = 1.0,
) -> np.ndarray:
    """Compute the dense LoRA update ``scaling * (B @ A)``."""
    b_arr = _to_numpy(lora_b)
    a_arr = _to_numpy(lora_a)
    if b_arr.ndim != 2 or a_arr.ndim != 2 or b_arr.shape[1] != a_arr.shape[0]:
        raise ValueError(f"Incompatible LoRA shapes for folding: B={b_arr.shape}, A={a_arr.shape}")
    return float(scaling) * (b_arr @ a_arr)


def svd_factorize_delta(
    delta_w: np.ndarray,
    target_rank: int,
    *,
    factor_split: str = "symmetric",
) -> Tuple[np.ndarray, np.ndarray]:
    """Factor a dense matrix ``delta_w`` into rank-``target_rank`` ``(B, A)`` via thin SVD."""
    if isinstance(target_rank, bool) or int(target_rank) < 1:
        raise ValueError(f"target_rank must be >= 1, got {target_rank!r}")
    if factor_split not in ("symmetric", "left"):
        raise ValueError(f"factor_split must be 'symmetric' or 'left', got {factor_split!r}")

    r = int(target_rank)
    d_out, d_in = delta_w.shape
    u, s, vt = np.linalg.svd(np.asarray(delta_w, dtype=np.float64), full_matrices=False)
    r_eff = min(r, s.shape[0])

    u_r = u[:, :r_eff]
    s_r = s[:r_eff]
    vt_r = vt[:r_eff, :]

    if factor_split == "left":
        b_eff = u_r * s_r[np.newaxis, :]
        a_eff = vt_r
    else:
        sqrt_s = np.sqrt(np.maximum(s_r, 0.0))
        b_eff = u_r * sqrt_s[np.newaxis, :]
        a_eff = sqrt_s[:, np.newaxis] * vt_r

    if r_eff == r:
        return b_eff, a_eff

    b_pad = np.zeros((d_out, r), dtype=np.float64)
    a_pad = np.zeros((r, d_in), dtype=np.float64)
    b_pad[:, :r_eff] = b_eff
    a_pad[:r_eff, :] = a_eff
    return b_pad, a_pad


def compress_lora_pair(
    lora_b: object,
    lora_a: object,
    target_rank: int,
    *,
    factor_split: str = "symmetric",
    scaling: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fold ``scaling * (B @ A)`` and re-project to ``target_rank`` via thin SVD."""
    delta_w = fold_lora_delta(lora_b, lora_a, scaling=scaling)
    return svd_factorize_delta(delta_w, target_rank, factor_split=factor_split)


def fold_adapter_weights(
    adapter_params: Mapping[str, object],
    *,
    lora_alpha: Optional[float] = None,
) -> OrderedDict[str, torch.Tensor]:
    """Fold every ``(lora_A, lora_B)`` pair into dense ``<prefix>.delta_weight`` tensors."""
    pairs, non_lora = _pair_lora_keys(adapter_params.keys())
    device = torch.device("cpu")
    for val in adapter_params.values():
        if isinstance(val, torch.Tensor):
            device = val.device
            break

    folded: OrderedDict[str, torch.Tensor] = OrderedDict()
    for a_key, b_key in pairs:
        a_arr = _to_numpy(adapter_params[a_key])
        b_arr = _to_numpy(adapter_params[b_key])
        rank = _validate_lora_pair_arrays(a_arr, b_arr, a_key=a_key, b_key=b_key)
        scale = (float(lora_alpha) / float(rank)) if lora_alpha is not None else 1.0
        delta = fold_lora_delta(b_arr, a_arr, scaling=scale)
        parts = a_key.split(".")
        idx = parts.index("lora_A")
        prefix = ".".join(parts[:idx])
        delta_key = f"{prefix}.delta_weight" if prefix else "delta_weight"
        folded[delta_key] = _to_torch(delta, device)

    for key in non_lora:
        folded[key] = _to_torch(_to_numpy(adapter_params[key]), device)
    return folded


def _resolve_initial_dimensions(
    initial_parameters: Mapping[str, object],
) -> Tuple[List[Tuple[str, str]], List[str], Dict[str, Tuple[int, int]]]:
    pairs, non_lora = _pair_lora_keys(initial_parameters.keys())
    dims: Dict[str, Tuple[int, int]] = {}
    for a_key, b_key in pairs:
        a_arr = _to_numpy(initial_parameters[a_key])
        b_arr = _to_numpy(initial_parameters[b_key])
        _validate_lora_pair_arrays(a_arr, b_arr, a_key=a_key, b_key=b_key)
        dims[a_key] = (b_arr.shape[0], a_arr.shape[1])
    return pairs, non_lora, dims


class FLoRAStrategy(Strategy):
    """FLoRA: Noise-free heterogeneous-rank stacking (Wang et al., NeurIPS 2024).

    Aggregates client LoRA pairs ``(A_k, B_k)`` of arbitrary heterogeneous ranks ``r_k``
    without zero-padding or cross-term aggregation noise:

        ``B_stack = [w_1 B_1, ..., w_K B_K]``, ``A_stack = [A_1; ...; A_K]``

    preserving ``B_stack @ A_stack == sum_k w_k * (B_k @ A_k)`` exactly.
    """

    def __init__(
        self,
        initial_parameters: OrderedDict[str, torch.Tensor],
        evaluate_fn: Optional[Callable] = None,
        min_fit_clients: int = 1,
        clients_per_round: Optional[int] = None,
        *,
        weighted: bool = True,
        weight_placement: str = "B",
        lora_alpha: Optional[float] = None,
        max_stacked_rank: Optional[int] = None,
        svd_factor_split: str = "symmetric",
    ) -> None:
        if weight_placement not in ("B", "symmetric"):
            raise ValueError(
                f"weight_placement must be 'B' or 'symmetric', got {weight_placement!r}"
            )
        if max_stacked_rank is not None and (isinstance(max_stacked_rank, bool) or int(max_stacked_rank) < 1):
            raise ValueError(f"max_stacked_rank must be >= 1, got {max_stacked_rank!r}")
        if lora_alpha is not None and (not math.isfinite(float(lora_alpha)) or float(lora_alpha) <= 0.0):
            raise ValueError(f"lora_alpha must be positive and finite, got {lora_alpha!r}")

        self.initial_parameters = initial_parameters
        self.evaluate_fn = evaluate_fn
        self.min_fit_clients = int(min_fit_clients)
        self.clients_per_round = (
            int(clients_per_round) if clients_per_round is not None else int(min_fit_clients)
        )
        self.weighted = bool(weighted)
        self.weight_placement = weight_placement
        self.lora_alpha = None if lora_alpha is None else float(lora_alpha)
        self.max_stacked_rank = None if max_stacked_rank is None else int(max_stacked_rank)
        self.svd_factor_split = svd_factor_split

        self._pairs, self._non_lora, self._pair_dims = _resolve_initial_dimensions(
            initial_parameters
        )
        self._allowed_keys = set(initial_parameters.keys())
        self.last_stacked_ranks: Dict[str, int] = {}

    def initialize_parameters(self) -> Optional[OrderedDict[str, torch.Tensor]]:
        return self.initial_parameters

    def aggregate_fit(
        self,
        server_round: int,
        results: list,
    ) -> Optional[OrderedDict[str, torch.Tensor]]:
        if not results:
            return None

        sanitized, weights, device = _sanitized_updates(results, weighted=self.weighted)
        for cid, params, _n in sanitized:
            extra = set(params.keys()) - self._allowed_keys
            if extra:
                raise ValueError(
                    f"FLoRAStrategy client {cid} sent unknown keys outside initial_parameters: {sorted(extra)}"
                )

        aggregated: OrderedDict[str, torch.Tensor] = OrderedDict()
        self.last_stacked_ranks = {}

        for a_key, b_key in self._pairs:
            d_out, d_in = self._pair_dims[a_key]
            b_blocks: List[np.ndarray] = []
            a_blocks: List[np.ndarray] = []

            for cid, params, _n in sanitized:
                if a_key not in params or b_key not in params:
                    raise ValueError(
                        f"FLoRAStrategy client {cid} missing LoRA pair ({a_key!r}, {b_key!r})"
                    )
            for (_cid, params, _n), w in zip(sanitized, weights):
                a_arr = params[a_key]
                b_arr = params[b_key]
                rank = _validate_lora_pair_arrays(
                    a_arr,
                    b_arr,
                    a_key=a_key,
                    b_key=b_key,
                    expected_out_dim=d_out,
                    expected_in_dim=d_in,
                )
                alpha_scale = (self.lora_alpha / float(rank)) if self.lora_alpha is not None else 1.0
                eff_w = w * alpha_scale
                if self.weight_placement == "B":
                    b_blocks.append(eff_w * b_arr)
                    a_blocks.append(a_arr)
                else:
                    sqrt_w = math.sqrt(eff_w)
                    b_blocks.append(sqrt_w * b_arr)
                    a_blocks.append(sqrt_w * a_arr)

            b_stack = np.hstack(b_blocks)
            a_stack = np.vstack(a_blocks)
            if self.max_stacked_rank is not None and a_stack.shape[0] > self.max_stacked_rank:
                b_stack, a_stack = compress_lora_pair(
                    b_stack,
                    a_stack,
                    self.max_stacked_rank,
                    factor_split=self.svd_factor_split,
                )

            self.last_stacked_ranks[a_key] = int(a_stack.shape[0])
            aggregated[a_key] = _to_torch(a_stack, device)
            aggregated[b_key] = _to_torch(b_stack, device)

        non_lora_agg = _aggregate_non_lora_keys(sanitized, weights, self._non_lora)
        for key, arr in non_lora_agg.items():
            aggregated[key] = _to_torch(arr, device)

        return aggregated

    def fold_adapters(
        self,
        params: Mapping[str, object],
        *,
        lora_alpha: Optional[float] = None,
    ) -> OrderedDict[str, torch.Tensor]:
        """Fold stacked LoRA pairs into dense delta matrices.

        Note: ``aggregate_fit`` already folds ``self.lora_alpha / r_k`` into stacked weights
        when ``self.lora_alpha`` is set, so ``lora_alpha`` defaults to ``None`` here.
        """
        return fold_adapter_weights(params, lora_alpha=lora_alpha)

    def project_adapters(
        self,
        params: Mapping[str, object],
        target_rank: int,
        *,
        factor_split: Optional[str] = None,
    ) -> OrderedDict[str, torch.Tensor]:
        """Project stacked LoRA pairs down to ``target_rank`` via SVD."""
        split = self.svd_factor_split if factor_split is None else factor_split
        pairs, non_lora = _pair_lora_keys(params.keys())
        device = torch.device("cpu")
        for val in params.values():
            if isinstance(val, torch.Tensor):
                device = val.device
                break

        projected: OrderedDict[str, torch.Tensor] = OrderedDict()
        for a_key, b_key in pairs:
            b_proj, a_proj = compress_lora_pair(
                params[b_key],
                params[a_key],
                target_rank,
                factor_split=split,
            )
            projected[a_key] = _to_torch(a_proj, device)
            projected[b_key] = _to_torch(b_proj, device)
        for key in non_lora:
            projected[key] = _to_torch(_to_numpy(params[key]), device)
        return projected

    def evaluate(
        self,
        server_round: int,
        parameters: OrderedDict[str, torch.Tensor],
    ) -> Optional[Tuple[float, dict]]:
        if self.evaluate_fn is None:
            return None
        loss, metrics = self.evaluate_fn(server_round, parameters)
        log.info("FLoRAStrategy eval round=%d loss=%.4f metrics=%s", server_round, loss, metrics)
        return loss, metrics


class FlexLoRAStrategy(Strategy):
    """FlexLoRA: SVD rank redistribution per client capability (Bai et al., 2024).

    Reconstructs the weighted global LoRA delta ``sum_k w_k * (B_k @ A_k)``, decomposes
    it with NumPy SVD, and distributes rank-adapted ``(B_i, A_i)`` factors tailored to
    each client's target rank ``r_i`` via ``redistribute_for_client``.
    """

    def __init__(
        self,
        initial_parameters: OrderedDict[str, torch.Tensor],
        evaluate_fn: Optional[Callable] = None,
        min_fit_clients: int = 1,
        clients_per_round: Optional[int] = None,
        *,
        client_ranks: Optional[Mapping[str, int]] = None,
        default_rank: Optional[int] = None,
        global_rank: Optional[int] = None,
        weighted: bool = True,
        factor_split: str = "symmetric",
        lora_alpha: Optional[float] = None,
    ) -> None:
        if factor_split not in ("symmetric", "left"):
            raise ValueError(f"factor_split must be 'symmetric' or 'left', got {factor_split!r}")
        if default_rank is not None and (isinstance(default_rank, bool) or int(default_rank) < 1):
            raise ValueError(f"default_rank must be >= 1, got {default_rank!r}")
        if global_rank is not None and (isinstance(global_rank, bool) or int(global_rank) < 1):
            raise ValueError(f"global_rank must be >= 1, got {global_rank!r}")
        if lora_alpha is not None and (not math.isfinite(float(lora_alpha)) or float(lora_alpha) <= 0.0):
            raise ValueError(f"lora_alpha must be positive and finite, got {lora_alpha!r}")

        self.initial_parameters = initial_parameters
        self.evaluate_fn = evaluate_fn
        self.min_fit_clients = int(min_fit_clients)
        self.clients_per_round = (
            int(clients_per_round) if clients_per_round is not None else int(min_fit_clients)
        )
        self.client_ranks: Dict[str, int] = {
            str(cid): int(rank) for cid, rank in (client_ranks or {}).items()
        }
        for cid, rank in self.client_ranks.items():
            if rank < 1:
                raise ValueError(f"client_ranks[{cid!r}] must be >= 1, got {rank}")

        self.default_rank = None if default_rank is None else int(default_rank)
        self.global_rank = None if global_rank is None else int(global_rank)
        self.weighted = bool(weighted)
        self.factor_split = factor_split
        self.lora_alpha = None if lora_alpha is None else float(lora_alpha)

        self._pairs, self._non_lora, self._pair_dims = _resolve_initial_dimensions(
            initial_parameters
        )
        self._allowed_keys = set(initial_parameters.keys())
        self._device = torch.device("cpu")
        for val in initial_parameters.values():
            if isinstance(val, torch.Tensor):
                self._device = val.device
                break

        self.observed_client_ranks: Dict[str, int] = {}
        self.latest_merged_deltas: Dict[str, np.ndarray] = {}
        self.latest_svd_factors: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self._latest_non_lora: Dict[str, np.ndarray] = {
            k: _to_numpy(initial_parameters[k]) for k in self._non_lora
        }
        self._last_global_rank = (
            int(initial_parameters[self._pairs[0][0]].shape[0])
            if self._pairs
            else (self.default_rank or 1)
        )

    def initialize_parameters(self) -> Optional[OrderedDict[str, torch.Tensor]]:
        return self.initial_parameters

    def aggregate_fit(
        self,
        server_round: int,
        results: list,
    ) -> Optional[OrderedDict[str, torch.Tensor]]:
        if not results:
            return None

        sanitized, weights, device = _sanitized_updates(results, weighted=self.weighted)
        self._device = device

        for cid, params, _n in sanitized:
            extra = set(params.keys()) - self._allowed_keys
            if extra:
                raise ValueError(
                    f"FlexLoRAStrategy client {cid} sent unknown keys outside initial_parameters: {sorted(extra)}"
                )

        max_observed_rank = 1
        self.latest_merged_deltas = {}
        self.latest_svd_factors = {}

        for a_key, b_key in self._pairs:
            d_out, d_in = self._pair_dims[a_key]
            merged = np.zeros((d_out, d_in), dtype=np.float64)

            for (cid, params, _n), w in zip(sanitized, weights):
                if a_key not in params or b_key not in params:
                    raise ValueError(
                        f"FlexLoRAStrategy client {cid} missing LoRA pair ({a_key!r}, {b_key!r})"
                    )
                a_arr = params[a_key]
                b_arr = params[b_key]
                rank = _validate_lora_pair_arrays(
                    a_arr,
                    b_arr,
                    a_key=a_key,
                    b_key=b_key,
                    expected_out_dim=d_out,
                    expected_in_dim=d_in,
                )
                if cid is not None:
                    self.observed_client_ranks[str(cid)] = rank
                max_observed_rank = max(max_observed_rank, rank)
                scale = (self.lora_alpha / float(rank)) if self.lora_alpha is not None else 1.0
                merged += (w * scale) * (b_arr @ a_arr)

            u, s, vt = np.linalg.svd(merged, full_matrices=False)
            self.latest_merged_deltas[a_key] = merged
            self.latest_svd_factors[a_key] = (u, s, vt)

        self._latest_non_lora = _aggregate_non_lora_keys(sanitized, weights, self._non_lora)
        target_global_rank = self.global_rank or self.default_rank or max_observed_rank
        self._last_global_rank = target_global_rank
        return self._reconstruct_for_rank(target_global_rank, device=device)

    def _reconstruct_for_rank(
        self,
        target_rank: int,
        *,
        device: Optional[torch.device] = None,
    ) -> OrderedDict[str, torch.Tensor]:
        if isinstance(target_rank, bool) or int(target_rank) < 1:
            raise ValueError(f"target_rank must be >= 1, got {target_rank!r}")
        r = int(target_rank)
        out_device = self._device if device is None else device
        out: OrderedDict[str, torch.Tensor] = OrderedDict()

        for a_key, b_key in self._pairs:
            d_out, d_in = self._pair_dims[a_key]
            if a_key in self.latest_svd_factors:
                u, s, vt = self.latest_svd_factors[a_key]
                r_eff = min(r, s.shape[0])
                u_r = u[:, :r_eff]
                s_r = s[:r_eff]
                vt_r = vt[:r_eff, :]
                scale_back = (float(r) / self.lora_alpha) if self.lora_alpha is not None else 1.0
                if self.factor_split == "left":
                    b_eff = (u_r * s_r[np.newaxis, :]) * scale_back
                    a_eff = vt_r
                else:
                    sqrt_s = np.sqrt(np.maximum(s_r, 0.0) * scale_back)
                    b_eff = u_r * sqrt_s[np.newaxis, :]
                    a_eff = sqrt_s[:, np.newaxis] * vt_r
                if r_eff < r:
                    b_mat = np.zeros((d_out, r), dtype=np.float64)
                    a_mat = np.zeros((r, d_in), dtype=np.float64)
                    b_mat[:, :r_eff] = b_eff
                    a_mat[:r_eff, :] = a_eff
                else:
                    b_mat, a_mat = b_eff, a_eff
            else:
                delta = fold_lora_delta(
                    self.initial_parameters[b_key],
                    self.initial_parameters[a_key],
                )
                scale_back = (float(r) / self.lora_alpha) if self.lora_alpha is not None else 1.0
                b_mat, a_mat = svd_factorize_delta(
                    delta * scale_back, r, factor_split=self.factor_split
                )

            out[a_key] = _to_torch(a_mat, out_device)
            out[b_key] = _to_torch(b_mat, out_device)

        for key in self._non_lora:
            if key in self._latest_non_lora:
                out[key] = _to_torch(self._latest_non_lora[key], out_device)
            elif key in self.initial_parameters:
                out[key] = _to_torch(_to_numpy(self.initial_parameters[key]), out_device)
        return out

    def redistribute_for_client(
        self,
        client_id: str,
        *,
        target_rank: Optional[int] = None,
    ) -> OrderedDict[str, torch.Tensor]:
        """Return rank-adapted ``(A_i, B_i)`` factors tailored to ``client_id``'s capability."""
        rank = (
            target_rank
            if target_rank is not None
            else self.client_ranks.get(
                client_id,
                self.observed_client_ranks.get(
                    client_id, self.default_rank or self._last_global_rank
                ),
            )
        )
        return self._reconstruct_for_rank(rank)

    def redistribute_all(
        self,
        client_ranks: Optional[Mapping[str, int]] = None,
    ) -> Dict[str, OrderedDict[str, torch.Tensor]]:
        """Generate rank-adapted parameter dicts for all known or specified clients."""
        merged_ranks: Dict[str, int] = dict(self.observed_client_ranks)
        merged_ranks.update(self.client_ranks)
        if client_ranks is not None:
            merged_ranks.update({str(k): int(v) for k, v in client_ranks.items()})
        return {
            cid: self.redistribute_for_client(cid, target_rank=rank)
            for cid, rank in merged_ranks.items()
        }

    def evaluate(
        self,
        server_round: int,
        parameters: OrderedDict[str, torch.Tensor],
    ) -> Optional[Tuple[float, dict]]:
        if self.evaluate_fn is None:
            return None
        loss, metrics = self.evaluate_fn(server_round, parameters)
        log.info("FlexLoRAStrategy eval round=%d loss=%.4f metrics=%s", server_round, loss, metrics)
        return loss, metrics


def _select_adaptive_rank(
    singular_values: np.ndarray,
    *,
    svd_rank: Optional[int],
    energy_threshold: Optional[float],
) -> int:
    max_r = int(singular_values.shape[0])
    if max_r == 0:
        return 0
    energies = np.square(singular_values)
    total_energy = float(np.sum(energies))
    if total_energy <= _ZERO_SV_EPS:
        return min(int(svd_rank), max_r) if svd_rank is not None else max_r

    if energy_threshold is not None:
        cumulative = np.cumsum(energies) / total_energy
        hits = np.nonzero(cumulative >= float(energy_threshold) - 1e-12)[0]
        rank = int(hits[0]) + 1 if hits.size > 0 else max_r
    else:
        rank = max_r

    if svd_rank is not None:
        rank = min(rank, int(svd_rank))
    return max(1, min(rank, max_r))


def _orthonormal_columns_from_cohort_2d(
    deltas: Sequence[np.ndarray],
    *,
    svd_rank: Optional[int],
    energy_threshold: Optional[float],
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract orthonormal left/right principal bases ``(U_k, V_k)`` for 2D LoRA deltas."""
    m, n = deltas[0].shape
    stacked_left = np.hstack(deltas)
    stacked_right = np.hstack([d.T for d in deltas])

    u_full, s_left, _ = np.linalg.svd(stacked_left, full_matrices=False)
    v_full, s_right, _ = np.linalg.svd(stacked_right, full_matrices=False)

    k_left = _select_adaptive_rank(s_left, svd_rank=svd_rank, energy_threshold=energy_threshold)
    k_right = _select_adaptive_rank(s_right, svd_rank=svd_rank, energy_threshold=energy_threshold)

    if float(np.sum(np.square(s_left))) <= _ZERO_SV_EPS:
        u_k = np.eye(m, k_left, dtype=np.float64)
    else:
        u_k = u_full[:, :k_left]

    if float(np.sum(np.square(s_right))) <= _ZERO_SV_EPS:
        v_k = np.eye(n, k_right, dtype=np.float64)
    else:
        v_k = v_full[:, :k_right]

    return u_k, v_k


def _orthonormal_basis_from_cohort_flat(
    deltas: Sequence[np.ndarray],
    *,
    svd_rank: Optional[int],
    energy_threshold: Optional[float],
) -> np.ndarray:
    """Extract orthonormal subspace basis ``B_k`` (shape ``[d, k]``) for non-2D deltas."""
    flat = np.vstack([d.reshape(1, -1) for d in deltas])
    d = flat.shape[1]
    _u, s, vt = np.linalg.svd(flat, full_matrices=False)
    k = _select_adaptive_rank(s, svd_rank=svd_rank, energy_threshold=energy_threshold)
    if float(np.sum(np.square(s))) <= _ZERO_SV_EPS:
        return np.eye(d, k, dtype=np.float64)
    return vt[:k, :].T


class FedSVDStrategy(Strategy):
    """FedSVD: Adaptive SVD orthogonalization before DP clipping/noising (Lee et al., NeurIPS 2025).

    Extracts orthonormal principal components via NumPy SVD on LoRA parameter updates prior
    to joint L2 clipping and calibrated Gaussian DP perturbation inside the signal subspace,
    reducing injected noise variance relative to ambient-space DP while maintaining RDP/GDP
    privacy accounting.
    """

    def __init__(
        self,
        initial_parameters: OrderedDict[str, torch.Tensor],
        evaluate_fn: Optional[Callable] = None,
        min_fit_clients: int = 1,
        clients_per_round: Optional[int] = None,
        *,
        svd_rank: Optional[int] = None,
        energy_threshold: Optional[float] = 0.99,
        freeze_lora_A: bool = False,
        dp_enabled: bool = True,
        dp_clip_norm: float = 1.0,
        dp_noise_multiplier: Optional[float] = None,
        dp_seed: Optional[int] = None,
        dp_target_epsilon: Optional[float] = None,
        dp_delta: Optional[float] = None,
        dp_num_clients: Optional[int] = None,
        dp_rounds: Optional[int] = None,
        dp_adjacency: str = "add_remove",
        dp_accountant: str = "rdp",
    ) -> None:
        if svd_rank is not None and (isinstance(svd_rank, bool) or int(svd_rank) < 1):
            raise ValueError(f"svd_rank must be >= 1, got {svd_rank!r}")
        if energy_threshold is not None and (
            not math.isfinite(float(energy_threshold)) or not (0.0 < float(energy_threshold) <= 1.0)
        ):
            raise ValueError(
                f"energy_threshold must be in (0.0, 1.0], got {energy_threshold!r}"
            )

        self.initial_parameters = initial_parameters
        self.evaluate_fn = evaluate_fn
        self.min_fit_clients = int(min_fit_clients)
        self._explicit_clients_per_round = clients_per_round is not None
        self.clients_per_round = (
            int(clients_per_round) if clients_per_round is not None else int(min_fit_clients)
        )
        self.svd_rank = None if svd_rank is None else int(svd_rank)
        self.energy_threshold = None if energy_threshold is None else float(energy_threshold)
        self.freeze_lora_A = bool(freeze_lora_A)

        self.dp_enabled = bool(dp_enabled)
        self.dp_clip_norm = float(dp_clip_norm)
        self.dp_noise_multiplier = (
            None if dp_noise_multiplier is None else float(dp_noise_multiplier)
        )
        self.dp_seed = None if dp_seed is None else int(dp_seed)
        self.dp_target_epsilon = (
            None if dp_target_epsilon is None else float(dp_target_epsilon)
        )
        self.dp_delta = None if dp_delta is None else float(dp_delta)
        self.dp_num_clients = None if dp_num_clients is None else int(dp_num_clients)
        self.dp_rounds = None if dp_rounds is None else int(dp_rounds)
        self.dp_adjacency = dp_adjacency
        self.dp_accountant = dp_accountant
        self.dp_accounted_epsilon: Optional[float] = None
        self.dp_q: Optional[float] = None
        self.epsilon_spent: Optional[float] = None
        self.rounds_executed: int = 0
        self.privacy_history: List[Dict[str, object]] = []
        self.last_svd_stats: Dict[str, object] = {}

        if self.dp_enabled:
            self._configure_dp()

        self._frozen_a: OrderedDict[str, torch.Tensor] = (
            OrderedDict((k, v.clone()) for k, v in initial_parameters.items() if _is_lora_a_key(k))
            if self.freeze_lora_A
            else OrderedDict()
        )
        self._global: Dict[str, np.ndarray] = {
            k: _to_numpy(v) for k, v in initial_parameters.items()
        }
        self._allowed_keys = set(initial_parameters.keys())
        self._rng = (
            np.random.default_rng(self.dp_seed)
            if self.dp_seed is not None
            else np.random.default_rng()
        )

    def _configure_dp(self) -> None:
        if not math.isfinite(self.dp_clip_norm) or self.dp_clip_norm <= 0.0:
            raise ValueError(f"dp_clip_norm must be finite and > 0, got {self.dp_clip_norm!r}")
        if self.dp_adjacency not in ADJACENCY_SENSITIVITY_FACTOR:
            raise ValueError(
                f"dp_adjacency must be one of {sorted(ADJACENCY_SENSITIVITY_FACTOR)}, "
                f"got {self.dp_adjacency!r}"
            )
        if self.dp_accountant not in ("rdp", "gdp"):
            raise ValueError(
                f"dp_accountant must be 'rdp' or 'gdp', got {self.dp_accountant!r}"
            )

        self.dp_q = (
            float(self.clients_per_round) / float(self.dp_num_clients)
            if self.dp_num_clients
            else 1.0
        )
        if self.dp_accountant == "gdp" and self.dp_q != 1.0:
            raise ValueError(
                f"dp_accountant='gdp' requires q=1.0 (got q={self.dp_q})"
            )

        if self.dp_target_epsilon is not None and self.dp_noise_multiplier is not None:
            raise ValueError(
                "Give either dp_noise_multiplier or dp_target_epsilon, not both"
            )
        if self.dp_target_epsilon is not None:
            if self.dp_delta is None or self.dp_rounds is None:
                raise ValueError(
                    "dp_target_epsilon requires dp_delta and dp_rounds"
                )
            if self.dp_accountant == "gdp":
                self.dp_noise_multiplier = float(
                    gdp_required_noise_multiplier(
                        self.dp_target_epsilon, self.dp_rounds, self.dp_delta
                    )
                )
            else:
                self.dp_noise_multiplier = float(
                    required_noise_multiplier(
                        self.dp_target_epsilon, self.dp_q, self.dp_rounds, self.dp_delta
                    )
                )
        elif self.dp_noise_multiplier is None:
            self.dp_noise_multiplier = 1.0

        if not math.isfinite(self.dp_noise_multiplier) or self.dp_noise_multiplier < 0.0:
            raise ValueError(
                f"dp_noise_multiplier must be finite and >= 0, got {self.dp_noise_multiplier!r}"
            )

        if self.dp_delta is not None and self.dp_rounds is not None:
            self.dp_accounted_epsilon = self._compute_epsilon(self.dp_rounds)

    def _compute_epsilon(self, steps: int) -> float:
        assert self.dp_delta is not None
        assert self.dp_noise_multiplier is not None
        assert self.dp_q is not None
        if self.dp_noise_multiplier <= 0.0:
            return math.inf
        if self.dp_accountant == "gdp":
            return float(gdp_epsilon(self.dp_noise_multiplier, steps, self.dp_delta))
        return float(
            get_epsilon(
                compute_rdp(self.dp_q, self.dp_noise_multiplier, steps),
                self.dp_delta,
            )[0]
        )

    def initialize_parameters(self) -> Optional[OrderedDict[str, torch.Tensor]]:
        return self.initial_parameters

    def aggregate_fit(
        self,
        server_round: int,
        results: list,
    ) -> Optional[OrderedDict[str, torch.Tensor]]:
        if not results:
            return None

        sanitized, _weights, device = _sanitized_updates(results, weighted=False)
        n = len(sanitized)
        if self.dp_enabled and self._explicit_clients_per_round and n != self.clients_per_round:
            raise ValueError(
                f"received {n} updates but clients_per_round is {self.clients_per_round}; "
                "cohort size mismatch alters DP sensitivity"
            )

        for cid, params, _num in sanitized:
            extra = set(params.keys()) - self._allowed_keys
            if extra:
                raise ValueError(
                    f"FedSVDStrategy client {cid} sent unknown keys outside initial_parameters: {sorted(extra)}"
                )

        first_keys = [k for k in sanitized[0][1].keys() if k not in self._frozen_a]
        agg_keys = sorted(first_keys)
        if not agg_keys:
            raise ValueError("FedSVDStrategy requires at least one aggregatable parameter key")

        for cid, params, _num in sanitized:
            client_agg = sorted(k for k in params.keys() if k not in self._frozen_a)
            if client_agg != agg_keys:
                raise ValueError(
                    f"FedSVDStrategy client {cid} key mismatch: expected {agg_keys}, got {client_agg}"
                )
            for key in agg_keys:
                if params[key].shape != self._global[key].shape:
                    raise ValueError(
                        f"FedSVDStrategy shape mismatch for {key!r} from client {cid}: "
                        f"expected {self._global[key].shape}, got {params[key].shape}"
                    )

        # Compute per-client deltas relative to the current global reference.
        per_key_deltas: Dict[str, List[np.ndarray]] = {
            key: [params[key] - self._global[key] for _cid, params, _n in sanitized]
            for key in agg_keys
        }

        # Step 1: Extract orthogonal principal components via SVD and project client updates.
        bases: Dict[str, Tuple[str, Tuple[int, ...], Tuple[np.ndarray, ...]]] = {}
        projected_per_client: List[List[np.ndarray]] = [[] for _ in range(n)]
        per_key_ranks: Dict[str, Tuple[int, ...]] = {}
        ambient_dim = 0
        subspace_dim = 0

        for key in agg_keys:
            deltas = per_key_deltas[key]
            shape = self._global[key].shape
            ambient_dim += int(np.prod(shape))
            if len(shape) == 2:
                u_k, v_k = _orthonormal_columns_from_cohort_2d(
                    deltas,
                    svd_rank=self.svd_rank,
                    energy_threshold=self.energy_threshold,
                )
                bases[key] = ("2d", shape, (u_k, v_k))
                per_key_ranks[key] = (int(u_k.shape[1]), int(v_k.shape[1]))
                subspace_dim += int(u_k.shape[1] * v_k.shape[1])
                for i, d_mat in enumerate(deltas):
                    proj = (u_k.T @ d_mat @ v_k).reshape(-1)
                    projected_per_client[i].append(proj)
            else:
                basis = _orthonormal_basis_from_cohort_flat(
                    deltas,
                    svd_rank=self.svd_rank,
                    energy_threshold=self.energy_threshold,
                )
                bases[key] = ("flat", shape, (basis,))
                per_key_ranks[key] = (int(basis.shape[1]),)
                subspace_dim += int(basis.shape[1])
                for i, d_arr in enumerate(deltas):
                    proj = basis.T @ d_arr.reshape(-1)
                    projected_per_client[i].append(proj)

        # Step 2: Joint L2 clipping inside the orthogonal subspace.
        clipped_vectors: List[np.ndarray] = []
        for i in range(n):
            z_i = np.concatenate(projected_per_client[i], axis=0)
            if self.dp_enabled:
                z_norm = float(np.linalg.norm(z_i))
                scale = min(1.0, self.dp_clip_norm / (z_norm + _NORM_EPS))
                z_i = z_i * scale
            clipped_vectors.append(z_i)

        # Step 3: Uniform average + calibrated Gaussian DP perturbation in subspace.
        mean_z = np.mean(np.vstack(clipped_vectors), axis=0)
        noise_std = 0.0
        if self.dp_enabled:
            assert self.dp_noise_multiplier is not None
            c_adj = ADJACENCY_SENSITIVITY_FACTOR[self.dp_adjacency]
            noise_std = c_adj * self.dp_noise_multiplier * self.dp_clip_norm / float(n)
            if noise_std > 0.0:
                noise = self._rng.normal(loc=0.0, scale=noise_std, size=mean_z.shape[0])
                noisy_z = mean_z + noise
            else:
                noisy_z = mean_z
        else:
            noisy_z = mean_z

        # Step 4: Reconstruct parameter-space updates and advance global state.
        aggregated: OrderedDict[str, torch.Tensor] = OrderedDict()
        offset = 0
        for key in agg_keys:
            kind, shape, mats = bases[key]
            if kind == "2d":
                u_k, v_k = mats
                k_l, k_r = u_k.shape[1], v_k.shape[1]
                sz = k_l * k_r
                z_slice = noisy_z[offset : offset + sz].reshape((k_l, k_r))
                recon_delta = u_k @ z_slice @ v_k.T
            else:
                (basis,) = mats
                sz = basis.shape[1]
                z_slice = noisy_z[offset : offset + sz]
                recon_delta = (basis @ z_slice).reshape(shape)
            offset += sz
            updated = self._global[key] + recon_delta
            self._global[key] = updated
            aggregated[key] = _to_torch(updated, device)

        if self.freeze_lora_A:
            for key, frozen in self._frozen_a.items():
                aggregated[key] = frozen.clone().to(device=device)

        self.rounds_executed += 1
        if self.dp_enabled and self.dp_delta is not None:
            self.epsilon_spent = self._compute_epsilon(self.rounds_executed)
            self.privacy_history.append(
                {
                    "server_round": int(server_round),
                    "steps": self.rounds_executed,
                    "epsilon_spent": self.epsilon_spent,
                    "delta": self.dp_delta,
                    "noise_std_subspace": noise_std,
                }
            )

        self.last_svd_stats = {
            "server_round": int(server_round),
            "ambient_dim": ambient_dim,
            "subspace_dim": subspace_dim,
            "variance_reduction_ratio": (
                float(subspace_dim) / float(ambient_dim) if ambient_dim > 0 else 1.0
            ),
            "noise_std_subspace": noise_std,
            "per_key_ranks": per_key_ranks,
        }
        return aggregated

    def evaluate(
        self,
        server_round: int,
        parameters: OrderedDict[str, torch.Tensor],
    ) -> Optional[Tuple[float, dict]]:
        if self.evaluate_fn is None:
            return None
        loss, metrics = self.evaluate_fn(server_round, parameters)
        log.info("FedSVDStrategy eval round=%d loss=%.4f metrics=%s", server_round, loss, metrics)
        return loss, metrics


__all__ = [
    "FLoRAStrategy",
    "FlexLoRAStrategy",
    "FedSVDStrategy",
    "compress_lora_pair",
    "fold_adapter_weights",
    "fold_lora_delta",
    "svd_factorize_delta",
]
