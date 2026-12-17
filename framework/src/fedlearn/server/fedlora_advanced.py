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

import hashlib
import logging
import math
from collections import OrderedDict, deque
from typing import Callable, Deque, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

from fedlearn.privacy.dp_accountant import (
    compute_rdp,
    get_epsilon,
    required_noise_multiplier,
)
from fedlearn.privacy.dp_mechanism import ADJACENCY_SENSITIVITY_FACTOR, sample_gaussian_noise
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


_DP_BASIS_MODES = ("causal", "prg", "public")


def _derive_basis_rng(subspace_seed: int, step: int, key: str) -> np.random.Generator:
    """Derive an isolated PRG generator for public/causal DP subspace bases."""
    payload = f"fedsvd-basis|{int(subspace_seed)}|{int(step)}|{key}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return np.random.default_rng(int.from_bytes(digest, "big"))


def _prg_orthonormal_columns(dim: int, k: int, rng: np.random.Generator) -> np.ndarray:
    """Sample a canonical orthonormal matrix of shape ``(dim, k)`` from ``rng``."""
    k_eff = max(1, min(int(k), int(dim)))
    g = rng.standard_normal((int(dim), k_eff)).astype(np.float64, copy=False)
    q, r = np.linalg.qr(g, mode="reduced")
    diag_signs = np.sign(np.diag(r))
    diag_signs = np.where(diag_signs == 0.0, 1.0, diag_signs)
    return q * diag_signs[np.newaxis, :]


def _orthonormal_complete(
    cols: np.ndarray,
    dim: int,
    target_k: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Orthonormalize ``cols`` and complete to ``target_k`` columns via ``rng`` exploration."""
    d = int(dim)
    k_tgt = max(1, min(int(target_k), d))
    arr = np.asarray(cols, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != d:
        raise ValueError(f"Expected 2D array with {d} rows, got shape {arr.shape}")

    if arr.shape[1] == 0:
        return _prg_orthonormal_columns(d, k_tgt, rng)

    u_c, s_c, _ = np.linalg.svd(arr, full_matrices=False)
    if s_c.size == 0 or float(s_c[0]) <= 1e-15:
        q_base = np.empty((d, 0), dtype=np.float64)
    else:
        tol = max(1e-12 * float(s_c[0]), 1e-15)
        keep = min(int(np.sum(s_c > tol)), k_tgt)
        q_base = u_c[:, :keep]

    for _attempt in range(16):
        if q_base.shape[1] >= k_tgt:
            break
        need = k_tgt - q_base.shape[1]
        cand = rng.standard_normal((d, need + 2)).astype(np.float64, copy=False)
        if q_base.shape[1] > 0:
            cand = cand - np.dot(q_base, np.dot(q_base.T, cand))
            cand = cand - np.dot(q_base, np.dot(q_base.T, cand))
        u_e, s_e, _ = np.linalg.svd(cand, full_matrices=False)
        valid = int(np.sum(s_e > 1e-10))
        if valid <= 0:
            continue
        take = min(need, valid)
        new_cols = u_e[:, :take]
        if q_base.shape[1] > 0:
            new_cols = new_cols - np.dot(q_base, np.dot(q_base.T, new_cols))
            new_cols = new_cols - np.dot(q_base, np.dot(q_base.T, new_cols))
            new_cols, r_new = np.linalg.qr(new_cols, mode="reduced")
            diag_signs = np.sign(np.diag(r_new))
            diag_signs = np.where(diag_signs == 0.0, 1.0, diag_signs)
            new_cols = new_cols * diag_signs[np.newaxis, :]
        q_base = new_cols if q_base.shape[1] == 0 else np.hstack([q_base, new_cols])

    if q_base.shape[1] < k_tgt:
        for idx in range(d):
            if q_base.shape[1] >= k_tgt:
                break
            e_vec = np.zeros((d, 1), dtype=np.float64)
            e_vec[idx, 0] = 1.0
            if q_base.shape[1] > 0:
                e_vec = e_vec - np.dot(q_base, np.dot(q_base.T, e_vec))
                e_vec = e_vec - np.dot(q_base, np.dot(q_base.T, e_vec))
            norm = float(np.linalg.norm(e_vec))
            if norm > 1e-10:
                col = e_vec / norm
                q_base = col if q_base.shape[1] == 0 else np.hstack([q_base, col])

    return q_base[:, :k_tgt]


def _validate_orthonormal_matrix(mat: np.ndarray, expected_rows: int, *, label: str) -> np.ndarray:
    arr = np.asarray(mat, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != expected_rows or arr.shape[1] < 1 or arr.shape[1] > expected_rows:
        raise ValueError(
            f"{label} must be 2D of shape ({expected_rows}, k) with 1 <= k <= {expected_rows}, "
            f"got {arr.shape}"
        )
    if not np.isfinite(arr).all():
        raise ValueError(f"{label} contains non-finite values")
    gram = np.dot(arr.T, arr)
    eye = np.eye(arr.shape[1], dtype=np.float64)
    if not np.allclose(gram, eye, atol=1e-4, rtol=1e-4):
        raise ValueError(f"{label} columns must be orthonormal (Q^T Q == I)")
    return arr.copy()


def _validate_and_normalize_public_bases(
    public_bases: Mapping[str, object],
    initial_parameters: Mapping[str, object],
) -> Dict[str, Tuple[str, Tuple[int, ...], Tuple[Optional[np.ndarray], ...]]]:
    if not isinstance(public_bases, Mapping):
        raise ValueError("public_bases must be a mapping from parameter key to basis")
    normalized: Dict[str, Tuple[str, Tuple[int, ...], Tuple[Optional[np.ndarray], ...]]] = {}
    for key, raw_basis in public_bases.items():
        if key not in initial_parameters:
            raise ValueError(f"public_bases key {key!r} is not present in initial_parameters")
        shape = tuple(_to_numpy(initial_parameters[key]).shape)
        if len(shape) == 2:
            if not isinstance(raw_basis, (tuple, list)) or len(raw_basis) != 2:
                raise ValueError(
                    f"public_bases[{key!r}] for 2D parameter {shape} must be a (U, V) pair"
                )
            u_mat = _validate_orthonormal_matrix(
                _to_numpy(raw_basis[0]), shape[0], label=f"public_bases[{key!r}][0]"
            )
            v_mat = _validate_orthonormal_matrix(
                _to_numpy(raw_basis[1]), shape[1], label=f"public_bases[{key!r}][1]"
            )
            normalized[key] = ("2d", shape, (u_mat, v_mat))
        else:
            dim = int(np.prod(shape))
            val = raw_basis[0] if (isinstance(raw_basis, (tuple, list)) and len(raw_basis) == 1) else raw_basis
            b_mat = _validate_orthonormal_matrix(
                _to_numpy(val), dim, label=f"public_bases[{key!r}]"
            )
            normalized[key] = ("flat", shape, (b_mat,))
    return normalized


class FedSVDStrategy(Strategy):
    """FedSVD: Adaptive SVD orthogonalization before DP clipping/noising (Lee et al., NeurIPS 2025).

    Extracts orthonormal principal components prior to joint L2 clipping and calibrated
    Gaussian DP perturbation inside the signal subspace, reducing injected noise variance
    relative to ambient-space DP while maintaining RDP/GDP privacy accounting.

    When ``dp_enabled=True``, basis selection NEVER reads current-round raw private client
    deltas (``dp_basis_mode`` selects ``"causal"`` prior-release SVD + PRG exploration,
    ``"prg"`` seed-derived orthonormal subspaces, or explicit orthonormal ``"public"`` bases).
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
        dp_basis_mode: str = "causal",
        public_bases: Optional[Mapping[str, object]] = None,
        subspace_seed: int = 42,
        dp_history_window: int = 4,
        dp_fixed_denominator: Optional[float] = None,
        dp_strict_cohort_check: Optional[bool] = None,
    ) -> None:
        if isinstance(min_fit_clients, bool) or not isinstance(min_fit_clients, int) or min_fit_clients < 1:
            raise ValueError(f"min_fit_clients must be an int >= 1, got {min_fit_clients!r}")
        if clients_per_round is not None and (
            isinstance(clients_per_round, bool)
            or not isinstance(clients_per_round, int)
            or clients_per_round < 1
        ):
            raise ValueError(f"clients_per_round must be an int >= 1, got {clients_per_round!r}")
        if svd_rank is not None and (isinstance(svd_rank, bool) or int(svd_rank) < 1):
            raise ValueError(f"svd_rank must be >= 1, got {svd_rank!r}")
        if energy_threshold is not None and (
            not math.isfinite(float(energy_threshold)) or not (0.0 < float(energy_threshold) <= 1.0)
        ):
            raise ValueError(
                f"energy_threshold must be in (0.0, 1.0], got {energy_threshold!r}"
            )
        if dp_basis_mode not in _DP_BASIS_MODES:
            raise ValueError(
                f"dp_basis_mode must be one of {_DP_BASIS_MODES}, got {dp_basis_mode!r}"
            )
        if isinstance(subspace_seed, bool) or not isinstance(subspace_seed, int):
            raise ValueError(f"subspace_seed must be an int, got {subspace_seed!r}")
        if isinstance(dp_history_window, bool) or not isinstance(dp_history_window, int) or dp_history_window < 1:
            raise ValueError(f"dp_history_window must be an int >= 1, got {dp_history_window!r}")
        if dp_fixed_denominator is not None and (
            isinstance(dp_fixed_denominator, bool)
            or not math.isfinite(float(dp_fixed_denominator))
            or float(dp_fixed_denominator) <= 0.0
        ):
            raise ValueError(
                f"dp_fixed_denominator must be finite and > 0, got {dp_fixed_denominator!r}"
            )
        if dp_seed is not None and isinstance(dp_seed, bool):
            raise ValueError(f"dp_seed must be an int or None, got {dp_seed!r}")
        if dp_delta is not None and (
            not math.isfinite(float(dp_delta)) or not (0.0 < float(dp_delta) < 1.0)
        ):
            raise ValueError(f"dp_delta must be in (0, 1), got {dp_delta!r}")
        if dp_rounds is not None and (isinstance(dp_rounds, bool) or int(dp_rounds) < 1):
            raise ValueError(f"dp_rounds must be an int >= 1, got {dp_rounds!r}")
        if dp_num_clients is not None and (isinstance(dp_num_clients, bool) or int(dp_num_clients) < 1):
            raise ValueError(f"dp_num_clients must be an int >= 1, got {dp_num_clients!r}")

        self.initial_parameters = initial_parameters
        self.evaluate_fn = evaluate_fn
        self.min_fit_clients = int(min_fit_clients)
        self._explicit_clients_per_round = clients_per_round is not None
        self.clients_per_round = (
            int(clients_per_round) if clients_per_round is not None else int(min_fit_clients)
        )
        if dp_num_clients is not None and int(dp_num_clients) < self.clients_per_round:
            raise ValueError(
                f"dp_num_clients ({dp_num_clients}) must be >= clients_per_round ({self.clients_per_round})"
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
        self.dp_basis_mode = dp_basis_mode
        self.subspace_seed = int(subspace_seed)
        self.dp_history_window = int(dp_history_window)
        self.dp_fixed_denominator = (
            None if dp_fixed_denominator is None else float(dp_fixed_denominator)
        )
        self.dp_strict_cohort_check = (
            (self.dp_fixed_denominator is None)
            if dp_strict_cohort_check is None
            else bool(dp_strict_cohort_check)
        )

        self.dp_accounted_epsilon: Optional[float] = None
        self.dp_q: Optional[float] = None
        self.epsilon_spent: Optional[float] = None
        self.rounds_executed: int = 0
        self.privacy_history: List[Dict[str, object]] = []
        self.last_svd_stats: Dict[str, object] = {}
        self.last_bases: Dict[str, Tuple[str, Tuple[int, ...], Tuple[Optional[np.ndarray], ...]]] = {}

        self._frozen_a: OrderedDict[str, torch.Tensor] = (
            OrderedDict((k, v.clone()) for k, v in initial_parameters.items() if _is_lora_a_key(k))
            if self.freeze_lora_A
            else OrderedDict()
        )
        self._public_bases = (
            _validate_and_normalize_public_bases(public_bases, initial_parameters)
            if public_bases is not None
            else None
        )
        if self.dp_enabled and self.dp_basis_mode == "public":
            if not self._public_bases:
                raise ValueError("dp_basis_mode='public' requires non-empty public_bases")
            agg_init_keys = [k for k in initial_parameters.keys() if k not in self._frozen_a]
            missing_public = [k for k in agg_init_keys if k not in self._public_bases]
            if missing_public:
                raise ValueError(
                    f"dp_basis_mode='public' missing public_bases for keys: {sorted(missing_public)}"
                )

        if self.dp_enabled:
            self._configure_dp()

        self._global: Dict[str, np.ndarray] = {
            k: _to_numpy(v) for k, v in initial_parameters.items()
        }
        self._allowed_keys = set(initial_parameters.keys())
        self._dp_delta_history: Dict[str, Deque[np.ndarray]] = {
            k: deque(maxlen=self.dp_history_window) for k in initial_parameters.keys()
        }
        self._dp_generator: Optional[torch.Generator] = None
        if self.dp_enabled and self.dp_seed is not None:
            self._dp_generator = torch.Generator(device="cpu").manual_seed(int(self.dp_seed))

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

    def _resolve_dp_basis(
        self,
        key: str,
        shape: Tuple[int, ...],
        step: int,
    ) -> Tuple[str, Tuple[int, ...], Tuple[Optional[np.ndarray], ...]]:
        """Resolve orthonormal projection basis without inspecting current-round private deltas."""
        if self._public_bases is not None and key in self._public_bases:
            return self._public_bases[key]
        if self.dp_basis_mode == "public":
            raise ValueError(f"dp_basis_mode='public' missing public basis for key {key!r}")

        hist = list(self._dp_delta_history.get(key, ()))
        if len(shape) == 2:
            m, n = shape
            if self.svd_rank is not None and self.svd_rank >= m and self.svd_rank >= n:
                return ("2d_identity", shape, ())

            rng_l = _derive_basis_rng(self.subspace_seed, step, f"{key}:left")
            rng_r = _derive_basis_rng(self.subspace_seed, step, f"{key}:right")

            if self.dp_basis_mode == "prg" or not hist:
                if self.svd_rank is None:
                    return ("2d_identity", shape, ())
                target_l = min(self.svd_rank, m)
                target_r = min(self.svd_rank, n)
                u_k = None if target_l == m else _prg_orthonormal_columns(m, target_l, rng_l)
                v_k = None if target_r == n else _prg_orthonormal_columns(n, target_r, rng_r)
                if u_k is None and v_k is None:
                    return ("2d_identity", shape, ())
                return ("2d", shape, (u_k, v_k))

            if self.svd_rank is None and (self.energy_threshold is None or self.energy_threshold >= 1.0):
                return ("2d_identity", shape, ())

            stacked_left = np.hstack(hist)
            stacked_right = np.hstack([d.T for d in hist])
            u_full, s_left, _ = np.linalg.svd(stacked_left, full_matrices=False)
            v_full, s_right, _ = np.linalg.svd(stacked_right, full_matrices=False)

            if float(np.sum(np.square(s_left))) <= _ZERO_SV_EPS:
                u_base = np.empty((m, 0), dtype=np.float64)
            else:
                k_l = _select_adaptive_rank(
                    s_left, svd_rank=self.svd_rank, energy_threshold=self.energy_threshold
                )
                u_base = u_full[:, :k_l]

            if float(np.sum(np.square(s_right))) <= _ZERO_SV_EPS:
                v_base = np.empty((n, 0), dtype=np.float64)
            else:
                k_r = _select_adaptive_rank(
                    s_right, svd_rank=self.svd_rank, energy_threshold=self.energy_threshold
                )
                v_base = v_full[:, :k_r]

            explore = (self.rounds_executed % 2) == 1
            if self.svd_rank is not None:
                target_l = min(self.svd_rank, m)
                if target_l == m:
                    u_k = None
                elif explore or u_base.shape[1] == 0:
                    u_k = _orthonormal_complete(u_base, m, target_l, rng_l)
                else:
                    u_k = u_base

                target_r = min(self.svd_rank, n)
                if target_r == n:
                    v_k = None
                elif explore or v_base.shape[1] == 0:
                    v_k = _orthonormal_complete(v_base, n, target_r, rng_r)
                else:
                    v_k = v_base
            else:
                if u_base.shape[1] == 0:
                    u_k = None
                elif explore and u_base.shape[1] < m:
                    target_l = min(m, u_base.shape[1] + 1)
                    u_k = None if target_l == m else _orthonormal_complete(u_base, m, target_l, rng_l)
                else:
                    u_k = u_base

                if v_base.shape[1] == 0:
                    v_k = None
                elif explore and v_base.shape[1] < n:
                    target_r = min(n, v_base.shape[1] + 1)
                    v_k = None if target_r == n else _orthonormal_complete(v_base, n, target_r, rng_r)
                else:
                    v_k = v_base

            if u_k is None and v_k is None:
                return ("2d_identity", shape, ())
            return ("2d", shape, (u_k, v_k))

        # Non-2D parameter tensor
        dim = int(np.prod(shape))
        if self.svd_rank is not None and self.svd_rank >= dim:
            return ("flat_identity", shape, ())

        rng_f = _derive_basis_rng(self.subspace_seed, step, f"{key}:flat")
        if self.dp_basis_mode == "prg" or not hist:
            if self.svd_rank is None:
                return ("flat_identity", shape, ())
            target_k = min(self.svd_rank, dim)
            return ("flat", shape, (_prg_orthonormal_columns(dim, target_k, rng_f),))

        if self.svd_rank is None and (self.energy_threshold is None or self.energy_threshold >= 1.0):
            return ("flat_identity", shape, ())

        flat_hist = np.vstack([d.reshape(1, -1) for d in hist])
        _u, s, vt = np.linalg.svd(flat_hist, full_matrices=False)
        if float(np.sum(np.square(s))) <= _ZERO_SV_EPS:
            base_cols = np.empty((dim, 0), dtype=np.float64)
        else:
            k_hist = _select_adaptive_rank(
                s, svd_rank=self.svd_rank, energy_threshold=self.energy_threshold
            )
            base_cols = vt[:k_hist, :].T

        explore = (self.rounds_executed % 2) == 1
        if self.svd_rank is not None:
            target_k = min(self.svd_rank, dim)
            if explore or base_cols.shape[1] == 0:
                basis = _orthonormal_complete(base_cols, dim, target_k, rng_f)
            else:
                basis = base_cols
        else:
            if base_cols.shape[1] == 0:
                return ("flat_identity", shape, ())
            if explore and base_cols.shape[1] < dim:
                target_k = min(dim, base_cols.shape[1] + 1)
                if target_k == dim:
                    return ("flat_identity", shape, ())
                basis = _orthonormal_complete(base_cols, dim, target_k, rng_f)
            else:
                basis = base_cols
        return ("flat", shape, (basis,))

    def initialize_parameters(self) -> Optional[OrderedDict[str, torch.Tensor]]:
        return self.initial_parameters

    def aggregate_fit(
        self,
        server_round: int,
        results: list,
    ) -> Optional[OrderedDict[str, torch.Tensor]]:
        if not results:
            return None

        if self.dp_enabled:
            raw_norm = normalize_updates(list(results))
            for cid, _params, num_examples in raw_norm:
                if (
                    isinstance(num_examples, bool)
                    or not isinstance(num_examples, (int, np.integer))
                    or int(num_examples) <= 0
                ):
                    raise ValueError(
                        f"FedSVDStrategy client {cid} num_examples must be a positive integer under DP, "
                        f"got {num_examples!r}"
                    )

        sanitized, _weights, device = _sanitized_updates(results, weighted=False)
        n = len(sanitized)
        if self.dp_enabled:
            if self.dp_adjacency == "replace_one":
                if n != self.clients_per_round:
                    raise ValueError(
                        f"received {n} updates but clients_per_round is {self.clients_per_round}; "
                        "cohort size mismatch alters DP sensitivity"
                    )
            elif self.dp_strict_cohort_check and n != self.clients_per_round:
                raise ValueError(
                    f"received {n} updates but clients_per_round is {self.clients_per_round}; "
                    "cohort size mismatch alters DP sensitivity"
                )
            denom = (
                float(self.dp_fixed_denominator)
                if self.dp_fixed_denominator is not None
                else float(self.clients_per_round)
            )
        else:
            denom = float(n)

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

        # Step 1: Select orthonormal bases and project client updates.
        # Under DP, basis selection strictly depends only on public/PRG or prior DP releases.
        bases: Dict[str, Tuple[str, Tuple[int, ...], Tuple[Optional[np.ndarray], ...]]] = {}
        projected_per_client: List[List[np.ndarray]] = [[] for _ in range(n)]
        per_key_ranks: Dict[str, Tuple[int, ...]] = {}
        ambient_dim = 0
        subspace_dim = 0
        basis_step = self.rounds_executed + 1

        for key in agg_keys:
            deltas = per_key_deltas[key]
            shape = self._global[key].shape
            ambient_dim += int(np.prod(shape))

            if self.dp_enabled:
                entry = self._resolve_dp_basis(key, shape, step=basis_step)
            elif len(shape) == 2:
                u_k, v_k = _orthonormal_columns_from_cohort_2d(
                    deltas,
                    svd_rank=self.svd_rank,
                    energy_threshold=self.energy_threshold,
                )
                entry = ("2d", shape, (u_k, v_k))
            else:
                basis = _orthonormal_basis_from_cohort_flat(
                    deltas,
                    svd_rank=self.svd_rank,
                    energy_threshold=self.energy_threshold,
                )
                entry = ("flat", shape, (basis,))

            kind, _entry_shape, mats = entry
            bases[key] = entry

            if kind == "2d_identity":
                per_key_ranks[key] = (shape[0], shape[1])
                subspace_dim += int(shape[0] * shape[1])
                for i, d_mat in enumerate(deltas):
                    projected_per_client[i].append(d_mat.reshape(-1))
            elif kind == "2d":
                u_k, v_k = mats
                k_l = shape[0] if u_k is None else int(u_k.shape[1])
                k_r = shape[1] if v_k is None else int(v_k.shape[1])
                per_key_ranks[key] = (k_l, k_r)
                subspace_dim += k_l * k_r
                for i, d_mat in enumerate(deltas):
                    tmp = d_mat if u_k is None else np.dot(u_k.T, d_mat)
                    proj = (tmp if v_k is None else np.dot(tmp, v_k)).reshape(-1)
                    projected_per_client[i].append(proj)
            elif kind == "flat_identity":
                dim = int(np.prod(shape))
                per_key_ranks[key] = (dim,)
                subspace_dim += dim
                for i, d_arr in enumerate(deltas):
                    projected_per_client[i].append(d_arr.reshape(-1))
            else:
                (basis,) = mats
                assert basis is not None
                per_key_ranks[key] = (int(basis.shape[1]),)
                subspace_dim += int(basis.shape[1])
                for i, d_arr in enumerate(deltas):
                    proj = np.dot(basis.T, d_arr.reshape(-1))
                    projected_per_client[i].append(proj)

        # Step 2: Joint L2 clipping inside the orthogonal subspace.
        clipped_vectors: List[np.ndarray] = []
        for i in range(n):
            z_i = np.concatenate(projected_per_client[i], axis=0)
            if not np.isfinite(z_i).all():
                raise ValueError("Non-finite projected client vector encountered in FedSVDStrategy")
            if self.dp_enabled:
                z_norm = float(np.linalg.norm(z_i))
                if not math.isfinite(z_norm):
                    raise ValueError("Non-finite projected client norm encountered in FedSVDStrategy")
                scale = min(1.0, self.dp_clip_norm / (z_norm + _NORM_EPS))
                z_i = z_i * scale
            clipped_vectors.append(z_i)

        # Step 3: Uniform average over fixed denominator + calibrated Gaussian DP perturbation.
        sum_z = np.sum(np.vstack(clipped_vectors), axis=0)
        mean_z = sum_z / denom
        if not np.isfinite(mean_z).all():
            raise ValueError("Non-finite aggregated subspace vector encountered in FedSVDStrategy")

        noise_std = 0.0
        if self.dp_enabled:
            assert self.dp_noise_multiplier is not None
            c_adj = ADJACENCY_SENSITIVITY_FACTOR[self.dp_adjacency]
            noise_std = c_adj * self.dp_noise_multiplier * self.dp_clip_norm / denom
            if not math.isfinite(noise_std) or noise_std < 0.0:
                raise ValueError(f"Non-finite or negative noise_std: {noise_std!r}")
            if noise_std > 0.0:
                noise_t = sample_gaussian_noise(
                    (int(mean_z.shape[0]),),
                    noise_std,
                    generator=self._dp_generator if self.dp_seed is not None else None,
                    device=torch.device("cpu"),
                    dtype=torch.float64,
                    csprng=(self.dp_seed is None),
                    high_precision=(self.dp_seed is not None),
                )
                noise = noise_t.detach().cpu().numpy()
                if not np.isfinite(noise).all():
                    raise ValueError("Non-finite DP noise generated in FedSVDStrategy")
                noisy_z = mean_z + noise
            else:
                noisy_z = mean_z
        else:
            noisy_z = mean_z

        if not np.isfinite(noisy_z).all():
            raise ValueError("Non-finite noisy subspace vector encountered in FedSVDStrategy")

        # Step 4: Reconstruct parameter-space updates into staging buffers for atomic commit.
        staged_aggregated: OrderedDict[str, torch.Tensor] = OrderedDict()
        staged_global: Dict[str, np.ndarray] = {}
        staged_recon_deltas: Dict[str, np.ndarray] = {}
        offset = 0
        for key in agg_keys:
            kind, shape, mats = bases[key]
            if kind == "2d_identity":
                sz = int(shape[0] * shape[1])
                recon_delta = noisy_z[offset : offset + sz].reshape(shape)
            elif kind == "2d":
                u_k, v_k = mats
                k_l = shape[0] if u_k is None else int(u_k.shape[1])
                k_r = shape[1] if v_k is None else int(v_k.shape[1])
                sz = k_l * k_r
                z_slice = noisy_z[offset : offset + sz].reshape((k_l, k_r))
                tmp = z_slice if u_k is None else np.dot(u_k, z_slice)
                recon_delta = tmp if v_k is None else np.dot(tmp, v_k.T)
            elif kind == "flat_identity":
                sz = int(np.prod(shape))
                recon_delta = noisy_z[offset : offset + sz].reshape(shape)
            else:
                (basis,) = mats
                assert basis is not None
                sz = int(basis.shape[1])
                z_slice = noisy_z[offset : offset + sz]
                recon_delta = np.dot(basis, z_slice).reshape(shape)
            offset += sz

            if not np.isfinite(recon_delta).all():
                raise ValueError(f"Non-finite reconstructed delta for {key!r} in FedSVDStrategy")
            updated = self._global[key] + recon_delta
            if not np.isfinite(updated).all():
                raise ValueError(f"Non-finite updated global parameter for {key!r} in FedSVDStrategy")
            staged_recon_deltas[key] = recon_delta.copy()
            staged_global[key] = updated
            staged_aggregated[key] = _to_torch(updated, device)

        if self.freeze_lora_A:
            for key, frozen in self._frozen_a.items():
                staged_aggregated[key] = frozen.clone().to(device=device)

        # Atomic state commit after all validation and finiteness checks pass.
        for key, updated in staged_global.items():
            self._global[key] = updated
        if self.dp_enabled:
            for key, recon_delta in staged_recon_deltas.items():
                self._dp_delta_history[key].append(recon_delta)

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

        self.last_bases = bases
        self.last_svd_stats = {
            "server_round": int(server_round),
            "ambient_dim": ambient_dim,
            "subspace_dim": subspace_dim,
            "variance_reduction_ratio": (
                float(subspace_dim) / float(ambient_dim) if ambient_dim > 0 else 1.0
            ),
            "noise_std_subspace": noise_std,
            "per_key_ranks": per_key_ranks,
            "dp_basis_mode": self.dp_basis_mode if self.dp_enabled else "cohort_svd",
        }
        return staged_aggregated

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
