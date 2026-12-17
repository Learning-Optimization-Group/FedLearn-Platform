"""Federated model ownership watermarking and provenance (FedIPR + TraMark + FedTracker).

Pure Python + NumPy implementation combining:
  * FedIPR: sign-hinge global embedding on ``main_idx`` with continual-learning L2 anchor.
  * TraMark: disjoint ``main_idx`` / ``fp_idx`` partitioning for interference-free aggregation.
  * FedTracker: Tardos fingerprint personalization on ``fp_idx``, hinge-capped FSS, and
    dual white-box (BDR + exact binomial tail) + black-box trigger verification.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import math
import secrets
from dataclasses import asdict, dataclass
from typing import Any, Callable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from fedlearn.watermarking.traitor_trace import TardosCodebook, TraitorAttribution

__all__ = ["FedWatermarkRegistry", "OwnershipReport", "ProvenanceReceipt"]


@dataclass(frozen=True)
class OwnershipReport:
    """Dual white-box and optional black-box ownership verification result."""

    verified: bool
    bit_detection_rate: float
    p_value: float
    trigger_accuracy: Optional[float] = None
    trigger_p_value: Optional[float] = None


@dataclass(frozen=True)
class ProvenanceReceipt:
    """HMAC-authenticated provenance record binding a model digest to attribution."""

    model_sha256: str
    round_index: int
    ownership: OwnershipReport
    top_suspects: List[TraitorAttribution]
    hmac_hex: str


def _binom_upper_tail(k: int, n: int, p: float = 0.5) -> float:
    """Exact upper-tail binomial probability P(X >= k) via ``math.comb``."""
    if k <= 0:
        return 1.0
    if k > n or p <= 0.0:
        return 0.0
    if p >= 1.0:
        return 1.0
    if p == 0.5:
        total = sum(math.comb(n, i) for i in range(k, n + 1))
        if total == 0:
            return 0.0
        shift = total.bit_length() - 60
        return math.ldexp(total >> shift, shift - n) if shift > 0 else math.ldexp(total, -n)
    if n <= 1000:
        return min(1.0, sum(math.comb(n, i) * (p ** i) * ((1.0 - p) ** (n - i))
                            for i in range(k, n + 1)))
    lp, lq = math.log(p), math.log1p(-p)
    return min(1.0, sum(math.exp(math.log(math.comb(n, i)) + i * lp + (n - i) * lq)
                        for i in range(k, n + 1)))


def _matvec(mat: np.ndarray, vec: np.ndarray) -> np.ndarray:
    return np.sum(mat * vec, axis=1)


def _optimize_hinge(
    sub_w: np.ndarray, proj: np.ndarray, target_pm: np.ndarray, anchor: np.ndarray,
    *, steps: int, lr: float, margin: float, anchor_lambda: float,
) -> np.ndarray:
    """Minimize hinge embedding loss plus continual-learning L2 anchor on one subspace."""
    if steps < 1 or not math.isfinite(lr) or lr <= 0.0:
        raise ValueError("steps must be >= 1 and lr must be finite and > 0")
    if not math.isfinite(margin) or margin <= 0.0:
        raise ValueError("margin must be finite and > 0")
    if not math.isfinite(anchor_lambda) or anchor_lambda < 0.0:
        raise ValueError("anchor_lambda must be finite and >= 0")
    w = sub_w.astype(np.float64, copy=True)
    lip = float(np.linalg.norm(proj, ord=2) ** 2) + anchor_lambda
    step_lr = min(float(lr), 1.5 / lip) if lip > 0.0 else float(lr)
    for _ in range(steps):
        active = ((target_pm * _matvec(proj, w)) < margin).astype(np.float64)
        if not np.any(active) and anchor_lambda == 0.0:
            break
        grad_hinge = np.sum(proj * (active * target_pm)[:, None], axis=0)
        w -= step_lr * (-grad_hinge + anchor_lambda * (w - anchor))
    return w


def _coerce_key(hmac_key: Union[bytes, str]) -> bytes:
    key = hmac_key.encode("utf-8") if isinstance(hmac_key, str) else bytes(hmac_key)
    if not key:
        raise ValueError("hmac_key must be non-empty")
    return key


def _receipt_payload(sha: str, round_idx: int, own: OwnershipReport,
                     suspects: Sequence[TraitorAttribution]) -> bytes:
    body = {"model_sha256": sha, "round_index": int(round_idx),
            "ownership": asdict(own), "top_suspects": [asdict(s) for s in suspects]}
    return json.dumps(body, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


class FedWatermarkRegistry:
    """Unified FedIPR/TraMark/FedTracker watermark registry for flat parameter vectors."""

    def __init__(
        self, param_dim: int, *, watermark_bits: int = 64, fingerprint_bits: int = 128,
        max_colluders: int = 3, fp_fraction: float = 0.25,
        main_idx: Optional[Sequence[int]] = None, fp_idx: Optional[Sequence[int]] = None,
        seed: Optional[int] = None,
    ) -> None:
        if param_dim < 2 or watermark_bits < 1 or fingerprint_bits < 1:
            raise ValueError("param_dim >= 2 and positive bit counts required")
        if seed is not None and isinstance(seed, bool):
            raise ValueError(f"seed must be an int or None, got {seed!r}")
        self.param_dim = int(param_dim)
        self.watermark_bits = int(watermark_bits)
        self.fingerprint_bits = int(fingerprint_bits)
        self.seed = secrets.randbits(128) if seed is None else int(seed)
        rng = np.random.default_rng(self.seed)

        self.main_idx, self.fp_idx = self._partition(param_dim, fp_fraction, main_idx, fp_idx, rng)
        self.E_global = rng.standard_normal(
            (self.watermark_bits, len(self.main_idx))
        ) / math.sqrt(len(self.main_idx))
        self.global_bits = np.where(rng.random(self.watermark_bits) >= 0.5, 1.0, -1.0)
        self.E_fp = rng.standard_normal(
            (self.fingerprint_bits, len(self.fp_idx))
        ) / math.sqrt(len(self.fp_idx))
        self.codebook = TardosCodebook(
            code_len=self.fingerprint_bits,
            max_colluders=max_colluders,
            seed=None if seed is None else self.seed + 1,
        )
        self._anchor_main: Optional[np.ndarray] = None

    @staticmethod
    def _partition(
        param_dim: int, fp_fraction: float,
        main_idx: Optional[Sequence[int]], fp_idx: Optional[Sequence[int]],
        rng: np.random.Generator,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if main_idx is None and fp_idx is None:
            if not 0.0 < fp_fraction < 1.0:
                raise ValueError(f"fp_fraction must be in (0, 1), got {fp_fraction!r}")
            k = max(1, min(param_dim - 1, int(round(param_dim * fp_fraction))))
            perm = rng.permutation(param_dim)
            return np.sort(perm[k:]).astype(np.int64), np.sort(perm[:k]).astype(np.int64)
        all_idx = np.arange(param_dim, dtype=np.int64)
        fp_a = (np.asarray(fp_idx, dtype=np.int64) if fp_idx is not None
                else np.setdiff1d(all_idx, np.asarray(main_idx, dtype=np.int64)))
        main_a = (np.asarray(main_idx, dtype=np.int64) if main_idx is not None
                  else np.setdiff1d(all_idx, fp_a))
        if main_a.ndim != 1 or fp_a.ndim != 1 or main_a.size == 0 or fp_a.size == 0:
            raise ValueError("main_idx and fp_idx must be non-empty 1D arrays")
        if np.any((main_a < 0) | (main_a >= param_dim)) or np.any((fp_a < 0) | (fp_a >= param_dim)):
            raise ValueError("partition indices out of bounds")
        if np.unique(main_a).size != main_a.size or np.unique(fp_a).size != fp_a.size:
            raise ValueError("partition indices must not contain duplicates")
        if np.intersect1d(main_a, fp_a).size > 0:
            raise ValueError("main_idx and fp_idx must be strictly disjoint")
        return main_a, fp_a

    def _validate(self, params: np.ndarray) -> np.ndarray:
        arr = np.asarray(params, dtype=np.float64)
        if arr.ndim != 1 or arr.shape[0] != self.param_dim or not np.all(np.isfinite(arr)):
            raise ValueError(f"params must be finite 1D array of shape ({self.param_dim},)")
        return arr

    def enroll_client(self, client_id: str) -> np.ndarray:
        """Enroll a client into the Tardos codebook and return its {0, 1} codeword."""
        return self.codebook.enroll(client_id)

    def set_anchor(self, anchor_params: np.ndarray) -> None:
        """Store the continual-learning L2 anchor on ``main_idx``."""
        self._anchor_main = self._validate(anchor_params)[self.main_idx].copy()

    def _resolve_anchor(self, fallback_main: np.ndarray,
                        anchor_params: Optional[np.ndarray]) -> np.ndarray:
        if anchor_params is not None:
            return self._validate(anchor_params)[self.main_idx]
        return self._anchor_main if self._anchor_main is not None else fallback_main

    def fedipr_loss(self, params: np.ndarray, *, anchor_params: Optional[np.ndarray] = None,
                    margin: float = 1.0, anchor_lambda: float = 0.05) -> float:
        """Evaluate global FedIPR hinge loss plus continual-learning L2 anchor penalty."""
        w = self._validate(params)[self.main_idx]
        hinge_vals = np.maximum(0.0, margin - self.global_bits * _matvec(self.E_global, w))
        hinge = float(np.sum(hinge_vals))
        anchor = self._resolve_anchor(w, anchor_params)
        return hinge + 0.5 * anchor_lambda * float(np.sum((w - anchor) ** 2))

    def embed_global(
        self, params: np.ndarray, *, anchor_params: Optional[np.ndarray] = None,
        steps: int = 40, lr: float = 0.15, margin: float = 1.0, anchor_lambda: float = 0.05,
    ) -> np.ndarray:
        """Embed the global FedIPR watermark into ``main_idx`` leaving ``fp_idx`` untouched."""
        out = self._validate(params).copy()
        w = out[self.main_idx]
        anchor = self._resolve_anchor(w, anchor_params)
        out[self.main_idx] = _optimize_hinge(
            w, self.E_global, self.global_bits, anchor,
            steps=steps, lr=lr, margin=margin, anchor_lambda=anchor_lambda,
        )
        return out

    def embed_client_fingerprint(
        self, client_id: str, params: np.ndarray, *,
        steps: int = 40, lr: float = 0.15, margin: float = 1.0, anchor_lambda: float = 0.05,
    ) -> np.ndarray:
        """Embed ``client_id``'s Tardos fingerprint solely into ``fp_idx`` (TraMark isolation)."""
        out = self._validate(params).copy()
        fp_pm = np.where(self.codebook.enroll(client_id) > 0, 1.0, -1.0)
        u = out[self.fp_idx]
        out[self.fp_idx] = _optimize_hinge(
            u, self.E_fp, fp_pm, u,
            steps=steps, lr=lr, margin=margin, anchor_lambda=anchor_lambda,
        )
        return out

    def aggregate_main_subspace(
        self, client_params: Union[Mapping[str, np.ndarray], Sequence[np.ndarray]],
        *, base_params: Optional[np.ndarray] = None,
        weights: Optional[Union[Mapping[str, float], Sequence[float]]] = None,
    ) -> np.ndarray:
        """Aggregate only ``main_idx``, leaving ``fp_idx`` untouched from ``base_params``."""
        if not client_params:
            raise ValueError("client_params must be non-empty")
        if isinstance(client_params, Mapping):
            keys = list(client_params.keys())
            arrays = [self._validate(client_params[k]) for k in keys]
            raw_w = ([float(weights[k]) for k in keys] if isinstance(weights, Mapping)
                     else (list(weights) if weights is not None else [1.0] * len(keys)))
        else:
            arrays = [self._validate(p) for p in client_params]
            raw_w = list(weights) if weights is not None else [1.0] * len(arrays)
        if len(raw_w) != len(arrays) or any(w < 0.0 or not math.isfinite(w) for w in raw_w):
            raise ValueError("weights must match client_params and be finite non-negative")
        total_w = sum(raw_w)
        if total_w <= 0.0:
            raise ValueError("total aggregation weight must be > 0")
        out = (self._validate(base_params).copy() if base_params is not None
               else np.zeros(self.param_dim, dtype=np.float64))
        out[self.main_idx] = sum((w / total_w) * a[self.main_idx] for a, w in zip(arrays, raw_w))
        return out

    def compute_fss(self, model_params: np.ndarray, client_id: str, *,
                    hinge_cap: float = 1.0) -> float:
        """Compute FedTracker continuous hinge-capped Fingerprint Similarity Score."""
        arr = self._validate(model_params)
        fp_pm = np.where(self.codebook.get_codeword(client_id) > 0, 1.0, -1.0)
        return float(np.mean(np.minimum(hinge_cap, fp_pm * _matvec(self.E_fp, arr[self.fp_idx]))))

    def verify_ownership(
        self, model_params: np.ndarray, *,
        trigger_eval: Optional[Callable[[np.ndarray], Any]] = None,
        trigger_chance: float = 0.1, trigger_total: Optional[int] = None,
        alpha: float = 0.01, bdr_threshold: float = 0.75, trigger_threshold: float = 0.5,
    ) -> OwnershipReport:
        """Run dual white-box (BDR + binomial tail) and optional black-box trigger checks."""
        arr = self._validate(model_params)
        if not 0.0 < alpha < 1.0 or not math.isfinite(alpha):
            raise ValueError("alpha must lie strictly in (0, 1)")
        if not 0.0 <= bdr_threshold <= 1.0 or not math.isfinite(bdr_threshold):
            raise ValueError("bdr_threshold must lie in [0, 1]")
        extracted = np.where(_matvec(self.E_global, arr[self.main_idx]) >= 0.0, 1.0, -1.0)
        matches = int(np.sum(extracted == self.global_bits))
        bdr = matches / self.watermark_bits
        p_val = _binom_upper_tail(matches, self.watermark_bits, 0.5)
        wb_ok = bdr >= bdr_threshold and p_val <= alpha

        trig_acc: Optional[float] = None
        trig_p: Optional[float] = None
        bb_ok = True
        if trigger_eval is not None:
            res = trigger_eval(arr)
            if isinstance(res, tuple):
                correct, total = int(res[0]), int(res[1])
                chance = float(res[2]) if len(res) > 2 else trigger_chance
                if total < 1 or not 0 <= correct <= total:
                    raise ValueError(f"invalid trigger_eval counts {(correct, total)!r}")
                if not 0.0 < chance < 1.0 or not math.isfinite(chance):
                    raise ValueError(f"trigger_chance must lie in (0, 1), got {chance!r}")
                trig_acc = correct / total
                trig_p = _binom_upper_tail(correct, total, chance)
                bb_ok = trig_p <= alpha
            else:
                trig_acc = float(res)
                if not 0.0 <= trig_acc <= 1.0 or not math.isfinite(trig_acc):
                    raise ValueError(f"trigger_eval accuracy must lie in [0, 1], got {trig_acc!r}")
                if trigger_total is not None and trigger_total > 0:
                    correct = max(0, min(trigger_total, int(round(trig_acc * trigger_total))))
                    trig_p = _binom_upper_tail(correct, trigger_total, trigger_chance)
                    bb_ok = trig_p <= alpha
                else:
                    bb_ok = trig_acc >= trigger_threshold

        return OwnershipReport(
            verified=bool(wb_ok and bb_ok), bit_detection_rate=float(bdr),
            p_value=float(p_val), trigger_accuracy=trig_acc, trigger_p_value=trig_p,
        )

    def trace_traitors(
        self, model_params: np.ndarray, *, top_k: Optional[int] = 5, fss_cap: float = 1.0,
        alpha: float = 0.01, bonferroni: bool = True,
    ) -> List[TraitorAttribution]:
        """Rank enrolled clients by Tardos z-score, FedTracker FSS, and bit match rate."""
        arr = self._validate(model_params)
        if not self.codebook.enrolled_clients:
            return []
        bits = (_matvec(self.E_fp, arr[self.fp_idx]) >= 0.0).astype(np.int8)
        z_scores = self.codebook.score_clients(bits)
        match_rates = self.codebook.bit_match_rates(bits)
        z_thresh = self.codebook.accusation_threshold(
            alpha=alpha, num_clients=len(z_scores), bonferroni=bonferroni
        )
        ranked = [
            TraitorAttribution(
                client_id=cid, tardos_z_score=z_scores[cid],
                fss_score=self.compute_fss(arr, cid, hinge_cap=fss_cap),
                bit_match_rate=match_rates[cid],
                is_accused=(z_scores[cid] >= z_thresh),
            )
            for cid in z_scores
        ]
        ranked.sort(key=lambda a: (a.tardos_z_score, a.fss_score, a.bit_match_rate), reverse=True)
        return ranked[:top_k] if top_k is not None else ranked

    def issue_receipt(
        self, model_params: np.ndarray, round_index: int, *, hmac_key: Union[bytes, str],
        trigger_eval: Optional[Callable[[np.ndarray], Any]] = None,
        trigger_chance: float = 0.1, trigger_total: Optional[int] = None,
        top_k: int = 3, alpha: float = 0.01, bdr_threshold: float = 0.75,
    ) -> ProvenanceReceipt:
        """Verify ownership, trace top suspects, and mint an HMAC-SHA256 provenance receipt."""
        arr = self._validate(model_params)
        key = _coerce_key(hmac_key)
        sha = hashlib.sha256(np.ascontiguousarray(arr, dtype=np.float64).tobytes()).hexdigest()
        own = self.verify_ownership(
            arr, trigger_eval=trigger_eval, trigger_chance=trigger_chance,
            trigger_total=trigger_total, alpha=alpha, bdr_threshold=bdr_threshold,
        )
        suspects = self.trace_traitors(arr, top_k=top_k)
        mac = hmac.new(key, _receipt_payload(sha, round_index, own, suspects),
                       hashlib.sha256).hexdigest()
        return ProvenanceReceipt(sha, int(round_index), own, suspects, mac)

    @staticmethod
    def verify_receipt(receipt: ProvenanceReceipt, *, hmac_key: Union[bytes, str]) -> bool:
        """Verify the HMAC-SHA256 tag on a ``ProvenanceReceipt`` in constant time."""
        key = _coerce_key(hmac_key)
        payload = _receipt_payload(
            receipt.model_sha256, receipt.round_index, receipt.ownership, receipt.top_suspects
        )
        expected = hmac.new(key, payload, hashlib.sha256).hexdigest()
        return hmac.compare_digest(receipt.hmac_hex, expected)
