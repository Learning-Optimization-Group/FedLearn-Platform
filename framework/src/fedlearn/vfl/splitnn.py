"""Torch-free vertical SplitNN trainer, protocols, and NumPy reference models."""
from __future__ import annotations

import math
from typing import Any, Protocol, Sequence, runtime_checkable
import warnings

import numpy as np

from fedlearn.vfl.ecdh_psi import PSIAlignment, run_ecdh_psi
from fedlearn.vfl.label_defense import (
    FedPassPassport,
    VFLDefenseConfig,
    audit_vfl_leakage,
    clip_and_noise,
    marvell_perturb,
    maxnorm_perturb,
    rr_with_prior,
)


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z_clipped = np.clip(z, -60.0, 60.0)
    return np.where(
        z >= 0.0,
        1.0 / (1.0 + np.exp(-np.maximum(z_clipped, 0.0))),
        np.exp(np.minimum(z_clipped, 0.0)) / (1.0 + np.exp(np.minimum(z_clipped, 0.0))),
    )


def _logits_to_proba(logits: np.ndarray) -> np.ndarray:
    if logits.shape[1] == 1:
        p = _sigmoid(logits[:, 0])
        return np.column_stack([1.0 - p, p])
    z_shift = logits - np.max(logits, axis=1, keepdims=True)
    exp_z = np.exp(z_shift)
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)


def _require_finite_array(arr: np.ndarray, name: str) -> np.ndarray:
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values (NaN/Inf)")
    return arr


@runtime_checkable
class SplitBottomModel(Protocol):
    """Protocol for passive/party bottom encoders in vertical SplitNN."""

    @property
    def embed_dim(self) -> int: ...

    def forward(self, x: np.ndarray) -> np.ndarray: ...

    def backward(self, grad_embed: np.ndarray) -> np.ndarray | None: ...

    def step(self, lr: float) -> None: ...


@runtime_checkable
class SplitTopModel(Protocol):
    """Protocol for the active party's top classifier head in vertical SplitNN."""

    def forward(self, embeddings: Sequence[np.ndarray]) -> np.ndarray: ...

    def backward(
        self,
        labels: np.ndarray,
        label_smoothing: float = 0.0,
    ) -> tuple[float, list[np.ndarray]]: ...

    def step(self, lr: float) -> None: ...


class LinearSplitBottom:
    """Pure-NumPy linear or two-layer ReLU MLP bottom encoder."""

    def __init__(
        self,
        in_dim: int,
        embed_dim: int,
        hidden_dim: int | None = None,
        l2_reg: float = 0.0,
        seed: int | None = None,
    ) -> None:
        if in_dim <= 0 or embed_dim <= 0:
            raise ValueError("in_dim and embed_dim must be positive")
        if hidden_dim is not None and hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive when provided")
        if not math.isfinite(l2_reg) or l2_reg < 0.0:
            raise ValueError("l2_reg must be finite and non-negative")
        self._in_dim = int(in_dim)
        self._embed_dim = int(embed_dim)
        self._hidden_dim = hidden_dim
        self.l2_reg = float(l2_reg)
        rng = np.random.default_rng(seed)
        if hidden_dim is None:
            self.w1 = rng.normal(0.0, 1.0 / math.sqrt(in_dim), size=(in_dim, embed_dim))
            self.b1 = np.zeros(embed_dim, dtype=np.float64)
            self.w2 = self.b2 = None
        else:
            self.w1 = rng.normal(0.0, math.sqrt(2.0 / in_dim), size=(in_dim, hidden_dim))
            self.b1 = np.zeros(hidden_dim, dtype=np.float64)
            self.w2 = rng.normal(0.0, 1.0 / math.sqrt(hidden_dim), size=(hidden_dim, embed_dim))
            self.b2 = np.zeros(embed_dim, dtype=np.float64)
        self._cache: tuple[np.ndarray, ...] | None = None
        self._grads: tuple[np.ndarray, ...] | None = None

    @property
    def embed_dim(self) -> int:
        return self._embed_dim

    def forward(self, x: np.ndarray) -> np.ndarray:
        arr = _require_finite_array(np.asarray(x, dtype=np.float64), "x")
        if arr.ndim != 2 or arr.shape[1] != self._in_dim or arr.shape[0] == 0:
            raise ValueError(f"Expected non-empty 2D input with shape (N, {self._in_dim}), got {arr.shape}")
        if self.w2 is None:
            self._cache = (arr,)
            return np.einsum("bi,ij->bj", arr, self.w1) + self.b1
        pre_act = np.einsum("bi,ij->bj", arr, self.w1) + self.b1
        hidden = np.maximum(pre_act, 0.0)
        self._cache = (arr, pre_act, hidden)
        return np.einsum("bi,ij->bj", hidden, self.w2) + self.b2

    def backward(self, grad_embed: np.ndarray) -> np.ndarray:
        if self._cache is None:
            raise RuntimeError("forward must be called before backward")
        g = _require_finite_array(np.asarray(grad_embed, dtype=np.float64), "grad_embed")
        expected_batch = self._cache[0].shape[0]
        if g.shape != (expected_batch, self._embed_dim):
            raise ValueError(f"Expected grad_embed shape {(expected_batch, self._embed_dim)}, got {g.shape}")
        if self.w2 is None:
            (x,) = self._cache
            gw1 = np.einsum("bi,bj->ij", x, g) + self.l2_reg * self.w1
            self._grads = (gw1, g.sum(axis=0))
            return np.einsum("bj,ij->bi", g, self.w1)
        x, pre_act, hidden = self._cache
        gw2 = np.einsum("bi,bj->ij", hidden, g) + self.l2_reg * self.w2
        gb2 = g.sum(axis=0)
        g_pre = np.einsum("bj,ij->bi", g, self.w2) * (pre_act > 0.0)
        gw1 = np.einsum("bi,bj->ij", x, g_pre) + self.l2_reg * self.w1
        self._grads = (gw1, g_pre.sum(axis=0), gw2, gb2)
        return np.einsum("bj,ij->bi", g_pre, self.w1)

    def step(self, lr: float) -> None:
        if self._grads is None:
            raise RuntimeError("backward must be called before step")
        if not math.isfinite(lr) or lr <= 0.0:
            raise ValueError("lr must be finite and positive")
        if self.w2 is None:
            gw1, gb1 = self._grads
            self.w1 -= lr * gw1
            self.b1 -= lr * gb1
        else:
            gw1, gb1, gw2, gb2 = self._grads
            self.w1 -= lr * gw1
            self.b1 -= lr * gb1
            self.w2 -= lr * gw2
            self.b2 -= lr * gb2
        self._grads = None


class LogisticSplitTop:
    """Pure-NumPy logistic/softmax top head with optional label smoothing."""

    def __init__(
        self,
        embed_dims: Sequence[int] | int,
        num_classes: int = 2,
        l2_reg: float = 0.0,
        seed: int | None = None,
    ) -> None:
        dims = [int(embed_dims)] if isinstance(embed_dims, int) else [int(d) for d in embed_dims]
        if not dims or any(d <= 0 for d in dims):
            raise ValueError("embed_dims must be non-empty positive integers")
        if num_classes < 2:
            raise ValueError("num_classes must be >= 2")
        if not math.isfinite(l2_reg) or l2_reg < 0.0:
            raise ValueError("l2_reg must be finite and non-negative")
        self.embed_dims = dims
        self.num_classes = int(num_classes)
        self.l2_reg = float(l2_reg)
        out_dim = 1 if num_classes == 2 else num_classes
        total_dim = sum(dims)
        rng = np.random.default_rng(seed)
        self.weights = rng.normal(0.0, 1.0 / math.sqrt(total_dim), size=(total_dim, out_dim))
        self.bias = np.zeros(out_dim, dtype=np.float64)
        self._last_concat: np.ndarray | None = None
        self._last_logits: np.ndarray | None = None
        self._grads: tuple[np.ndarray, np.ndarray] | None = None

    def forward(self, embeddings: Sequence[np.ndarray]) -> np.ndarray:
        if len(embeddings) != len(self.embed_dims):
            raise ValueError(f"Expected {len(self.embed_dims)} embeddings, got {len(embeddings)}")
        arrays = [_require_finite_array(np.asarray(e, dtype=np.float64), "embeddings") for e in embeddings]
        if any(a.ndim != 2 or a.shape[1] != d for a, d in zip(arrays, self.embed_dims)):
            raise ValueError(f"Embedding shapes do not match embed_dims={self.embed_dims}")
        if len({a.shape[0] for a in arrays}) != 1:
            raise ValueError("All party embeddings must share the same batch size")
        concat = np.concatenate(arrays, axis=1)
        if concat.shape[0] == 0:
            raise ValueError("Batch size must be positive")
        self._last_concat = concat
        self._last_logits = np.einsum("bi,ij->bj", concat, self.weights) + self.bias
        return self._last_logits

    def backward(
        self,
        labels: np.ndarray,
        label_smoothing: float = 0.0,
    ) -> tuple[float, list[np.ndarray]]:
        if self._last_logits is None or self._last_concat is None:
            raise RuntimeError("forward must be called before backward")
        if not math.isfinite(label_smoothing) or not (0.0 <= label_smoothing < 1.0):
            raise ValueError("label_smoothing must satisfy 0.0 <= label_smoothing < 1.0")
        y = np.asarray(labels)
        batch_size = self._last_logits.shape[0]
        if y.shape != (batch_size,):
            raise ValueError(f"labels must have shape {(batch_size,)}, got {y.shape}")

        if self.num_classes == 2:
            if not np.all((y == 0) | (y == 1)):
                raise ValueError("Binary labels must contain only 0 and 1")
            z = self._last_logits[:, 0]
            yf = y.astype(np.float64)
            y_smooth = (1.0 - label_smoothing) * yf + 0.5 * label_smoothing
            probs = _sigmoid(z)
            loss_vec = np.maximum(z, 0.0) - z * y_smooth + np.log1p(np.exp(-np.abs(z)))
            loss = float(np.mean(loss_vec))
            dz = ((probs - y_smooth) / batch_size)[:, None]
        else:
            yi = y.astype(np.int64)
            if np.any((yi < 0) | (yi >= self.num_classes)):
                raise ValueError(f"Multiclass labels must be in [0, {self.num_classes - 1}]")
            z_shift = self._last_logits - np.max(self._last_logits, axis=1, keepdims=True)
            exp_z = np.exp(z_shift)
            sum_exp = np.sum(exp_z, axis=1, keepdims=True)
            probs = exp_z / sum_exp
            targets = np.eye(self.num_classes, dtype=np.float64)[yi]
            t_smooth = (1.0 - label_smoothing) * targets + label_smoothing / self.num_classes
            loss = float(-np.mean(np.sum(t_smooth * (z_shift - np.log(sum_exp)), axis=1)))
            dz = (probs - t_smooth) / batch_size

        if self.l2_reg > 0.0:
            loss += 0.5 * self.l2_reg * float(np.sum(self.weights * self.weights))
        gw = np.einsum("bi,bj->ij", self._last_concat, dz) + self.l2_reg * self.weights
        self._grads = (gw, dz.sum(axis=0))
        grad_concat = np.einsum("bj,ij->bi", dz, self.weights)
        splits = np.cumsum(self.embed_dims[:-1]).tolist()
        return loss, [g.copy() for g in np.split(grad_concat, splits, axis=1)]

    def step(self, lr: float) -> None:
        if self._grads is None:
            raise RuntimeError("backward must be called before step")
        if not math.isfinite(lr) or lr <= 0.0:
            raise ValueError("lr must be finite and positive")
        gw, gb = self._grads
        self.weights -= lr * gw
        self.bias -= lr * gb
        self._grads = None

    def predict_proba(self, embeddings: Sequence[np.ndarray]) -> np.ndarray:
        return _logits_to_proba(self.forward(embeddings))


class VerticalSplitTrainer:
    """Orchestrates ECDH-PSI alignment, SplitNN training, and label-leakage defenses."""

    def __init__(
        self,
        bottom_models: Sequence[SplitBottomModel],
        top_model: SplitTopModel,
        defense: VFLDefenseConfig | None = None,
        lr: float = 0.05,
        seed: int | None = None,
        passports: Sequence[FedPassPassport | None] | None = None,
        active_party: int | None = None,
    ) -> None:
        if not bottom_models:
            raise ValueError("At least one bottom model is required")
        if not math.isfinite(lr) or lr <= 0.0:
            raise ValueError("lr must be finite and positive")
        self.bottom_models = list(bottom_models)
        self.top_model = top_model
        self.defense = defense if defense is not None else VFLDefenseConfig()
        self.lr = float(lr)
        self.active_party = active_party
        self._rng = np.random.default_rng(seed)
        if passports is not None:
            if len(passports) != len(self.bottom_models):
                raise ValueError("passports length must match bottom_models length")
            self.passports: list[FedPassPassport | None] = list(passports)
        elif self.defense.use_passport:
            self.passports = [
                FedPassPassport(m.embed_dim, seed=int(self._rng.integers(0, 2**31 - 1)))
                for m in self.bottom_models
            ]
        else:
            self.passports = [None] * len(self.bottom_models)

    def align_datasets(
        self,
        party_ids: Sequence[Sequence[str | bytes]],
        party_features: Sequence[np.ndarray],
        labels: np.ndarray,
        active_party: int = 0,
    ) -> tuple[list[np.ndarray], np.ndarray, list[PSIAlignment]]:
        """Align multi-party features and active-party labels via P-256 ECDH-PSI."""
        n_parties = len(self.bottom_models)
        if len(party_ids) != n_parties or len(party_features) != n_parties:
            raise ValueError("party_ids and party_features must match bottom_models length")
        if not (0 <= active_party < n_parties):
            raise ValueError("active_party index out of range")
        for idx, (ids, feats) in enumerate(zip(party_ids, party_features)):
            if len(ids) != np.asarray(feats).shape[0]:
                raise ValueError(f"party_ids[{idx}] length does not match party_features[{idx}] row count")
        y_arr = np.asarray(labels)
        if y_arr.shape[0] != len(party_ids[active_party]):
            raise ValueError("labels length must match active_party row count")

        if n_parties == 2:
            other = 1 - active_party
            a_align, p_align = run_ecdh_psi(party_ids[active_party], party_ids[other])
            alignments = [a_align, p_align] if active_party == 0 else [p_align, a_align]
        else:
            common_anchor = list(range(len(party_ids[active_party])))
            for idx in range(n_parties):
                if idx == active_party:
                    continue
                anchor_ids = [party_ids[active_party][i] for i in common_anchor]
                a_align, _ = run_ecdh_psi(anchor_ids, party_ids[idx])
                common_anchor = [common_anchor[pos] for pos in a_align.local_indices]

            anchor_ids = [party_ids[active_party][i] for i in common_anchor]
            alignments = []
            last_digest = ""
            for idx in range(n_parties):
                if idx == active_party:
                    alignments.append(
                        PSIAlignment(
                            local_indices=common_anchor,
                            intersection_size=len(common_anchor),
                            protocol_digest="",
                        )
                    )
                    continue
                a_align, p_align = run_ecdh_psi(anchor_ids, party_ids[idx])
                if len(a_align.local_indices) != len(anchor_ids):
                    raise RuntimeError("PSI intersection changed during multi-party alignment")
                last_digest = p_align.protocol_digest
                reordered = [0] * len(anchor_ids)
                for anchor_pos, peer_row in zip(a_align.local_indices, p_align.local_indices):
                    reordered[anchor_pos] = peer_row
                alignments.append(
                    PSIAlignment(
                        local_indices=reordered,
                        intersection_size=p_align.intersection_size,
                        protocol_digest=p_align.protocol_digest,
                    )
                )
            alignments[active_party] = PSIAlignment(
                local_indices=common_anchor,
                intersection_size=len(common_anchor),
                protocol_digest=last_digest,
            )

        aligned_x = [
            np.asarray(party_features[idx])[np.asarray(align.local_indices, dtype=np.int64)]
            for idx, align in enumerate(alignments)
        ]
        y_idx = np.asarray(alignments[active_party].local_indices, dtype=np.int64)
        aligned_y = y_arr[y_idx]
        return aligned_x, aligned_y, alignments

    def _defend_grad(self, grad: np.ndarray, labels: np.ndarray) -> np.ndarray:
        g = _require_finite_array(np.asarray(grad, dtype=np.float64), "grad")
        mode = self.defense.mode
        if mode == "marvell":
            return marvell_perturb(g, labels, budget=self.defense.marvell_budget, rng=self._rng)
        if mode == "maxnorm":
            return maxnorm_perturb(g, rng=self._rng)
        if mode == "dp_grad":
            return clip_and_noise(
                g,
                clip_norm=self.defense.grad_clip_norm,
                noise_std=self.defense.grad_noise_std,
                rng=self._rng,
            )
        return g

    def _execute_step(
        self,
        party_features: Sequence[np.ndarray],
        labels: np.ndarray,
        *,
        compute_leakage: bool = False,
        capture_diag_grad: bool = False,
    ) -> tuple[dict[str, Any], np.ndarray | None]:
        if len(party_features) != len(self.bottom_models):
            raise ValueError("party_features length must match bottom_models length")
        embeds = []
        for idx, (model, x) in enumerate(zip(self.bottom_models, party_features)):
            h = _require_finite_array(np.asarray(model.forward(x), dtype=np.float64), "bottom_embed")
            passport = self.passports[idx]
            if passport is not None:
                h = passport.forward(h)
            if self.defense.embed_clip_norm is not None or self.defense.embed_noise_std > 0.0:
                h = clip_and_noise(
                    h,
                    clip_norm=self.defense.embed_clip_norm,
                    noise_std=self.defense.embed_noise_std,
                    rng=self._rng,
                )
            embeds.append(h)

        self.top_model.forward(embeds)
        loss, top_grads = self.top_model.backward(
            labels,
            label_smoothing=self.defense.label_smoothing,
        )

        defended_grads: list[np.ndarray] = []
        for idx, (model, grad) in enumerate(zip(self.bottom_models, top_grads)):
            if self.active_party is not None and idx == self.active_party:
                g = grad
            else:
                g = self._defend_grad(grad, labels)
            defended_grads.append(g)
            passport = self.passports[idx]
            model.backward(passport.backward(g) if passport is not None else g)

        self.top_model.step(self.lr)
        for model in self.bottom_models:
            model.step(self.lr)

        out: dict[str, Any] = {"loss": float(loss)}
        diag_grad: np.ndarray | None = None
        if compute_leakage or capture_diag_grad:
            diag_idx = next(
                (i for i in range(len(defended_grads)) if i != self.active_party),
                0,
            )
            diag_grad = defended_grads[diag_idx]
            if compute_leakage:
                out["leakage"] = audit_vfl_leakage(
                    diag_grad,
                    labels,
                    max_audit_samples=self.defense.audit_max_samples,
                )
        return out, diag_grad if capture_diag_grad else None

    def train_step(
        self,
        party_features: Sequence[np.ndarray],
        labels: np.ndarray,
        compute_leakage: bool = False,
    ) -> dict[str, Any]:
        """Execute one forward, defense-perturbed backward, and optimizer step."""
        if self.defense.mode == "rr_with_prior":
            warnings.warn(
                "VFLDefenseConfig(mode='rr_with_prior') applies randomized response once in "
                "VerticalSplitTrainer.fit(); calling train_step() directly uses labels as provided "
                "without re-randomizing.",
                UserWarning,
                stacklevel=2,
            )
        out, _ = self._execute_step(
            party_features,
            labels,
            compute_leakage=compute_leakage,
            capture_diag_grad=False,
        )
        return out

    def fit(
        self,
        party_features: Sequence[np.ndarray],
        labels: np.ndarray,
        epochs: int = 10,
        batch_size: int | None = None,
        party_ids: Sequence[Sequence[str | bytes]] | None = None,
        active_party: int | None = None,
        compute_leakage: bool = False,
    ) -> list[dict[str, Any]]:
        """Optionally run ECDH-PSI alignment and train for ``epochs`` passes."""
        xs = [np.asarray(x) for x in party_features]
        y = np.asarray(labels)
        if party_ids is not None:
            ap = 0 if active_party is None else active_party
            xs, y, _ = self.align_datasets(party_ids, xs, y, active_party=ap)
        n = y.shape[0]
        if n == 0 or epochs <= 0:
            return []
        if batch_size is not None and batch_size <= 0:
            raise ValueError("batch_size must be positive when provided")

        y_train = y
        if self.defense.mode == "rr_with_prior":
            if self.defense.rr_epsilon is None:
                raise ValueError("rr_epsilon must be configured when mode='rr_with_prior'")
            if hasattr(self.top_model, "num_classes"):
                num_classes = int(self.top_model.num_classes)
            elif self.defense.rr_prior is not None:
                num_classes = len(self.defense.rr_prior)
            else:
                num_classes = max(2, int(np.max(y)) + 1)
            prior_arr = (
                np.asarray(self.defense.rr_prior, dtype=np.float64)
                if self.defense.rr_prior is not None
                else None
            )
            if prior_arr is not None and prior_arr.shape != (num_classes,):
                raise ValueError(
                    f"rr_prior length {prior_arr.shape[0]} must match num_classes={num_classes}"
                )
            y_train, _ = rr_with_prior(
                y,
                epsilon=self.defense.rr_epsilon,
                num_classes=num_classes,
                prior=prior_arr,
                rng=self._rng,
            )

        bs = n if batch_size is None or batch_size >= n else int(batch_size)
        audit_cap = self.defense.audit_max_samples
        history: list[dict[str, Any]] = []
        for epoch in range(epochs):
            perm = self._rng.permutation(n)
            losses: list[float] = []
            audit_grads: list[np.ndarray] = []
            audit_labels: list[np.ndarray] = []
            audit_collected = 0
            for start in range(0, n, bs):
                idx = perm[start : start + bs]
                need_grad = compute_leakage and len(idx) == bs and audit_collected < audit_cap
                res, diag_grad = self._execute_step(
                    [x[idx] for x in xs],
                    y_train[idx],
                    compute_leakage=False,
                    capture_diag_grad=need_grad,
                )
                losses.append(res["loss"])
                if need_grad and diag_grad is not None:
                    audit_grads.append(diag_grad)
                    audit_labels.append(y[idx])
                    audit_collected += len(idx)
            entry: dict[str, Any] = {"epoch": epoch, "loss": float(np.mean(losses))}
            if compute_leakage and audit_grads:
                g_slice = np.concatenate(audit_grads, axis=0)[:audit_cap]
                y_slice = np.concatenate(audit_labels, axis=0)[:audit_cap]
                entry["leakage"] = audit_vfl_leakage(
                    g_slice,
                    y_slice,
                    max_audit_samples=audit_cap,
                    seed=epoch,
                )
            history.append(entry)
        return history

    def predict_proba(self, party_features: Sequence[np.ndarray]) -> np.ndarray:
        """Compute predicted class probabilities across aligned party features."""
        embeds = []
        for idx, (model, x) in enumerate(zip(self.bottom_models, party_features)):
            h = model.forward(x)
            passport = self.passports[idx]
            embeds.append(passport.forward(h) if passport is not None else h)
        if hasattr(self.top_model, "predict_proba"):
            return self.top_model.predict_proba(embeds)
        return _logits_to_proba(self.top_model.forward(embeds))

    def predict(self, party_features: Sequence[np.ndarray]) -> np.ndarray:
        """Compute argmax class predictions across aligned party features."""
        return np.argmax(self.predict_proba(party_features), axis=1)
