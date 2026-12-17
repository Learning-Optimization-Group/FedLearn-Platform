"""Research-only per-client update recorder with indexed digests and checkpoint rollback handles.

With ``FEDLEARN_RECORD_CLIENT_UPDATES=<path>``, accepted DeComFL updates and first-order model updates
are recorded after ingress clipping. Model records reference content-addressed float32 safetensors files
beside the JSONL log, so each client's update can be replayed independently.

Writing individual updates to disk exposes each client's contribution. It is therefore off unless asked for,
and refused on a run with secure aggregation or central differential privacy, whose purpose is that no
individual update is kept.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import hmac
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from fedlearn.communication.safetensors_codec import load_safetensors, save_safetensors

ENV_VAR = "FEDLEARN_RECORD_CLIENT_UPDATES"
TRANSCRIPT_ENV_VAR = "FEDLEARN_RECORD_ROUND_TRANSCRIPT"
GENESIS_TRANSCRIPT_SHA256 = "0" * 64


def _to_numpy_f32(value: Any) -> np.ndarray:
    """Convert a numpy array or torch-like tensor to contiguous float32 without importing torch."""
    if hasattr(value, "detach"):
        arr = value.detach().float().cpu().numpy()
    else:
        arr = np.asarray(value, dtype=np.float32)
    return np.ascontiguousarray(arr, dtype=np.float32)


def _to_numpy_dict(parameters: Dict[str, Any]) -> Dict[str, np.ndarray]:
    if not isinstance(parameters, dict) or not parameters:
        raise ValueError("parameters must be a non-empty mapping of parameter names to arrays/tensors")
    return {str(key): _to_numpy_f32(val) for key, val in parameters.items()}


def _serialize_state_dict(parameters: Dict[str, Any]) -> tuple[Dict[str, np.ndarray], bytes, str]:
    """Serialize a parameter mapping canonically in sorted key order and return (tensors, payload, sha256)."""
    tensors = _to_numpy_dict(parameters)
    ordered = sorted(tensors.items(), key=lambda item: item[0])
    payload = save_safetensors(ordered)
    return {k: v for k, v in ordered}, payload, hashlib.sha256(payload).hexdigest()


def hash_state_dict(parameters: Dict[str, Any]) -> str:
    """Return the canonical safetensors SHA-256 digest of a parameter dictionary without importing torch."""
    _, _, sha = _serialize_state_dict(parameters)
    return sha


def _l2_norm_dict(tensors: Dict[str, np.ndarray]) -> float:
    total_sq = 0.0
    for arr in tensors.values():
        v = arr.astype(np.float64, copy=False)
        total_sq += float(np.sum(v * v))
    return float(math.sqrt(total_sq))


def _atomic_write_bytes(target: Path, payload: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as fh:
            temporary = Path(fh.name)
            fh.write(payload)
        os.replace(temporary, target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


@dataclass(frozen=True)
class ClientUpdateDigest:
    """Indexed cryptographic digest, norm, and shape summary for one accepted client update."""

    round_number: int
    client_id: str
    num_examples: int
    sha256: str
    l2_norm: float
    param_shapes: Dict[str, tuple[int, ...]]
    kind: str
    artifact_path: Optional[str] = None
    sensitivity: Optional[float] = None


@dataclass(frozen=True)
class RoundDeltaRecord:
    """Indexed aggregated parameter delta record for one completed federated round."""

    round_number: int
    client_ids: tuple[str, ...]
    global_before_sha256: Optional[str]
    global_after_sha256: Optional[str]
    delta_sha256: str
    l2_norm: float
    param_shapes: Dict[str, tuple[int, ...]]
    artifact_path: str


@dataclass(frozen=True)
class CheckpointHandle:
    """Integrity-checked handle referencing a checkpointed global model state."""

    round_number: int
    checkpoint_id: str
    sha256: str
    path: str
    param_shapes: Dict[str, tuple[int, ...]]
    participating_clients: tuple[str, ...]
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RoundTranscriptEntry:
    """Tamper-evident, identity-free per-round commitment transcript entry."""

    round_number: int
    global_before_sha256: Optional[str]
    global_after_sha256: str
    delta_sha256: Optional[str] = None
    participant_count: Optional[int] = None
    commitment_only: bool = False
    privacy_protected: bool = False
    prev_transcript_sha256: str = GENESIS_TRANSCRIPT_SHA256
    transcript_sha256: str = ""


def _transcript_canonical_bytes(
    *,
    round_number: int,
    global_before_sha256: Optional[str],
    global_after_sha256: str,
    delta_sha256: Optional[str],
    participant_count: Optional[int],
    commitment_only: bool,
    privacy_protected: bool,
    prev_transcript_sha256: str,
) -> bytes:
    payload: Dict[str, Any] = {
        "kind": "round_transcript",
        "round_number": int(round_number),
        "global_before_sha256": global_before_sha256,
        "global_after_sha256": str(global_after_sha256),
        "delta_sha256": delta_sha256,
        "commitment_only": bool(commitment_only),
        "privacy_protected": bool(privacy_protected),
        "prev_transcript_sha256": str(prev_transcript_sha256),
    }
    if not privacy_protected and participant_count is not None:
        payload["participant_count"] = int(participant_count)
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


class ClientUpdateRecorder:
    """Appends accepted client updates to JSONL and maintains indexed digests, transcripts, and rollback handles."""

    def __init__(self, path: os.PathLike | str, *, commitment_only: bool = False):
        self.path = Path(path)
        self.index_path = self.path.with_name(self.path.name + ".unlearning_index.jsonl")
        self.commitment_only = bool(commitment_only)
        self._digests: list[ClientUpdateDigest] = []
        self._by_client: dict[str, list[ClientUpdateDigest]] = {}
        self._by_round: dict[int, list[ClientUpdateDigest]] = {}
        self._by_key: dict[tuple[int, str], ClientUpdateDigest] = {}
        self._round_deltas: dict[int, RoundDeltaRecord] = {}
        self._checkpoints: dict[int, CheckpointHandle] = {}
        self._transcripts: list[RoundTranscriptEntry] = []
        self._transcript_by_round: dict[int, RoundTranscriptEntry] = {}

    def _require_full_recorder(self, operation: str) -> None:
        if self.commitment_only:
            raise ValueError(f"{operation} is forbidden when commitment_only=True")

    def _index_digest(self, digest: ClientUpdateDigest) -> None:
        self._digests.append(digest)
        self._by_client.setdefault(digest.client_id, []).append(digest)
        self._by_round.setdefault(digest.round_number, []).append(digest)
        self._by_key[(digest.round_number, digest.client_id)] = digest

    def _append_sidecar(self, entry: dict) -> None:
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        with self.index_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, sort_keys=True, allow_nan=False) + "\n")

    def record_decomfl(
        self,
        round_number: int,
        client_id: str,
        gradient_scalars: List[List[float]],
        num_examples: int,
        timings: Optional[dict] = None,
    ) -> None:
        self._require_full_recorder("record_decomfl")
        line = {
            "round": round_number,
            "client_id": client_id,
            "num_examples": num_examples,
            "gradient_scalars": gradient_scalars,
        }
        if timings:
            line["timings"] = timings
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(line) + "\n")

        arr = np.asarray(gradient_scalars, dtype=np.float64)
        payload = json.dumps(gradient_scalars, separators=(",", ":"), allow_nan=False).encode("utf-8")
        digest = ClientUpdateDigest(
            round_number=int(round_number),
            client_id=str(client_id),
            num_examples=int(num_examples),
            sha256=hashlib.sha256(payload).hexdigest(),
            l2_norm=float(np.linalg.norm(arr)),
            param_shapes={"gradient_scalars": tuple(arr.shape)},
            kind="decomfl",
            artifact_path=None,
            sensitivity=float(np.linalg.norm(arr)),
        )
        self._index_digest(digest)

    def record_model(
        self,
        round_number: int,
        client_id: str,
        parameters,
        num_examples: int,
        timings: Optional[dict] = None,
        *,
        sensitivity: Optional[float] = None,
    ) -> ClientUpdateDigest:
        self._require_full_recorder("record_model")
        sens_val: Optional[float] = None
        if sensitivity is not None:
            sens_val = float(sensitivity)
            if not math.isfinite(sens_val) or sens_val < 0.0:
                raise ValueError("sensitivity must be finite and non-negative")

        tensors, payload, sha = _serialize_state_dict(parameters)
        directory = self.path.with_name(self.path.name + ".states")
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / (sha + ".safetensors")
        _atomic_write_bytes(target, payload)
        rel_path = str(target.relative_to(self.path.parent))

        line: Dict[str, Any] = {
            "round": round_number,
            "client_id": client_id,
            "num_examples": num_examples,
            "model_state": {
                "codec": "safetensors-f32-v1",
                "path": rel_path,
                "sha256": sha,
                "bytes": len(payload),
            },
        }
        if sens_val is not None:
            line["sensitivity"] = sens_val
        if timings:
            line["timings"] = timings
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(line, allow_nan=False) + "\n")

        norm = _l2_norm_dict(tensors)
        digest = ClientUpdateDigest(
            round_number=int(round_number),
            client_id=str(client_id),
            num_examples=int(num_examples),
            sha256=sha,
            l2_norm=norm,
            param_shapes={k: tuple(v.shape) for k, v in tensors.items()},
            kind="model",
            artifact_path=rel_path,
            sensitivity=sens_val,
        )
        self._index_digest(digest)
        return digest

    def record_round_delta(
        self,
        round_number: int,
        delta_parameters,
        *,
        client_ids: Sequence[str] = (),
        global_before_sha256: Optional[str] = None,
        global_after_sha256: Optional[str] = None,
    ) -> RoundDeltaRecord:
        """Persist and index an aggregated per-round parameter delta."""
        self._require_full_recorder("record_round_delta")
        r = int(round_number)
        if r in self._round_deltas:
            raise ValueError(f"duplicate round_delta for round {r}")
        tensors, payload, sha = _serialize_state_dict(delta_parameters)
        directory = self.path.with_name(self.path.name + ".deltas")
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / f"round-{r:06d}-{sha[:12]}.safetensors"
        _atomic_write_bytes(target, payload)
        rel_path = str(target.relative_to(self.path.parent))

        record = RoundDeltaRecord(
            round_number=r,
            client_ids=tuple(str(c) for c in client_ids),
            global_before_sha256=global_before_sha256,
            global_after_sha256=global_after_sha256,
            delta_sha256=sha,
            l2_norm=_l2_norm_dict(tensors),
            param_shapes={k: tuple(v.shape) for k, v in tensors.items()},
            artifact_path=rel_path,
        )
        self._round_deltas[record.round_number] = record
        self._append_sidecar(
            {
                "kind": "round_delta",
                "round_number": record.round_number,
                "client_ids": list(record.client_ids),
                "global_before_sha256": record.global_before_sha256,
                "global_after_sha256": record.global_after_sha256,
                "delta_sha256": record.delta_sha256,
                "l2_norm": record.l2_norm,
                "param_shapes": {k: list(v) for k, v in record.param_shapes.items()},
                "artifact_path": record.artifact_path,
            }
        )
        return record

    def record_checkpoint(
        self,
        round_number: int,
        global_parameters,
        *,
        participating_clients: Sequence[str] = (),
        metadata: Optional[dict[str, Any]] = None,
    ) -> CheckpointHandle:
        """Persist and index an integrity-checked global checkpoint handle for rollback."""
        self._require_full_recorder("record_checkpoint")
        r = int(round_number)
        if r < 0:
            raise ValueError(f"checkpoint round_number must be >= 0, got {r}")
        if r in self._checkpoints:
            raise ValueError(f"duplicate checkpoint for round {r}")
        tensors, payload, sha = _serialize_state_dict(global_parameters)
        directory = self.path.with_name(self.path.name + ".checkpoints")
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / f"round-{r:06d}-{sha[:12]}.safetensors"
        _atomic_write_bytes(target, payload)
        rel_path = str(target.relative_to(self.path.parent))

        handle = CheckpointHandle(
            round_number=r,
            checkpoint_id=f"ckpt-r{r}-{sha[:12]}",
            sha256=sha,
            path=rel_path,
            param_shapes={k: tuple(v.shape) for k, v in tensors.items()},
            participating_clients=tuple(str(c) for c in participating_clients),
            metadata=dict(metadata) if metadata else {},
        )
        self._checkpoints[handle.round_number] = handle
        self._append_sidecar(
            {
                "kind": "checkpoint",
                "round_number": handle.round_number,
                "checkpoint_id": handle.checkpoint_id,
                "sha256": handle.sha256,
                "path": handle.path,
                "param_shapes": {k: list(v) for k, v in handle.param_shapes.items()},
                "participating_clients": list(handle.participating_clients),
                "metadata": handle.metadata,
            }
        )
        return handle

    def record_round_transcript(
        self,
        round_number: int,
        global_before_sha256: Optional[str] = None,
        global_after_sha256: Optional[str] = None,
        *,
        delta_sha256: Optional[str] = None,
        participant_count: Optional[int] = None,
        commitment_only: Optional[bool] = None,
        privacy_protected: bool = False,
    ) -> RoundTranscriptEntry:
        """Append a hash-chained, client-identity-free round commitment entry to the transcript."""
        r = int(round_number)
        if r < 0:
            raise ValueError(f"transcript round_number must be >= 0, got {r}")
        if r in self._transcript_by_round:
            raise ValueError(f"duplicate round_transcript for round {r}")
        if self._transcripts and r <= self._transcripts[-1].round_number:
            raise ValueError(
                f"transcript round_number {r} must be greater than previous round {self._transcripts[-1].round_number}"
            )
        if not isinstance(global_after_sha256, str) or not global_after_sha256.strip():
            raise ValueError("global_after_sha256 must be a non-empty SHA-256 string")
        if global_before_sha256 is not None and (
            not isinstance(global_before_sha256, str) or not global_before_sha256.strip()
        ):
            raise ValueError("global_before_sha256 must be None or a non-empty SHA-256 string")

        is_priv = bool(privacy_protected)
        is_commit = self.commitment_only if commitment_only is None else (bool(commitment_only) or self.commitment_only)
        eff_delta = None if (is_priv or is_commit or delta_sha256 is None) else str(delta_sha256)
        eff_count: Optional[int] = None
        if not is_priv and participant_count is not None:
            eff_count = int(participant_count)
            if eff_count < 0:
                raise ValueError(f"participant_count must be >= 0, got {eff_count}")

        prev_sha = self.latest_transcript_sha256()
        canonical = _transcript_canonical_bytes(
            round_number=r,
            global_before_sha256=global_before_sha256,
            global_after_sha256=global_after_sha256,
            delta_sha256=eff_delta,
            participant_count=eff_count,
            commitment_only=is_commit,
            privacy_protected=is_priv,
            prev_transcript_sha256=prev_sha,
        )
        t_sha = hashlib.sha256(canonical).hexdigest()

        entry = RoundTranscriptEntry(
            round_number=r,
            global_before_sha256=global_before_sha256,
            global_after_sha256=global_after_sha256,
            delta_sha256=eff_delta,
            participant_count=eff_count,
            commitment_only=is_commit,
            privacy_protected=is_priv,
            prev_transcript_sha256=prev_sha,
            transcript_sha256=t_sha,
        )
        self._transcripts.append(entry)
        self._transcript_by_round[r] = entry

        sidecar: Dict[str, Any] = {
            "kind": "round_transcript",
            "round_number": entry.round_number,
            "global_before_sha256": entry.global_before_sha256,
            "global_after_sha256": entry.global_after_sha256,
            "delta_sha256": entry.delta_sha256,
            "commitment_only": entry.commitment_only,
            "privacy_protected": entry.privacy_protected,
            "prev_transcript_sha256": entry.prev_transcript_sha256,
            "transcript_sha256": entry.transcript_sha256,
        }
        if not entry.privacy_protected and entry.participant_count is not None:
            sidecar["participant_count"] = entry.participant_count
        self._append_sidecar(sidecar)
        return entry

    def get_round_transcript(self, round_number: int) -> Optional[RoundTranscriptEntry]:
        """Return the recorded transcript entry for `round_number`, or None if absent."""
        return self._transcript_by_round.get(int(round_number))

    def list_transcripts(self) -> list[RoundTranscriptEntry]:
        """Return all recorded round transcript entries in chain order."""
        return list(self._transcripts)

    def latest_transcript_sha256(self) -> str:
        """Return the latest transcript entry SHA-256, or GENESIS_TRANSCRIPT_SHA256 when empty."""
        return self._transcripts[-1].transcript_sha256 if self._transcripts else GENESIS_TRANSCRIPT_SHA256

    @staticmethod
    def _validate_transcript_entries(entries: Sequence[RoundTranscriptEntry]) -> Optional[str]:
        expected_prev = GENESIS_TRANSCRIPT_SHA256
        seen_rounds: set[int] = set()
        last_round: Optional[int] = None
        for idx, entry in enumerate(entries):
            if entry.round_number < 0:
                return f"transcript[{idx}] has negative round_number {entry.round_number}"
            if entry.round_number in seen_rounds:
                return f"duplicate round_transcript for round {entry.round_number}"
            if last_round is not None and entry.round_number <= last_round:
                return (
                    f"transcript[{idx}] round_number {entry.round_number} "
                    f"did not advance past {last_round}"
                )
            if not isinstance(entry.global_after_sha256, str) or not entry.global_after_sha256.strip():
                return f"transcript[{idx}] missing global_after_sha256"
            if entry.privacy_protected and (entry.participant_count is not None or entry.delta_sha256 is not None):
                return f"transcript[{idx}] privacy_protected entry contains redacted fields"
            if entry.commitment_only and entry.delta_sha256 is not None:
                return f"transcript[{idx}] commitment_only entry contains delta_sha256"
            if not entry.prev_transcript_sha256 or not hmac.compare_digest(
                entry.prev_transcript_sha256, expected_prev
            ):
                return (
                    f"transcript[{idx}] prev_transcript_sha256 mismatch at round {entry.round_number}"
                )
            canonical = _transcript_canonical_bytes(
                round_number=entry.round_number,
                global_before_sha256=entry.global_before_sha256,
                global_after_sha256=entry.global_after_sha256,
                delta_sha256=entry.delta_sha256,
                participant_count=entry.participant_count,
                commitment_only=entry.commitment_only,
                privacy_protected=entry.privacy_protected,
                prev_transcript_sha256=entry.prev_transcript_sha256,
            )
            expected_sha = hashlib.sha256(canonical).hexdigest()
            if not entry.transcript_sha256 or not hmac.compare_digest(entry.transcript_sha256, expected_sha):
                return f"transcript[{idx}] transcript_sha256 mismatch at round {entry.round_number}"
            seen_rounds.add(entry.round_number)
            last_round = entry.round_number
            expected_prev = entry.transcript_sha256
        return None

    def verify_transcript_chain(self) -> bool:
        """Verify continuity and SHA-256 integrity across the in-memory transcript chain."""
        return self._validate_transcript_entries(self._transcripts) is None

    def _load_verified_safetensors(self, rel_path: str, expected_sha256: str) -> Dict[str, np.ndarray]:
        target = self.path.parent / rel_path
        payload = target.read_bytes()
        actual = hashlib.sha256(payload).hexdigest()
        if actual != expected_sha256:
            raise ValueError(f"artifact checksum mismatch for {rel_path}: expected {expected_sha256}, got {actual}")
        tensors, _ = load_safetensors(payload)
        return {name: arr for name, arr in tensors}

    def get_client_history(self, client_id: str) -> list[ClientUpdateDigest]:
        """Return all indexed update digests submitted by `client_id` in round order."""
        return sorted(self._by_client.get(client_id, []), key=lambda d: d.round_number)

    def get_round_digests(self, round_number: int) -> list[ClientUpdateDigest]:
        """Return all indexed client update digests recorded in `round_number`."""
        return list(self._by_round.get(int(round_number), []))

    def participation_rounds(self, client_id: str) -> list[int]:
        """Return sorted unique round numbers in which `client_id` participated."""
        return sorted({d.round_number for d in self._by_client.get(client_id, [])})

    def all_client_ids(self) -> list[str]:
        """Return sorted unique client IDs seen in the recorder."""
        return sorted(self._by_client.keys())

    def load_client_update(self, round_number: int, client_id: str) -> Dict[str, np.ndarray]:
        """Load and integrity-verify a recorded model update for `(round_number, client_id)`."""
        digest = self._by_key.get((int(round_number), str(client_id)))
        if digest is None or digest.artifact_path is None:
            raise KeyError(f"no model artifact recorded for client={client_id!r}, round={round_number}")
        return self._load_verified_safetensors(digest.artifact_path, digest.sha256)

    def get_round_delta(self, round_number: int) -> Optional[RoundDeltaRecord]:
        return self._round_deltas.get(int(round_number))

    def load_round_delta(self, round_number: int) -> Dict[str, np.ndarray]:
        """Load and integrity-verify the aggregated delta recorded for `round_number`."""
        record = self._round_deltas.get(int(round_number))
        if record is None:
            raise KeyError(f"no round delta recorded for round={round_number}")
        return self._load_verified_safetensors(record.artifact_path, record.delta_sha256)

    def get_checkpoint(self, round_number: int) -> Optional[CheckpointHandle]:
        return self._checkpoints.get(int(round_number))

    def list_checkpoints(self) -> list[CheckpointHandle]:
        """Return all checkpoint handles sorted by round number."""
        return [self._checkpoints[r] for r in sorted(self._checkpoints)]

    def rollback_to_checkpoint(self, round_number: int) -> tuple[CheckpointHandle, Dict[str, np.ndarray]]:
        """Load and integrity-verify the checkpointed state at `round_number` for unlearning rollback."""
        handle = self._checkpoints.get(int(round_number))
        if handle is None:
            raise KeyError(f"no checkpoint recorded at round={round_number}")
        state = self._load_verified_safetensors(handle.path, handle.sha256)
        return handle, state

    def rebuild_index_from_disk(self) -> None:
        """Reconstruct in-memory update digests, round deltas, checkpoints, and transcripts from disk logs."""
        self._digests.clear()
        self._by_client.clear()
        self._by_round.clear()
        self._by_key.clear()
        self._round_deltas.clear()
        self._checkpoints.clear()
        self._transcripts.clear()
        self._transcript_by_round.clear()

        if self.path.is_file():
            for raw_line in self.path.read_text(encoding="utf-8").splitlines():
                if not raw_line.strip():
                    continue
                if self.commitment_only:
                    raise ValueError("commitment_only recorder cannot load raw client updates from disk")
                entry = json.loads(raw_line)
                round_num = int(entry["round"])
                client_id = str(entry["client_id"])
                num_examples = int(entry["num_examples"])
                if "model_state" in entry:
                    ms = entry["model_state"]
                    tensors = self._load_verified_safetensors(ms["path"], ms["sha256"])
                    norm = _l2_norm_dict(tensors)
                    raw_sens = entry.get("sensitivity")
                    sens_val = None if raw_sens is None else float(raw_sens)
                    if sens_val is not None and (not math.isfinite(sens_val) or sens_val < 0.0):
                        raise ValueError(f"invalid persisted sensitivity {raw_sens!r} in {self.path}")
                    self._index_digest(
                        ClientUpdateDigest(
                            round_number=round_num,
                            client_id=client_id,
                            num_examples=num_examples,
                            sha256=str(ms["sha256"]),
                            l2_norm=norm,
                            param_shapes={k: tuple(v.shape) for k, v in tensors.items()},
                            kind="model",
                            artifact_path=str(ms["path"]),
                            sensitivity=sens_val,
                        )
                    )
                elif "gradient_scalars" in entry:
                    gs = entry["gradient_scalars"]
                    arr = np.asarray(gs, dtype=np.float64)
                    payload = json.dumps(gs, separators=(",", ":"), allow_nan=False).encode("utf-8")
                    norm = float(np.linalg.norm(arr))
                    self._index_digest(
                        ClientUpdateDigest(
                            round_number=round_num,
                            client_id=client_id,
                            num_examples=num_examples,
                            sha256=hashlib.sha256(payload).hexdigest(),
                            l2_norm=norm,
                            param_shapes={"gradient_scalars": tuple(arr.shape)},
                            kind="decomfl",
                            artifact_path=None,
                            sensitivity=norm,
                        )
                    )

        if self.index_path.is_file():
            for raw_line in self.index_path.read_text(encoding="utf-8").splitlines():
                if not raw_line.strip():
                    continue
                entry = json.loads(raw_line)
                kind = entry.get("kind")
                if kind == "round_delta":
                    if self.commitment_only:
                        raise ValueError("commitment_only recorder cannot load round_delta entries")
                    rec = RoundDeltaRecord(
                        round_number=int(entry["round_number"]),
                        client_ids=tuple(str(c) for c in entry["client_ids"]),
                        global_before_sha256=entry.get("global_before_sha256"),
                        global_after_sha256=entry.get("global_after_sha256"),
                        delta_sha256=str(entry["delta_sha256"]),
                        l2_norm=float(entry["l2_norm"]),
                        param_shapes={k: tuple(int(d) for d in v) for k, v in entry["param_shapes"].items()},
                        artifact_path=str(entry["artifact_path"]),
                    )
                    if rec.round_number in self._round_deltas:
                        raise ValueError(f"duplicate round_delta for round {rec.round_number} on disk")
                    self._round_deltas[rec.round_number] = rec
                elif kind == "checkpoint":
                    if self.commitment_only:
                        raise ValueError("commitment_only recorder cannot load checkpoint entries")
                    handle = CheckpointHandle(
                        round_number=int(entry["round_number"]),
                        checkpoint_id=str(entry["checkpoint_id"]),
                        sha256=str(entry["sha256"]),
                        path=str(entry["path"]),
                        param_shapes={k: tuple(int(d) for d in v) for k, v in entry["param_shapes"].items()},
                        participating_clients=tuple(str(c) for c in entry["participating_clients"]),
                        metadata=dict(entry.get("metadata") or {}),
                    )
                    if handle.round_number in self._checkpoints:
                        raise ValueError(f"duplicate checkpoint for round {handle.round_number} on disk")
                    self._checkpoints[handle.round_number] = handle
                elif kind == "round_transcript":
                    if "client_ids" in entry:
                        raise ValueError("round_transcript entry must not contain client_ids")
                    priv = bool(entry.get("privacy_protected", False))
                    if priv and "participant_count" in entry and entry["participant_count"] is not None:
                        raise ValueError("privacy_protected round_transcript must omit participant_count")
                    raw_count = entry.get("participant_count")
                    t_entry = RoundTranscriptEntry(
                        round_number=int(entry["round_number"]),
                        global_before_sha256=entry.get("global_before_sha256"),
                        global_after_sha256=str(entry.get("global_after_sha256") or ""),
                        delta_sha256=entry.get("delta_sha256"),
                        participant_count=None if raw_count is None else int(raw_count),
                        commitment_only=bool(entry.get("commitment_only", False)),
                        privacy_protected=priv,
                        prev_transcript_sha256=str(entry.get("prev_transcript_sha256") or ""),
                        transcript_sha256=str(entry.get("transcript_sha256") or ""),
                    )
                    if t_entry.round_number in self._transcript_by_round:
                        raise ValueError(f"duplicate round_transcript for round {t_entry.round_number} on disk")
                    self._transcripts.append(t_entry)
                    self._transcript_by_round[t_entry.round_number] = t_entry

            err = self._validate_transcript_entries(self._transcripts)
            if err is not None:
                self._transcripts.clear()
                self._transcript_by_round.clear()
                raise ValueError(err)


def update_recorder_from_env(*, secure_aggregation: bool, dp_enabled: bool) -> Optional[ClientUpdateRecorder]:
    """The recorder ``FEDLEARN_RECORD_CLIENT_UPDATES`` asks for, or None; raises on a run that must not record."""
    path = os.environ.get(ENV_VAR)
    if not path:
        return None
    if secure_aggregation or dp_enabled:
        raise ValueError(
            f"{ENV_VAR} would record individual client updates, which a run with "
            f"{'secure aggregation' if secure_aggregation else 'central differential privacy'} must not keep; "
            f"unset it for this run"
        )
    return ClientUpdateRecorder(path)


def transcript_recorder_from_env() -> Optional[ClientUpdateRecorder]:
    """Return a commitment-only recorder when ``FEDLEARN_RECORD_ROUND_TRANSCRIPT`` is set, else None."""
    path = os.environ.get(TRANSCRIPT_ENV_VAR)
    if not path:
        return None
    return ClientUpdateRecorder(path, commitment_only=True)
