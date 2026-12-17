"""P2-2 slice 8 — the client half of LightSecAgg over the DeComFL channel.

Slices 1-7 built the primitives, the wire contract and the server's per-round session. This is the
participant: it runs the three phases against the ``fedlearn.v2`` RPCs, and it is the piece that
decides what the server is allowed to learn.

THE THREE PHASES, AND WHY THEY ARE SEPARATE CALLS
    1. ``begin_round``      -- publish this client's X25519 public key, receive the cohort's.
    2. ``distribute_shares`` then ``collect_shares`` -- Shamir-share this client's OWN mask, seal
       each share to its recipient, hand the sealed blobs to the server to relay, then collect the
       ones addressed here.
    3. ``mask`` then ``finish_round`` -- send ``quantize(x) + z`` in place of the plaintext
       scalars, then return ONE summed share over the surviving dealers.

    They cannot be collapsed into one call, and the reason is a rendezvous rather than a style
    choice. Phase 2 must seal against keys that phase 1 collects from OTHER clients; a client's
    inbound shares do not exist until every peer has relayed, so the first client to submit sees
    an empty inbox and must come back for it; and phase 3b's sum is over a surviving set the
    server can only name once every phase-3a submission has landed. Each boundary is a point
    where this client has to wait for the cohort.

TWO DECISIONS THAT ARE SECURITY, NOT STYLE
    **The mask comes from ``os.urandom``, never from ``lightsecagg.client_mask``.** That helper
    derives a mask from ``sha256(round | client_id)``, both of which are public — anyone could
    regenerate this client's mask and strip it from the masked submission, recovering the
    individual contribution. It is a legitimate test fixture (its only callers are tests) and an
    illegitimate client. See ``test_the_mask_is_not_derivable_from_public_values``.

    **Associated data is rebuilt locally on open, never taken from the wire.** The AD binds a
    ciphertext to ``(round, sender, recipient)``. Trusting a relayed copy of it would make the
    binding self-certifying and therefore worthless.

WHAT THIS CLIENT STILL TRUSTS THE SERVER FOR
    The cohort key map. A dishonest server can substitute its own public key for a peer's and
    machine-in-the-middle that pair — the limitation recorded in ``security/key_agreement.py`` and
    ``security/public_key_registry.py``. The threat model is an honest-but-curious server, and
    nothing here upgrades it.
"""
from __future__ import annotations

from collections import OrderedDict
import logging
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from fedlearn.communication.generated import fedlearn_pb2
from fedlearn.privacy.distributed_skellam import SkellamPlan
from fedlearn.security.key_agreement import (
    decrypt_share,
    derive_shared_key,
    encrypt_share,
    generate_keypair,
)
from fedlearn.security.lightsecagg import (
    VSSCommitments,
    VSSShare,
    aggregate_shares,
    aggregate_vss_shares,
    csprng_uniform_mod_prime,
    mask_values,
    open_vss_share,
    pedersen_vss_share,
    seal_vss_share,
    shamir_share,
)
from fedlearn.security.lightsecagg_coded import (
    CodedParams,
    CodedSecAggBridge,
    open_coded_share,
    seal_coded_share,
)

log = logging.getLogger(__name__)

_QUANTIZATION_SCALE = 1_000_000


class SecureAggregationNotReady(RuntimeError):
    """Raised when a phase runs before the phase it depends on."""


@dataclass(frozen=True)
class FrozenSurvivors:
    """A surviving set the server has declared FINAL for a round.

    A distinct type rather than a plain list, because the difference is not cosmetic. The
    ``surviving_partitions`` a client reads off its own submission response is a partial view
    that is still growing: the first client to submit is told ``[1]`` while the last is told
    ``[1,2,3]``. If each holder sums the shares for the set IT was handed, they produce shares of
    DIFFERENT mask-sums, and the server's single interpolation decodes to a well-formed wrong
    aggregate that nothing downstream can detect. Measured, before this existed: an expected
    ``[0.0, 1.25]`` came back as ``[-764.6, 61.4]``, with every RPC reporting success.

    Only a response carrying ``submissions_closed`` produces one of these, so the dangerous call
    is not merely discouraged — it does not typecheck.
    """

    partitions: Tuple[int, ...]

    def __iter__(self):
        return iter(self.partitions)

    def __len__(self) -> int:
        return len(self.partitions)


class SecureAggregationClient:
    """One client's participation in one run's secure aggregation.

    Holds the long-lived X25519 keypair and the per-round mask. Constructed with a stub rather
    than a channel so it can be driven against the real servicer in-process — which is how the
    protocol is tested end to end without a network.

    Args:
        stub: a ``FederatedLearningServiceStub`` (or anything exposing the three RPCs).
        client_id: the wire identifier. Carried for logging and server-side correlation only —
            **never** for authorisation, and never as mask entropy. The server binds everything
            on the SE-15 verified partition instead.
    """

    def __init__(self, stub, client_id: str) -> None:
        self._stub = stub
        self.client_id = str(client_id)

        self._private, self._public = generate_keypair()

        self.partition: int | None = None
        self._cohort: Dict[int, bytes] = {}
        self._cohort_closed = False
        self._round: int | None = None
        self._threshold: int | None = None
        self._num_scalars: int | None = None
        self._mask: torch.Tensor | None = None
        # Shares this client HOLDS, opened from the relay: dealer partition -> share vector.
        self._held: Dict[int, torch.Tensor] = {}
        # Slice 3 Pedersen VSS & Coded/Dense bridge state
        self._vss_commitments: VSSCommitments | None = None
        self._vss_shares_out: Dict[int, VSSShare] = {}
        self._vss_held: Dict[int, VSSShare] = {}
        self._coded_bridge: CodedSecAggBridge | None = None
        self._coded_mask: np.ndarray | None = None
        self._coded_shares_out: np.ndarray | None = None
        self._coded_held: Dict[int, np.ndarray] = {}
        self._coded_meta: Dict[str, object] = {}

    # ---- phase 1 --------------------------------------------------------------------------
    def begin_round(
            self,
            round_num: int,
            threshold: int,
            num_scalars: int,
            cohort_size: int,
            run_id: str = "",
    ) -> Dict[int, bytes]:
        """Publish this client's public key and learn the cohort's.

        Also draws this round's mask. ``cohort_size`` is the expected number of participants; it
        sizes the Shamir sharing in phase 2 and is passed here so a client that is first to
        publish — and therefore sees a cohort of one — still shares to the right degree.

        Returns:
            The cohort's ``partition -> public key`` map as the server knows it *right now*,
            which for an early caller is partial. Phase 2 refreshes it.

        Raises:
            SecureAggregationNotReady: if the server refused the publish, which means this
                partition already published a different key this run.
        """
        if threshold < 1 or threshold > cohort_size:
            raise ValueError(
                f"threshold must be in [1, cohort_size={cohort_size}], got {threshold}"
            )

        response = self._stub.PublishPublicKey(
            fedlearn_pb2.PublishPublicKeyRequest(
                client_id=self.client_id,
                run_id=run_id,
                round=int(round_num),
                public_key=self._public,
            )
        )
        if not response.accepted:
            raise SecureAggregationNotReady(
                f"server refused the public key for round {round_num}: "
                f"{response.rejection_reason or 'no reason given'}"
            )

        self._round = int(round_num)
        self._threshold = int(threshold)
        self._num_scalars = int(num_scalars)
        self._cohort_size = int(cohort_size)
        self._cohort = dict(response.cohort_public_keys)
        self._cohort_closed = bool(response.cohort_closed)
        self.partition = self._locate_self(self._cohort)

        # Real entropy via CSPRNG (os.urandom), avoiding 32-bit PRNG seed truncation inherent to torch.Generator
        self._mask = csprng_uniform_mod_prime(self._num_scalars)
        self._held = {}
        self._vss_commitments = None
        self._vss_shares_out = {}
        self._vss_held = {}
        self._coded_mask = None
        self._coded_shares_out = None
        self._coded_held = {}
        self._coded_meta = {}
        return dict(self._cohort)

    def _locate_self(self, cohort: Dict[int, bytes]) -> int:
        """Find this client's own partition by matching its published key.

        The server never *tells* a client its partition, and that is deliberate: a client that
        accepted an assigned identifier could be told it is somebody else, and would then seal
        and index its shares under the wrong slot. Matching on the key it generated locally means
        the answer is self-evident.
        """
        for partition, key in cohort.items():
            if bytes(key) == self._public:
                return int(partition)
        raise SecureAggregationNotReady(
            "the cohort the server returned does not contain this client's own public key; it "
            "cannot determine its partition and must not guess one"
        )

    # ---- phase 2 --------------------------------------------------------------------------
    def distribute_shares(self, round_num: int, run_id: str = "") -> Dict[int, torch.Tensor]:
        """Secret-share this client's mask to the cohort, and open the shares addressed here.

        Re-publishes the (identical) public key first. That is not a redundant call: a client
        that published early saw a partial cohort, and shares must be sealed against every peer's
        real key. The registry is idempotent for an identical key precisely so this refresh is
        safe — a retry is not mistaken for a key-swap attack.

        Returns:
            The shares this client now HOLDS, keyed by dealer partition.
        """
        self._require_round(round_num)

        self._refresh_cohort(round_num, run_id)
        if not self._cohort_closed:
            raise SecureAggregationNotReady(
                f"round {round_num}: the server has not closed key registration, so the cohort is "
                f"still growing. Sealing shares against a partial view would leave every "
                f"later-arriving peer holding no share from this client, and those peers could "
                f"never contribute a summed share. Call await_cohort() first."
            )

        indices = self._holder_indices()
        num_shares = max(len(indices), self._cohort_size)
        shares = shamir_share(
            secret=self._mask,
            num_shares=num_shares,
            threshold=self._threshold,
        )

        sealed: List[fedlearn_pb2.SealedShare] = []
        for peer, peer_key in self._cohort.items():
            if int(peer) == self.partition:
                # A dealer keeps its own share rather than relaying it to itself; the server
                # rejects a self-addressed share because counting it would distort the holder set.
                self._held[self.partition] = shares[indices[self.partition]]
                continue
            associated = self._associated_data(round_num, self.partition, int(peer))
            key = derive_shared_key(
                self._private, bytes(peer_key), context=self._context(round_num)
            )
            payload = _encode_share(shares[indices[int(peer)]])
            sealed.append(
                fedlearn_pb2.SealedShare(
                    recipient_partition=int(peer),
                    ciphertext=encrypt_share(key, payload, associated),
                    associated_data=associated,
                )
            )

        response = self._stub.SubmitSecureShares(
            fedlearn_pb2.SubmitSecureSharesRequest(
                client_id=self.client_id,
                run_id=run_id,
                round=int(round_num),
                shares=sealed,
            )
        )
        if not response.accepted:
            raise SecureAggregationNotReady(
                f"server refused the sealed shares for round {round_num}"
            )

        self._absorb(round_num, response.inbound_ciphertexts)
        return dict(self._held)

    def _refresh_cohort(self, round_num: int, run_id: str = "") -> bool:
        """Re-publish the (identical) key to read the server's current cohort view.

        Not a redundant call: a client that published early saw a partial cohort. The registry is
        idempotent for an identical key precisely so this refresh is safe -- a retry is not
        mistaken for a key-swap attack.

        Returns:
            Whether the server has closed key registration.
        """
        response = self._stub.PublishPublicKey(
            fedlearn_pb2.PublishPublicKeyRequest(
                client_id=self.client_id,
                run_id=run_id,
                round=int(round_num),
                public_key=self._public,
            )
        )
        self._cohort = dict(response.cohort_public_keys)
        self._cohort_closed = bool(response.cohort_closed)
        self.partition = self._locate_self(self._cohort)
        return self._cohort_closed

    def await_cohort(
            self,
            round_num: int,
            poll_interval_s: float = 1.0,
            max_wait_s: float = 300.0,
            run_id: str = "",
    ) -> bool:
        """Block until the server closes key registration for this round.

        The first rendezvous of the round, and the one that has to happen before any sealing:
        shares are encrypted to a specific cohort, so every client must seal against the SAME
        set. A client sealing against a view that is still growing leaves later-arriving peers
        holding no share from it, and a peer holding no share from a surviving dealer cannot
        contribute a summed share at all -- the round becomes unrecoverable rather than degraded.

        Returns:
            True once the cohort is closed; False if it did not close within ``max_wait_s``.
        """
        self._require_round(round_num)
        deadline = time.monotonic() + max_wait_s
        while True:
            if self._refresh_cohort(round_num, run_id):
                return True
            if time.monotonic() >= deadline:
                log.error(
                    "[%s] Round %d: key registration did not close within %.1fs (%d key(s) "
                    "published)", self.client_id, round_num, max_wait_s, len(self._cohort),
                )
                return False
            time.sleep(poll_interval_s)

    def collect_shares(self, round_num: int, run_id: str = "") -> Dict[int, torch.Tensor]:
        """Poll for shares that peers relayed AFTER this client submitted its own.

        Relay is a rendezvous: the response to ``distribute_shares`` can only carry shares that
        had already arrived, so whichever client goes first sees an empty inbox. Re-submitting
        with an EMPTY share list is a read of the inbox rather than a second relay -- the server
        stores nothing new and returns the current view.

        A deployment calls this on a backoff until it holds a share from every dealer it will be
        asked to sum over. Returning short is not an error here; ``finish_round`` is where a
        missing dealer becomes one, because that is the point at which it would corrupt the
        aggregate.
        """
        self._require_round(round_num)
        response = self._stub.SubmitSecureShares(
            fedlearn_pb2.SubmitSecureSharesRequest(
                client_id=self.client_id,
                run_id=run_id,
                round=int(round_num),
                shares=[],
            )
        )
        self._absorb(round_num, response.inbound_ciphertexts)
        return dict(self._held)

    def _absorb(self, round_num: int, inbound) -> None:
        """Open every inbound ciphertext this client has not already opened."""
        for sender, ciphertext in inbound.items():
            if int(sender) in self._held:
                continue
            self._held[int(sender)] = self._open(round_num, int(sender), bytes(ciphertext))

    def _open(self, round_num: int, sender: int, ciphertext: bytes) -> torch.Tensor:
        """Decrypt one inbound share, under an AD this client rebuilds itself."""
        peer_key = self._cohort.get(sender)
        if peer_key is None:
            raise SecureAggregationNotReady(
                f"received a share from partition {sender}, which published no public key; it "
                f"cannot be opened and must not be treated as a zero"
            )
        key = derive_shared_key(self._private, bytes(peer_key), context=self._context(round_num))
        associated = self._associated_data(round_num, sender, self.partition)
        return _decode_share(decrypt_share(key, ciphertext, associated))

    # ---- phase 3a -------------------------------------------------------------------------
    def mask(self, scalars: Sequence[float]) -> List[int]:
        """This client's wire payload: ``quantize(x) + z (mod PRIME)``, as field elements.

        Uniformly distributed to anyone without ``threshold`` shares of the mask, the server
        included. Returned as plain ``int`` so it drops straight into the proto's
        ``repeated uint64``.
        """
        if self._mask is None:
            raise SecureAggregationNotReady("mask() called before begin_round()")
        if len(scalars) != self._num_scalars:
            raise ValueError(
                f"expected {self._num_scalars} scalars (K*P), got {len(scalars)}"
            )
        return [int(v) for v in mask_values(scalars, self._mask, scale=_QUANTIZATION_SCALE)]

    # ---- Slice 3: Pedersen VSS encrypted share transport -----------------------------
    def prepare_vss_shares(
        self,
        round_num: int,
    ) -> Tuple[VSSCommitments, Dict[int, bytes]]:
        """Generate Pedersen VSS shares + commitments for ``self._mask`` and X25519+AES-GCM seal them."""
        self._require_round(round_num)
        if not self._cohort:
            raise SecureAggregationNotReady("cohort keys unavailable for VSS share sealing")
        indices = self._holder_indices()
        num_shares = max(len(indices), getattr(self, "_cohort_size", len(indices)))
        shares, comms = pedersen_vss_share(
            secret=self._mask,
            num_shares=num_shares,
            threshold=self._threshold,
        )
        self._vss_commitments = comms
        self._vss_shares_out = shares
        sealed: Dict[int, bytes] = {}
        for peer, peer_key in self._cohort.items():
            p_int = int(peer)
            h_idx = indices[p_int]
            if p_int == self.partition:
                self._vss_held[self.partition] = shares[h_idx]
                continue
            sealed[p_int] = seal_vss_share(
                sender_private_key=self._private,
                recipient_public_key=bytes(peer_key),
                share=shares[h_idx],
                round_num=round_num,
                sender_partition=self.partition,
                recipient_partition=p_int,
            )
        return comms, sealed

    def open_vss_inbound(
        self,
        round_num: int,
        inbound: Dict[int, bytes],
        dealer_commitments: Dict[int, VSSCommitments],
    ) -> Dict[int, VSSShare]:
        """Decrypt and Pedersen-VSS verify inbound shares, rejecting corrupted dealer shares."""
        self._require_round(round_num)
        my_idx = self._holder_indices()[self.partition]
        for sender, blob in inbound.items():
            s_int = int(sender)
            if s_int in self._vss_held:
                continue
            peer_key = self._cohort.get(s_int)
            comms = dealer_commitments.get(s_int)
            if peer_key is None or comms is None:
                raise SecureAggregationNotReady(
                    f"missing public key or VSS commitments for sender partition {s_int}"
                )
            self._vss_held[s_int] = open_vss_share(
                recipient_private_key=self._private,
                sender_public_key=bytes(peer_key),
                ciphertext=bytes(blob),
                round_num=round_num,
                sender_partition=s_int,
                recipient_partition=self.partition,
                commitments=comms,
                expected_holder_index=my_idx,
            )
        return dict(self._vss_held)

    def sum_vss_shares(self, round_num: int, survivors: FrozenSurvivors) -> Tuple[int, VSSShare]:
        """Aggregate verified held VSS shares over ``survivors`` for one-shot server recovery."""
        if not isinstance(survivors, FrozenSurvivors):
            raise TypeError(f"sum_vss_shares needs FrozenSurvivors, got {type(survivors).__name__}")
        self._require_round(round_num)
        missing = sorted(set(int(p) for p in survivors) - set(self._vss_held))
        if missing:
            raise SecureAggregationNotReady(
                f"round {round_num}: missing verified VSS shares from survivors {missing}"
            )
        my_idx = self._holder_indices()[self.partition]
        summed = aggregate_vss_shares([self._vss_held[int(p)] for p in survivors], holder_index=my_idx)
        return my_idx, summed

    # ---- Coded LightSecAgg + Dense Tensor / Distributed Skellam bridge -----------------
    def configure_coded_bridge(
        self,
        coded_params: CodedParams,
        *,
        scale: int = _QUANTIZATION_SCALE,
        skellam_plan: Optional[SkellamPlan] = None,
    ) -> CodedSecAggBridge:
        """Attach Coded LightSecAgg (and optional Distributed Skellam) codec for dense vectors."""
        self._coded_bridge = CodedSecAggBridge(coded_params, scale=scale, skellam_plan=skellam_plan)
        return self._coded_bridge

    def begin_local_coded_round(
        self,
        round_num: int,
        partition: int,
        cohort: Dict[int, bytes],
        coded_params: CodedParams,
        *,
        scale: int = _QUANTIZATION_SCALE,
        skellam_plan: Optional[SkellamPlan] = None,
    ) -> bytes:
        """Initialize coded dense-tensor round state without RPC (for local/session bridges)."""
        self._round = int(round_num)
        self.partition = int(partition)
        self._cohort = {int(k): bytes(v) for k, v in cohort.items()}
        self._cohort_closed = True
        self._threshold = coded_params.target
        self._cohort_size = coded_params.num_users
        self.configure_coded_bridge(coded_params, scale=scale, skellam_plan=skellam_plan)
        self._coded_held = {}
        self._coded_mask = None
        self._coded_shares_out = None
        return self._public

    def mask_dense(
        self,
        update: Union[OrderedDict[str, torch.Tensor], torch.Tensor, np.ndarray, Sequence[float]],
        *,
        round_seed: int = 0,
        clip: bool = True,
        rng: Optional[np.random.Generator] = None,
    ) -> Tuple[List[int], Dict[int, bytes]]:
        """Quantize (fixed-point or Skellam) and coded-mask a dense update, sealing shares to peers."""
        if self._coded_bridge is None:
            raise SecureAggregationNotReady("configure_coded_bridge() or begin_local_coded_round() required")
        if self._round is None or self.partition is None:
            raise SecureAggregationNotReady("client round/partition not initialized")
        masked, shares, mask, meta = self._coded_bridge.prepare_client_upload(
            update,
            round_seed=round_seed,
            clip=clip,
            rng=rng,
        )
        self._num_scalars = int(masked.size)
        self._coded_mask = mask
        self._coded_shares_out = shares
        self._coded_meta = meta

        sorted_peers = sorted(int(p) for p in self._cohort)
        if len(sorted_peers) != self._coded_bridge.params.num_users:
            raise ValueError(
                f"cohort size {len(sorted_peers)} != coded_params.num_users {self._coded_bridge.params.num_users}"
            )
        sealed: Dict[int, bytes] = {}
        for j_idx, peer in enumerate(sorted_peers):
            if peer == self.partition:
                self._coded_held[self.partition] = shares[j_idx]
                continue
            sealed[peer] = seal_coded_share(
                sender_private_key=self._private,
                recipient_public_key=self._cohort[peer],
                coded_share=shares[j_idx],
                round_num=self._round,
                sender_partition=self.partition,
                recipient_partition=peer,
            )
        return [int(v) for v in masked.tolist()], sealed

    def open_coded_inbound(self, round_num: int, inbound: Dict[int, bytes]) -> Dict[int, np.ndarray]:
        """Decrypt inbound coded LightSecAgg shares from peers."""
        self._require_round(round_num)
        for sender, blob in inbound.items():
            s_int = int(sender)
            if s_int in self._coded_held:
                continue
            peer_key = self._cohort.get(s_int)
            if peer_key is None:
                raise SecureAggregationNotReady(f"missing public key for sender partition {s_int}")
            self._coded_held[s_int] = open_coded_share(
                recipient_private_key=self._private,
                sender_public_key=peer_key,
                ciphertext=bytes(blob),
                round_num=round_num,
                sender_partition=s_int,
                recipient_partition=self.partition,
            )
        return dict(self._coded_held)

    def sum_coded_shares(self, round_num: int, survivors: FrozenSurvivors) -> Tuple[int, np.ndarray]:
        """Return ``(0_based_peer_index, summed_coded_share)`` over ``survivors``."""
        if not isinstance(survivors, FrozenSurvivors):
            raise TypeError(f"sum_coded_shares needs FrozenSurvivors, got {type(survivors).__name__}")
        self._require_round(round_num)
        if self._coded_bridge is None:
            raise SecureAggregationNotReady("coded bridge not configured")
        missing = sorted(set(int(p) for p in survivors) - set(self._coded_held))
        if missing:
            raise SecureAggregationNotReady(f"round {round_num}: missing coded shares from {missing}")
        sorted_peers = sorted(int(p) for p in self._cohort)
        peer_idx = sorted_peers.index(int(self.partition))
        total = np.mod(
            np.sum(np.stack([self._coded_held[int(p)] for p in survivors]), axis=0),
            self._coded_bridge.params.prime,
        )
        return peer_idx, total

    # ---- phase 3b -------------------------------------------------------------------------
    def finish_round(
            self, round_num: int, survivors: "FrozenSurvivors", run_id: str = ""
    ) -> int:
        """Return ONE summed share covering the surviving dealers.

        This is the step that makes the scheme *Light*SecAgg: whatever the dropout, a holder
        replies with a single vector and the server decodes once — where classic SecAgg would
        reconstruct each dropped client's mask individually.

        A dealer that dropped is simply absent from ``survivors``, so its share is left out of
        the sum and its mask never enters the recovered total.

        Args:
            survivors: a :class:`FrozenSurvivors`, obtainable only from a response in which the
                server declared submissions closed. A bare list is refused — see that class for
                what accepting one silently produces.

        Returns:
            How many more summed shares the server still needs to reach the threshold.
        """
        if not isinstance(survivors, FrozenSurvivors):
            raise TypeError(
                f"finish_round needs a FrozenSurvivors, got {type(survivors).__name__}. The "
                f"surviving set is only safe to sum over once the server has frozen it; a view "
                f"read off this client's own submission response is still growing, and holders "
                f"acting on different views decode to a well-formed wrong aggregate."
            )
        self._require_round(round_num)

        held = [self._held[p] for p in survivors if p in self._held]
        if not held:
            raise SecureAggregationNotReady(
                f"round {round_num}: this client holds no shares from the {len(survivors)} "
                f"surviving dealers, so it cannot contribute a summed share"
            )
        if len(held) != len(survivors):
            missing = sorted(set(int(p) for p in survivors) - set(self._held))
            log.warning(
                "Round %d: holding shares for %d of %d survivors; missing dealers %s. Summing "
                "the subset would decode to the wrong aggregate.",
                round_num, len(held), len(survivors), missing,
            )
            raise SecureAggregationNotReady(
                f"round {round_num}: missing shares from surviving dealers {missing}; a partial "
                f"sum is a silently wrong aggregate, not a degraded one"
            )

        response = self._stub.SubmitAggregatedShare(
            fedlearn_pb2.SubmitAggregatedShareRequest(
                client_id=self.client_id,
                run_id=run_id,
                round=int(round_num),
                holder_index=self._holder_indices()[self.partition],
                summed_share=[int(v) for v in aggregate_shares(held)],
            )
        )
        return int(response.shares_still_needed)

    # ---- helpers --------------------------------------------------------------------------
    def _holder_indices(self) -> Dict[int, int]:
        """Partition -> Shamir x-coordinate, 1-based.

        Derived from the sorted cohort so every client computes the same mapping without the
        server assigning one. ``x = 0`` is reserved: it evaluates to the secret itself.
        """
        return {int(p): i + 1 for i, p in enumerate(sorted(int(k) for k in self._cohort))}

    def _context(self, round_num: int) -> bytes:
        """KDF context — separates keys per round so one round's compromise stays local."""
        return f"fedlearn|secagg|round={int(round_num)}".encode()

    def _associated_data(self, round_num: int, sender: int, recipient: int) -> bytes:
        """AEAD binding for one directed share. Directional on purpose: ``a -> b`` must not open
        as ``b -> a``, or the server could reflect a share back and corrupt the sum."""
        return f"round={int(round_num)}|from={int(sender)}|to={int(recipient)}".encode()

    def _require_round(self, round_num: int) -> None:
        if self._round is None:
            raise SecureAggregationNotReady("begin_round() has not run for this client")
        if int(round_num) != self._round:
            raise SecureAggregationNotReady(
                f"client is in round {self._round}, asked to act in round {round_num}; masks and "
                f"keys are round-scoped and mixing them would corrupt the aggregate"
            )


def _encode_share(share: torch.Tensor) -> bytes:
    """A share vector as fixed-width big-endian bytes for sealing.

    Fixed width rather than a text or pickle encoding: the length is then implied by the payload
    size, and there is no parser between the AEAD and the field arithmetic.
    """
    return b"".join(int(v).to_bytes(8, "big") for v in share.tolist())


def _decode_share(payload: bytes) -> torch.Tensor:
    if len(payload) % 8 != 0:
        raise ValueError(f"share payload is {len(payload)} bytes, not a multiple of 8")
    return torch.tensor(
        [int.from_bytes(payload[i:i + 8], "big") for i in range(0, len(payload), 8)],
        dtype=torch.int64,
    )
