"""P2-2 — per-round server state for secure aggregation over the DeComFL channel.

The three secure-aggregation RPCs are stateful across a round: the keys published in phase 1 are
what phase 2 seals against, and the surviving set established in phase 3a decides which dealers
phase 3b must sum over. That state lives here rather than in the gRPC servicer, so it can be
tested without a channel and so the handlers stay thin adapters.

EVERYTHING SECURITY-RELEVANT IS KEYED ON THE PARTITION
    Not on the wire ``client_id``, which the proto itself marks as untrusted for authz. The
    partition comes from the SE-15 verified connection token, so a client cannot publish a key,
    relay a share, or submit a masked value as somebody else.

WHAT THE SERVER LEARNS, AND WHAT IT DOES NOT
    It holds every masked submission, every sealed share (as ciphertext it has no key for), and
    the summed shares. From those it recovers exactly one thing: the SUM of the surviving clients'
    scalars. No individual contribution is recoverable, because the individual masks are only ever
    reconstructible in aggregate — that is the LightSecAgg construction.

    This assumes an honest-but-curious server. A server that substitutes its own public key during
    phase 1 can machine-in-the-middle the exchange; see
    ``security/public_key_registry.py`` for why that is out of scope here.
"""
from __future__ import annotations

from collections import OrderedDict
import logging
import threading
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from fedlearn.privacy.distributed_skellam import SkellamPlan
from fedlearn.security.lightsecagg import (
    PRIME,
    VSSCommitments,
    VSSShare,
    aggregate_vss_commitments,
    recover_aggregate,
    recover_vss_aggregate,
    verify_vss_share,
)
from fedlearn.security.lightsecagg_coded import (
    CodedParams,
    CodedSecAggBridge,
)
from fedlearn.security.public_key_registry import PublicKeyRegistry

log = logging.getLogger(__name__)


class SecureAggregationSession:
    """State for one secure-aggregation round.

    Supports both scalar DeComFL payloads (LightSecAgg Slice 2/3 with optional
    Pedersen VSS verification) and dense tensor / distributed-Skellam payloads
    via Coded LightSecAgg.
    """

    def __init__(
        self,
        round_index: int,
        threshold: int,
        num_scalars: int,
        *,
        prime: int = PRIME,
        scale: int = 1_000_000,
        coded_params: Optional[CodedParams] = None,
        skellam_plan: Optional[SkellamPlan] = None,
        require_vss: bool = False,
        round_seed: Optional[int] = None,
    ) -> None:
        if threshold < 1:
            raise ValueError(f"threshold must be >= 1, got {threshold}")
        if num_scalars < 1:
            raise ValueError(f"num_scalars must be >= 1, got {num_scalars}")
        if skellam_plan is not None and prime == PRIME and skellam_plan.prime != PRIME:
            prime = skellam_plan.prime
        if coded_params is not None and coded_params.prime != prime:
            raise ValueError(f"coded_params.prime ({coded_params.prime}) != prime ({prime})")

        self.round_index = int(round_index)
        self.threshold = int(threshold)
        self.num_scalars = int(num_scalars)
        self.prime = int(prime)
        self.scale = int(scale)
        self.coded_params = coded_params
        self.skellam_plan = skellam_plan
        self.require_vss = bool(require_vss)
        self.round_seed = int(round_index) if round_seed is None else int(round_seed)
        self._coded_bridge = (
            CodedSecAggBridge(coded_params, scale=self.scale, skellam_plan=skellam_plan)
            if coded_params is not None else None
        )

        self._registry = PublicKeyRegistry()
        # (sender_partition, recipient_partition) -> sealed ciphertext the server cannot open.
        self._relayed: Dict[int, Dict[int, bytes]] = {}
        self._masked: Dict[int, torch.Tensor] = {}
        self._summed: Dict[int, torch.Tensor] = {}
        self._vss_commitments: Dict[int, VSSCommitments] = {}
        self._vss_summed: Dict[int, VSSShare] = {}
        self._coded_summed: Dict[int, np.ndarray] = {}
        self._closed = False
        self._cohort_closed = False
        self._lock = threading.RLock()

    # ---- phase 1: key publication ----------------------------------------------------------
    def publish_key(self, partition: int, public_key: bytes) -> Dict[int, bytes]:
        """Record this partition's X25519 key and return the cohort's published keys.

        Raises:
            PublicKeyConflict: if the partition already published a different key. First write
                wins — peers may already have sealed shares to the original.
        """
        with self._lock:
            if self._cohort_closed and self._registry.get(partition) is None:
                raise ValueError(
                    f"round {self.round_index}: key registration is closed; partition "
                    f"{partition} cannot join this round. Peers have already sealed their shares "
                    f"against the frozen cohort, so a new member would hold no share from anyone."
                )
            self._registry.register(partition_id=partition, public_key=public_key)
            return self._registry.cohort()

    @property
    def is_cohort_closed(self) -> bool:
        """True once key registration is final and shares are safe to seal against it."""
        return self._cohort_closed

    def close_cohort(self) -> Dict[int, bytes]:
        """Freeze key registration. Idempotent.

        Shares are sealed against the cohort view, so sealing against a view that is still growing
        leaves later-arriving peers holding no share from this client -- and a peer holding no
        share from a surviving dealer cannot contribute a summed share at all. Freezing first is
        what makes every client seal against the same set.

        Driven by the expected cohort having published, or by the round deadline. Both must be
        able to fire, so calling this twice is not an error.
        """
        with self._lock:
            if not self._cohort_closed:
                self._cohort_closed = True
                log.info(
                    "Secure aggregation round %d: cohort closed with %d key(s): %s",
                    self.round_index, len(self._registry), sorted(self._registry.cohort()),
                )
            return self._registry.cohort()

    def cohort_keys(self) -> Dict[int, bytes]:
        """The published keys, without publishing one. Used when a publish is REFUSED: the caller
        still needs the cohort view, and reaching into the registry from outside would couple the
        servicer to this class's internals."""
        with self._lock:
            return self._registry.cohort()

    # ---- phase 2: share relay ---------------------------------------------------------------
    def relay_shares(self, sender: int, shares: Dict[int, bytes]) -> None:
        """Accept sealed shares from ``sender``, addressed by recipient partition.

        The server stores ciphertext it has no key for. It is a post box, not a participant.

        Raises:
            ValueError: if a share is addressed to the sender itself — meaningless, and it would
                skew the holder count the threshold is measured against.
        """
        with self._lock:
            self._relay_shares_locked(sender, shares)

    def _relay_shares_locked(self, sender: int, shares: Dict[int, bytes]) -> None:
        if sender in shares:
            raise ValueError(
                f"partition {sender} addressed a share to itself; a dealer does not relay to "
                f"itself and counting it would distort the holder set"
            )
        for recipient, ciphertext in shares.items():
            self._relayed.setdefault(int(recipient), {})[int(sender)] = bytes(ciphertext)

    def inbound_for(self, partition: int) -> Dict[int, bytes]:
        """Sealed shares addressed TO ``partition``, keyed by sending partition."""
        with self._lock:
            return dict(self._relayed.get(int(partition), {}))

    # ---- phase 3a: masked submissions --------------------------------------------------------
    def submit_masked(self, partition: int, elements: Sequence[int]) -> List[int]:
        """Record one client's masked scalars; return the surviving set so far, sorted.

        Raises:
            ValueError: if the submission is not exactly ``num_scalars`` long. A short or long
                vector would misalign the decode rather than fail, so it is rejected here.
        """
        with self._lock:
            return self._submit_masked_locked(partition, elements)

    def _submit_masked_locked(self, partition: int, elements: Sequence[int]) -> List[int]:
        if self._closed:
            raise ValueError(
                f"round {self.round_index}: submissions are closed; partition {partition} is too "
                f"late. Holders have already summed over the frozen set, so admitting a dealer "
                f"now would leave its mask in the total with no share to cancel it."
            )
        if len(elements) != self.num_scalars:
            raise ValueError(
                f"masked submission from partition {partition} has {len(elements)} elements, "
                f"expected num_scalars = {self.num_scalars}"
            )
        self._masked[int(partition)] = torch.tensor(list(elements), dtype=torch.int64) % self.prime
        return sorted(self._masked)

    def submit_masked_dense(
        self,
        partition: int,
        elements: Union[Sequence[int], np.ndarray, torch.Tensor],
    ) -> List[int]:
        """Record one client's masked dense field vector (fixed-point or Skellam)."""
        vals = elements.tolist() if isinstance(elements, (np.ndarray, torch.Tensor)) else list(elements)
        return self.submit_masked(partition=partition, elements=vals)

    def publish_vss_commitments(
        self,
        partition: int,
        commitments: Union[VSSCommitments, bytes],
    ) -> None:
        """Record a dealer's public Pedersen VSS commitments for Slice 3 verification."""
        parsed = commitments if isinstance(commitments, VSSCommitments) else VSSCommitments.from_bytes(commitments)
        if parsed.threshold != self.threshold:
            raise ValueError(
                f"VSS threshold {parsed.threshold} from partition {partition} != session threshold {self.threshold}"
            )
        if parsed.num_elements != self.num_scalars:
            raise ValueError(
                f"VSS element count {parsed.num_elements} from partition {partition} != num_scalars {self.num_scalars}"
            )
        with self._lock:
            existing = self._vss_commitments.get(int(partition))
            if existing is not None and existing != parsed:
                raise ValueError(f"partition {partition} attempted to replace its VSS commitments")
            self._vss_commitments[int(partition)] = parsed

    def vss_commitments(self) -> Dict[int, VSSCommitments]:
        """Snapshot of dealer partition -> VSSCommitments."""
        with self._lock:
            return dict(self._vss_commitments)

    @property
    def survivors(self) -> List[int]:
        """Partitions whose masked submission the server accepted this round.

        Only AUTHORITATIVE once :attr:`is_closed`. Before then it is a partial view that is still
        growing, and two holders acting on the views they were handed at different moments would
        sum over different dealer sets — producing shares of different mask-sums, which decode to
        a well-formed wrong aggregate. That is why phase 3b waits for the freeze.
        """
        return sorted(self._masked)

    @property
    def summed_share_count(self) -> int:
        """How many holders have returned a summed share. Reported when a round fails so the log
        says how far short of the threshold it fell."""
        return len(self._summed)

    @property
    def is_closed(self) -> bool:
        """True once the surviving set is frozen and safe for holders to sum over."""
        return self._closed

    def close_submissions(self) -> List[int]:
        """Freeze the surviving set. Idempotent.

        Driven by whichever comes first: the last expected client submitting, or a deadline the
        deployment enforces. Both must be able to fire, so calling this twice is not an error.

        Returns:
            The frozen surviving set.
        """
        with self._lock:
            if not self._closed:
                self._closed = True
                log.info(
                    "Secure aggregation round %d: submissions closed with %d survivor(s): %s",
                    self.round_index, len(self._masked), self.survivors,
                )
            return self.survivors

    def submission_state(self) -> Tuple[bool, List[int]]:
        """Whether submissions are closed, and the surviving set, read together under one lock.

        A response built from two separate reads can pair a survivor list taken before a concurrent freeze with
        ``is_closed`` read after it, telling a holder the round is final on a partial set. Once closed, the set
        returned here is the frozen one.
        """
        with self._lock:
            return self._closed, sorted(self._masked)

    # ---- phase 3b: summed shares -------------------------------------------------------------
    def holder_index_for(self, partition: int) -> int:
        """This partition's Shamir x-coordinate: its 1-based position in the sorted cohort.

        Every client derives the same mapping from the cohort it was handed (``x = 0`` is reserved —
        it evaluates to the secret itself), so the server can derive a caller's index from its
        VERIFIED partition instead of believing the one in the request. Believing it would let one
        client write its summed share into another holder's slot, and the round would decode a
        well-formed wrong aggregate.

        Raises:
            ValueError: if the partition published no key. It is not in the cohort, so it has no
                x-coordinate and no share of anyone's mask.
        """
        with self._lock:
            members = sorted(self._registry.cohort())
        try:
            return members.index(int(partition)) + 1
        except ValueError:
            raise ValueError(
                f"partition {partition} is not in round {self.round_index}'s cohort {members}, so "
                f"it has no holder index and cannot contribute a summed share"
            ) from None

    def submit_summed_share(self, holder_index: int, share: Sequence[int]) -> int:
        """Record one holder's summed share; return how many more are needed for the threshold."""
        if len(share) != self.num_scalars:
            raise ValueError(
                f"summed share from holder {holder_index} has {len(share)} elements, "
                f"expected num_scalars = {self.num_scalars}"
            )
        with self._lock:
            self._summed[int(holder_index)] = (
                torch.tensor(list(share), dtype=torch.int64) % self.prime
            )
            return max(0, self.threshold - len(self._summed))

    def submit_vss_summed_share(
        self,
        holder_index: int,
        share: Union[VSSShare, bytes],
    ) -> int:
        """Verify and record one holder's Pedersen-VSS summed share over frozen survivors."""
        parsed = share if isinstance(share, VSSShare) else VSSShare.from_bytes(share)
        with self._lock:
            if not self._closed:
                raise ValueError(
                    f"round {self.round_index}: submissions must be closed before verifying summed VSS shares"
                )
            if parsed.holder_index != int(holder_index):
                raise ValueError(
                    f"VSSShare holder_index {parsed.holder_index} != expected {holder_index}"
                )
            missing_comms = [p for p in self.survivors if p not in self._vss_commitments]
            if missing_comms:
                raise ValueError(
                    f"missing VSS commitments for surviving dealer(s): {missing_comms}"
                )
            agg_commit = aggregate_vss_commitments([self._vss_commitments[p] for p in self.survivors])
            if not verify_vss_share(parsed, agg_commit, holder_index=int(holder_index)):
                raise ValueError(
                    f"summed VSS share from holder {holder_index} failed Pedersen commitment verification"
                )
            self._vss_summed[int(holder_index)] = parsed
            return max(0, self.threshold - len(self._vss_summed))

    def submit_coded_summed_share(
        self,
        holder_index: int,
        coded_share: Union[Sequence[int], np.ndarray, torch.Tensor],
    ) -> int:
        """Record one peer's summed Coded LightSecAgg share (0-based peer index)."""
        if self.coded_params is None:
            raise ValueError("submit_coded_summed_share requires coded_params on the session")
        expected_len = self.coded_params.piece_length(self.num_scalars)
        arr = (
            coded_share.detach().cpu().numpy().astype(np.int64)
            if isinstance(coded_share, torch.Tensor)
            else np.asarray(coded_share, dtype=np.int64).reshape(-1)
        )
        if arr.size != expected_len:
            raise ValueError(
                f"coded summed share from peer {holder_index} has {arr.size} elements, expected {expected_len}"
            )
        with self._lock:
            self._coded_summed[int(holder_index)] = np.mod(arr, self.prime)
            return max(0, self.coded_params.target - len(self._coded_summed))

    # ---- recovery ----------------------------------------------------------------------------
    def ready(self) -> bool:
        """True once enough summed shares are in to decode."""
        with self._lock:
            if not self._masked:
                return False
            if self.coded_params is not None and self._coded_summed:
                return len(self._coded_summed) >= self.coded_params.target
            if self.require_vss or self._vss_summed:
                return len(self._vss_summed) >= self.threshold
            return len(self._summed) >= self.threshold

    def recovery_inputs(self):
        """``(masked_values, summed_shares)`` in the shape the strategy's secure path expects."""
        with self._lock:
            self._assert_recoverable()
            return [self._masked[p] for p in self.survivors], dict(self._summed)

    def _assert_recoverable(self) -> None:
        if not self._closed:
            raise ValueError(
                f"round {self.round_index}: submissions have not been closed, so the surviving "
                f"set is not yet frozen; holders may have summed over different sets and the "
                f"decode would be silently wrong"
            )
        if not self._masked:
            raise ValueError(f"round {self.round_index}: no masked submissions to aggregate")
        if self.coded_params is not None and self._coded_summed:
            if len(self._coded_summed) < self.coded_params.target:
                raise ValueError(
                    f"round {self.round_index}: have {len(self._coded_summed)} coded shares, "
                    f"target is {self.coded_params.target}"
                )
            return
        if self.require_vss or self._vss_summed:
            if len(self._vss_summed) < self.threshold:
                raise ValueError(
                    f"round {self.round_index}: have {len(self._vss_summed)} VSS summed shares, "
                    f"threshold is {self.threshold}"
                )
            return
        if len(self._summed) < self.threshold:
            raise ValueError(
                f"round {self.round_index}: have {len(self._summed)} summed shares, "
                f"threshold is {self.threshold}"
            )

    def recover_vss(self) -> torch.Tensor:
        """Recover the plaintext sum using verified Pedersen VSS summed shares."""
        with self._lock:
            self._assert_recoverable()
            survivor_comms = [self._vss_commitments[p] for p in self.survivors]
            return recover_vss_aggregate(
                masked_values=[self._masked[p] for p in self.survivors],
                summed_shares=self._vss_summed,
                dealer_commitments=survivor_comms,
                threshold=self.threshold,
                scale=self.scale,
                prime=self.prime,
            )

    def recover_dense(
        self,
        *,
        average: bool = False,
        template: Optional[OrderedDict[str, torch.Tensor]] = None,
    ) -> Union[torch.Tensor, OrderedDict[str, torch.Tensor]]:
        """Recover dense tensor or state_dict sum/mean using Coded LightSecAgg + optional Skellam."""
        with self._lock:
            self._assert_recoverable()
            masked_list = [self._masked[p] for p in self.survivors]
            if self._coded_bridge is not None and self._coded_summed:
                return self._coded_bridge.recover_sum(
                    masked_values=masked_list,
                    summed_shares=self._coded_summed,
                    length=self.num_scalars,
                    round_seed=self.round_seed,
                    num_clients=len(masked_list),
                    average=average,
                    template=template,
                )
            raw_sum = self.recover()
            if average and masked_list:
                raw_sum = raw_sum / float(len(masked_list))
            if template is None:
                return raw_sum
            out: OrderedDict[str, torch.Tensor] = OrderedDict()
            offset = 0
            for key, ref in template.items():
                n_elem = ref.numel()
                out[key] = raw_sum[offset:offset + n_elem].reshape(ref.shape).clone()
                offset += n_elem
            return out

    def recover(self) -> torch.Tensor:
        """The plaintext sum over the surviving clients, as float32."""
        with self._lock:
            self._assert_recoverable()
            if self.coded_params is not None and self._coded_summed:
                return self.recover_dense(average=False)  # type: ignore[return-value]
            if self.require_vss or self._vss_summed:
                return self.recover_vss()
            log.info(
                "Secure aggregation round %d: recovering over %d survivors from %d summed shares",
                self.round_index, len(self._masked), len(self._summed),
            )
            return recover_aggregate(
                masked_values=[self._masked[p] for p in self.survivors],
                summed_shares=self._summed,
                threshold=self.threshold,
                scale=self.scale,
            )
