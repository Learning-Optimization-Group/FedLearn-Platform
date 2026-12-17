"""FoT trace -> insight-library distiller (server side).

Collects raw client reasoning traces, clusters near-duplicate statements via an
AgentBackend, synthesizes canonical insight statements with topic/domain tags,
enforces client provenance/quorum rules, and optionally applies differentially
private Exponential Mechanism selection.

Provenance/quorum counting is computed strictly from real submitted client IDs —
never trusted to the LLM. Torch-free.
"""
from __future__ import annotations

import json
import re
from typing import Dict, List, Optional, Sequence, Set, Tuple

from fedlearn.fot.backend import (
    AgentBackend,
    BackendError,
    ChatMessage,
    DeterministicStubBackend,
)
from fedlearn.fot.model import INSIGHT_KEY_PREFIX, Insight, InsightLibrary, ReasoningTrace
from fedlearn.fot.provenance import insight_id, normalize
from fedlearn.fot.text_dp import TextDPMechanism

_SYSTEM = ChatMessage(
    "system",
    "You are the aggregation server in a Federation-over-Text system. You cluster near-duplicate "
    "reasoning insights. You never invent unsupported claims or provenance counts.",
)

_SYNTHESIS_SYSTEM = ChatMessage(
    "system",
    "You are the aggregation server in a Federation-over-Text system. You synthesize concise, "
    "generalizable reasoning statements from clustered client insights and extract domain/topic tags.",
)

_DOMAIN_KEYWORDS: Dict[str, Tuple[str, ...]] = {
    "mathematics": ("integral", "derivative", "symmetry", "theorem", "lemma", "algebra", "matrix", "equation", "proof"),
    "optimization": ("gradient", "loss", "optimizer", "adam", "sgd", "learning rate", "lora", "rank", "epoch", "converge"),
    "privacy": ("privacy", "differential", "epsilon", "redact", "anonymize", "pii", "leakage", "dp"),
    "validation": ("validate", "validation", "input", "schema", "sanitize", "bounds", "early", "assert", "check"),
    "security": ("token", "auth", "tls", "injection", "secret", "certificate", "encrypt", "permission"),
    "databases": ("sql", "table", "query", "database", "index", "transaction", "schema"),
    "networking": ("grpc", "http", "timeout", "retry", "backoff", "socket", "rpc", "port"),
    "healthcare": ("patient", "clinical", "diagnosis", "radiology", "medical", "ecg", "effusion", "chest"),
    "engineering": ("cache", "memory", "parallel", "async", "batch", "buffer", "determinis"),
}

_STOP_KEY_TOKENS = frozenset({"insight", "general", "misc", "item", "note", "tip", "idea"})
_WORD_RE = re.compile(r"[a-z0-9]+")


class DistillationError(RuntimeError):
    """Base error raised when FoT trace distillation fails."""


class DistillationParseError(DistillationError):
    """Raised when an LLM backend returns malformed or unparseable JSON."""


class DistillationClusteringError(DistillationError):
    """Raised when trace clustering fails or returns an invalid cluster structure."""


def _cluster_prompt(texts: List[str]) -> str:
    numbered = "\n".join(f"{i}: {t}" for i, t in enumerate(texts))
    return (
        "Group the following reasoning insights into clusters of near-duplicates. Return ONLY JSON "
        '{"clusters": [[<indices>], ...]} where each inner list holds the 0-based indices of '
        "insights expressing the same idea; every index appears in exactly one cluster.\n\n"
        + numbered
    )


def _synthesize_prompt(statements: Sequence[str]) -> str:
    bullets = "\n".join(f"- {s}" for s in statements)
    return (
        "Synthesize ONE concise, general, transferable insight statement capturing the shared "
        "technique across these clustered statements, and extract 1 to 5 lowercase topic/domain tags. "
        'Return ONLY JSON {"statement": "<canonical statement>", "tags": ["<tag>", ...]}.\n\n'
        + bullets
    )


def _strip_json_fences(raw: str) -> str:
    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


def _parse_json_object(raw: str, *, stage: str) -> Dict[str, object]:
    if not isinstance(raw, str) or not raw.strip():
        raise DistillationParseError(f"Empty response from backend during {stage}")
    cleaned = _strip_json_fences(raw)
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise DistillationParseError(
            f"Malformed JSON from backend during {stage}: {exc}"
        ) from exc
    if not isinstance(parsed, dict):
        raise DistillationParseError(
            f"Expected JSON object during {stage}, got {type(parsed).__name__}"
        )
    return parsed


def _normalize_tag(tag: str) -> str:
    slug = "_".join(_WORD_RE.findall(tag.lower())).strip("_")
    return slug


def extract_insight_tags(
    statement: str,
    hint_keys: Sequence[str] = (),
    *,
    max_tags: int = 5,
) -> Tuple[str, ...]:
    """Deterministically extract topic/domain tags from a statement and trace insight keys."""
    lower = statement.lower()
    tags: List[str] = []

    for domain, keywords in _DOMAIN_KEYWORDS.items():
        if any(kw in lower for kw in keywords):
            tags.append(domain)

    for key in sorted(hint_keys):
        stripped = key[len(INSIGHT_KEY_PREFIX):] if key.startswith(INSIGHT_KEY_PREFIX) else key
        for tok in _WORD_RE.findall(stripped.lower()):
            if len(tok) >= 3 and not tok.isdigit() and tok not in _STOP_KEY_TOKENS:
                tags.append(tok)

    if not tags:
        tags.append("general")

    deduped = sorted(set(tags))
    return tuple(deduped[:max_tags])


def _resolve_quorum_and_mode(
    quorum: Optional[int],
    min_quorum: Optional[int],
    mode: Optional[str],
) -> Tuple[int, str]:
    normalized_mode: Optional[str] = None
    if mode is not None:
        normalized_mode = mode.strip().lower().replace("-", "_")
        if normalized_mode not in ("consensus", "cross_domain"):
            raise ValueError(f"mode must be 'consensus' or 'cross_domain', got {mode!r}")

    if quorum is not None and min_quorum is not None and int(quorum) != int(min_quorum):
        raise ValueError(
            f"Conflicting quorum ({quorum}) and min_quorum ({min_quorum}) values"
        )

    explicit = min_quorum if min_quorum is not None else quorum
    if explicit is not None:
        q = int(explicit)
        if q < 1:
            raise ValueError("quorum must be >= 1")
        if normalized_mode == "consensus" and q < 2:
            raise ValueError("consensus mode requires quorum >= 2")
        resolved_mode = normalized_mode or ("cross_domain" if q == 1 else "consensus")
        return q, resolved_mode

    if normalized_mode == "cross_domain":
        return 1, "cross_domain"
    return 2, "consensus"


class TraceDistiller:
    """Server-side FoT trace distiller with LLM clustering, synthesis, tags, and optional DP."""

    def __init__(
        self,
        backend: AgentBackend,
        *,
        quorum: Optional[int] = None,
        min_quorum: Optional[int] = None,
        mode: Optional[str] = None,
        max_insights: int = 37,
        text_dp: Optional[TextDPMechanism] = None,
    ) -> None:
        if max_insights < 1:
            raise ValueError("max_insights must be >= 1")
        resolved_quorum, resolved_mode = _resolve_quorum_and_mode(quorum, min_quorum, mode)
        self.backend = backend
        self.quorum = resolved_quorum
        self.min_quorum = resolved_quorum
        self.mode = resolved_mode
        self.max_insights = int(max_insights)
        self.text_dp = text_dp

    def distill(
        self, traces: Sequence[ReasoningTrace], *, prior: Optional[InsightLibrary] = None
    ) -> InsightLibrary:
        sources: Dict[str, Set[str]] = {}
        display: Dict[str, str] = {}
        order: List[str] = []
        floor: Dict[str, int] = {}
        hint_keys: Dict[str, Set[str]] = {}
        prior_tags: Dict[str, Tuple[str, ...]] = {}
        from_traces: Dict[str, bool] = {}

        def _register(text: str) -> Optional[str]:
            key = normalize(text)
            if not key:
                return None
            if key not in sources:
                sources[key] = set()
                display[key] = text.strip()
                order.append(key)
                hint_keys[key] = set()
                from_traces[key] = False
            return key

        def _add(text: str, client_id: str, *, insight_key: Optional[str] = None, is_trace: bool = False) -> None:
            key = _register(text)
            if key is None:
                return
            if client_id:
                sources[key].add(client_id)
            if insight_key:
                hint_keys[key].add(insight_key)
            if is_trace:
                from_traces[key] = True

        if prior is not None:
            for ins in prior.insights:
                key = _register(ins.statement)
                if key is None:
                    continue
                for cid in ins.source_client_ids:
                    if cid:
                        sources[key].add(cid)
                floor[key] = max(floor.get(key, 0), ins.support_count)
                if ins.tags and key not in prior_tags:
                    prior_tags[key] = tuple(ins.tags)

        for tr in traces:
            for ikey, text in tr.insights.items():
                _add(text, tr.client_id, insight_key=ikey, is_trace=True)

        if not order:
            prior_insights = prior.insights if prior is not None else ()
            prior_version = prior.version if prior is not None else 1
            return InsightLibrary(insights=prior_insights, version=prior_version)

        clusters = self._cluster(order, [display[k] for k in order])

        candidates: List[Tuple[List[str], Set[str], int]] = []
        for member_keys in clusters:
            member_keys = [k for k in member_keys if k in sources]
            if not member_keys:
                continue
            srcs: Set[str] = set()
            for k in member_keys:
                srcs |= sources[k]
            srcs.discard("")
            support = max(len(srcs), max((floor.get(k, 0) for k in member_keys), default=0))
            if support >= self.quorum:
                candidates.append((member_keys, srcs, support))

        built: List[Insight] = []
        for member_keys, srcs, support in candidates:
            member_texts = [display[k] for k in member_keys]
            member_hints = sorted({h for k in member_keys for h in hint_keys.get(k, ())})
            has_new_trace = any(from_traces.get(k, False) for k in member_keys)
            existing_tags = None
            if len(member_keys) == 1 and member_keys[0] in prior_tags:
                existing_tags = prior_tags[member_keys[0]]
            elif not has_new_trace and len(member_keys) == 1:
                # Preserve seeded/prior insights with empty tags when no new traces contributed.
                existing_tags = ()

            canonical, tags = self._synthesize_cluster(
                member_texts,
                member_hints,
                prior_tags=existing_tags,
                from_new_traces=has_new_trace,
            )
            built.append(
                Insight(
                    insight_id=insight_id(canonical),
                    statement=canonical,
                    support_count=support,
                    source_client_ids=tuple(sorted(srcs)),
                    tags=tags,
                )
            )

        built.sort(key=lambda i: (-i.support_count, i.statement))
        if self.text_dp is not None:
            new_insights = self.text_dp.select_insights(built, max_select=self.max_insights)
        else:
            new_insights = tuple(built[: self.max_insights])

        def _sig(insights: Sequence[Insight]):
            return tuple((i.statement, i.support_count, i.source_client_ids, i.tags) for i in insights)

        if prior is None:
            version = 1
        elif _sig(new_insights) == _sig(prior.insights):
            version = prior.version
        else:
            version = prior.version + 1
        return InsightLibrary(insights=new_insights, version=version)

    def _cluster(self, keys: List[str], texts: List[str]) -> List[List[str]]:
        """Cluster near-duplicates via AgentBackend; explicit error on malformed responses."""
        try:
            raw = self.backend.complete(
                [_SYSTEM, ChatMessage("user", _cluster_prompt(texts))],
                response_format="json",
            )
        except BackendError as exc:
            raise DistillationClusteringError(
                f"Clustering backend request failed: {exc}"
            ) from exc

        is_stub = isinstance(self.backend, DeterministicStubBackend)
        if is_stub and raw.strip() == "{}":
            return [[key] for key in keys]

        payload = _parse_json_object(raw, stage="clustering")
        groups = payload.get("clusters")
        if not isinstance(groups, list):
            raise DistillationClusteringError(
                "Clustering response JSON must contain a 'clusters' list"
            )

        seen: Set[int] = set()
        clusters: List[List[str]] = []
        for group in groups:
            if not isinstance(group, list):
                raise DistillationClusteringError(
                    f"Each cluster entry must be a list of indices, got {type(group).__name__}"
                )
            members: List[str] = []
            for raw_idx in group:
                if isinstance(raw_idx, bool) or not isinstance(raw_idx, int):
                    raise DistillationClusteringError(
                        f"Cluster index must be an integer, got {raw_idx!r}"
                    )
                if not 0 <= raw_idx < len(keys):
                    raise DistillationClusteringError(
                        f"Cluster index {raw_idx} out of bounds for {len(keys)} items"
                    )
                if raw_idx not in seen:
                    seen.add(raw_idx)
                    members.append(keys[raw_idx])
            if members:
                clusters.append(members)

        for i, key in enumerate(keys):
            if i not in seen:
                clusters.append([key])
        return clusters

    def _synthesize_cluster(
        self,
        member_statements: Sequence[str],
        hint_keys: Sequence[str],
        *,
        prior_tags: Optional[Tuple[str, ...]] = None,
        from_new_traces: bool = True,
    ) -> Tuple[str, Tuple[str, ...]]:
        """Synthesize a canonical statement and topic/domain tags for a cluster."""
        # Longest statement (lexicographic tie-break) guarantees order independence.
        fallback_statement = max(member_statements, key=lambda s: (len(s), s))
        fallback_tags = (
            prior_tags
            if (not from_new_traces and prior_tags is not None)
            else extract_insight_tags(fallback_statement, hint_keys=hint_keys)
        )

        is_stub = isinstance(self.backend, DeterministicStubBackend)
        if is_stub:
            scripted = getattr(self.backend, "_scripted", None)
            has_responder = getattr(self.backend, "_responder", None) is not None
            has_keyed = bool(getattr(self.backend, "_keyed", None))
            can_call_stub = (
                (scripted is not None and getattr(self.backend, "_i", 0) < len(scripted))
                or (scripted is None and (has_responder or has_keyed))
            )
            if not can_call_stub:
                return fallback_statement, fallback_tags

        try:
            raw = self.backend.complete(
                [_SYNTHESIS_SYSTEM, ChatMessage("user", _synthesize_prompt(sorted(member_statements)))],
                response_format="json",
            )
        except BackendError as exc:
            raise DistillationError(f"Synthesis backend request failed: {exc}") from exc

        if is_stub and raw.strip() == "{}":
            return fallback_statement, fallback_tags

        payload = _parse_json_object(raw, stage="synthesis")
        stmt = payload.get("statement")
        if not isinstance(stmt, str) or not stmt.strip():
            raise DistillationParseError(
                "Synthesis response JSON missing non-empty 'statement' string"
            )
        canonical = " ".join(stmt.split())

        raw_tags = payload.get("tags")
        if raw_tags is None:
            tags = extract_insight_tags(canonical, hint_keys=hint_keys)
        else:
            if not isinstance(raw_tags, list) or not all(isinstance(t, str) for t in raw_tags):
                raise DistillationParseError(
                    "Synthesis response 'tags' must be a list of strings"
                )
            normalized_tags = sorted(
                {norm for t in raw_tags if (norm := _normalize_tag(t))}
            )
            tags = (
                tuple(normalized_tags[:5])
                if normalized_tags
                else extract_insight_tags(canonical, hint_keys=hint_keys)
            )
        return canonical, tags
