"""Security primitives for the FL framework (connection auth, SecAgg, ZKPs, and TEE)."""
from __future__ import annotations

from importlib import import_module

_SUBMODULES = frozenset({
    "verifiable_decomfl",
    "lightsecagg",
    "lightsecagg_coded",
    "willow_secagg",
    "oblivious_tee",
    "key_agreement",
    "public_key_registry",
    "secure_aggregation",
    "identity",
    "interceptor",
    "client_interceptor",
    "tls",
    "token_verify",
})

_TEE_SYMBOLS = (
    "ALLOWED_EAT_JWT_ALGORITHMS",
    "AttestationPolicy",
    "AttestationQuote",
    "AttestationVerificationError",
    "AttestedTeeAggregator",
    "AttestedTranscriptEnvelope",
    "EnclaveMeasurement",
    "HARDWARE_TEE_ENCLAVES",
    "HardwareAttestationClaims",
    "NonceReplayCache",
    "SUPPORTED_ENCLAVES",
    "SnpTcbVersion",
    "build_compliance_tee_attestation",
    "compute_nras_eat_nonce",
    "compute_report_data",
    "compute_transcript_digest",
    "decode_snp_tcb_version",
    "normalize_tcb_status",
    "oblivious_bitonic_median",
    "oblivious_bitonic_sort",
    "oblivious_bitonic_trimmed_mean",
    "verify_attested_envelope",
    "verify_eat_jwt_claims",
)

__all__ = [*sorted(_SUBMODULES), *_TEE_SYMBOLS]


def __getattr__(name: str):
    if name in _SUBMODULES:
        mod = import_module(f".{name}", __name__)
        globals()[name] = mod
        return mod
    if name in _TEE_SYMBOLS:
        mod = import_module(".oblivious_tee", __name__)
        val = getattr(mod, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
