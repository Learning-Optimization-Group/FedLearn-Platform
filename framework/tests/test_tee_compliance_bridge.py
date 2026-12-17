"""Comprehensive tests for D13 hardware TEE attestation, D14 card grounding, and D15 unlearning binding."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import textwrap
import threading
import time

from cryptography.hazmat.primitives.asymmetric import ec, rsa
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
import jwt as pyjwt
import numpy as np
import pytest
import torch

from fedlearn.security import (
    ALLOWED_EAT_JWT_ALGORITHMS,
    AttestationPolicy,
    AttestationVerificationError,
    AttestedTeeAggregator,
    EnclaveMeasurement,
    HARDWARE_TEE_ENCLAVES,
    HardwareAttestationClaims,
    NonceReplayCache,
    SnpTcbVersion,
    build_compliance_tee_attestation,
    compute_nras_eat_nonce,
    decode_snp_tcb_version,
    normalize_tcb_status,
    verify_attested_envelope,
    verify_eat_jwt_claims,
)
from fedlearn.unlearning import (
    ErasureAuditor,
    IDFTConfig,
    IDFTUnlearner,
    SIFUConfig,
    SIFUUnlearner,
)
from fedlearn.watermarking import (
    GENESIS_PREV_SHA256,
    GENESIS_TRANSCRIPT_SHA256,
    HARDWARE_TEE_ENCLAVE_TYPES,
    VALID_TEE_ENCLAVE_TYPES,
    ComplianceAuditCard,
    DPLedgerEntry,
    FedWatermarkRegistry,
    TEEAttestation,
    UnlearningEvent,
    WatermarkAttestation,
    compute_transcript_entry_sha256,
    evaluate_regulatory_checks,
    seal_compliance_card,
    verify_card_chain,
    verify_transcript_chain,
)

_SRC_ROOT = str(Path(__file__).resolve().parents[1] / "src")


def _make_measurement(
    enclave_type: str = "intel_tdx",
    *,
    debug_disabled: bool = True,
    isv_svn: int = 2,
    tcb_status: str = "up_to_date",
) -> EnclaveMeasurement:
    return EnclaveMeasurement(
        enclave_type=enclave_type,
        mr_enclave=b"\x11" * 32,
        mr_signer=b"\x22" * 32,
        product_id=1,
        isv_svn=isv_svn,
        debug_disabled=debug_disabled,
        tcb_status=tcb_status,
    )


def _make_base_card(
    *,
    card_id: str = "card-1",
    run_id: str = "run-bridge",
    round_index: int = 3,
    model_sha256: str = "a" * 64,
    prev_card_sha256: str = GENESIS_PREV_SHA256,
    **extra,
) -> ComplianceAuditCard:
    return ComplianceAuditCard(
        card_id=card_id,
        run_id=run_id,
        round_index=round_index,
        model_sha256=model_sha256,
        model_name="fed-clinical-classifier",
        intended_purpose="Federated risk scoring",
        operator_id="operator-1",
        audit_controls_enabled=True,
        phi_deidentified=True,
        deidentification_method="SafeHarbor+DP",
        max_epsilon_budget=4.0,
        max_delta_budget=1e-4,
        dp_ledger=[
            DPLedgerEntry(
                round_index=round_index,
                epsilon=1.0,
                delta=1e-5,
                mechanism="gaussian",
                cumulative_epsilon=1.0,
            )
        ],
        prev_card_sha256=prev_card_sha256,
        **extra,
    )


def _build_transcript_chain(round_index: int = 3):
    e1 = {
        "round_index": 1,
        "event": "round_start",
        "prev_transcript_sha256": GENESIS_TRANSCRIPT_SHA256,
    }
    h1 = compute_transcript_entry_sha256(e1)
    e1["transcript_sha256"] = h1
    e2 = {
        "round_index": round_index,
        "event": "round_aggregate",
        "prev_transcript_sha256": h1,
    }
    h2 = compute_transcript_entry_sha256(e2)
    e2["transcript_sha256"] = h2
    return [e1, e2], h2


# ======================================================================================
# 1. Pure-stdlib watermarking isolation & public exports
# ======================================================================================


def test_watermarking_subprocess_import_isolation_and_lazy_exports():
    env = dict(os.environ)
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{_SRC_ROOT}{os.pathsep}{existing}" if existing else _SRC_ROOT

    script = textwrap.dedent(
        """
        import sys
        import fedlearn.watermarking as wm

        forbidden = ("torch", "numpy", "cryptography", "jwt", "fedlearn.security")
        for mod in forbidden:
            assert mod not in sys.modules, f"{mod} unexpectedly imported on import fedlearn.watermarking"

        # Exercise compliance card, TEEAttestation, UnlearningEvent, and transcript chain with pure stdlib.
        e1 = {"step": 1, "prev_transcript_sha256": wm.GENESIS_TRANSCRIPT_SHA256}
        tip = wm.compute_transcript_entry_sha256(e1)
        sha = "a" * 64
        tee = wm.TEEAttestation(
            verified=True,
            enclave_type="intel_tdx",
            round_index=1,
            model_sha256=sha,
        )
        ev = wm.UnlearningEvent.from_sifu(
            {
                "forgotten_clients": ["c1"],
                "original_round": 1,
                "rolled_back_to_round": 0,
                "rounds_retrained": 1,
                "epsilon": 1.0,
                "delta": 1e-5,
                "sigma": 0.5,
                "cumulative_sensitivity": 0.1,
            },
            pre_model_sha256="b" * 64,
            post_model_sha256=sha,
            audit_result={"passed": True, "verdict": "ERASED"},
        )
        card = wm.ComplianceAuditCard(
            card_id="iso-1",
            run_id="run-iso",
            round_index=1,
            model_sha256=sha,
            model_name="iso-net",
            intended_purpose="isolation test",
            operator_id="op-1",
            phi_deidentified=True,
            deidentification_method="dp",
            unlearning_events=[ev],
            transcript_sha256=tip,
            checkpoint_sha256="c" * 64,
            tee_attestation=tee,
        )
        wm.seal_compliance_card(card)
        checks = wm.evaluate_regulatory_checks(
            card,
            require_unlearning=True,
            require_transcript=True,
            require_certified_unlearning=True,
            require_tee=True,
            transcript_entries=[e1],
            expected_checkpoint_sha256="c" * 64,
        )
        assert all(checks.values()), checks
        for mod in forbidden:
            assert mod not in sys.modules, f"{mod} unexpectedly imported after compliance card operations"

        # Lazy NumPy exports still load on explicit access.
        assert wm.FedWatermarkRegistry is not None
        assert wm.TardosCodebook is not None
        assert "numpy" in sys.modules
        assert "torch" not in sys.modules
        """
    )
    res = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True)
    assert res.returncode == 0, f"Isolation failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"


def test_public_exports_between_security_and_watermarking():
    assert VALID_TEE_ENCLAVE_TYPES == HARDWARE_TEE_ENCLAVE_TYPES | {"simulated_tee"}
    assert HARDWARE_TEE_ENCLAVES == HARDWARE_TEE_ENCLAVE_TYPES
    assert ALLOWED_EAT_JWT_ALGORITHMS == frozenset({"ES384", "RS256"})
    assert "TEEAttestation" in __import__("fedlearn.watermarking", fromlist=["__all__"]).__all__
    assert "SnpTcbVersion" in __import__("fedlearn.security", fromlist=["__all__"]).__all__
    assert "build_compliance_tee_attestation" in __import__("fedlearn.security", fromlist=["__all__"]).__all__


# ======================================================================================
# 2. D13: SEV-SNP TCB decoding, AttestationPolicy, NonceReplayCache, EAT JWT
# ======================================================================================


def test_decode_snp_tcb_version_milan_genoa_vs_turin_and_unknown_fail_closed():
    # Milan / Genoa layout: [7:0]=BL, [15:8]=TEE, [55:48]=SNP, [63:56]=ucode
    milan_raw = (115 << 56) | (14 << 48) | (2 << 8) | 3
    for gen in ("milan", "Genoa"):
        tcb_int = decode_snp_tcb_version(milan_raw, generation=gen)
        assert tcb_int == SnpTcbVersion(
            boot_loader=3, tee=2, snp=14, microcode=115, fmc=0, generation=gen.lower()
        )
        tcb_le = decode_snp_tcb_version(milan_raw.to_bytes(8, "little"), generation=gen)
        assert tcb_le == tcb_int
        tcb_hex = decode_snp_tcb_version(f"0x{milan_raw:016x}", generation=gen)
        assert tcb_hex == tcb_int

    # Turin layout: [7:0]=FMC, [15:8]=BL, [23:16]=TEE, [31:24]=SNP, [63:56]=ucode
    turin_raw = (210 << 56) | (19 << 24) | (5 << 16) | (8 << 8) | 4
    tcb_turin = decode_snp_tcb_version(turin_raw, generation="Turin")
    assert tcb_turin == SnpTcbVersion(
        fmc=4, boot_loader=8, tee=5, snp=19, microcode=210, generation="turin"
    )
    assert decode_snp_tcb_version(turin_raw.to_bytes(8, "little"), generation="turin") == tcb_turin

    # Component-wise minimum checks (higher BL does NOT compensate for lower microcode/fmc).
    min_tcb = SnpTcbVersion(boot_loader=3, tee=2, snp=14, microcode=115, fmc=0)
    assert tcb_int.meets_minimum(min_tcb)
    assert not SnpTcbVersion(boot_loader=99, tee=2, snp=14, microcode=114).meets_minimum(min_tcb)
    assert not SnpTcbVersion(boot_loader=3, tee=2, snp=13, microcode=200).meets_minimum(min_tcb)
    assert not tcb_turin.meets_minimum(SnpTcbVersion(boot_loader=8, tee=5, snp=19, microcode=210, fmc=5))

    # Unknown generation and malformed raw values must fail closed.
    for bad_gen in ("naples", "rome", "bergamo", "", "   "):
        with pytest.raises(ValueError):
            decode_snp_tcb_version(milan_raw, generation=bad_gen)
    with pytest.raises(ValueError):
        decode_snp_tcb_version(b"\x01\x02", generation="milan")
    with pytest.raises(ValueError):
        decode_snp_tcb_version(-1, generation="milan")
    with pytest.raises(ValueError):
        decode_snp_tcb_version(1 << 64, generation="turin")


def test_attestation_policy_thresholds_tdx_svn_snp_gpu_driver_vbios_and_freshness():
    assert normalize_tcb_status("UpToDate") == "up_to_date"
    assert normalize_tcb_status("up_to_date") == "up_to_date"
    assert normalize_tcb_status("SWHardeningNeeded") == "sw_hardening_needed"

    root_priv = Ed25519PrivateKey.generate()
    root_pub = root_priv.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)

    # Validation checks on AttestationPolicy construction.
    with pytest.raises(ValueError):
        AttestationPolicy(min_tdx_tcb_svn=b"\x01" * 15)
    with pytest.raises(ValueError):
        AttestationPolicy(min_gpu_driver_version="550.abc")
    with pytest.raises(ValueError):
        AttestationPolicy(min_gpu_vbios_version="96.00.GG")
    with pytest.raises(ValueError):
        AttestationPolicy(max_quote_age_s=-1.0)

    # 1. TDX 16-byte component-wise TCB SVN check (catches single-byte downgrade even when byte 0 is higher).
    tdx_agg = AttestedTeeAggregator(_make_measurement("intel_tdx", tcb_status="UpToDate"), hardware_root_private_key=root_priv)
    _, tdx_env = tdx_agg.execute_trimmed_mean(torch.ones(4, 2), round_index=1)
    min_svn = bytes([2] * 16)
    policy_tdx = AttestationPolicy(min_tdx_tcb_svn=min_svn, allowed_tcb_statuses=("UpToDate",))
    good_tdx_claims = HardwareAttestationClaims(
        enclave_type="intel_tdx",
        tcb_status="UpToDate",
        tdx_tcb_svn=bytes([2] * 16),
    )
    assert verify_attested_envelope(tdx_env, root_public_key=root_pub, policy=policy_tdx, claims=good_tdx_claims)

    downgraded_svn = bytearray([5] * 16)
    downgraded_svn[11] = 1  # single component below min=2 (higher byte[0]=5 must NOT fool comparison)
    bad_tdx_claims = replace(good_tdx_claims, tdx_tcb_svn=bytes(downgraded_svn))
    with pytest.raises(AttestationVerificationError, match="TDX TCB SVN"):
        verify_attested_envelope(tdx_env, root_public_key=root_pub, policy=policy_tdx, claims=bad_tdx_claims)

    # 2. NVIDIA GPU decimal driver + HEXADECIMAL VBIOS version checks + secboot.
    gpu_agg = AttestedTeeAggregator(_make_measurement("nvidia_confidential_gpu"), hardware_root_private_key=root_priv)
    _, gpu_env = gpu_agg.execute_trimmed_mean(torch.ones(4, 2), round_index=2)
    gpu_policy = AttestationPolicy(
        min_gpu_driver_version="550.54.15",
        min_gpu_vbios_version="96.00.89.00.01",
        require_gpu_secboot=True,
    )
    # Hexadecimal VBIOS 96.00.9A.00.01 > 96.00.89.00.01 and decimal driver 550.100.0 > 550.54.15.
    good_gpu_claims = HardwareAttestationClaims(
        enclave_type="nvidia_confidential_gpu",
        provider="nvidia_nras",
        measres="success",
        secboot=True,
        dbgstat="disabled",
        gpu_driver_version="550.100.0",
        gpu_vbios_version="96.00.9A.00.01",
    )
    assert verify_attested_envelope(gpu_env, root_public_key=root_pub, policy=gpu_policy, claims=good_gpu_claims)

    # Hex comparison: 0x0A < 0x10 and 0x88 < 0x89.
    bad_vbios_claims = replace(good_gpu_claims, gpu_vbios_version="96.00.88.00.01")
    with pytest.raises(AttestationVerificationError, match="VBIOS"):
        verify_attested_envelope(gpu_env, root_public_key=root_pub, policy=gpu_policy, claims=bad_vbios_claims)

    bad_driver_claims = replace(good_gpu_claims, gpu_driver_version="550.54.2")
    with pytest.raises(AttestationVerificationError, match="driver"):
        verify_attested_envelope(gpu_env, root_public_key=root_pub, policy=gpu_policy, claims=bad_driver_claims)

    no_secboot_claims = replace(good_gpu_claims, secboot=False)
    with pytest.raises(AttestationVerificationError, match="secboot"):
        verify_attested_envelope(gpu_env, root_public_key=root_pub, policy=gpu_policy, claims=no_secboot_claims)

    # 3. Quote age, future skew, min_nonce_bytes, min_isv_svn, and allow_simulated=False.
    default_policy = AttestationPolicy()
    q_ts = gpu_env.quote.quote_timestamp
    with pytest.raises(AttestationVerificationError, match="expired"):
        verify_attested_envelope(gpu_env, root_public_key=root_pub, policy=default_policy, now=q_ts + 301.0)
    with pytest.raises(AttestationVerificationError, match="future"):
        verify_attested_envelope(gpu_env, root_public_key=root_pub, policy=default_policy, now=q_ts - 31.0)
    assert verify_attested_envelope(gpu_env, root_public_key=root_pub, policy=default_policy, now=q_ts + 10.0)

    _, short_nonce_env = gpu_agg.execute_trimmed_mean(torch.ones(4, 2), round_nonce=b"\x01" * 15)
    with pytest.raises(AttestationVerificationError, match="round_nonce too short"):
        verify_attested_envelope(short_nonce_env, root_public_key=root_pub, policy=default_policy)

    low_svn_agg = AttestedTeeAggregator(_make_measurement("intel_tdx", isv_svn=0), hardware_root_private_key=root_priv)
    _, low_svn_env = low_svn_agg.execute_trimmed_mean(torch.ones(4, 2))
    with pytest.raises(AttestationVerificationError, match="isv_svn"):
        verify_attested_envelope(low_svn_env, root_public_key=root_pub, policy=default_policy)

    sim_agg = AttestedTeeAggregator(_make_measurement("simulated_tee"), hardware_root_private_key=root_priv)
    _, sim_env = sim_agg.execute_trimmed_mean(torch.ones(4, 2))
    with pytest.raises(AttestationVerificationError, match="simulated_tee"):
        verify_attested_envelope(sim_env, root_public_key=root_pub, policy=default_policy)
    assert verify_attested_envelope(
        sim_env, root_public_key=root_pub, policy=AttestationPolicy(allow_simulated=True)
    )


def test_nonce_replay_cache_lru_thread_safety_and_no_poisoning_on_failure():
    cache = NonceReplayCache(max_size=2)
    assert cache.add(b"n1") is True
    assert cache.add(b"n1") is False
    assert cache.add(b"n2") is True
    assert b"n1" in cache  # touches n1 -> n2 becomes LRU
    assert cache.add(b"n3") is True
    assert len(cache) == 2
    assert b"n1" in cache
    assert b"n2" not in cache
    assert b"n3" in cache

    root_priv = Ed25519PrivateKey.generate()
    root_pub = root_priv.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
    wrong_pub = Ed25519PrivateKey.generate().public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
    agg = AttestedTeeAggregator(_make_measurement("intel_tdx"), hardware_root_private_key=root_priv)
    _, env = agg.execute_trimmed_mean(torch.ones(4, 2), round_index=1)

    replay_cache = NonceReplayCache(max_size=64)
    policy = AttestationPolicy()

    # Failed verification MUST NOT add round_nonce to seen_nonces.
    with pytest.raises(AttestationVerificationError):
        verify_attested_envelope(env, root_public_key=wrong_pub, policy=policy, seen_nonces=replay_cache)
    assert env.round_nonce not in replay_cache

    tampered = replace(env, session_id="tampered")
    with pytest.raises(AttestationVerificationError):
        verify_attested_envelope(tampered, root_public_key=root_pub, policy=policy, seen_nonces=replay_cache)
    assert env.round_nonce not in replay_cache

    # Concurrent replay race against the same valid envelope: exactly 1 succeeds.
    barrier = threading.Barrier(8)

    def _verify_race(_idx: int) -> bool:
        barrier.wait()
        return verify_attested_envelope(
            env,
            root_public_key=root_pub,
            policy=policy,
            seen_nonces=replay_cache,
            raise_on_error=False,
        )

    with ThreadPoolExecutor(max_workers=8) as pool:
        outcomes = list(pool.map(_verify_race, range(8)))

    assert sum(outcomes) == 1
    assert env.round_nonce in replay_cache
    with pytest.raises(AttestationVerificationError, match="replay"):
        verify_attested_envelope(env, root_public_key=root_pub, policy=policy, seen_nonces=replay_cache)


def test_verify_eat_jwt_claims_ita_and_nras_offline_and_fail_closed(monkeypatch):
    # Ensure PyJWKClient is absent from oblivious_tee source and network calls cannot occur.
    import fedlearn.security.oblivious_tee as tee_mod

    source_text = Path(tee_mod.__file__).read_text(encoding="utf-8")
    assert "PyJWKClient" not in source_text

    import socket

    def _forbid_network(*_args, **_kwargs):
        raise AssertionError("network socket access is forbidden during EAT verification")

    monkeypatch.setattr(socket, "create_connection", _forbid_network)

    ec_priv = ec.generate_private_key(ec.SECP384R1())
    ec_pub = ec_priv.public_key()
    rsa_priv = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    rsa_pub = rsa_priv.public_key()

    root_priv = Ed25519PrivateKey.generate()
    root_pub = root_priv.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)

    # 1. Intel ITA TDX EAT JWT signed with RS256 + audience bypassed when expected_audience=None.
    tdx_agg = AttestedTeeAggregator(_make_measurement("intel_tdx"), hardware_root_private_key=root_priv)
    _, tdx_env = tdx_agg.execute_trimmed_mean(torch.ones(4, 2), round_index=4)
    now = int(time.time())
    ita_payload = {
        "iss": "https://api.trustauthority.intel.com",
        "aud": "optional-aud",
        "iat": now,
        "exp": now + 300,
        "attester_type": "TDX",
        "attester_tcb_status": "UpToDate",
        "tdx_is_debuggable": False,
        "tdx_tee_tcb_svn": bytes(range(1, 17)).hex(),
        "attester_held_data": tdx_env.quote.report_data.hex(),
        "attester_isvsvn": 3,
    }
    ita_jwt = pyjwt.encode(ita_payload, rsa_priv, algorithm="RS256")
    ita_claims = verify_eat_jwt_claims(
        ita_jwt,
        rsa_pub,
        expected_issuer="https://api.trustauthority.intel.com",
        expected_audience=None,  # verify_aud=False when None!
        expected_report_data=tdx_env.quote.report_data,
    )
    assert ita_claims.enclave_type == "intel_tdx"
    assert ita_claims.tcb_status == "up_to_date"
    assert ita_claims.tdx_tcb_svn == bytes(range(1, 17))
    assert ita_claims.nonce_matched is True

    # Audience enforced when explicitly supplied.
    with pytest.raises(AttestationVerificationError):
        verify_eat_jwt_claims(ita_jwt, rsa_pub, expected_audience="wrong-audience")
    assert verify_eat_jwt_claims(ita_jwt, rsa_pub, expected_audience="optional-aud").nonce_matched is None

    # 2. NVIDIA NRAS EAT JWT signed with ES384, verifying eat_nonce = sha256(report_data).
    gpu_agg = AttestedTeeAggregator(_make_measurement("nvidia_confidential_gpu"), hardware_root_private_key=root_priv)
    _, gpu_env = gpu_agg.execute_trimmed_mean(torch.ones(4, 2), round_index=5)
    expected_eat_nonce = compute_nras_eat_nonce(gpu_env.quote.report_data)
    assert len(expected_eat_nonce) == 64

    nras_payload = {
        "iss": "https://nras.attestation.nvidia.com",
        "iat": now,
        "exp": now + 300,
        "eat_nonce": expected_eat_nonce,
        "x-nvidia-overall-att-result": True,
        "submods": {
            "GPU-0": {
                "measres": "success",
                "secboot": True,
                "dbgstat": "disabled",
                "hwmodel": "GH100",
                "x-nvidia-gpu-driver-version": "550.90.07",
                "x-nvidia-gpu-vbios-version": "96.00.9A.00.01",
            }
        },
    }
    nras_jwt = pyjwt.encode(nras_payload, ec_priv, algorithm="ES384")
    nras_claims = verify_eat_jwt_claims(
        nras_jwt,
        ec_pub,
        expected_report_data=gpu_env.quote.report_data,
    )
    assert nras_claims.enclave_type == "nvidia_confidential_gpu"
    assert nras_claims.measres == "success"
    assert nras_claims.secboot is True
    assert nras_claims.dbgstat == "disabled"
    assert nras_claims.gpu_driver_version == "550.90.07"
    assert nras_claims.gpu_vbios_version == "96.00.9A.00.01"
    assert nras_claims.nonce_matched is True

    # Offline JWK dict verification works with zero network.
    ec_jwk = json.loads(pyjwt.algorithms.ECAlgorithm.to_jwk(ec_pub))
    ec_jwk["kid"] = "nras-k1"
    nras_jwt_kid = pyjwt.encode(nras_payload, ec_priv, algorithm="ES384", headers={"kid": "nras-k1"})
    assert verify_eat_jwt_claims(
        nras_jwt_kid, {"keys": [ec_jwk]}, expected_report_data=gpu_env.quote.report_data
    ).hwmodel == "GH100"

    # Algorithm allowlist rejection (HS256, none, ES256).
    hs_tok = pyjwt.encode({"exp": now + 300, "measres": "success"}, b"secret-key-at-least-32-bytes-long!", algorithm="HS256")
    with pytest.raises(AttestationVerificationError):
        verify_eat_jwt_claims(hs_tok, b"secret-key-at-least-32-bytes-long!")
    with pytest.raises(AttestationVerificationError):
        verify_eat_jwt_claims(hs_tok, b"secret-key-at-least-32-bytes-long!", allowed_algorithms=("HS256",))

    # Reject failed NRAS / ITA security posture claims.
    for bad_override in (
        {"measres": "fail"},
        {"secboot": False},
        {"secboot": "true"},
        {"dbgstat": "enabled"},
        {"eat_nonce": "0" * 64},
    ):
        bad_submod = dict(nras_payload["submods"]["GPU-0"])
        bad_submod.update(bad_override if "eat_nonce" not in bad_override else {})
        bad_p = dict(nras_payload, submods={"GPU-0": bad_submod})
        if "eat_nonce" in bad_override:
            bad_p["eat_nonce"] = bad_override["eat_nonce"]
        bad_tok = pyjwt.encode(bad_p, ec_priv, algorithm="ES384")
        with pytest.raises(AttestationVerificationError):
            verify_eat_jwt_claims(bad_tok, ec_pub, expected_report_data=gpu_env.quote.report_data)

    for bad_ita in (
        {"tdx_is_debuggable": True},
        {"attester_tcb_status": "OutOfDate"},
        {"attester_held_data": (b"\xff" * 64).hex()},
        {"exp": now - 120},
    ):
        p = dict(ita_payload, **bad_ita)
        tok = pyjwt.encode(p, rsa_priv, algorithm="RS256")
        with pytest.raises(AttestationVerificationError):
            verify_eat_jwt_claims(tok, rsa_pub, expected_report_data=tdx_env.quote.report_data)

    # Bound end-to-end inside verify_attested_envelope.
    assert verify_attested_envelope(
        gpu_env,
        root_public_key=root_pub,
        policy=AttestationPolicy(min_gpu_driver_version="550.54.15", min_gpu_vbios_version="96.00.89.00.01"),
        eat_jwt=nras_jwt,
        eat_verification_key=ec_pub,
    )


def test_verify_attested_envelope_enclave_type_consistency_even_with_policy_none():
    root_priv = Ed25519PrivateKey.generate()
    root_pub = root_priv.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
    agg = AttestedTeeAggregator(_make_measurement("intel_tdx"), hardware_root_private_key=root_priv)
    _, env = agg.execute_trimmed_mean(torch.ones(4, 2))
    # Legacy policy=None succeeds on consistent measurement.
    assert verify_attested_envelope(env, root_public_key=root_pub, policy=None)
    # Mismatched quote.enclave_type vs measurement.enclave_type fails even when policy=None.
    mismatched = replace(env, quote=replace(env.quote, enclave_type="amd_sev_snp"))
    assert not verify_attested_envelope(mismatched, root_public_key=root_pub, policy=None, raise_on_error=False)
    with pytest.raises(AttestationVerificationError, match="enclave_type"):
        verify_attested_envelope(mismatched, root_public_key=root_pub, policy=None, raise_on_error=True)


# ======================================================================================
# 3. D14-card: TEE bridge, transcript chain, checkpoint grounding, watermark receipt HMAC
# ======================================================================================


def test_build_compliance_tee_attestation_and_card_regulatory_checks():
    root_priv = Ed25519PrivateKey.generate()
    root_pub = root_priv.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)

    # Simulated TEE is rejected by default policy in build_compliance_tee_attestation.
    sim_agg = AttestedTeeAggregator(_make_measurement("simulated_tee"), hardware_root_private_key=root_priv)
    _, sim_env = sim_agg.execute_trimmed_mean(torch.ones(4, 2), round_index=3)
    with pytest.raises(AttestationVerificationError, match="simulated_tee"):
        build_compliance_tee_attestation(sim_env, model_sha256="a" * 64, root_public_key=root_pub)

    # Even if caller passes raise_on_error=False in verify_kwargs, bridge must still verify & raise.
    with pytest.raises(AttestationVerificationError):
        build_compliance_tee_attestation(
            sim_env, model_sha256="a" * 64, root_public_key=root_pub, raise_on_error=False
        )

    sim_tee = build_compliance_tee_attestation(
        sim_env,
        policy=AttestationPolicy(allow_simulated=True),
        model_sha256="a" * 64,
        root_public_key=root_pub,
    )
    sim_card = _make_base_card(round_index=3, model_sha256="a" * 64, tee_attestation=sim_tee)
    seal_compliance_card(sim_card)
    assert not evaluate_regulatory_checks(sim_card, require_tee=True, allow_simulated_tee=False)[
        "tee_attestation_verified"
    ]
    assert evaluate_regulatory_checks(sim_card, require_tee=True, allow_simulated_tee=True)[
        "tee_attestation_verified"
    ]

    # Hardware TDX attestation bridge produces JSON-safe primitives and passes compliance card checks.
    tdx_agg = AttestedTeeAggregator(_make_measurement("intel_tdx"), hardware_root_private_key=root_priv)
    _, tdx_env = tdx_agg.execute_trimmed_mean(torch.ones(4, 2), round_index=3)
    tdx_tee = build_compliance_tee_attestation(tdx_env, model_sha256="a" * 64, root_public_key=root_pub)
    assert isinstance(tdx_tee, TEEAttestation)
    json.dumps(asdict(tdx_tee), allow_nan=False)

    hw_card = _make_base_card(round_index=3, model_sha256="a" * 64, tee_attestation=tdx_tee)
    seal_compliance_card(hw_card)
    assert evaluate_regulatory_checks(hw_card, require_tee=True)["tee_attestation_verified"]

    # No TEE attached: True when require_tee=False, False when require_tee=True.
    no_tee_card = _make_base_card(round_index=3, model_sha256="a" * 64, tee_attestation=None)
    seal_compliance_card(no_tee_card)
    assert evaluate_regulatory_checks(no_tee_card, require_tee=False)["tee_attestation_verified"]
    assert not evaluate_regulatory_checks(no_tee_card, require_tee=True)["tee_attestation_verified"]

    # Attached invalid/mismatched TEE attestation fails closed even when require_tee=False.
    for bad_tee in (
        replace(tdx_tee, verified=False),
        replace(tdx_tee, debug_disabled=False),
        replace(tdx_tee, round_index=99),
        replace(tdx_tee, model_sha256="b" * 64),
        replace(tdx_tee, model_sha256=""),
        replace(tdx_tee, tcb_status="out_of_date"),
        replace(tdx_tee, mr_enclave_hex="not-hex"),
    ):
        bad_card = _make_base_card(round_index=3, model_sha256="a" * 64, tee_attestation=bad_tee)
        seal_compliance_card(bad_card)
        assert not evaluate_regulatory_checks(bad_card, require_tee=False)["tee_attestation_verified"]


def test_transcript_chain_checkpoint_and_watermark_receipt_grounding():
    entries, tip = _build_transcript_chain(round_index=3)
    ok_chain, errs = verify_transcript_chain(entries, expected_tip_sha256=tip)
    assert ok_chain and errs == []

    # Tampering with transcript chain fails verification.
    bad_genesis = [dict(entries[0], prev_transcript_sha256="f" * 64), entries[1]]
    assert not verify_transcript_chain(bad_genesis)[0]
    tampered_body = [entries[0], dict(entries[1], event="tampered")]
    assert not verify_transcript_chain(tampered_body)[0]

    # Watermark receipt HMAC grounding.
    wm_key = b"wm-hmac-secret-32-bytes-key-test"
    reg = FedWatermarkRegistry(param_dim=256, watermark_bits=32, fingerprint_bits=64, seed=3)
    params = reg.embed_global(np.zeros(256, dtype=np.float64), steps=80, lr=0.25)
    receipt = reg.issue_receipt(params, round_index=3, hmac_key=wm_key)

    ckpt_sha = hashlib.sha256(b"checkpoint-bytes").hexdigest()
    card = _make_base_card(
        round_index=3,
        model_sha256=receipt.model_sha256,
        transcript_sha256=tip,
        checkpoint_sha256=ckpt_sha,
        watermark_attestation=WatermarkAttestation(
            verified=receipt.ownership.verified,
            bit_detection_rate=receipt.ownership.bit_detection_rate,
            p_value=receipt.ownership.p_value,
            model_sha256=receipt.model_sha256,
            receipt_hmac_hex=receipt.hmac_hex,
        ),
    )
    seal_compliance_card(card)

    res = evaluate_regulatory_checks(
        card,
        require_dp=True,
        require_watermark=True,
        require_transcript=True,
        transcript_entries=entries,
        expected_checkpoint_sha256=ckpt_sha,
        watermark_receipt=receipt,
        watermark_hmac_key=wm_key,
    )
    assert all(res.values()), res

    # Negative transcript, checkpoint, and watermark receipt checks.
    assert not evaluate_regulatory_checks(card, require_transcript=True, transcript_entries=tampered_body)[
        "eu_ai_act_art12_record_keeping"
    ]
    assert not evaluate_regulatory_checks(card, expected_checkpoint_sha256="f" * 64)[
        "eu_ai_act_art12_record_keeping"
    ]
    assert not evaluate_regulatory_checks(
        replace(card, transcript_sha256=""), require_transcript=True
    )["eu_ai_act_art12_record_keeping"]

    assert not evaluate_regulatory_checks(
        card, require_watermark=True, watermark_receipt=receipt, watermark_hmac_key=b"wrong-key"
    )["eu_ai_act_art50_watermark_transparency"]
    assert not evaluate_regulatory_checks(
        card,
        require_watermark=True,
        watermark_receipt=replace(receipt, round_index=9),
        watermark_hmac_key=wm_key,
    )["eu_ai_act_art50_watermark_transparency"]
    assert not evaluate_regulatory_checks(
        card, require_watermark=True, watermark_receipt=receipt, watermark_hmac_key=None
    )["eu_ai_act_art50_watermark_transparency"]


# ======================================================================================
# 4. D15-card: UnlearningEvent factories & certified unlearning checks
# ======================================================================================


def test_unlearning_event_from_sifu_and_idft_and_certified_checks():
    sifu = SIFUUnlearner(SIFUConfig(epsilon=1.5, delta=1e-5, sensitivity_threshold=0.5))
    sifu.register_checkpoint(0, {"w": np.zeros(4, dtype=np.float32)})
    sifu.record_round(1, {"target": 0.4, "keep": 0.1})
    sifu.register_checkpoint(1, {"w": np.ones(4, dtype=np.float32)})
    sifu.record_round(2, {"target": 2.0, "keep": 0.1})
    sifu_res = sifu.unlearn("target", seed=7)

    idft = IDFTUnlearner(IDFTConfig())
    idft.record_update(1, "keep", {"w": np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)})
    idft.record_update(1, "target", {"w": np.array([1.0, 2.0, 0.0, 0.0], dtype=np.float32)})
    idft_res = idft.unlearn({"w": np.array([1.0, 1.0, 0.0, 0.0], dtype=np.float32)}, "target")

    y = np.array([0, 1, 0, 1, 0, 1, 0, 1])
    auditor = ErasureAuditor()
    audit_ok = auditor.audit(
        canary_before=np.array([[0.95, 0.05] if v == 0 else [0.05, 0.95] for v in y]),
        canary_after=np.array([[0.51, 0.49] if v == 0 else [0.49, 0.51] for v in y]),
        canary_labels=y,
        nonmember_before=np.array([[0.51, 0.49] if v == 0 else [0.49, 0.51] for v in y]),
        nonmember_after=np.array([[0.51, 0.49] if v == 0 else [0.49, 0.51] for v in y]),
        nonmember_labels=y,
    )
    assert audit_ok.verdict == "ERASED"

    pre_sha = "1" * 64
    post_sha = "2" * 64
    ev_sifu = UnlearningEvent.from_sifu(
        sifu_res,
        pre_model_sha256=pre_sha,
        post_model_sha256=post_sha,
        audit_result=audit_ok,
        audit_power=0.92,
    )
    assert ev_sifu.certified is True
    assert ev_sifu.epsilon == pytest.approx(1.5)
    assert ev_sifu.delta == pytest.approx(1e-5)
    assert ev_sifu.sigma == pytest.approx(sifu_res.sigma)
    assert ev_sifu.cumulative_sensitivity == pytest.approx(sifu_res.cumulative_sensitivity)
    assert ev_sifu.rolled_back_to_round == sifu_res.rolled_back_to_round
    assert ev_sifu.rounds_retrained == sifu_res.rounds_retrained
    assert ev_sifu.audit_verdict == "ERASED"
    assert ev_sifu.audit_power == pytest.approx(0.92)

    # Dict duck-typing works identically.
    ev_sifu_dict = UnlearningEvent.from_sifu(
        sifu_res.to_dict(),
        pre_model_sha256=pre_sha,
        post_model_sha256=post_sha,
        audit_result=audit_ok.to_dict(),
    )
    assert ev_sifu_dict.certified is True
    assert ev_sifu_dict.epsilon == pytest.approx(1.5)

    ev_idft = UnlearningEvent.from_idft(
        idft_res,
        round_index=2,
        pre_model_sha256=pre_sha,
        post_model_sha256=post_sha,
        audit_result=audit_ok,
    )
    assert ev_idft.certified is False
    assert ev_idft.audit_verdict == "ERASED"

    # Certified card passes with budget checks.
    cert_card = _make_base_card(
        round_index=2,
        model_sha256=post_sha,
        unlearning_events=[ev_sifu],
        max_unlearning_epsilon_budget=2.0,
        max_unlearning_delta_budget=1e-4,
    )
    seal_compliance_card(cert_card)
    checks_ok = evaluate_regulatory_checks(
        cert_card, require_unlearning=True, require_certified_unlearning=True
    )
    assert checks_ok["certified_unlearning_verified"] is True
    assert checks_ok["gdpr_art17_right_to_erasure"] is True

    # Non-certified IDFT fails require_certified_unlearning=True while passing require_certified_unlearning=False.
    idft_card = _make_base_card(round_index=2, model_sha256=post_sha, unlearning_events=[ev_idft])
    seal_compliance_card(idft_card)
    assert evaluate_regulatory_checks(idft_card, require_unlearning=True, require_certified_unlearning=False)[
        "certified_unlearning_verified"
    ]
    assert not evaluate_regulatory_checks(idft_card, require_unlearning=True, require_certified_unlearning=True)[
        "certified_unlearning_verified"
    ]

    # Invalid/negative DP, bad audit_verdict, budget exceeded, or bogus certified=True fail even when flag is False!
    for bad_ev in (
        replace(ev_idft, epsilon=-0.5),
        replace(ev_idft, delta=0.0),
        replace(ev_idft, audit_verdict="RESIDUAL_MEMORIZATION"),
        replace(ev_sifu, post_model_sha256="9" * 64),
        replace(ev_sifu, pre_model_sha256=""),
        replace(ev_sifu, sigma=0.0, cumulative_sensitivity=0.4),
        replace(ev_sifu, audit_verdict=""),
    ):
        bad_card = _make_base_card(round_index=2, model_sha256=post_sha, unlearning_events=[bad_ev])
        seal_compliance_card(bad_card)
        assert not evaluate_regulatory_checks(bad_card, require_certified_unlearning=False)[
            "certified_unlearning_verified"
        ]

    over_budget_card = _make_base_card(
        round_index=2,
        model_sha256=post_sha,
        unlearning_events=[ev_sifu],
        max_unlearning_epsilon_budget=1.0,  # 1.5 > 1.0
    )
    seal_compliance_card(over_budget_card)
    assert not evaluate_regulatory_checks(
        over_budget_card, require_certified_unlearning=True
    )["certified_unlearning_verified"]


# ======================================================================================
# 5. End-to-End Bridge: Attested GPU TEE + NRAS EAT JWT + SIFU + FedIPR + Compliance Chain
# ======================================================================================


def test_e2e_tee_nras_sifu_watermark_transcript_and_compliance_card_chain():
    root_priv = Ed25519PrivateKey.generate()
    root_pub = root_priv.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
    ec_priv = ec.generate_private_key(ec.SECP384R1())
    ec_pub = ec_priv.public_key()

    agg = AttestedTeeAggregator(
        _make_measurement("nvidia_confidential_gpu"),
        hardware_root_private_key=root_priv,
    )
    updates = torch.tensor([[1.0, 2.0], [1.5, 2.5], [2.0, 3.0], [100.0, -100.0]], dtype=torch.float32)
    _, tee_env = agg.execute_trimmed_mean(updates, trim_ratio=0.25, session_id="e2e-tee", round_index=2)

    now = int(time.time())
    nras_jwt = pyjwt.encode(
        {
            "iss": "https://nras.attestation.nvidia.com",
            "exp": now + 300,
            "eat_nonce": compute_nras_eat_nonce(tee_env.quote.report_data),
            "measres": "success",
            "secboot": True,
            "dbgstat": "disabled",
            "x-nvidia-gpu-driver-version": "550.90.07",
            "x-nvidia-gpu-vbios-version": "96.00.9A.00.01",
        },
        ec_priv,
        algorithm="ES384",
    )

    wm_key = b"e2e-watermark-hmac-key-32-bytes!"
    reg = FedWatermarkRegistry(param_dim=256, watermark_bits=32, fingerprint_bits=64, seed=11)
    wm_params = reg.embed_global(np.zeros(256, dtype=np.float64), steps=80, lr=0.25)
    receipt = reg.issue_receipt(wm_params, round_index=2, hmac_key=wm_key)

    replay_cache = NonceReplayCache(max_size=128)
    policy = AttestationPolicy(
        min_gpu_driver_version="550.54.15",
        min_gpu_vbios_version="96.00.89.00.01",
        require_gpu_secboot=True,
    )
    tee_att = build_compliance_tee_attestation(
        tee_env,
        policy=policy,
        model_sha256=receipt.model_sha256,
        root_public_key=root_pub,
        eat_jwt=nras_jwt,
        eat_verification_key=ec_pub,
        seen_nonces=replay_cache,
    )
    assert tee_att.claims_gpu_secboot is True
    assert tee_att.claims_nonce_matched is True

    sifu = SIFUUnlearner(SIFUConfig(epsilon=1.2, delta=1e-5, sensitivity_threshold=0.5))
    sifu.register_checkpoint(0, {"w": np.zeros(4, dtype=np.float32)})
    sifu.record_round(1, {"c_forget": 0.8})
    sifu_res = sifu.unlearn("c_forget", seed=5)
    unlearn_ev = UnlearningEvent.from_sifu(
        sifu_res,
        round_index=2,
        pre_model_sha256="1" * 64,
        post_model_sha256=receipt.model_sha256,
        audit_verdict="ERASED",
    )

    transcript_entries, transcript_tip = _build_transcript_chain(round_index=2)
    ckpt_sha = hashlib.sha256(b"e2e-checkpoint").hexdigest()
    card_hmac_key = b"e2e-card-hmac-key-32-bytes-long!"

    card_r1 = _make_base_card(card_id="c-r1", round_index=1, model_sha256="1" * 64)
    seal_compliance_card(card_r1, hmac_key=card_hmac_key)

    card_r2 = _make_base_card(
        card_id="c-r2",
        round_index=2,
        model_sha256=receipt.model_sha256,
        prev_card_sha256=card_r1.card_sha256,
        watermark_attestation=WatermarkAttestation(
            verified=receipt.ownership.verified,
            bit_detection_rate=receipt.ownership.bit_detection_rate,
            p_value=receipt.ownership.p_value,
            model_sha256=receipt.model_sha256,
            receipt_hmac_hex=receipt.hmac_hex,
        ),
        unlearning_events=[unlearn_ev],
        transcript_sha256=transcript_tip,
        checkpoint_sha256=ckpt_sha,
        tee_attestation=tee_att,
        max_unlearning_epsilon_budget=2.0,
        max_unlearning_delta_budget=1e-4,
    )
    seal_compliance_card(card_r2, hmac_key=card_hmac_key)

    chain_ok, errs = verify_card_chain([card_r1, card_r2], hmac_key=card_hmac_key)
    assert chain_ok and errs == []

    reg_checks = evaluate_regulatory_checks(
        card_r2,
        require_dp=True,
        require_watermark=True,
        require_unlearning=True,
        require_transcript=True,
        require_certified_unlearning=True,
        require_tee=True,
        transcript_entries=transcript_entries,
        expected_checkpoint_sha256=ckpt_sha,
        watermark_receipt=receipt,
        watermark_hmac_key=wm_key,
    )
    assert all(reg_checks.values()), reg_checks
