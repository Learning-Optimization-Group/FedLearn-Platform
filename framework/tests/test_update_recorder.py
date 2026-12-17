"""The research-only per-client update recorder.

A multi-device run could only be checked through the aggregate, so a larger per-client disagreement between
compute backends could average out unseen. With FEDLEARN_RECORD_CLIENT_UPDATES set, the coordinator writes every
DeComFL update it accepts, exactly as it will aggregate it, to a JSONL file. Recording individual updates is a
privacy regression, so it is off by default and refused outright on a run with secure aggregation or central DP.
"""
import json
import hashlib
from collections import OrderedDict
from unittest.mock import MagicMock

import pytest
import torch

from fedlearn.server.coordinator import FLCoordinator
from fedlearn.server.server import ServerConfig, build_coordinator
from fedlearn.server.strategy import Strategy
from fedlearn.server.update_recorder import ClientUpdateRecorder, update_recorder_from_env
from fedlearn.communication.safetensors_codec import load_safetensors

ENV = "FEDLEARN_RECORD_CLIENT_UPDATES"


def _coordinator(tmp_path, clients=3):
    strategy = MagicMock(spec=Strategy)
    c = FLCoordinator(strategy=strategy, min_clients_for_aggregation=clients, clients_per_round=clients)
    c.set_initial_parameters(OrderedDict([("w", torch.tensor([0.0]))]))
    path = tmp_path / "updates.jsonl"
    c.update_recorder = ClientUpdateRecorder(path)
    return c, path


def _lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def test_each_accepted_decomfl_update_is_recorded_as_one_line(tmp_path):
    c, path = _coordinator(tmp_path)
    c.submit_decomfl_update("mac", [[0.25, -0.5]], 8, trained_on_round=1)
    c.submit_decomfl_update("phone", [[0.125, 1.0]], 8, trained_on_round=1)

    assert _lines(path) == [
        {"round": 1, "client_id": "mac", "num_examples": 8, "gradient_scalars": [[0.25, -0.5]]},
        {"round": 1, "client_id": "phone", "num_examples": 8, "gradient_scalars": [[0.125, 1.0]]},
    ]


def test_updates_the_coordinator_does_not_accept_are_not_recorded(tmp_path):
    c, path = _coordinator(tmp_path)
    c.submit_decomfl_update("mac", [[0.25]], 8, trained_on_round=1)
    c.submit_decomfl_update("mac", [[0.75]], 8, trained_on_round=1)             # duplicate
    c.submit_decomfl_update("stale", [[0.5]], 8, trained_on_round=0)            # stale round
    c.submit_decomfl_update("bad", [[float("nan")]], 8, trained_on_round=1)     # non-finite

    assert [(r["client_id"], r["gradient_scalars"]) for r in _lines(path)] == [("mac", [[0.25]])]


def test_the_record_holds_the_value_aggregated_after_the_clamp(tmp_path):
    c, path = _coordinator(tmp_path)
    c.submit_decomfl_update("big", [[5e6]], 8, trained_on_round=1)

    assert _lines(path)[0]["gradient_scalars"] == [[c.grad_clip_threshold]]


def test_first_order_records_preserve_each_accepted_model_for_replay(tmp_path):
    c, path = _coordinator(tmp_path)
    assert c.submit_client_update('phone', OrderedDict(w=torch.tensor([0.125])), 8, trained_on_round=1)
    record = _lines(path)[0]
    assert (record['round'], record['client_id'], record['num_examples']) == (1, 'phone', 8)
    payload = (path.parent / record['model_state']['path']).read_bytes()
    assert record['model_state']['bytes'] == len(payload)
    assert record['model_state']['sha256'] == hashlib.sha256(payload).hexdigest()
    tensors, _ = load_safetensors(payload)
    assert tensors[0][0] == 'w'
    assert tensors[0][1].tolist() == [0.125]


def test_first_order_refusals_never_create_extra_replay_records(tmp_path):
    c, path = _coordinator(tmp_path)
    assert c.submit_client_update('phone', OrderedDict(w=torch.tensor([0.125])), 8, trained_on_round=1)
    assert not c.submit_client_update('phone', OrderedDict(w=torch.tensor([0.5])), 8, trained_on_round=1)
    assert not c.submit_client_update('stale', OrderedDict(w=torch.tensor([0.5])), 8, trained_on_round=0)
    with pytest.raises(ValueError, match='non-finite'):
        c.submit_client_update('invalid', OrderedDict(w=torch.tensor([float('nan')])), 8, trained_on_round=1)
    assert [r['client_id'] for r in _lines(path)] == ['phone']


def test_first_order_replay_record_contains_the_clipped_update_used_in_aggregation(tmp_path):
    c, path = _coordinator(tmp_path)
    c.client_update_l2_clip = 0.25
    assert c.submit_client_update('phone', OrderedDict(w=torch.tensor([2.0])), 8, trained_on_round=1)
    payload = (path.parent / _lines(path)[0]['model_state']['path']).read_bytes()
    tensors, _ = load_safetensors(payload)
    assert tensors[0][1].tolist() == [0.25]


def test_without_the_env_var_nothing_is_recorded(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    assert update_recorder_from_env(secure_aggregation=False, dp_enabled=False) is None


def test_the_env_var_turns_recording_on(monkeypatch, tmp_path):
    monkeypatch.setenv(ENV, str(tmp_path / "u.jsonl"))
    recorder = update_recorder_from_env(secure_aggregation=False, dp_enabled=False)
    assert isinstance(recorder, ClientUpdateRecorder)


@pytest.mark.parametrize("secure_aggregation, dp_enabled", [(True, False), (False, True), (True, True)])
def test_recording_is_refused_on_a_private_run(monkeypatch, tmp_path, secure_aggregation, dp_enabled):
    monkeypatch.setenv(ENV, str(tmp_path / "u.jsonl"))
    with pytest.raises(ValueError, match="individual client updates"):
        update_recorder_from_env(secure_aggregation=secure_aggregation, dp_enabled=dp_enabled)
    assert not (tmp_path / "u.jsonl").exists()


def test_the_run_coordinator_records_when_asked_and_refuses_before_serving(monkeypatch, tmp_path):
    monkeypatch.setenv(ENV, str(tmp_path / "u.jsonl"))
    strategy = MagicMock(spec=Strategy)
    strategy.min_fit_clients = 1
    strategy.clients_per_round = 1
    strategy.dp_enabled = False
    assert isinstance(build_coordinator(strategy, ServerConfig()).update_recorder, ClientUpdateRecorder)

    with pytest.raises(ValueError):
        build_coordinator(strategy, ServerConfig(secure_aggregation=True))


def test_by_default_the_run_coordinator_records_nothing(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    strategy = MagicMock(spec=Strategy)
    strategy.min_fit_clients = 1
    strategy.clients_per_round = 1
    assert build_coordinator(strategy, ServerConfig()).update_recorder is None


def test_commitment_only_recorder_blocks_raw_updates_and_checkpoints(tmp_path):
    import torch
    from fedlearn.server.update_recorder import ClientUpdateRecorder

    rec = ClientUpdateRecorder(tmp_path / "rec.jsonl", commitment_only=True)
    params = {"w": torch.ones(4)}
    with pytest.raises(ValueError, match="commitment"):
        rec.record_decomfl(1, "c1", [[0.1]], 10)
    with pytest.raises(ValueError, match="commitment"):
        rec.record_model(1, "c1", params, 10)
    with pytest.raises(ValueError, match="commitment"):
        rec.record_round_delta(1, params)
    with pytest.raises(ValueError, match="commitment"):
        rec.record_checkpoint(0, params)


def test_record_model_persists_explicit_sensitivity_and_preserves_none(tmp_path):
    import json
    import torch
    from fedlearn.server.update_recorder import ClientUpdateRecorder

    rec_path = tmp_path / "rec.jsonl"
    rec = ClientUpdateRecorder(rec_path)
    d1 = rec.record_model(1, "c1", {"w": torch.ones(4)}, 10, sensitivity=1.25)
    d2 = rec.record_model(1, "c2", {"w": torch.ones(4) * 2.0}, 10)
    rec.record_decomfl(1, "c3", [[0.5]], 10)

    assert d1.sensitivity == pytest.approx(1.25)
    assert d2.sensitivity is None

    lines = [
        json.loads(line)
        for line in rec_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    decomfl_record = [entry for entry in lines if "gradient_scalars" in entry][0]
    assert set(decomfl_record.keys()) == {
        "round",
        "client_id",
        "num_examples",
        "gradient_scalars",
    }

    reloaded = ClientUpdateRecorder(rec_path)
    reloaded.rebuild_index_from_disk()
    reloaded_digests = {d.client_id: d for d in reloaded.get_round_digests(1)}
    assert reloaded_digests["c1"].sensitivity == pytest.approx(1.25)
    assert reloaded_digests["c2"].sensitivity is None


def test_duplicate_round_numbers_rejected_and_round0_checkpoint_allowed_once(tmp_path):
    import torch
    from fedlearn.server.update_recorder import ClientUpdateRecorder

    rec_path = tmp_path / "rec.jsonl"
    rec = ClientUpdateRecorder(rec_path)
    params = {"w": torch.ones(2)}

    rec.record_checkpoint(0, params)
    with pytest.raises(ValueError, match="(?i)duplicate"):
        rec.record_checkpoint(0, params)

    rec.record_checkpoint(1, params)
    with pytest.raises(ValueError, match="(?i)duplicate"):
        rec.record_checkpoint(1, params)

    rec.record_round_delta(1, params)
    with pytest.raises(ValueError, match="(?i)duplicate"):
        rec.record_round_delta(1, params)

    raw = rec.index_path.read_text(encoding="utf-8").splitlines()
    import json

    delta_row = next(
        row for row in raw if json.loads(row).get("kind") == "round_delta"
    )
    rec.index_path.write_text("\n".join(raw + [delta_row]) + "\n", encoding="utf-8")
    reloaded = ClientUpdateRecorder(rec_path)
    with pytest.raises(ValueError, match="(?i)duplicate"):
        reloaded.rebuild_index_from_disk()


def test_round_transcript_chain_gdpr_redaction_and_tamper_detection(tmp_path, monkeypatch):
    import dataclasses
    import json
    import torch
    from fedlearn.server.update_recorder import (
        GENESIS_TRANSCRIPT_SHA256,
        TRANSCRIPT_ENV_VAR,
        ClientUpdateRecorder,
        RoundTranscriptEntry,
        hash_state_dict,
        transcript_recorder_from_env,
    )

    h1 = hash_state_dict({"b": torch.tensor([1.0, 2.0]), "a": torch.tensor([3.0])})
    h2 = hash_state_dict({"a": torch.tensor([3.0]), "b": torch.tensor([1.0, 2.0])})
    assert h1 == h2

    rec_path = tmp_path / "transcript.jsonl"
    rec = ClientUpdateRecorder(rec_path, commitment_only=True)
    assert rec.latest_transcript_sha256() == GENESIS_TRANSCRIPT_SHA256

    e1 = rec.record_round_transcript(
        round_number=1,
        global_before_sha256=h1,
        global_after_sha256=hash_state_dict({"a": torch.tensor([4.0])}),
        delta_sha256=None,
        participant_count=3,
        commitment_only=True,
        privacy_protected=True,
    )
    assert isinstance(e1, RoundTranscriptEntry)
    assert e1.prev_transcript_sha256 == GENESIS_TRANSCRIPT_SHA256
    assert e1.participant_count is None
    assert "client_ids" not in {f.name for f in dataclasses.fields(RoundTranscriptEntry)}

    e2 = rec.record_round_transcript(
        round_number=2,
        global_before_sha256=e1.global_after_sha256,
        global_after_sha256=hash_state_dict({"a": torch.tensor([5.0])}),
        delta_sha256=hash_state_dict({"a": torch.tensor([1.0])}),
        participant_count=2,
        commitment_only=False,
        privacy_protected=False,
    )
    assert e2.prev_transcript_sha256 == e1.transcript_sha256
    assert e2.participant_count == 2
    assert rec.latest_transcript_sha256() == e2.transcript_sha256
    assert rec.get_round_transcript(1) == e1
    assert [entry.round_number for entry in rec.list_transcripts()] == [1, 2]
    assert rec.verify_transcript_chain() is True

    with pytest.raises(ValueError, match="(?i)duplicate"):
        rec.record_round_transcript(
            round_number=2,
            global_before_sha256=e1.global_after_sha256,
            global_after_sha256=e2.global_after_sha256,
        )

    reloaded = ClientUpdateRecorder(rec_path, commitment_only=True)
    reloaded.rebuild_index_from_disk()
    assert reloaded.verify_transcript_chain() is True
    assert reloaded.get_round_transcript(2) == e2

    monkeypatch.delenv(TRANSCRIPT_ENV_VAR, raising=False)
    assert transcript_recorder_from_env() is None
    env_path = tmp_path / "env_transcript.jsonl"
    monkeypatch.setenv(TRANSCRIPT_ENV_VAR, str(env_path))
    env_rec = transcript_recorder_from_env()
    assert env_rec is not None
    assert env_rec.commitment_only is True

    lines = [
        json.loads(line)
        for line in rec.index_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    lines[-1]["transcript_sha256"] = "f" * 64
    rec.index_path.write_text(
        "\n".join(json.dumps(line) for line in lines) + "\n", encoding="utf-8"
    )
    tampered = ClientUpdateRecorder(rec_path, commitment_only=True)
    with pytest.raises(ValueError, match="(?i)transcript"):
        tampered.rebuild_index_from_disk()

