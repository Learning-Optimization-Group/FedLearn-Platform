"""Adversarial hardening for the deterministic cross-language safetensors wire (paper C4).

Covers correctness properties of ``safetensors_codec`` + ``serializer`` that the existing
suite does not pin:

* byte-level determinism of ``save_safetensors`` / ``state_dict_to_safetensors`` (the whole
  point of the format — a C++ core must reproduce the same bytes and a golden can pin it);
* exact float32 bit-fidelity of the wire for the pathological corners of the domain
  (NaN payloads, +/-Inf, negative zero, denormals) — the codec is a faithful byte container,
  distinct from the serializer's separate non-finite poison-reject layer;
* fail-loud rejection of the remaining malformed-header branches;
* chunk-boundary arithmetic (no spurious empty trailing chunk on an exact multiple);
* empty / zero-element edge shapes.

These are all PASSING assertions of behaviour the module already gets right. Two genuinely
broken edges found during this audit (0-dim scalar shape corruption and a ``__metadata__``
tensor-name collision) are reported separately, not encoded as tests here.
"""
from collections import OrderedDict

import numpy as np
import pytest
import struct
import torch

from fedlearn.communication.safetensors_codec import load_safetensors, save_safetensors
from fedlearn.communication.serializer import (
    chunks_to_parameters,
    parameters_to_chunks,
    state_dict_to_safetensors,
)


# --------------------------------------------------------------------------------------
# 1. Byte-level determinism (paper C4: byte-identical cross-language wire)
# --------------------------------------------------------------------------------------

def _sample_named_arrays():
    return [
        ("layer.weight", np.arange(12, dtype="<f4").reshape(3, 4)),
        ("layer.bias", np.array([0.25, -0.5, 1.5], dtype="<f4")),
    ]


def test_save_safetensors_is_byte_identical_across_repeated_calls():
    """Repeated serialisation of the same tensors + metadata yields the exact same bytes."""
    tensors = _sample_named_arrays()
    meta = {"num_examples": "17"}
    first = save_safetensors(tensors, meta)
    for _ in range(50):
        assert save_safetensors(tensors, meta) == first


def test_save_safetensors_byte_identical_for_fresh_equal_inputs():
    """Two independently constructed but value-equal inputs serialise to identical bytes —
    determinism must not depend on object identity or allocation order."""
    a = save_safetensors(_sample_named_arrays(), {"num_examples": "17"})
    b = save_safetensors(_sample_named_arrays(), {"num_examples": "17"})
    assert a == b


def test_state_dict_to_safetensors_is_byte_identical_across_calls():
    """The torch-facing entry point is deterministic too (multi-key metadata included)."""
    def build():
        torch.manual_seed(0)
        return OrderedDict([
            ("a", torch.randn(5, 3, dtype=torch.float32)),
            ("b", torch.randn(3, dtype=torch.float32)),
        ])

    blob = state_dict_to_safetensors(build(), num_examples=9)
    for _ in range(20):
        assert state_dict_to_safetensors(build(), num_examples=9) == blob


def test_metadata_key_order_is_deterministic():
    """Multi-entry metadata serialises deterministically (dict insertion order, stable JSON)."""
    meta = OrderedDict([("num_examples", "3"), ("codec", "safetensors"), ("round", "7")])
    tensors = _sample_named_arrays()
    ref = save_safetensors(tensors, meta)
    for _ in range(20):
        assert save_safetensors(tensors, OrderedDict(meta)) == ref
    # And it round-trips exactly.
    _out, got = load_safetensors(ref)
    assert got == dict(meta)


# --------------------------------------------------------------------------------------
# 2. Float32 bit-fidelity of the wire (NaN / Inf / -0.0 / denormal)
#    The codec is a byte container: every bit pattern must survive save->load exactly.
#    (The serializer's _reject_non_finite is a *separate* poison-defense layer; the wire
#    format itself must not silently canonicalise NaNs or flip a sign bit.)
# --------------------------------------------------------------------------------------

# Raw float32 bit patterns spanning the nasty corners of the IEEE-754 domain.
_EDGE_BITS = np.array([
    0x80000000,  # -0.0
    0x00000000,  # +0.0
    0x7f800000,  # +Inf
    0xff800000,  # -Inf
    0x00000001,  # smallest positive denormal (~1.4e-45)
    0x807fffff,  # largest-magnitude negative denormal
    0x7fc00000,  # quiet NaN
    0x7f800001,  # signalling NaN (specific payload)
    0xffc00000,  # negative-sign NaN
    0x7f7fffff,  # largest finite float32
], dtype=np.uint32)


def test_codec_preserves_exact_float32_bits_for_edge_values():
    """Every edge bit pattern round-trips byte-for-byte — compared as raw uint32 because
    float equality is meaningless for NaN. A silent NaN-canonicalisation or sign flip would
    corrupt a model bit-identically-but-wrongly across languages."""
    arr = _EDGE_BITS.view(np.float32).astype("<f4")
    out, _meta = load_safetensors(save_safetensors([("x", arr)]))
    recovered_bits = out[0][1].view(np.uint32)
    assert np.array_equal(recovered_bits, _EDGE_BITS), (
        f"bit corruption: in={_EDGE_BITS} out={recovered_bits}"
    )


def test_negative_zero_signbit_survives_the_wire():
    """-0.0 must not be flattened to +0.0 (signbit is load-bearing for some ops)."""
    neg_zero = np.array([-0.0, 0.0], dtype="<f4")
    out, _ = load_safetensors(save_safetensors([("z", neg_zero)]))
    got = out[0][1]
    assert bool(np.signbit(got[0])) is True, "-0.0 lost its sign bit"
    assert bool(np.signbit(got[1])) is False


def test_denormal_float32_survives_the_wire():
    """The smallest positive denormal must not be flushed to zero by the codec."""
    tiny = np.array([1.401298464324817e-45], dtype="<f4")  # 0x00000001
    assert tiny.view(np.uint32)[0] == 1
    out, _ = load_safetensors(save_safetensors([("d", tiny)]))
    assert out[0][1].view(np.uint32)[0] == 1


# --------------------------------------------------------------------------------------
# 3. float32-only dtype rule (fail-loud, no silent coercion) — beyond int64 already covered
# --------------------------------------------------------------------------------------

@pytest.mark.parametrize("dtype", [torch.float64, torch.bfloat16, torch.float16])
def test_non_float32_dtypes_are_rejected_loudly(dtype):
    """A float64 / bfloat16 / float16 tensor must raise (naming the tensor), never be
    silently down/upcast to F32 on the wire. bfloat16 in particular is a *float* type that
    still must be refused — casting it to F32 would silently change its representable set."""
    sd = OrderedDict([
        ("ok", torch.ones(2, 2, dtype=torch.float32)),
        ("bad", torch.ones(2, dtype=dtype)),
    ])
    with pytest.raises(ValueError, match=r"bad"):
        state_dict_to_safetensors(sd, num_examples=1)


# --------------------------------------------------------------------------------------
# 4. Malformed / tampered header — remaining fail-loud branches
# --------------------------------------------------------------------------------------

def _raw_blob(header, data: bytes) -> bytes:
    import json
    hjson = json.dumps(header, separators=(",", ":")).encode("utf-8")
    return struct.pack("<Q", len(hjson)) + hjson + data


@pytest.mark.parametrize("blob", [
    b"\x00\x00\x00",                                   # < 8 bytes: too short for the length prefix
    struct.pack("<Q", 4096) + b"{}",                  # header_len far exceeds the blob
    struct.pack("<Q", 3) + b"abc",                    # declared header is not valid JSON
])
def test_structurally_broken_blobs_are_rejected(blob):
    with pytest.raises(ValueError):
        load_safetensors(blob)


@pytest.mark.parametrize("header,data", [
    ([1, 2, 3], b""),                                                       # header is a JSON array, not an object
    ({"__metadata__": "not-an-object"}, b""),                              # metadata is a string, not a dict
    ({"w": {"dtype": "F32", "shape": [2], "data_offsets": [0.0, 8.0]}}, b"\x00" * 8),  # non-integer offsets
    ({"w": {"dtype": "F32", "shape": [2], "data_offsets": [8, 0]}}, b"\x00" * 8),      # reversed offsets (s > e)
    ({"w": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8, 16]}}, b"\x00" * 8),  # wrong offsets arity
    ({"w": {"dtype": "F32", "shape": [2]}}, b"\x00" * 8),                   # entry missing data_offsets
], ids=["array-header", "bad-metadata", "float-offsets", "reversed-offsets",
        "three-offsets", "missing-key"])
def test_malformed_header_entries_are_rejected(header, data):
    with pytest.raises(ValueError):
        load_safetensors(_raw_blob(header, data))


# --------------------------------------------------------------------------------------
# 5. Chunk-boundary arithmetic
# --------------------------------------------------------------------------------------

def _serialized_size(sd, num_examples):
    return len(state_dict_to_safetensors(sd, num_examples))


def test_chunk_boundary_exact_and_off_by_one():
    """A payload of size N chunked at N -> one chunk; at N-1 -> two chunks; and an exact
    divisor never yields a spurious empty trailing chunk (the (N+cs-1)//cs off-by-one)."""
    sd = OrderedDict([("w", torch.arange(100, dtype=torch.float32))])
    n = _serialized_size(sd, 3)

    one = list(parameters_to_chunks(sd, 3, chunk_size=n, compress=False))
    assert len(one) == 1 and one[0]["is_final_chunk"] is True
    assert len(one[0]["chunk_data"]) == n

    two = list(parameters_to_chunks(sd, 3, chunk_size=n - 1, compress=False))
    assert len(two) == 2
    assert [c["is_final_chunk"] for c in two] == [False, True]
    assert all(len(c["chunk_data"]) > 0 for c in two)

    # Exact divisor: no empty extra chunk, correct count, reassembles bit-exactly.
    cs = n
    while n % cs != 0:
        cs -= 1
    exact = list(parameters_to_chunks(sd, 3, chunk_size=cs, compress=False))
    assert len(exact) == n // cs
    assert all(len(c["chunk_data"]) > 0 for c in exact)
    assert exact[-1]["is_final_chunk"] is True
    reassembled = b"".join(c["chunk_data"] for c in exact)
    assert reassembled == state_dict_to_safetensors(sd, 3)
    recovered, num = chunks_to_parameters(reassembled, compressed=False)
    assert num == 3
    assert torch.equal(recovered["w"], sd["w"])


# --------------------------------------------------------------------------------------
# 6. Empty / zero-element edge shapes
# --------------------------------------------------------------------------------------

def test_empty_state_dict_round_trips_with_num_examples():
    """A state_dict with no tensors still carries num_examples through the wire."""
    blob = b"".join(c["chunk_data"]
                     for c in parameters_to_chunks(OrderedDict(), 11, compress=False))
    recovered, num = chunks_to_parameters(blob, compressed=False)
    assert list(recovered.keys()) == []
    assert num == 11


def test_zero_element_tensors_preserve_shape():
    """0-element tensors (shape (0,) and (2, 0)) survive with their exact shape."""
    sd = OrderedDict([
        ("empty1d", torch.zeros(0, dtype=torch.float32)),
        ("empty2d", torch.zeros(2, 0, dtype=torch.float32)),
        ("normal", torch.ones(3, dtype=torch.float32)),
    ])
    blob = b"".join(c["chunk_data"]
                    for c in parameters_to_chunks(sd, 1, compress=False))
    recovered, _ = chunks_to_parameters(blob, compressed=False)
    assert tuple(recovered["empty1d"].shape) == (0,)
    assert tuple(recovered["empty2d"].shape) == (2, 0)
    assert torch.equal(recovered["normal"], sd["normal"])
