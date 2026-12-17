import hashlib
import json
import logging
import os
import struct
from collections import OrderedDict
from typing import Dict, Generator, Optional, Tuple

import numpy as np
import torch

from fedlearn.communication.generated import fedlearn_pb2
from fedlearn.communication.safetensors_codec import load_safetensors, save_safetensors

log = logging.getLogger(__name__)

try:
    import lz4.frame  # noqa: F401
    LZ4_AVAILABLE = True
except ImportError:
    log.debug("lz4 not installed; wire compression unavailable unless installed.")
    LZ4_AVAILABLE = False

# Opt-in wire compression via FEDLEARN_WIRE_COMPRESS=lz4 or legacy FEDLEARN_USE_COMPRESSION=1.
USE_COMPRESSION = LZ4_AVAILABLE and (
    os.environ.get("FEDLEARN_USE_COMPRESSION", "0") == "1"
    or os.environ.get("FEDLEARN_WIRE_COMPRESS", "").strip().lower() == "lz4"
)

# Default chunk size (4 MB, appropriate for mobile and ALB limits).
# Override with FEDLEARN_CHUNK_SIZE_MB.
_DEFAULT_CHUNK_SIZE_MB = int(os.environ.get("FEDLEARN_CHUNK_SIZE_MB", "4"))
CHUNK_SIZE = _DEFAULT_CHUNK_SIZE_MB * 1024 * 1024

ModelParameters = fedlearn_pb2.ModelParameters
Tensor = fedlearn_pb2.Tensor


def _resolve_wire_compress(compress: Optional[bool]) -> bool:
    """Resolve whether LZ4 wire compression should be used, failing cleanly if unavailable."""
    if compress is not None:
        use_lz4 = bool(compress)
        if use_lz4 and not LZ4_AVAILABLE:
            raise RuntimeError(
                "lz4 wire compression requested, but the optional 'lz4' package is not installed. "
                "Install with: pip install lz4"
            )
        return use_lz4

    raw_mode = os.environ.get("FEDLEARN_WIRE_COMPRESS")
    if raw_mode is not None and raw_mode.strip() != "":
        mode = raw_mode.strip().lower()
        if mode == "lz4":
            if not LZ4_AVAILABLE:
                raise RuntimeError(
                    "FEDLEARN_WIRE_COMPRESS=lz4 requested, but the optional 'lz4' package is not "
                    "installed. Install with: pip install lz4"
                )
            return True
        if mode in ("none", "off", "0", "false"):
            return False
        raise ValueError(f"Unsupported FEDLEARN_WIRE_COMPRESS={raw_mode!r}; expected 'lz4' or 'none'")

    if os.environ.get("FEDLEARN_USE_COMPRESSION", "0") == "1":
        return LZ4_AVAILABLE
    return USE_COMPRESSION


def _resolve_wire_dtype(wire_dtype: Optional[str] = None) -> str:
    """Resolve the wire floating-point dtype ('float32' default or opt-in 'float16')."""
    raw = wire_dtype if wire_dtype is not None else os.environ.get("FEDLEARN_WIRE_DTYPE", "float32")
    mode = str(raw).strip().lower()
    if mode in ("", "float32", "fp32", "f32"):
        return "float32"
    if mode in ("float16", "fp16", "f16"):
        return "float16"
    raise ValueError(f"Unsupported FEDLEARN_WIRE_DTYPE={raw!r}; expected 'float32' or 'fp16'")


def parameters_to_proto(parameters: OrderedDict[str, torch.Tensor], num_examples: int) -> ModelParameters:
    """Serialize a PyTorch state_dict to a proto message."""
    tensors = {}
    for name, tensor in parameters.items():
        np_array = tensor.cpu().detach().numpy()
        tensors[name] = Tensor(
            data=np_array.tobytes(),
            dims=list(np_array.shape),
            dtype=str(np_array.dtype),
        )
    return ModelParameters(tensors=tensors, num_examples_trained=num_examples)


# Whitelist of safe numpy dtypes to prevent arbitrary dtype injection.
_SAFE_DTYPES = {
    'float16', 'float32', 'float64',
    'int8', 'int16', 'int32', 'int64',
    'uint8',
    'bool',
}


def _reject_non_finite(name: str, np_array: np.ndarray) -> None:
    """Reject a deserialized tensor carrying NaN/Inf. A single malicious or buggy client could
    otherwise push non-finite weights that propagate into the averaged global model and destroy it
    for every honest client in a round (SE-3 poisoning defense)."""
    if not np.isfinite(np_array).all():
        raise ValueError(
            f"Tensor '{name}' contains non-finite values (NaN/Inf); rejecting poisoned update."
        )


def proto_to_parameters(proto: ModelParameters) -> Tuple[OrderedDict[str, torch.Tensor], int]:
    """Deserialize a proto message to a PyTorch state_dict."""
    parameters: OrderedDict[str, torch.Tensor] = OrderedDict()
    for name, tensor_proto in proto.tensors.items():
        dtype_str = tensor_proto.dtype
        if dtype_str not in _SAFE_DTYPES:
            raise ValueError(f"Unsafe dtype '{dtype_str}' for tensor '{name}'. Allowed: {_SAFE_DTYPES}")

        np_array = np.frombuffer(tensor_proto.data, dtype=np.dtype(dtype_str))

        expected_size = 1
        for d in tensor_proto.dims:
            if d <= 0:
                raise ValueError(f"Invalid dimension {d} for tensor '{name}'")
            expected_size *= d
        if expected_size != len(np_array):
            raise ValueError(
                f"Shape mismatch for tensor '{name}': dims product {expected_size} != data length {len(np_array)}")

        np_array = np_array.reshape(tensor_proto.dims).copy()
        _reject_non_finite(name, np_array)
        parameters[name] = torch.tensor(np_array)
    return parameters, proto.num_examples_trained


def _save_fp16_safetensors(
        tensors: list[Tuple[str, np.ndarray]],
        metadata: Dict[str, str],
) -> bytes:
    """Serialize float32 tensors as deterministic float16 safetensors (wire compression)."""
    header: Dict[str, object] = {}
    data = bytearray()
    for name, arr in tensors:
        if not np.isfinite(arr).all():
            raise ValueError(f"Tensor '{name}' contains non-finite values; refusing fp16 wire encode.")
        arr_f16 = np.ascontiguousarray(arr, dtype="<f2")
        if not np.isfinite(arr_f16).all():
            raise ValueError(
                f"Tensor '{name}' overflows float16 range during FEDLEARN_WIRE_DTYPE=fp16 wire encoding."
            )
        start = len(data)
        data += arr_f16.tobytes()
        header[name] = {"dtype": "F16", "shape": list(arr_f16.shape), "data_offsets": [start, len(data)]}
    header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    hjson = json.dumps(header, separators=(",", ":")).encode("utf-8")
    return struct.pack("<Q", len(hjson)) + hjson + bytes(data)


def _load_safetensors_wire(blob: bytes) -> Tuple[list[Tuple[str, np.ndarray]], Dict[str, str]]:
    """Decode safetensors wire payloads supporting standard F32 and opt-in F16 wire dtype."""
    if len(blob) < 8:
        raise ValueError("safetensors blob too short")
    (hlen,) = struct.unpack("<Q", blob[:8])
    if 8 + hlen > len(blob):
        raise ValueError("safetensors header length exceeds blob (corrupt or legacy pickle blob)")
    header = json.loads(blob[8:8 + hlen].decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError("safetensors header is not a JSON object")

    has_fp16 = any(
        isinstance(info, dict) and info.get("dtype") == "F16"
        for name, info in header.items()
        if name != "__metadata__"
    )
    if not has_fp16:
        return load_safetensors(blob)

    meta = header.pop("__metadata__", {})
    if not isinstance(meta, dict):
        raise ValueError("safetensors __metadata__ is not an object")
    base = 8 + hlen
    data_len = len(blob) - base
    out: list[Tuple[str, np.ndarray]] = []
    total_span = 0
    for name, info in header.items():
        if not isinstance(info, dict) or not {"dtype", "shape", "data_offsets"} <= info.keys():
            raise ValueError(f"safetensors: malformed entry for tensor {name!r}")
        dtype_code = info["dtype"]
        if dtype_code not in ("F16", "F32"):
            raise ValueError(f"safetensors: unsupported dtype {dtype_code!r} for {name!r}")
        shape = info["shape"]
        if not isinstance(shape, list) or not all(isinstance(d, int) and d >= 0 for d in shape):
            raise ValueError(f"safetensors: invalid shape {shape!r} for {name!r}")
        offsets = info["data_offsets"]
        if (not isinstance(offsets, list) or len(offsets) != 2
                or not all(isinstance(o, int) for o in offsets)):
            raise ValueError(f"safetensors: invalid data_offsets {offsets!r} for {name!r}")
        s, e = offsets
        if not (0 <= s <= e <= data_len):
            raise ValueError(
                f"safetensors: data_offsets [{s},{e}] out of range (data length {data_len}) for {name!r}"
            )
        elem_bytes = 2 if dtype_code == "F16" else 4
        np_dtype = "<f2" if dtype_code == "F16" else "<f4"
        expected = elem_bytes * int(np.prod(shape, dtype=np.int64))
        if (e - s) != expected:
            raise ValueError(
                f"safetensors: byte count {e - s} != shape {shape} size {expected} for {name!r}"
            )
        total_span += (e - s)
        if total_span > data_len:
            raise ValueError(
                f"safetensors: total tensor bytes {total_span} exceed data section {data_len} "
                "(overlapping/duplicated data_offsets — decode-amplification guard)"
            )
        arr = np.frombuffer(blob[base + s:base + e], dtype=np_dtype).reshape(shape)
        out.append((name, arr.astype(np.float32, copy=True)))
    return out, meta


def state_dict_to_safetensors(
        params: OrderedDict[str, torch.Tensor],
        num_examples: int = 0,
        wire_dtype: Optional[str] = None,
) -> bytes:
    """Serialize a full state_dict to a single deterministic safetensors blob — the inverse of
    chunks_to_parameters. Enforces float32 model state on entry; optionally encodes as float16
    when FEDLEARN_WIRE_DTYPE=fp16."""
    for name, tensor in params.items():
        if tensor.dtype != torch.float32:
            raise ValueError(
                f"Tensor '{name}' has dtype {tensor.dtype}; only float32 is supported "
                "on the safetensors wire format. Cast to float32 before training."
            )
        if tensor.dim() == 0:
            raise ValueError(
                f"Tensor '{name}' is 0-dim (scalar); the safetensors wire carries rank>=1 model "
                "parameters — reshape or exclude a scalar rather than send it."
            )
        if name == "__metadata__":
            raise ValueError(
                "Parameter name '__metadata__' is reserved (it names the safetensors metadata "
                "block); rename the parameter."
            )
    named_arrays = [(name, tensor.detach().cpu().numpy()) for name, tensor in params.items()]
    dtype_mode = _resolve_wire_dtype(wire_dtype)
    if dtype_mode == "float16":
        return _save_fp16_safetensors(
            named_arrays,
            metadata={"num_examples": str(num_examples), "wire_dtype": "fp16"},
        )
    return save_safetensors(named_arrays, metadata={"num_examples": str(num_examples)})


def parameters_to_chunks(
        params: OrderedDict[str, torch.Tensor],
        num_examples: int,
        chunk_size: int = CHUNK_SIZE,
        compress: Optional[bool] = None,
        wire_dtype: Optional[str] = None,
) -> Generator[Dict, None, None]:
    """Memory-efficient serialization using the safetensors wire format."""
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    use_lz4 = _resolve_wire_compress(compress)

    try:
        log.debug("Serializing %d tensors with safetensors", len(params))
        serialized = state_dict_to_safetensors(params, num_examples, wire_dtype=wire_dtype)

        original_size = len(serialized)
        log.debug("Serialized size: %.2f MB", original_size / (1024 ** 2))

        if use_lz4:
            import lz4.frame
            log.debug("Compressing with lz4")
            compressed_blob = lz4.frame.compress(serialized, compression_level=lz4.frame.COMPRESSIONLEVEL_MIN)
            data_to_send = compressed_blob
            ratio = original_size / len(compressed_blob) if compressed_blob else 1.0
            log.debug("Compressed size: %.2f MB (ratio %.2fx)", len(compressed_blob) / (1024 ** 2), ratio)
            codec = "lz4+safetensors"
        else:
            data_to_send = serialized
            codec = "safetensors"

        del serialized

        total_size = len(data_to_send)
        payload_sha256 = hashlib.sha256(data_to_send).hexdigest()
        num_chunks = max(1, (total_size + chunk_size - 1) // chunk_size)
        log.debug("Emitting %d chunks of ~%d bytes (%s)", num_chunks, chunk_size, codec)

        for i in range(num_chunks):
            start = i * chunk_size
            end = min(start + chunk_size, total_size)

            yield {
                'chunk_index': i,
                'total_chunks': num_chunks,
                'chunk_data': data_to_send[start:end],
                'is_final_chunk': (i == num_chunks - 1),
                'num_examples': num_examples,
                'codec': codec,
                'compressed': use_lz4,
                'total_bytes': total_size,
                'sha256': payload_sha256,
            }

    except Exception:
        log.exception("parameters_to_chunks failed")
        raise


def _looks_like_safetensors(data: bytes) -> bool:
    """FR-27: positively identify a safetensors blob to avoid false-rejecting it as legacy pickle/zip."""
    if len(data) < 9:
        return False
    header_len = int.from_bytes(data[:8], "little")
    return 0 < header_len <= len(data) - 8 and data[8:9] == b"{"


def chunks_to_parameters(
        chunks_data: bytes,
        compressed: Optional[bool] = None,
) -> Tuple[OrderedDict[str, torch.Tensor], int]:
    """Reconstruct a state_dict from a safetensors blob (optionally lz4-compressed)."""
    use_lz4 = _resolve_wire_compress(compressed) if compressed is not None else _resolve_wire_compress(None)

    try:
        if use_lz4:
            if not LZ4_AVAILABLE:
                raise RuntimeError(
                    "Received lz4-compressed payload, but the optional 'lz4' package is not "
                    "installed. Install with: pip install lz4"
                )
            import lz4.frame
            log.debug("Decompressing lz4 blob")
            data = lz4.frame.decompress(chunks_data)
        else:
            data = chunks_data

        if not _looks_like_safetensors(data) and len(data) >= 2 and (data[:2] == b"PK" or data[0] == 0x80):
            raise ValueError(
                "Received a legacy pickle/zip blob (torch.save format). "
                "Only safetensors wire format is accepted. Re-upload with an updated client."
            )

        named_arrays, meta = _load_safetensors_wire(data)

        params: OrderedDict[str, torch.Tensor] = OrderedDict()
        for name, arr in named_arrays:
            _reject_non_finite(name, arr)
            params[name] = torch.tensor(arr)

        num_examples = int(meta["num_examples"])
        return params, num_examples

    except Exception:
        log.exception("chunks_to_parameters failed")
        raise
