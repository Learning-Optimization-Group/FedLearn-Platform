"""Schema contracts, column harmonization, and zero-leakage HIPAA-18 PII screening."""
from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

_HEADER_PII: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("ssn", re.compile(r"(?:^|_)(?:ssn|social_security|ss_num)(?:$|_)")),
    ("mrn", re.compile(r"(?:^|_)(?:mrn|medical_record|patient_id|chart_no|chart_number)(?:$|_)")),
    ("dob", re.compile(r"(?:^|_)(?:dob|birth_date|birthdate|date_of_birth)(?:$|_)")),
    ("zip", re.compile(r"(?:^|_)(?:zip|zipcode|zip_code|postal_code)(?:$|_)")),
    ("email", re.compile(r"(?:^|_)(?:email|e_mail|email_address)(?:$|_)")),
    ("phone", re.compile(r"(?:^|_)(?:phone|telephone|mobile|cell_phone|fax)(?:$|_)")),
    ("ipv4", re.compile(r"(?:^|_)(?:ip|ipv4|ipv6|ip_address|mac_address)(?:$|_)")),
    ("name", re.compile(r"(?:^|_)(?:first_name|last_name|full_name|patient_name|surname)(?:$|_)")),
    ("address", re.compile(r"(?:^|_)(?:address|street_address|home_address)(?:$|_)")),
    ("license", re.compile(r"(?:^|_)(?:drivers_license|license_number|account_number)(?:$|_)")),
)

_VALUE_PII: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("ssn", re.compile(r"\b\d{3}[-\s]\d{2}[-\s]\d{4}\b")),
    ("email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("phone", re.compile(r"(?:\+?1[-.\s]?)?(?:\(\d{3}\)[-.\s]?|\d{3}[-.\s])\d{3}[-.\s]\d{4}\b")),
    (
        "ipv4",
        re.compile(
            r"\b(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}"
            r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\b"
        ),
    ),
    ("mrn", re.compile(r"\b(?:MRN|MED[-_]?REC)\s*[:#=-]?\s*[A-Za-z0-9-]{4,}\b", re.I)),
    ("dob", re.compile(
        r"\b(?:DOB|BIRTH[-_\s]?DATE)\s*[:#=-]\s*\d{2,4}[-/]\d{1,2}[-/]\d{1,4}\b", re.I
    )),
    ("zip", re.compile(r"\b(?:ZIP|POSTAL)\s*[:#=-]\s*\d{5}(?:-\d{4})?\b", re.I)),
)


@dataclass(frozen=True)
class FeatureSpec:
    """Canonical specification for a single dataset feature column."""

    name: str
    dtype: str
    unit: str | None = None
    vocab_code: str | None = None
    value_range: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        if self.value_range is not None:
            lo, hi = float(self.value_range[0]), float(self.value_range[1])
            if lo > hi:
                raise ValueError(f"value_range min > max for {self.name!r}: {(lo, hi)}")


@dataclass(frozen=True)
class SchemaContract:
    """Cross-site data schema contract with deterministic SHA-256 fingerprint."""

    contract_name: str
    features: Sequence[FeatureSpec]
    label_classes: Sequence[str | int]
    version: str = "1.0"

    def contract_hash(self) -> str:
        """Compute canonical JSON SHA-256 hash of this schema contract."""
        payload = {
            "contract_name": self.contract_name,
            "version": self.version,
            "features": [
                {
                    "name": f.name,
                    "dtype": f.dtype,
                    "unit": f.unit,
                    "vocab_code": f.vocab_code,
                    "value_range": (
                        [float(f.value_range[0]), float(f.value_range[1])]
                        if f.value_range is not None
                        else None
                    ),
                }
                for f in self.features
            ],
            "label_classes": list(self.label_classes),
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass
class HarmonizationRule:
    """Declarative column rename, affine unit scaling, and dtype casting rule."""

    rename: Mapping[str, str] = field(default_factory=dict)
    scale_shift: Mapping[str, tuple[float, float]] = field(default_factory=dict)
    cast_dtype: Mapping[str, str] = field(default_factory=dict)


def _is_missing(val: Any) -> bool:
    return val is None or (isinstance(val, (float, np.floating)) and math.isnan(float(val)))


def _cast_value(val: Any, dtype: str) -> Any:
    if _is_missing(val):
        return None
    norm = dtype.strip().lower()
    if norm in {"float", "float32", "float64", "double"}:
        return float(val)
    if norm in {"int", "int32", "int64"}:
        return int(float(val)) if isinstance(val, str) else int(val)
    if norm in {"bool", "boolean"}:
        if isinstance(val, (bool, np.bool_)):
            return bool(val)
        if isinstance(val, str):
            tok = val.strip().lower()
            if tok in {"1", "true", "t", "yes", "y"}:
                return True
            if tok in {"0", "false", "f", "no", "n"}:
                return False
            raise ValueError(f"cannot cast {val!r} to bool")
        return bool(val)
    if norm in {"str", "string", "object", "categorical"}:
        return str(val)
    raise ValueError(f"unsupported cast dtype: {dtype!r}")


def harmonize_columns(
    columns: Mapping[str, Sequence[Any]],
    rule: HarmonizationRule,
) -> dict[str, list[Any]]:
    """Apply column renames, affine unit transforms, and dtype casts locally."""
    out: dict[str, list[Any]] = {}
    for src_name, raw_vals in columns.items():
        dst_name = rule.rename.get(src_name, src_name)
        if dst_name in out:
            raise ValueError(f"column rename collision on target {dst_name!r}")
        vals = raw_vals.tolist() if isinstance(raw_vals, np.ndarray) else list(raw_vals)
        affine = rule.scale_shift.get(dst_name) or rule.scale_shift.get(src_name)
        if affine is not None:
            scale, shift = float(affine[0]), float(affine[1])
            vals = [None if _is_missing(v) else float(v) * scale + shift for v in vals]
        target_dtype = rule.cast_dtype.get(dst_name) or rule.cast_dtype.get(src_name)
        if target_dtype is not None:
            vals = [_cast_value(v, target_dtype) for v in vals]
        out[dst_name] = vals
    return out


def scan_pii_headers_and_samples(
    columns: Mapping[str, Sequence[Any]],
    max_rows: int = 2000,
    *,
    sensitive_corpus: Sequence[str] | None = None,
    leakage_threshold: float = 0.5,
) -> dict[str, list[str]]:
    """Detect HIPAA-18 PII column headers and value regexes without leaking raw values."""
    if max_rows < 0:
        raise ValueError("max_rows must be >= 0")
    scanner = None
    if sensitive_corpus:
        from fedlearn.fot.redaction import LeakageScanner

        scanner = LeakageScanner(sensitive_corpus)

    hits: dict[str, list[str]] = {}
    for col_name, values in columns.items():
        norm_col = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", col_name).lower()
        tags = {f"header:{tag}" for tag, pat in _HEADER_PII if pat.search(norm_col)}
        for val in (values[:max_rows] if max_rows > 0 else ()):
            if not isinstance(val, str) or not val:
                continue
            for tag, pat in _VALUE_PII:
                if pat.search(val):
                    tags.add(f"value:{tag}")
            if scanner is not None and scanner.overlap(val) > leakage_threshold:
                tags.add("value:corpus_leakage")
        if tags:
            hits[col_name] = sorted(tags)
    return hits
