"""Manifest-driven dataset loading for Fc/Fc⁺ analysis.

An Fc attribution is only meaningful for a *set* of acquisitions that share a
formulation, so the file interface is a manifest rather than one path. The
manifest names each acquisition and carries the Fc metadata that an instrument
export cannot express: how much ferrocene was added, whether the file is a
blank, and which trace the operator considers primary.

Relative paths are resolved against the manifest's directory, so a manifest and
its acquisitions can be moved together.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any

import yaml
from yaml.constructor import ConstructorError

from ..io import DataReadError, ExperimentMetadata, InputReport, read_electrochem_file
from .config import FcConfig, _checked
from .models import FcDataset, FcMetadata, ReferenceCalibration, FcTrace

MANIFEST_KEYS = frozenset({
    "formulation_id", "sample_id", "primary_trace_id", "reference_calibration", "metadata", "defaults", "traces",
})
# A trace entry carries its file plumbing plus any Fc metadata field directly, so
# a manifest reads as a table rather than a table of nested blocks.
TRACE_KEYS = frozenset({"path", "id", "reference_drift_bound_v"}) | frozenset(
    item.name for item in fields(FcMetadata)
)


class FcManifestError(ValueError):
    """The manifest is malformed or names an unreadable acquisition."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


@dataclass(frozen=True, slots=True)
class ManifestTrace:
    """One manifest entry before its file is read."""

    trace_id: str
    path: Path
    fc: FcMetadata
    reference_drift_bound_v: float | None = None


@dataclass(frozen=True, slots=True)
class FcManifest:
    """A parsed, unread manifest."""

    path: Path
    formulation_id: str
    traces: tuple[ManifestTrace, ...]
    sample_id: str | None = None
    primary_trace_id: str | None = None
    reference_calibration: ReferenceCalibration | None = None
    defaults: FcMetadata = field(default_factory=FcMetadata)
    metadata: ExperimentMetadata = field(default_factory=ExperimentMetadata)


class _UniqueKeyLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        mapping = {}
        for key_node, value_node in node.value:
            key = self.construct_object(key_node, deep=deep)
            if not isinstance(key, str) or key in mapping:
                raise ConstructorError(None, None, f"non-string or duplicate manifest key: {key!r}", key_node.start_mark)
            mapping[key] = self.construct_object(value_node, deep=deep)
        return mapping


def _mapping(value: Any, where: str) -> dict:
    if not isinstance(value, dict):
        raise FcManifestError("FC_MANIFEST_INVALID", f"{where} must be a mapping")
    return value


def _unknown(value: dict, allowed: frozenset[str], where: str) -> None:
    extra = set(value) - allowed
    if extra:
        raise FcManifestError(
            "FC_MANIFEST_INVALID", f"unknown key(s) in {where}: {', '.join(sorted(map(str, extra)))}"
        )


def _merge_metadata(base: FcMetadata, overlay: dict, where: str) -> FcMetadata:
    """Combine manifest defaults with per-trace values, per-trace winning."""
    combined = {item.name: getattr(base, item.name) for item in fields(FcMetadata)}
    combined.update(overlay)
    return _checked(combined, FcMetadata, where)


def trace_metadata_fields(entry: dict) -> dict:
    """Select the Fc metadata keys from one trace entry."""
    known = {item.name for item in fields(FcMetadata)}
    return {key: value for key, value in entry.items() if key in known}


def load_manifest(path: str | Path) -> FcManifest:
    """Parse a YAML manifest without reading any acquisition file."""
    location = Path(path)
    try:
        with location.open(encoding="utf-8-sig") as stream:
            contents = yaml.load(stream, Loader=_UniqueKeyLoader)
    except OSError as error:
        raise FcManifestError("FC_MANIFEST_UNREADABLE", f"cannot read {location}: {error}") from error
    except yaml.YAMLError as error:
        raise FcManifestError("FC_MANIFEST_INVALID", f"{location} is not valid YAML: {error}") from error

    document = _mapping({} if contents is None else contents, str(location))
    _unknown(document, MANIFEST_KEYS, str(location))

    formulation = document.get("formulation_id")
    if not isinstance(formulation, str) or not formulation.strip():
        raise FcManifestError("FC_MANIFEST_INVALID", "formulation_id is required and must be a nonempty string")

    defaults = FcMetadata()
    if "defaults" in document:
        defaults = _checked(_mapping(document["defaults"], "defaults"), FcMetadata, "defaults")

    declared = ExperimentMetadata()
    if document.get("metadata") is not None:
        declared = _checked(_mapping(document["metadata"], "metadata"), ExperimentMetadata, "metadata")

    calibration = None
    if document.get("reference_calibration") is not None:
        calibration = _checked(
            _mapping(document["reference_calibration"], "reference_calibration"),
            ReferenceCalibration, "reference_calibration",
        )

    entries = document.get("traces")
    if not isinstance(entries, list) or not entries:
        raise FcManifestError("FC_MANIFEST_INVALID", "traces must be a nonempty list")

    directory = location.resolve().parent
    traces: list[ManifestTrace] = []
    seen: set[str] = set()
    for position, entry in enumerate(entries, start=1):
        where = f"traces[{position}]"
        item = _mapping(entry, where)
        _unknown(item, TRACE_KEYS, where)
        relative = item.get("path")
        if not isinstance(relative, str) or not relative.strip():
            raise FcManifestError("FC_MANIFEST_INVALID", f"{where}.path is required")
        source = (directory / relative).resolve()
        identifier = item.get("id") or source.stem
        if not isinstance(identifier, str) or not identifier.strip():
            raise FcManifestError("FC_MANIFEST_INVALID", f"{where}.id must be a nonempty string")
        identifier = identifier.strip()
        if identifier in seen:
            raise FcManifestError("FC_MANIFEST_DUPLICATE_TRACE", f"duplicate trace id {identifier!r}")
        seen.add(identifier)
        metadata = _merge_metadata(defaults, trace_metadata_fields(item), where)
        drift = item.get("reference_drift_bound_v")
        if drift is not None and (isinstance(drift, bool) or not isinstance(drift, (int, float)) or drift < 0):
            raise FcManifestError("FC_MANIFEST_INVALID", f"{where}.reference_drift_bound_v must be nonnegative")
        traces.append(ManifestTrace(identifier, source, metadata, None if drift is None else float(drift)))

    primary = document.get("primary_trace_id")
    if primary is not None and primary not in seen:
        raise FcManifestError(
            "FC_MANIFEST_INVALID", f"primary_trace_id {primary!r} does not match any trace id"
        )
    sample = document.get("sample_id")
    if sample is not None and (not isinstance(sample, str) or not sample.strip()):
        raise FcManifestError("FC_MANIFEST_INVALID", "sample_id must be a nonempty string when present")

    return FcManifest(
        path=location.resolve(),
        formulation_id=formulation.strip(),
        traces=tuple(traces),
        sample_id=None if sample is None else sample.strip(),
        primary_trace_id=primary,
        reference_calibration=calibration,
        defaults=defaults,
        metadata=declared,
    )


def load_dataset(manifest: FcManifest, config: FcConfig) -> tuple[FcDataset, tuple[InputReport, ...]]:
    """Read every acquisition named by the manifest into one dataset.

    A missing file is a data error, never a silently skipped trace: dropping an
    acquisition would change the evidence level and therefore the verdict.
    """
    traces = []
    reports = []
    for entry in manifest.traces:
        if not entry.path.is_file():
            raise FcManifestError("FC_MANIFEST_MISSING_FILE", f"acquisition not found: {entry.path}")
        try:
            result = read_electrochem_file(entry.path, config.input)
        except DataReadError as error:
            raise FcManifestError(error.code, f"{entry.path}: {error}") from error
        except OSError as error:
            raise FcManifestError("FC_MANIFEST_UNREADABLE", f"cannot read {entry.path}: {error}") from error
        # The manifest may declare acquisition metadata the export omits, such
        # as the electrode area. A conflict is an error, never a silent override.
        metadata = result.data.metadata.with_defaults(manifest.metadata)
        data = replace(result.data, metadata=metadata)
        traces.append(FcTrace(entry.trace_id, data, entry.fc, entry.reference_drift_bound_v))
        reports.append(result.report)
    dataset = FcDataset(
        manifest.formulation_id, tuple(traces), sample_id=manifest.sample_id,
        reference_calibration=manifest.reference_calibration,
        primary_trace_id=manifest.primary_trace_id,
    )
    return dataset, tuple(reports)


def shared_metadata(dataset: FcDataset, config: FcConfig) -> ExperimentMetadata:
    """Return the metadata every acquisition agrees on, filling from config.

    A formulation is analysed under one reference and one acquisition setup; the
    manifest is rejected when its traces disagree, because no single result could
    describe both.
    """
    resolved = [item.metadata.with_defaults(config.metadata) for item in dataset.traces]
    first = resolved[0]
    for other in resolved[1:]:
        if other.reference_electrode != first.reference_electrode:
            raise FcManifestError(
                "FC_MANIFEST_REFERENCE_MISMATCH",
                "traces disagree on reference_electrode; convert them to one scale before analysis",
            )
    return first
