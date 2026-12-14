"""Load a manifest's acquisitions into formulation bundles.

Association is strictly by the declared `formulation_id`. A file that cannot be
read becomes a recorded error for its formulation rather than a silently
dropped row, because dropping it would change which calibration applies.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import Path

from ..io import DataReadError, ExperimentMetadata, read_electrochem_file
from ..io.config import InputConfig
from ..io.models import MetadataConflictError
from .manifest import load_manifest
from .models import FormulationBundle, LoadedAcquisition, Manifest, ManifestEntry, ManifestError


@dataclass(frozen=True, slots=True)
class BundleLoadError:
    """One acquisition that could not be read, kept with the formulation it belongs to."""

    entry: ManifestEntry
    code: str
    message: str


@dataclass(frozen=True, slots=True, eq=False)
class BundleLoadResult:
    manifest: Manifest
    bundles: tuple[FormulationBundle, ...]
    errors: tuple[BundleLoadError, ...]

    @property
    def formulation_ids(self) -> tuple[str, ...]:
        return tuple(bundle.formulation_id for bundle in self.bundles)


def load_bundles(
    manifest: Manifest | str | Path,
    input_config: InputConfig = InputConfig(),
) -> BundleLoadResult:
    """Read every acquisition named by the manifest, grouped by formulation."""
    parsed = load_manifest(manifest) if not isinstance(manifest, Manifest) else manifest
    grouped: dict[str, list[LoadedAcquisition]] = defaultdict(list)
    errors: list[BundleLoadError] = []
    for entry in parsed.entries:
        try:
            loaded = _read(entry, input_config)
        except BundleReadError as error:
            errors.append(BundleLoadError(entry, error.code, str(error)))
            continue
        grouped[entry.formulation_id].append(loaded)
    bundles = tuple(
        FormulationBundle(formulation, tuple(items))
        for formulation, items in grouped.items()
    )
    return BundleLoadResult(parsed, bundles, tuple(errors))


class BundleReadError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def _read(entry: ManifestEntry, config: InputConfig) -> LoadedAcquisition:
    if not entry.file_path.is_file():
        raise BundleReadError("HTS_ACQUISITION_MISSING", f"acquisition not found: {entry.file_path}")
    try:
        result = read_electrochem_file(entry.file_path, config)
    except DataReadError as error:
        raise BundleReadError(error.code, f"{entry.file_path.name}: {error}") from error
    except OSError as error:
        raise BundleReadError("HTS_ACQUISITION_UNREADABLE", f"cannot read {entry.file_path.name}: {error}") from error

    # The manifest is allowed to supply metadata the instrument export omits. A
    # value that contradicts the file is a conflict, never a silent override.
    defaults = ExperimentMetadata(
        scan_rate_v_s=entry.scan_rate_v_s,
        electrode_area_cm2=entry.electrode_area_cm2,
        reference_electrode=entry.reference_electrode,
    )
    try:
        metadata = result.data.metadata.with_defaults(defaults)
    except MetadataConflictError as error:
        raise BundleReadError("METADATA_CONFLICT", f"{entry.file_path.name}: {error}") from error
    return LoadedAcquisition(entry, replace(result.data, metadata=metadata), result.report)


def group_entries(manifest: Manifest) -> dict[str, tuple[ManifestEntry, ...]]:
    """Group manifest rows by formulation without reading any file."""
    grouped: dict[str, list[ManifestEntry]] = defaultdict(list)
    for entry in manifest.entries:
        grouped[entry.formulation_id].append(entry)
    return {key: tuple(value) for key, value in grouped.items()}
