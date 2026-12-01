"""File and directory entry points with per-acquisition error isolation."""

import logging
from collections.abc import Iterator
from dataclasses import dataclass, replace
from pathlib import Path

from ..io import DataReadError, read_electrochem_file
from ..io.models import MetadataConflictError
from ..io.readers import SUPPORTED_SUFFIXES
from .analysis import analyze_esw
from .config import AESWConfig
from .models import AESWResult, Status

_LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class FileError:
    code: str
    exception_type: str
    message: str


@dataclass(frozen=True, slots=True, eq=False)
class BatchItem:
    source_path: Path
    result: AESWResult | None = None
    error: FileError | None = None

    def __post_init__(self) -> None:
        if (self.result is None) == (self.error is None):
            raise ValueError("a batch item requires exactly one result or error")

    @property
    def status(self) -> Status:
        return self.result.status if self.result is not None else Status.FAIL


@dataclass(frozen=True, slots=True, eq=False)
class BatchResult:
    directory: Path
    items: tuple[BatchItem, ...]
    analysis_config: AESWConfig

    @property
    def error_count(self) -> int:
        return sum(item.error is not None for item in self.items)

    @property
    def failed_count(self) -> int:
        return sum(item.status is Status.FAIL for item in self.items)


def analyze_esw_file(file_path: str | Path, config: AESWConfig = AESWConfig()) -> AESWResult:
    """Analyze one supported file. Input contract errors raise DataReadError."""
    if not isinstance(config, AESWConfig):
        raise TypeError("config must be AESWConfig")
    acquisition = read_electrochem_file(file_path, config.input)
    try:
        result = analyze_esw(acquisition.data, config)
    except MetadataConflictError as error:
        raise DataReadError("METADATA_CONFLICT", str(error)) from error
    warnings = tuple(dict.fromkeys(acquisition.report.warnings + result.warnings))
    return replace(result, warnings=warnings, input_report=acquisition.report)


def _batch_paths(root: Path) -> tuple[Path, ...]:
    try:
        paths = tuple(sorted((path for path in root.iterdir() if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES
                              and not (path.suffix.lower() == ".xlsx" and path.name.startswith("~$"))),
                             key=lambda path: (path.name.casefold(), path.name)))
    except OSError as error:
        raise DataReadError("DIRECTORY_IO", str(error)) from error
    if not paths:
        raise DataReadError("NO_INPUT_FILES", f"no CSV, TXT, or XLSX acquisitions in {root}")
    return paths


def _analyze_items(paths: tuple[Path, ...], config: AESWConfig) -> Iterator[BatchItem]:
    for path in paths:
        try:
            result = analyze_esw_file(path, config)
        except Exception as error:
            code = error.code if isinstance(error, DataReadError) else "ANALYSIS_ERROR"
            message = str(error) or type(error).__name__
            _LOGGER.warning("%s [%s] %s", path, code, message)
            yield BatchItem(path, error=FileError(code, type(error).__name__, message))
        else:
            if result.status is Status.FAIL:
                _LOGGER.warning("%s [FAIL] %s", path, result.recommended_action)
            yield BatchItem(path, result=result)


def analyze_esw_batch(directory: str | Path, config: AESWConfig = AESWConfig()) -> BatchResult:
    """Analyze supported immediate children in filename order, recording each outcome."""
    if not isinstance(config, AESWConfig):
        raise TypeError("config must be AESWConfig")
    root = Path(directory).absolute()
    return BatchResult(root, tuple(_analyze_items(_batch_paths(root), config)), config)
