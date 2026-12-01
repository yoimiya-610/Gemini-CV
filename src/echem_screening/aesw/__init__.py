"""Apparent electrochemical stability window analysis API."""

from ..io import ElectrochemData, ExperimentMetadata
from .analysis import analyze_esw
from .batch import BatchResult, analyze_esw_batch, analyze_esw_file
from .config import AESWConfig, CurrentMode, PlotConfig, PlotFormat, load_config
from .events import classify_events
from .export import BatchExportResult, ExportFormat, export_esw_batch, export_esw_result, run_esw_batch
from .figures import PlotKind, export_esw_plots, plot_esw
from .models import AESWResult, Method, MethodStatus, ReactionClass, Status
from .onset import detect_derivative, detect_tangent, detect_threshold
from .preprocess import prepare_branch

__all__ = [
    "AESWConfig", "AESWResult", "BatchExportResult", "BatchResult", "CurrentMode", "ElectrochemData", "ExperimentMetadata",
    "ExportFormat", "Method", "MethodStatus", "PlotConfig", "PlotFormat", "PlotKind", "ReactionClass", "Status", "analyze_esw", "analyze_esw_batch",
    "analyze_esw_file", "classify_events", "detect_derivative", "detect_tangent", "detect_threshold", "export_esw_batch",
    "export_esw_plots", "export_esw_result", "load_config", "plot_esw", "prepare_branch", "run_esw_batch",
]
